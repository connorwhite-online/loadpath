"""Feature lines of a lumpy, melted generated mesh: creases and ridges found
as crest lines of curvature, kept only if lumps cannot have made them, then
placed at the intersection of the two sides fitted away from the line.

What melt does to an edge (derived here, checked in tests/test_featurelines.py).
The generator blurs the distance field with a Gaussian of standard deviation
s. A sharp edge turning by theta is max(d1, d2) of two planes' distances;
E|u + N| for N ~ N(0, w^2) is w psi(u / w) with psi(z) = sqrt(2/pi) e^(-z^2/2)
+ z erf(z / sqrt 2), so the blurred zero set in the bisector frame (p along
the bisector, t across) is p = -tan(theta/2) s psi(t/s), and psi(z) -> |z|
away from the edge. It lies inside the sharp V by tan(theta/2) s (psi - |z|).
Three facts follow:
  apex bias       sqrt(2/pi) tan(theta/2) s, inward: why the sides are
                  intersected and the apex is not taken as the line;
  peak curvature  tan(theta/2) sqrt(2/pi) / s (radius 1.25 s / tan(theta/2));
  area between the V and the profile = tan(theta/2) s^2, since the integral
                  of psi(z) - |z| is 1 (E of the integral of |z+w| - |z| is w^2).
`radius` reports the area as the radius R_A of the circular fillet with the
same area, R_A^2 (tan(theta/2) - theta/2): an integral over many vertices
instead of a curvature read off a noisy apex. A sharp edge blurred by s thus
reads R_A = c(theta) s, c = sqrt(tan(theta/2) / (tan(theta/2) - theta/2)) (2.16
at 90 deg); a line whose R_A exceeds c s by twice its standard error is a
ridge (a fillet with its own radius), otherwise a crease (meant sharp: its
radius is not distinguishable from the blur). Inverting the area gives s:
`melt_scale` = sqrt(area / tan(theta/2)) of the sharpest well-measured line
(turn > 30 deg), floored at half the vertex spacing, the smallest radius the
mesh can show. Assumed: Gaussian isotropic blur as in
loadpath.benchmarks.generated. A mesh with no sharp line cannot separate a
fillet from a blur: its melt is the upper bound read off the lines it has,
and such a line reads crease.

Detection. Curvature is the largest-magnitude principal curvature of a
Gaussian-weighted quadric over radius rho at points thinned to rho/3. rho
comes from a ladder (3, 4.2, 6, 8.5 h) by one criterion: the 99.5th
percentile of k over the robust spread (1.4826 MAD) of k, the scale where the
strongest curvature stands furthest above what the bulk (the lumps) makes. A
point is a crest if k beats both neighbours across the line and exceeds
mu + z sigma of the bulk, z = sqrt(2 ln N), N the independent cells of area
rho^2 (a Bonferroni margin). Lumps of amplitude a and wavelength L curve by
about a (2 pi / L)^2; with `noise` given sigma is floored at 0.87 noise /
sig_l^2, sig_l half the correlation length of the mesh's own curvature
(approximate). Crest points are chained (minimum spanning tree, longest path)
and a line is kept if the mean of its strengths in sigma units times sqrt(n)
(n its independent samples, lumps' mean has sigma / sqrt n) beats the same z.
Each line point's two sides are fitted beyond 3 s from the line (plane plus a
quadratic along the line) and intersected; the corner line is smoothed along
itself over rho.

Checked against loadpath.benchmarks.generated (remote, bottle, mouse x three
levels x two seeds): table in the commit message. Indexed endpoint joins
checked against exhaustive search on fragmented lines with ties and loops.
"""
from dataclasses import dataclass
import os
from math import erf, sqrt

import numpy as np


@dataclass
class FeatureLine:
    points: np.ndarray        # (N, 3) polyline on the mesh, evenly spaced
    closed: bool
    kind: str                 # "crease" | "ridge"
    radius: float             # mm, area-equivalent fillet radius across the line
    angle: float              # degrees, between the tangent planes of the two sides
    confidence: float         # 0..1, the line's evidence against the lump test
    melt_ratio: float = 1.0   # radius / (c(angle) melt_scale): 1 is a blurred sharp edge


# ------------------------------------------------------------------ melt theory

def melt_radius_factor(theta):
    """c(theta): area-equivalent radius of a sharp edge of turn theta (rad)
    after a Gaussian blur of the field of standard deviation s, in units of s."""
    t = np.tan(theta / 2.0)
    return float(np.sqrt(t / max(t - theta / 2.0, 1e-12)))


def melt_apex_bias(theta, s):
    """How far inside the sharp edge the blurred apex lies (mm)."""
    return float(sqrt(2.0 / np.pi) * np.tan(theta / 2.0) * s)


# ------------------------------------------------------------------ edge or blend

def span_miss(radius, theta, span, crease=False):
    """How far a cubic spline with knots every `span` mm stands off a line's
    profile at worst, mm: two straight sides turning `theta` (rad) through a
    circular fillet of `radius`, the spline fitted by least squares with a
    knot on the line (where a layout that takes the line lays its loop).
    `crease`: the knot on the line is a crease (the spline is only
    continuous there). In the bisector frame, the spans measured along the
    sides and the miss square to them, read within two spans of the line
    (exact from the B-spline basis; the frame is the docstring's above, and
    like it holds for turns short of 180 degrees). A smooth spline misses a
    sharp edge of 90 degrees by 0.080 span and a fillet of half a span's
    radius by 0.008; a creased one misses the sharp edge by nothing and
    fillets of a quarter span and more as the smooth one does."""
    from scipy.interpolate import BSpline
    theta = float(np.clip(theta, 1e-6, np.pi - 1e-3))
    c, t = np.cos(theta / 2.0), np.tan(theta / 2.0)
    R, wx = max(float(radius), 0.0), float(span) * c
    spans, per = 6, 48
    kn = np.arange(-spans, spans + 1) * wx
    if crease:
        kn = np.sort(np.r_[kn, 0.0, 0.0])
    kn = np.r_[[kn[0]] * 3, kn, [kn[-1]] * 3]
    x = np.linspace(kn[0], kn[-1], 2 * spans * per + 1)
    y = -t * np.abs(x)
    if R > 0:
        y = np.where(np.abs(x) < R * np.sin(theta / 2.0), np.sqrt(np.maximum(R * R - x * x, 0.0)) - R / c, y)
    B = BSpline.design_matrix(x, kn, 3).toarray()
    r = (B @ np.linalg.lstsq(B, y, rcond=None)[0] - y) * c
    return float(np.abs(r[np.abs(x) <= 2.0 * wx]).max())


def edge_kind(radius, angle, tolerance, span):
    """"crease" or "ridge": whether a found line of area-equivalent `radius`
    (mm) and turn `angle` (degrees) is an edge of the surface or a blend in
    it, for a surface laid to `tolerance` (mm) by a layout whose shortest
    span is `span` (mm; sparsecage.shortest_span).

    The decision is which reading stands nearer the MESH, since that is
    what the deviation and the shape gate measure and what the mesh shows
    (melt and sampling only round an edge, so the measured radius is an
    upper bound of the meant one, and the profile with that radius is the
    mesh's own):
      smooth  the best a smooth layout can do is its shortest span across
              the line with a loop on it: span_miss(radius, theta, span);
      creased the same spans with the loop a crease:
              span_miss(..., crease=True).
    A line is an edge when the smooth reading cannot be laid to tolerance
    (its miss is over `tolerance`) and the creased one stands nearer.
    Otherwise it stays a blend: the layout can carry the mesh's own profile,
    and no assumption about what was meant is needed.

    What follows, without a constant set for it. A melted mesh: a sharp edge
    blurred by s reads a radius c(theta) s (2.16 s at 90 degrees: 1.7 mm at
    the bench's typical melt of 0.8), three quarters of the 2.1 mm span its
    0.5 mm mesh allows, and the smooth spline carries that profile to 0.03
    mm for a tolerance of 0.12 to 0.5: every bench line stays a blend, which
    is the measured rule this replaces (found lines taken sharp there:
    mouse 0.33 against 0.13 mm to truth). The lumps enter through the
    tolerance (sigma / sqrt(images), floored). A crisp mesh: an edge reads
    the radius its sampling leaves, about c h / 2 for edges of h, a quarter
    of the shortest span 4 h, where the smooth miss is 0.02 to 0.08 span
    (0.15 to 0.5 mm at h = 1.65 for a tolerance of 0.1) and the crease's
    is less: an edge. Measured (2026-12-13, pitch 0.5, seeds 0 and 1): the
    twelve bench meshes 0 edges of 205 lines, the nearest a rough remote's
    true sharp top edge at 0.64 of the tolerance; a generated truck body
    (410k faces, 1.65 mm edges, mirror mismatch 0.07 mm) 92 edges of 141.
    Assumed: the line's profile is a circular fillet between flats (a
    curved side adds its own miss to both readings alike); a line the
    layout lays no loop on is missed by more, whichever its kind."""
    th = np.radians(float(angle))
    smooth = span_miss(radius, th, span)
    if smooth <= float(tolerance):
        return "ridge"
    return "crease" if span_miss(radius, th, span, crease=True) < smooth else "ridge"


# ------------------------------------------------------------------ curvature

def _thin(V, d):
    """Indices of one vertex per d-voxel (the one nearest the voxel's mean)."""
    key = np.floor((V - V.min(0)) / d).astype(np.int64)
    key = key[:, 0] + 100003 * key[:, 1] + 10000019 * key[:, 2]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    cnt = np.diff(np.r_[start, len(ks)])
    mean = np.add.reduceat(V[order], start) / cnt[:, None]
    grp = np.repeat(np.arange(len(start)), cnt)
    dist = np.linalg.norm(V[order] - mean[grp], axis=1)
    o2 = np.lexsort((dist, grp))
    first = np.r_[0, np.flatnonzero(np.diff(grp[o2])) + 1]
    return order[o2[first]]


def _curvature(V, VN, tree, Q, rho):
    """Largest-|k| principal curvature (positive convex) and its cross
    direction at points Q, from Gaussian-weighted quadrics over rho."""
    n = len(Q)
    kmax = np.zeros(n)
    e1 = np.zeros((n, 3))
    N = np.zeros((n, 3))
    sig = rho / 2.0
    Vp = np.vstack([V, np.zeros((1, 3))])
    VNp = np.vstack([VN, np.zeros((1, 3))])
    for s0 in range(0, n, 3000):
        sl = slice(s0, min(n, s0 + 3000))
        # Keep neighbour storage bounded by one fit batch. Columns past
        # the fullest neighbourhood in this batch carry only zero weight.
        dd, ii = tree.query(Q[sl], k=300, distance_upper_bound=rho, workers=1)
        cols = max(int(np.isfinite(dd).sum(axis=1).max()), 1)
        dd, ii = dd[:, :cols], ii[:, :cols]
        ok = np.isfinite(dd)
        w = np.where(ok, np.exp(-0.5 * (np.where(ok, dd, 0) / sig) ** 2), 0.0)
        ii = np.where(ok, ii, len(V))
        nn = np.einsum("nk,nkj->nj", w, VNp[ii])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        ref = np.where(np.abs(nn[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        T1 = np.cross(nn, ref)
        T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
        T2 = np.cross(nn, T1)
        D = np.where(ok[..., None], Vp[ii] - Q[sl][:, None, :], 0.0)
        x = np.einsum("nkj,nj->nk", D, T1)
        y = np.einsum("nkj,nj->nk", D, T2)
        z = np.einsum("nkj,nj->nk", D, nn)
        M = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], -1) * w[..., None]
        MtM = np.einsum("nki,nkj->nij", M, M) + 1e-9 * np.eye(6)
        Mtb = np.einsum("nki,nk->ni", M, z * w)
        c = np.linalg.solve(MtM, Mtb[..., None])[..., 0]
        H = np.stack([np.stack([2 * c[:, 0], c[:, 1]], -1), np.stack([c[:, 1], 2 * c[:, 2]], -1)], -2)
        lam, vec = np.linalg.eigh(H)
        pick = (np.abs(lam[:, 1]) >= np.abs(lam[:, 0])).astype(int)
        r = np.arange(len(lam))
        kmax[sl] = -lam[r, pick]                           # convex: bends away from the normal
        v2 = vec[r, :, pick]
        e1[sl] = v2[:, :1] * T1 + v2[:, 1:] * T2
        N[sl] = nn
    return kmax, e1, N


def _robust(k):
    mu = float(np.median(k))
    return mu, max(1.4826 * float(np.median(np.abs(k - mu))), 1e-9)


def _corr_length(Q, k):
    """Distance at which the correlation of k between nearby point pairs falls to 1/e."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    sel = rng.choice(len(Q), min(len(Q), 3000), replace=False)
    d, j = cKDTree(Q).query(Q[sel], k=60)
    kk = np.clip(k - np.median(k), -3 * k.std(), 3 * k.std())
    num = (kk[sel][:, None] * kk[j]).ravel()
    dd = d.ravel()
    bins = np.linspace(0, dd.max(), 25)
    b = np.digitize(dd, bins)
    c = np.array([num[b == i].mean() if (b == i).sum() > 20 else np.nan for i in range(1, len(bins))])
    if not (np.isfinite(c[0]) and c[0] > 0):
        return float(bins[-1])
    c = c / c[0]
    below = np.flatnonzero(c < np.exp(-1))
    return float(bins[below[0]]) if len(below) else float(bins[-1])


# ------------------------------------------------------------------ crest lines

def _along_mean(Q, k, e1, N, rho, d):
    """Matched filter for a line: the mean of k over points that lie along the
    line through each point (its direction is perpendicular to e1 in the
    tangent plane), within +-1.5 d across and a Gaussian of sigma rho along,
    weighted, with e1 agreeing. Lumps' k averages down by sqrt(independent
    samples along the window); a crease's does not."""
    from scipy.spatial import cKDTree
    pr = cKDTree(Q).query_pairs(7.5 * rho, output_type="ndarray")
    e2 = np.cross(N, e1)
    num = k.copy()
    den = np.ones(len(Q))
    n = len(Q)
    # in chunks (the arrays of 8M pairs fall out of cache), the pair's offset and the two directions' e1
    # agreement shared; the cheap tests first: the slab across the line keeps about one pair in seven, and
    # a pair outside any of the three tests has weight 0
    for s0 in range(0, len(pr), 400000):
        a0, b0 = pr[s0:s0 + 400000, 0], pr[s0:s0 + 400000, 1]
        u0 = Q[b0] - Q[a0]
        agree = np.abs(np.einsum("ij,ij->i", e1[b0], e1[a0])) > 0.8      # the same both ways
        for a, b, u in ((a0, b0, u0), (b0, a0, -u0)):                    # i = a sees j = b
            m = (np.abs(np.einsum("ij,ij->i", u, e1[a])) <= 1.5 * d) & agree
            a_, b_, u_ = a[m], b[m], u[m]
            w = np.exp(-0.5 * (np.einsum("ij,ij->i", u_, e2[a_]) / (3 * rho)) ** 2)
            num += np.bincount(a_, w * k[b_], n)
            den += np.bincount(a_, w, n)
    return num / den


def _crest_points(Q, k, e1, d, thr):
    """Query points whose k exceeds thr and both neighbours across the line
    (along e1 at distance d)."""
    from scipy.spatial import cKDTree
    t = cKDTree(Q)
    cand = np.flatnonzero(k > thr)
    keep = np.ones(len(cand), bool)
    for sgn in (1.0, -1.0):
        dist, j = t.query(Q[cand] + sgn * d * e1[cand], k=1)
        keep &= (k[cand] >= k[j]) | (dist > 1.5 * d)
    return cand[keep]


def _chains(P, E1, d):
    """Order crest points into polylines: minimum spanning tree over points
    within 2.2 d that are mostly along the line, longest path of each
    component, repeated once on the leftovers. [(index array, closed)]"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
    from scipy.spatial import cKDTree
    out = []
    left = np.arange(len(P))
    for _ in range(3):
        if len(left) < 6:
            break
        X, Ex = P[left], E1[left]
        pairs = cKDTree(X).query_pairs(2.2 * d, output_type="ndarray")
        if not len(pairs):
            break
        u = X[pairs[:, 1]] - X[pairs[:, 0]]
        L = np.linalg.norm(u, axis=1)
        across = np.maximum(np.abs(np.einsum("ij,ij->i", u, Ex[pairs[:, 0]])),
                            np.abs(np.einsum("ij,ij->i", u, Ex[pairs[:, 1]]))) / np.maximum(L, 1e-12)
        keep = across < 0.5                       # within 30 deg of the line direction
        pairs, L = pairs[keep], L[keep] * (1.0 + 4.0 * across[keep] ** 2)   # off-line steps cost more, so the tree follows the line
        if not len(pairs):
            break
        T = minimum_spanning_tree(sp.coo_matrix((L, (pairs[:, 0], pairs[:, 1])), shape=(len(X), len(X))).tocsr())
        T = T + T.T
        nc, lab = connected_components(T, directed=False)
        used = np.zeros(len(X), bool)
        # Keep the same member order as flatnonzero without scanning
        # every crest point again for every disconnected fragment.
        order = np.argsort(lab, kind="stable")
        counts = np.bincount(lab, minlength=nc)
        ends = np.cumsum(counts)
        for c in np.flatnonzero(counts >= 6):
            mem = order[ends[c] - counts[c]:ends[c]]
            sub = T[mem][:, mem]
            d0 = dijkstra(sub, indices=0, directed=False)
            a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
            da, pred = dijkstra(sub, indices=a, directed=False, return_predecessors=True)
            b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
            path = [b]
            while path[-1] != a:
                path.append(int(pred[path[-1]]))
            path = np.array(path)
            if len(path) < 6:
                continue
            gap = np.linalg.norm(X[mem[path[0]]] - X[mem[path[-1]]])
            out.append((left[mem[path]], bool(gap < 2.2 * d and len(path) > 8)))
            used[mem[path]] = True
        left = left[~used]
    return out


def _join(chains, P, E1, d, reach):
    """Join open chains whose end points lie within `reach` of each other and
    continue each other's direction (a gap in the crest where the lumps flatten
    it); a chain whose two ends meet is closed. Returns [(index array, closed)]."""
    from heapq import heappop, heappush
    from scipy.spatial import cKDTree

    # A join only removes endpoints. Their positions never change, so one
    # spatial index suffices. The merged chain occupies the earlier slot,
    # preserving the exhaustive scan's tie order (a, b, wa, wb).
    live = {i: (np.asarray(idx), closed) for i, (idx, closed) in enumerate(chains)}
    ends = {}
    points = []
    for i, (idx, closed) in live.items():
        if not closed:
            ends[i] = (len(points), len(points) + 1)
            points.extend((idx[0], idx[-1]))
    if not points:
        return list(live.values())
    tree = cKDTree(P[points])
    owner = {p: (i, w) for i, pair in ends.items() for w, p in enumerate(pair)}
    version = [0] * len(live)
    queue = []

    def end_dir(idx, which):
        v = P[idx[0]] - P[idx[min(3, len(idx) - 1)]] if which == 0 else P[idx[-1]] - P[idx[max(-4, -len(idx))]]
        return v / max(np.linalg.norm(v), 1e-12)

    def offer(i, initial=False):
        for p in ends[i]:
            # The box is a broad phase only. Use the original Euclidean
            # norm for both the reach test and the priority.
            for q in tree.query_ball_point(P[points[p]], reach, p=np.inf):
                if q not in owner or p == q:
                    continue
                j = owner[q][0]
                if i == j and p > q:
                    continue
                if initial and i > j:
                    continue
                (a, wa), (b, wb) = sorted((owner[p], owner[q]))
                ia, ib = live[a][0], live[b][0]
                u, v = points[ends[a][wa]], points[ends[b][wb]]
                g = P[v] - P[u]
                L = np.linalg.norm(g)
                if L > reach or (a == b and len(ia) < 8):
                    continue
                if L > 0.5 * d:
                    if max(abs(g @ E1[u]), abs(g @ E1[v])) > 0.5 * L:
                        continue
                    ga = g / max(L, 1e-9)
                    if end_dir(ia, wa) @ ga < 0.3 or end_dir(ib, wb) @ -ga < 0.3:
                        continue
                heappush(queue, (L, a, b, wa, wb, version[a], version[b]))

    for i in ends:
        offer(i, initial=True)
    while queue:
        _, a, b, wa, wb, va, vb = heappop(queue)
        if version[a] != va or version[b] != vb:
            continue                          # a previous join replaced this chain
        version[a] += 1
        del owner[ends[a][wa]], owner[ends[b][wb]]
        if a == b:
            live[a] = (live[a][0], True)
            del ends[a]
        else:
            version[b] += 1
            ia, ib = live[a][0], live.pop(b)[0]
            live[a] = (np.r_[ia if wa else ia[::-1], ib[::-1] if wb else ib], False)
            ends[a] = (ends[a][1 - wa], ends.pop(b)[1 - wb])
            owner[ends[a][0]], owner[ends[a][1]] = (a, 0), (a, 1)
            offer(a)                          # only this chain has new neighbours or directions
    return list(live.values())


def _resample(P, closed, step):
    Pc = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pc, axis=0), axis=1))]
    n = max(int(round(s[-1] / step)), 3)
    u = np.arange(n) * s[-1] / n if closed else np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, Pc[:, i]) for i in range(3)], 1)


def _smooth_line(P, closed, sigma, step):
    """Gaussian smoothing along the polyline (sigma mm), ends extended by reflection."""
    n = len(P)
    m = min(max(int(np.ceil(3 * sigma / step)), 1), n - 1)
    k = np.exp(-0.5 * (np.arange(-m, m + 1) * step / sigma) ** 2)
    k /= k.sum()
    if closed:
        Pe = np.vstack([P[-m:], P, P[:m]])
    else:
        Pe = np.vstack([2 * P[0] - P[1:m + 1][::-1], P, 2 * P[-1] - P[-m - 1:-1][::-1]])
    return np.stack([np.convolve(Pe[:, i], k, mode="valid") for i in range(3)], 1)


def _tangents(P, closed):
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
    return T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ side fits

def _fit_sides(V, VN, tree, P, T, t0, W, a, h):
    """At each line point fit the two sides (a plane b = c0 + c1 x + g y plus e y^2, x across, y along the
    line; a cross-line quadratic term was tried and extrapolates too wildly) beyond |x| = t0 within W and |y| <= a, and
    intersect them. Returns corner points, turn angle (rad) between the sides'
    tangent planes at the corner, and the area (mm^2) between the V of the two
    sides and the surface within t0 of the corner; NaN where a side is empty."""
    n = len(P)
    corner = np.full((n, 3), np.nan)
    theta = np.full(n, np.nan)
    area = np.full(n, np.nan)
    R = float(np.hypot(W, a))
    for i in range(n):
        c = P[i]
        idx = np.array(tree.query_ball_point(c, R))
        if len(idx) < 20:
            continue
        b = VN[idx].mean(0)
        if np.linalg.norm(b) < 1e-6:
            continue
        b /= np.linalg.norm(b)
        tau = T[i] - (T[i] @ b) * b
        if np.linalg.norm(tau) < 1e-6:
            continue
        tau /= np.linalg.norm(tau)
        t = np.cross(b, tau)
        D = V[idx] - c
        al, cr, hb = D @ tau, D @ t, D @ b
        inb = (np.abs(al) <= a) & (np.abs(cr) <= W)
        fits = []
        for sgn in (1.0, -1.0):
            m = inb & (sgn * cr >= t0)
            if m.sum() < 12:
                break
            A = np.stack([np.ones(m.sum()), cr[m], np.zeros(m.sum()), al[m], al[m] ** 2], 1)
            fits.append(np.linalg.lstsq(A, hb[m], rcond=1e-9)[0])
        if len(fits) < 2:
            continue
        (a1, b1, q1, g1, _), (a2, b2, q2, g2, _) = fits
        x = 0.0                                   # root of the difference of the sides nearest the start
        for _ in range(6):
            f = (a1 - a2) + (b1 - b2) * x + (q1 - q2) * x * x
            df = (b1 - b2) + 2 * (q1 - q2) * x
            if abs(df) < 1e-9:
                break
            x -= f / df
        if not np.isfinite(x) or abs(x) > 1.5 * t0:
            continue
        s1, s2 = b1 + 2 * q1 * x, b2 + 2 * q2 * x
        n1 = np.array([-s1, -g1, 1.0]); n1 /= np.linalg.norm(n1)
        n2 = np.array([-s2, -g2, 1.0]); n2 /= np.linalg.norm(n2)
        theta[i] = np.arccos(np.clip(n1 @ n2, -1, 1))
        corner[i] = c + x * t + (a1 + b1 * x + q1 * x * x) * b
        w = inb & (np.abs(cr - x) <= t0)
        if w.sum() >= 6:
            f1 = a1 + b1 * cr + q1 * cr ** 2 + g1 * al
            f2 = a2 + b2 * cr + q2 * cr ** 2 + g2 * al
            gap = np.minimum(f1, f2) - hb
            bins = np.linspace(x - t0, x + t0, max(int(2 * t0 / max(h, 1e-6)), 3) + 1)
            bi = np.digitize(cr[w], bins) - 1
            gm = np.array([gap[w][bi == j].mean() if (bi == j).any() else np.nan for j in range(len(bins) - 1)])
            ok = np.isfinite(gm)
            if ok.sum() >= 3:
                gm = np.interp(np.arange(len(gm)), np.flatnonzero(ok), gm[ok])
                area[i] = float(gm.sum() * (bins[1] - bins[0]))
    return corner, theta, area


# ------------------------------------------------------------------ pipeline

def _detect(mesh, noise=None, s_known=None, memo=None):
    """(lines as dicts, diagnostics). `s_known` re-runs the side fits with the
    measured melt scale (second pass). `memo`: a dict that keeps the scale
    search (it does not depend on `s_known`), so the second pass reads
    curvature once, not twice."""
    from scipy.spatial import cKDTree
    V = np.asarray(mesh.vertices, float)
    VN = np.asarray(mesh.vertex_normals, float)
    tree = cKDTree(V)
    h = float(np.mean(mesh.edges_unique_length))
    # scale: the rho at which the strongest crest line is most significant
    # (mean strength in sigma units times sqrt(independent samples along it))
    best = memo.get("best") if memo is not None else None
    for f in (2.5, 3.5, 5.0, 7.0) if best is None else ():
        rho = f * h
        if best is not None and rho > 0.25 * float(np.max(mesh.extents)):
            break
        d = rho / 1.5                  # crest points every d; the side fits place the line to better than d
        Q = V[_thin(V, d)]
        k, e1, Nq = _curvature(V, VN, tree, Q, rho)
        k = _along_mean(Q, k, e1, Nq, rho, d)
        mu, sd = _robust(k)
        ell = max(_corr_length(Q, k), rho)
        sd_pred = 0.87 * float(noise) / max(ell / 2.0, 1e-3) ** 2 if noise else 0.0
        sigma = max(sd, sd_pred)
        zb = sqrt(2.0 * np.log(max(float(mesh.area) / rho ** 2, 10.0)))
        cand = _crest_points(Q, k, e1, d, mu + 1.645 * sigma)   # continuation level, one-sided 5%
        chains = _join(_chains(Q[cand], e1[cand], d), Q[cand], e1[cand], d, 7.0 * d) if len(cand) >= 6 else []
        scored = []
        for idx, closed in chains:
            zl = (k[cand[idx]] - mu) / sigma
            ln = float(np.linalg.norm(np.diff(Q[cand[idx]], axis=0), axis=1).sum())
            nl = max(ln / max(2.5 * rho, ell), 1.0)
            scored.append((float(np.mean(zl)) * sqrt(nl), nl, ln))
        top = max((x[0] for x in scored), default=0.0)
        if os.environ.get('FL_DEBUG'):
            print('rho', round(rho, 1), 'sigma', round(sigma, 3), 'mu', round(mu, 3), 'ell', round(ell, 1), 'ncand', len(cand), 'chains', len(chains), 'scores', sorted([round(x[0], 1) for x in scored])[-4:], 'zb', round(zb, 1))
        if best is None or top > best[0] * 1.05:
            best = (top, rho, d, Q, k, e1, mu, sigma, sd, sd_pred, zb, cand, chains, scored, ell)
    if memo is not None:
        memo["best"] = best
    top, rho, d, Q, k, e1, mu, sigma, sd, sd_pred, zb, cand, chains, scored, ell = best
    diag = dict(rho=rho, sigma_k=sigma, sigma_k_measured=sd, sigma_k_noise=sd_pred, z=zb, h=h, corr=ell,
                n_crest=int(len(cand)))
    if not chains:
        return [], diag
    step = rho / 3.0
    cand_d = d
    s_fit = s_known if s_known is not None else 0.25 * rho
    lines = []
    for (idx, closed), (S, n_ind, _) in zip(chains, scored):
        if S < zb:
            continue
        t0 = max(3.0 * s_fit, 0.5 * rho)
        W = t0 + 2.0 * rho
        P = _resample(Q[cand[idx]], closed, step)
        if len(P) < 8:
            continue
        P = _smooth_line(P, closed, rho / 2.0, step)
        corner, theta, area = _fit_sides(V, VN, tree, P, _tangents(P, closed), t0, W, rho, h)
        good = np.isfinite(theta) & np.all(np.isfinite(corner), 1)
        if good.sum() < 6:
            continue
        ar = np.arange(len(P))
        C = np.stack([np.interp(ar, ar[good], corner[good, i]) for i in range(3)], 1)
        C = _resample(_smooth_line(C, closed, rho, step), closed, step)
        length = float(np.linalg.norm(np.diff(np.vstack([C, C[:1]]) if closed else C, axis=0), axis=1).sum())
        th, ar_ = theta[good], area[good]
        rec = dict(points=C, closed=closed, theta=th, area=ar_, S=S, n=n_ind, z=zb, length=length)
        thd, R, _ = _stats(rec)
        # the turn must happen within the lumps' own correlation length, else it is the form's, not a feature
        if not np.isfinite(R) or R * np.tan(np.radians(thd) / 2.0) > ell:
            continue
        lines.append(rec)
    return lines, diag


def _stats(L):
    """(turn deg, R_A, s) of a line: the mean area over its points (lump
    errors of the side fits have zero mean, so the mean is unbiased where a
    median of per-point radii is not)."""
    th = float(np.nanmedian(L["theta"]))
    ok = np.isfinite(L["area"])
    if not ok.any():
        return float(np.degrees(th)), float("nan"), float("nan")
    A = max(float(np.mean(L["area"][ok])), 0.0)
    t = np.tan(th / 2.0)
    return float(np.degrees(th)), float(np.sqrt(A / max(t - th / 2.0, 1e-6))), float(np.sqrt(A / max(t, 1e-6)))


def _melt_from(lines, h):
    sharp = [_stats(L)[2] for L in lines if _stats(L)[0] > 30 and np.isfinite(_stats(L)[2])]
    return max(min(sharp), 0.5 * h) if sharp else 0.5 * h


def _analyse(mesh, noise=None):
    cache = mesh.metadata.setdefault("_featurelines", {})
    key = None if noise is None else float(noise)
    if key not in cache:
        memo = {}
        lines, diag = _detect(mesh, noise, memo=memo)
        s0 = _melt_from(lines, diag["h"])
        if lines:
            lines, d2 = _detect(mesh, noise, s_known=s0, memo=memo)
            diag.update(d2)
            s0 = _melt_from(lines, diag["h"])
        cache[key] = (lines, s0, diag)
    return cache[key]


def melt_scale(mesh):
    """The generator's blur s (mm), measured from the mesh: the smallest
    radius of curvature the mesh carries is c(theta) s for an edge of turn
    theta (see the module docstring). Read off the sharpest well-measured
    feature line, floored at half the vertex spacing."""
    return float(_analyse(mesh)[1])


def feature_lines(mesh, noise=None, symmetry=None):
    """Feature lines of `mesh` as FeatureLine. `noise`: RMS lump amplitude
    (mm) if known. `symmetry`: objects with kind ("mirror"/"axis"), point,
    normal; the set is made symmetric under them."""
    lines, s_melt, diag = _analyse(mesh, noise)
    out = []
    for L in lines:
        th, R, s = _stats(L)
        # A fitted line between coplanar sides has no turn or melt
        # radius. Discard that line alone, retaining the measured edges.
        if not np.isfinite(R) or not th > 0 or not s_melt > 0:
            continue
        c = melt_radius_factor(np.radians(th))
        per = L["area"][np.isfinite(L["area"])]
        nb = max(int(len(per) / max(L["n"], 1.0)), 1)
        blocks = np.array([np.mean(b) for b in np.array_split(per, nb)])
        kite = max(np.tan(np.radians(th) / 2.0) - np.radians(th) / 2.0, 1e-6)
        se_A = float(np.std(blocks) / sqrt(len(blocks))) if len(blocks) > 1 else float(np.mean(per))
        se = se_A / (2.0 * max(R, 1e-6) * kite)             # d R_A = d A / (2 R_A kite)
        kind = "ridge" if R > c * s_melt + 2.0 * se else "crease"
        out.append(FeatureLine(L["points"], L["closed"], kind, R, th, float(_cdf(L["S"] - L["z"])), R / (c * s_melt)))
    return _symmetrise(out, symmetry, diag["rho"]) if symmetry else out


def _cdf(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


# ------------------------------------------------------------------ symmetry

def _reflect(P, point, normal):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    return P - 2.0 * ((P - np.asarray(point, float)) @ n)[:, None] * n


def _perp(n):
    ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, ref)
    return u / np.linalg.norm(u)


def _like(L, P, conf=None, radius=None, angle=None):
    return FeatureLine(P, L.closed, L.kind, L.radius if radius is None else radius,
                       L.angle if angle is None else angle, L.confidence if conf is None else conf, L.melt_ratio)


def _symmetrise(lines, symmetry, rho):
    """Mirror: each line is averaged with the reflection of the line whose
    reflection lies within rho of it (itself, if it is its own image); a line
    with no partner is added reflected, confidence halved. Axis: a closed line
    around the axis whose height and radius are constant becomes a circle."""
    from scipy.spatial import cKDTree
    for s in symmetry:
        pt, nm = np.asarray(s.point, float), np.asarray(s.normal, float)
        nm = nm / np.linalg.norm(nm)
        if getattr(s, "kind", "mirror") == "axis":
            u = _perp(nm)
            v = np.cross(nm, u)
            new = []
            for L in lines:
                rel = L.points - pt
                hh = rel @ nm
                rad = np.linalg.norm(rel - hh[:, None] * nm, axis=1)
                P = L.points
                if L.closed and np.std(hh) < 0.1 * np.mean(rad) and np.std(rad) < 0.2 * np.mean(rad):
                    ang = np.arctan2(rel @ v, rel @ u)
                    P = pt + hh.mean() * nm + rad.mean() * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
                new.append(_like(L, P))
            lines = new
            continue
        trees = [cKDTree(L.points) for L in lines]
        done, new = set(), []
        for i, L in enumerate(lines):
            R = _reflect(L.points, pt, nm)
            dists = [float(np.median(t.query(R)[0])) for t in trees]
            j = int(np.argmin(dists))
            if dists[j] > rho:
                new += [_like(L, L.points, 0.5 * L.confidence), _like(L, R, 0.5 * L.confidence)]
            elif j == i:
                jj = trees[i].query(R)[1]
                new.append(_like(L, 0.5 * (L.points + _reflect(L.points[jj], pt, nm))))
            elif (j, i) not in done:
                done.add((i, j))
                M = lines[j]
                Pa = 0.5 * (L.points + _reflect(M.points[trees[j].query(R)[1]], pt, nm))
                rad, ang, cf = 0.5 * (L.radius + M.radius), 0.5 * (L.angle + M.angle), max(L.confidence, M.confidence)
                new += [_like(L, Pa, cf, rad, ang), _like(M, _reflect(Pa, pt, nm), cf, rad, ang)]
        lines = new
    return lines
