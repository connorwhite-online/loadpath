"""
For drawn curves without a mesh, quintic_strip fits one row of C2
patches. Checked on a piecewise polynomial and the freeform pod sections.

Character lines read the way a surfacer reads them: from sections that
no fair curve can follow.

A Class-A face may only turn its curvature once or twice along an
iso-curve (classa: `EXTREMA_OPEN`, a significant extremum being one whose
turning beats the 1 degree stripe kink). On the generated and scanned
bodies resurface handles, the faces that fail that test are not lumpy:
their sections cross crisp lines (arch flares, sills, shoulders), and a
smooth curve forced over a crisp line rings on both sides of it. Fairing
cannot fix that (2026-12-14, CarConcept body on the six-face coarse
layout: mean curvature turned ~100 times along one iso-curve; fairing
every section within +-0.15..0.3 mm removed about 30 % of the extrema,
not the rest). The face has to end at the line.

So the lines are found by the test the faces have to pass:

1. the mesh is cut by three families of parallel planes (`sections`),
   along the axes of the mesh's principal frame, one plane every
   `spacing`;
2. each section is fitted by the fairest curve within +-`band` of it (a
   cubic B-spline minimising the integrated squared third derivative with
   squared excess beyond the band, an active-set Newton solve as
   panelfit._within_band does for a height field). If that curve still
   has more significant curvature extrema than an open face may have
   (classa._turns, _most_between_rests: one bump and one dip), the section
   is cut at its sharpest turn and both pieces are tried again
   (`fair_cuts`);
3. a cut that is a line is a cut its neighbours make too: cuts on
   neighbouring planes of a family are chained when they are mutual
   nearest within `LINK` plane spacings, and a chain is a line once it
   crosses `PERSIST` planes (a cut forced by noise does not repeat on
   the next plane); the same line read by two families is kept once;
4. every line is itself faired in 1D, the fairest curve within the band
   (a line is what the faces end on: its own ripple is every face's).

A line is a crease where the two fair pieces either side of its cuts meet
at more than classa's crease angle (`CREASE_DEG`, the angle below which
classa grades an edge as G1), else a soft line, with the radius of the
circle through the section across the cut.

Checked against: a rounded box with known edges and a crisp crease
(tests/test_curvenet.py), and the CarConcept body (cuts trace the arch
flares in pairs, the sill, roof, hood and fascia edges; image
(working files, not in this repo)).

Assumed: the planes are the principal axes of the mesh (a car's or
product's body axes), one every `spacing` (default the part's size / 120,
so a line is crossed at least every 1 % of the part); pieces shorter than
`MIN_SAMPLES` resampled points are not cut further (a face narrower than
that is a fillet, not a face).
"""
from __future__ import annotations

import numpy as np

CREASE_DEG = 10.0      # classa.check's default crease_deg: above it an edge is a crease, not graded G1
LINK = 2.0             # plane spacings a line may move between neighbouring planes (up to ~63 deg off the planes' normal)
PERSIST = 4            # planes a chain must cross to be a line
MIN_SAMPLES = 16       # resampled points a piece needs to be cut again
PER_SPAN = 4           # resampled points per B-spline span of a piece's fit


# ---- the fairest curve within a band ------------------------------------------

def _band(B, E, z, band, c0, fixed):
    """One coordinate: poles minimising c'Ec / E0 + |excess|^2 in units of
    the band (excess past +-band), the poles in `fixed` held at c0."""
    m = B.shape[1]
    free = np.ones(m, bool)
    free[fixed] = False
    cs, zs = c0 / band, z / band
    e0 = cs @ (E @ cs)
    if e0 <= 1e-20:
        return c0
    Bf = B[:, free]
    Ef = E[np.ix_(free, free)] / e0
    lin = (E[np.ix_(free, ~free)] / e0) @ cs[~free]
    base = B[:, ~free] @ cs[~free]
    K0 = Ef + 1e-7 * (Bf.T @ Bf) / len(z)
    h = cs[free].copy()

    def obj(h):
        err = Bf @ h + base - zs
        ex = err - np.clip(err, -1.0, 1.0)
        return h @ (Ef @ h) + 2.0 * lin @ h + ex @ ex, ex

    val, ex = obj(h)
    for _ in range(60):
        A = Bf[ex != 0]
        g = Ef @ h + lin + Bf.T @ ex
        M = K0 + A.T @ A
        try:
            d = np.linalg.solve(M, g)
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(M, g, rcond=None)[0]
        if d @ g <= 1e-12 * max(val, 1e-30):
            break
        step = 1.0
        while step > 1e-8:
            t = h - step * d
            s, e = obj(t)
            if s < val:
                h, val, ex = t, s, e
                break
            step *= 0.5
        else:
            break
    cs = cs.copy()
    cs[free] = h
    return cs * band


def _spline(s, per_span=PER_SPAN):
    from scipy.interpolate import BSpline
    L = s[-1]
    br = np.linspace(0.0, L, max(1, len(s) // per_span) + 1)
    t = np.r_[[0.0] * 3, br, [L] * 3]
    m = len(t) - 4
    B = BSpline.design_matrix(np.clip(s, 0, L), t, 3).toarray()
    mid = 0.5 * (br[1:] + br[:-1])
    eye = np.eye(m)
    J = np.stack([BSpline(t, eye[i], 3).derivative(3)(mid) for i in range(m)], 1) * np.sqrt(np.diff(br))[:, None]
    return t, B, J.T @ J


def fair_curve(X, band, ends=True):
    """The fairest cubic B-spline within +-band of the polyline X (n, d),
    by coordinate, ends held (`ends`): (scipy BSpline, arclength of X)."""
    from scipy.interpolate import BSpline
    X = np.asarray(X, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    t, B, E = _spline(s)
    c0 = np.linalg.lstsq(B, X, rcond=None)[0]
    m = B.shape[1]
    fixed = np.array([0, m - 1]) if ends else np.array([], int)
    if ends:
        c0[0], c0[-1] = X[0], X[-1]
    C = np.stack([_band(B, E, X[:, k], band, c0[:, k], fixed) for k in range(X.shape[1])], 1)
    return BSpline(t, C, 3), s


def curvature_turns(curve, length, n=None):
    """Significant curvature extrema of a curve as classa counts them on
    an open iso-curve (the most between rests), and its curvature."""
    from . import classa
    n = n or 400
    ss = np.linspace(0.0, length, n)
    d1, d2 = curve.derivative(1)(ss), curve.derivative(2)(ss)
    if d1.shape[1] == 2:
        cr = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    else:
        cr = np.linalg.norm(np.cross(d1, d2), axis=1)
    k = cr / np.maximum(np.linalg.norm(d1, axis=1), 1e-300) ** 3
    ds = np.full(n, ss[1] - ss[0])
    eps = np.radians(classa.KINK_DEG)
    tt = classa._turns(k, ds, eps)
    return (classa._most_between_rests(k, ds, tt, eps) if tt else 0), k


def _turning(X):
    T = np.diff(X, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
    return np.arccos(np.clip((T[1:] * T[:-1]).sum(1), -1.0, 1.0))


def fair_cuts(X, band, limit=None, window=0):
    """Indices where the polyline X must be cut so the fairest curve within
    +-band of every piece turns its curvature no more than an open
    Class-A iso-curve may (`classa.EXTREMA_OPEN`)."""
    from . import classa
    limit = classa.EXTREMA_OPEN if limit is None else limit
    out = []
    if window:
        # creases first: a turn of CREASE_DEG within `window` samples is sharper than the sections resolve
        # read on the fairest curve within the band, not on the samples: the lumps turn a sealed skin's
        # samples by several degrees per step (CarConcept skin: 9838 cuts against 2275 without this)
        c, L = fair_curve(X, band)
        a = np.convolve(_turning(c(L)), np.ones(window), "same")
        # ... and on the samples too: the fair curve rings beside a crease it rounds (a box's 90 degree
        # edges read as two more 10 degree "creases" 6 samples in), and the samples do not
        a = np.minimum(a, np.convolve(_turning(X), np.ones(window), "same"))
        a[:2] = a[-2:] = 0.0
        pk = np.flatnonzero((a >= np.radians(CREASE_DEG)) & (a >= np.r_[a[1:], 0]) & (a > np.r_[0, a[:-1]])) + 1
        keep = []
        for i in pk[np.argsort(-a[pk - 1])]:
            if all(abs(i - j) > window for j in keep):
                keep.append(int(i))
        out = sorted(keep)
    bounds = [0] + out + [len(X) - 1]
    stack = [(a_, b_ + 1) for a_, b_ in zip(bounds[:-1], bounds[1:])]
    while stack:
        a, b = stack.pop()
        P = X[a:b]
        if len(P) < MIN_SAMPLES:
            continue
        c, L = fair_curve(P, band)
        if curvature_turns(c, L[-1])[0] <= limit:
            continue
        w = np.convolve(_turning(P), np.ones(3), "same")
        w[:3] = w[-3:] = 0.0
        i = int(np.argmax(w)) + 1
        if w[i - 1] <= 0:
            continue
        out.append(a + i)
        stack += [(a, a + i + 1), (a + i, b)]
    return sorted(out)


# ---- sections of a mesh -----------------------------------------------------------

def _frame(mesh):
    V = np.asarray(mesh.vertices, float)
    c = V.mean(0)
    w, R = np.linalg.eigh(np.cov((V - c).T))
    return c, R[:, ::-1].T


def _resample(P, step, closed):
    if closed:
        P = np.vstack([P, P[:1]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(2, int(s[-1] / step) + 1)
    x = np.linspace(0.0, s[-1], n + (0 if not closed else 1))[: n if closed else None]
    return np.stack([np.interp(x, s, P[:, k]) for k in range(P.shape[1])], 1)


def sections(mesh, spacing, axes=None):
    """Planar sections of the mesh: list of (family, plane, normal, polyline (n, 3), closed)."""
    c, R = _frame(mesh) if axes is None else (np.asarray(mesh.vertices).mean(0), np.asarray(axes, float))
    V = np.asarray(mesh.vertices, float)
    out = []
    for f, nrm in enumerate(R):
        h = (V - c) @ nrm
        heights = np.arange(h.min() + 0.5 * spacing, h.max(), spacing)
        for pi, z in enumerate(heights):
            try:
                path = mesh.section(plane_origin=c + z * nrm, plane_normal=nrm)
            except Exception:
                path = None
            if path is None:
                continue
            for ent in path.discrete:
                P = np.asarray(ent, float)
                if len(P) < 3:
                    continue
                closed = bool(np.linalg.norm(P[0] - P[-1]) < 1e-6)
                if closed:
                    P = P[:-1]
                out.append((f, pi, nrm, P, closed))
    return out


def _open_at_flattest(P):
    """A closed section opened where it turns least, so every line it
    crosses is inside an open arc."""
    a = np.convolve(np.r_[_turning(np.vstack([P[-1:], P, P[:1]]))], np.ones(9), "same")
    i = int(np.argmin(a))
    return np.vstack([P[i:], P[: i + 1]])


# ---- cuts into lines --------------------------------------------------------------

def _chain(cuts, spacing):
    """Chains of cuts across neighbouring planes of one family: (plane, point index) per chain."""
    from scipy.spatial import cKDTree
    by = {}
    for j, (pl, X) in enumerate(cuts):
        by.setdefault(pl, []).append(j)
    nxt = {}
    for pl, js in by.items():
        ks = by.get(pl + 1)
        if not ks:
            continue
        A = np.array([cuts[j][1] for j in js])
        Bp = np.array([cuts[k][1] for k in ks])
        da, ia = cKDTree(Bp).query(A)
        db, ib = cKDTree(A).query(Bp)
        for a, (d, b) in enumerate(zip(da, ia)):
            if ib[b] == a and d <= LINK * spacing:
                nxt[js[a]] = ks[b]
    has_prev = set(nxt.values())
    chains = []
    for j in range(len(cuts)):
        if j in has_prev:
            continue
        ch = [j]
        while ch[-1] in nxt:
            ch.append(nxt[ch[-1]])
        if len(ch) >= PERSIST:
            chains.append(ch)
    return chains


def character_lines(mesh, band, spacing=None, axes=None, step=None, progress=None):
    """Lines no fair face may cross, as resurface `lines=` dicts
    {"points", "kind", "radius", "closed", "planes", "angle"}, and a report."""
    import time
    t0 = time.time()
    V = np.asarray(mesh.vertices, float)
    size = float(np.linalg.norm(V.max(0) - V.min(0)))
    spacing = spacing or size / 120.0
    if step is None:
        e = np.asarray(mesh.edges_unique_length)
        step = float(min(max(np.median(e), band), spacing / 3.0))   # the section read at least 3x per plane spacing
    secs = sections(mesh, spacing, axes)
    t1 = time.time()
    fam_cuts = {}
    for f, pl, nrm, P, closed in secs:
        if closed:
            P = _open_at_flattest(P)
        X = _resample(P, step, False)
        if len(X) < MIN_SAMPLES:
            continue
        ix = fair_cuts(X, band, window=max(3, int(round(spacing / step))))
        ang = _turning(X)
        tp = np.r_[0.0, _turning(P), 0.0]                 # the section's own vertices: the cut is placed on
        for i in ix:                                      # the sharpest of them within a step (not on the resampling)
            near = np.flatnonzero(np.linalg.norm(P - X[i], axis=1) <= 1.5 * step)
            at = P[near[np.argmax(tp[near])]] if len(near) else X[i]
            lo, hi = max(i - 3, 1), min(i + 3, len(X) - 2)
            a = float(np.degrees(ang[lo - 1:hi].sum()))
            fam_cuts.setdefault(f, []).append((pl, at, a))
    t2 = time.time()
    lines = []
    for f, cuts in fam_cuts.items():
        for ch in _chain([(pl, x) for pl, x, _ in cuts], spacing):
            P = np.array([cuts[j][1] for j in ch])
            ang = float(np.median([cuts[j][2] for j in ch]))
            lines.append(dict(points=P, angle=ang, family=f, planes=len(ch)))
    # the same line read by two families: keep the one crossing more planes
    lines.sort(key=lambda d: -d["planes"])
    kept = []
    from scipy.spatial import cKDTree
    for ln in lines:
        dup = False
        for k in kept:
            d = cKDTree(k["points"]).query(ln["points"])[0]
            if (d <= LINK * spacing).mean() >= 0.5:
                dup = True
                break
        if not dup:
            kept.append(ln)
    out = []
    for ln in kept:
        P = ln["points"]
        if len(P) >= MIN_SAMPLES // 2:
            c, s = fair_curve(P, band)
            P = c(np.linspace(0, s[-1], len(P)))
        kind = "crease" if ln["angle"] >= CREASE_DEG else "ridge"
        out.append(dict(points=P.tolist(), kind=kind, closed=False, angle=round(ln["angle"], 2),
                        planes=int(ln["planes"]), family=int(ln["family"])))
    rep = dict(sections=len(secs), spacing=spacing, step=step, band=band,
               cuts=int(sum(len(v) for v in fam_cuts.values())), lines=len(out),
               creases=sum(o["kind"] == "crease" for o in out),
               seconds=dict(sections=round(t1 - t0, 2), cuts=round(t2 - t1, 2), lines=round(time.time() - t2, 2)))
    if progress:
        progress(f"curvenet: {rep['lines']} lines ({rep['creases']} creases) from {rep['cuts']} cuts on {rep['sections']} sections")
    return out, rep


def quintic_strip(network, joins, samples=(80, 80)):
    """Fit an open strip of single-span degree-five faces to drawn curves.

    network(u, v) evaluates the surface between the curves on a tensor grid
    of parameter vectors in [0, 1], returning (nu, nv, 3). joins are interior
    v stations in increasing order. The least-squares fit approximates the
    curves, it does not interpolate them. Chebyshev nodes sample more densely
    near the free ends. A triple knot leaves two continuous derivatives in
    the common parameter, hence G2 wherever the surface is regular.
    """
    from scipy.interpolate import BSpline
    from .surfacing import Surface

    cuts = np.asarray(joins, float)
    if cuts.ndim != 1 or not np.all(np.diff(np.r_[0., cuts, 1.]) > 0):
        raise ValueError("joins must increase strictly inside (0, 1)")
    u, v = [(1 - np.cos(np.linspace(0, np.pi, n))) / 2 for n in samples]
    points = np.asarray(network(u, v), float)
    if points.shape != (len(u), len(v), 3) or not np.isfinite(points).all():
        raise ValueError("expected a finite (nu, nv, 3) network grid")

    def inverse(params, breaks):
        knots = np.repeat(np.r_[0., breaks, 1.], [6] + [3]*len(breaks) + [6])
        basis = BSpline.design_matrix(params, knots, 5).toarray()
        if np.linalg.matrix_rank(basis) < basis.shape[1]:
            raise ValueError("too few samples to resolve all quintic spans")
        return np.linalg.pinv(basis), knots

    a, _ = inverse(u, [])
    b, knots = inverse(v, cuts)
    net = np.einsum("ia,jb,abc->ijc", a, b, points, optimize=True)
    # Only split after fitting. Knot insertion changes no point or derivative.
    strip = Surface(net, 5, 5, vknots=knots)
    poles = strip.insert_knots(v=np.repeat(cuts, 2)).poles
    return [Surface(poles[:, j:j+6], 5, 5) for j in range(0, poles.shape[1] - 1, 5)]
