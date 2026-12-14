"""Simplify a clamped rectangular Surface and match its immediate neighbours.

Assume the section and sweep follow the two parameter directions. The
developables include parallel rulings and tangent strips along a single
Bezier curve (checked on the twisted cubic). A circular sweep translates
one fixed arc along a spline path. All candidates are exact NURBS, including
the circular sections. Compare at corresponding parameters, so a large
reparameterisation is grounds to decline even a geometrically similar fit.
Checked on a crowned remote, Porsche door and roof windows and exact arcs.
"""
import numpy as np

from . import primitiveblend, primitivefit, surfaceedit as E, surfacing as S


def _beziers(s, cuts, origin):
    """Homogeneous Bezier nets over the common knot rectangles, multiplied
    by binomial coefficients for Bernstein polynomial multiplication."""
    from scipy.interpolate import BSpline
    from scipy.special import comb

    w = np.ones(s.poles.shape[:2]) if s.weights is None else s.weights
    net = np.dstack(((s.poles - origin) * w[..., None], w))

    def extract(net, axis, t):
        knots, p, _ = s._axis(axis)
        spline = BSpline(knots, net, p)
        for k in t[1:-1]:
            missing = p - np.count_nonzero(knots == k)
            if missing:
                spline = spline.insert_knot(k, missing)
        # Consecutive Beziers have a pole row in common.
        idx = p * np.arange(len(t)-1)[:, None] + np.arange(p+1)
        scale = comb(p, np.arange(p+1)).reshape((-1,) + (1,)*(net.ndim-1))
        return spline.c[idx] * scale

    u = extract(net, "u", cuts[0])                       # span, pole, v, xyz+w
    v = extract(u.transpose(2, 0, 1, 3), "v", cuts[1])
    # Keep each component's pole rows contiguous for the shifted products
    # below. In particular, every Cartesian component uses the same weights.
    return np.ascontiguousarray(v.transpose(4, 2, 0, 3, 1))  # xyz+w, spans, poles


def _bound(old, new, tolerance=np.inf):
    """Convex hull bound for A/a - B/b = (Ab - Ba)/(ab), weights positive.
    The degree-sum binomial coefficients cancel in each Cartesian pole."""
    cuts = [np.union1d(old.breaks(k), new.breaks(k)) for k in "uv"]
    a, b = [_beziers(s, cuts, old.poles[0, 0]) for s in (old, new)]
    _, u, v, m, n = b.shape
    total = np.zeros((4, u, v, m+a.shape[-2]-1, n+a.shape[-1]-1))
    for i, j in np.ndindex(a.shape[-2:]):
        p = a[..., i:i+1, j:j+1]
        part = total[..., i:i+m, j:j+n]
        part += p * b[3:]
        part[:3] -= b[:3] * p[3:]
    total = np.ascontiguousarray(np.moveaxis(total, 0, -1))
    # Displacements are rational with positive weights. If one hull
    # straddles the requested limit, subdivide only the unresolved cells.
    # Restore binomial factors before applying de Casteljau in both axes.
    from scipy.special import comb
    from .classa import _halves

    peak = float(np.max(np.linalg.norm(total[..., :3], axis=-1) / total[..., 3]))
    if peak <= tolerance:
        return peak
    m, n = total.shape[2:4]
    factors = np.outer(comb(m-1, np.arange(m)), comb(n-1, np.arange(n)))
    net = total.reshape(-1, m, n, 4) / factors[..., None]
    U, V = _halves(m-1), _halves(n-1)
    upper = 0.
    for _ in range(np.finfo(float).nmant):
        d = np.linalg.norm(net[..., :3], axis=3) / net[..., 3]
        if not np.isfinite(d).all() or d[:, ::m-1, ::n-1].max() > tolerance:
            return peak
        hull = d.max(axis=(1, 2))
        upper = max(upper, float(hull[hull <= tolerance].max(initial=0.)))
        net = net[hull > tolerance]
        if not len(net):
            return upper
        if 4 * net.nbytes > S._BASIS_CACHE_MAX_ENTRY:
            break
        kids = (U @ net.transpose(0, 3, 1, 2) @ V.T).reshape(-1, 4, 2, m, 2, n)
        net = kids.transpose(0, 2, 4, 3, 5, 1).reshape(-1, m, n, 4)
    return peak


def _sections(s, u, v):
    """Keep nonuniform translation speeds and fit swept circular sections."""
    x = s(u, v)
    # Project each pole column to the best common ruling direction.
    P = s.poles
    mid = P.mean(1, keepdims=True)
    direction = np.linalg.svd((P - mid).reshape(-1, 3), full_matrices=False)[2][0]
    ruled = mid + ((P - mid) @ direction)[..., None] * direction
    w = None if s.weights is None else np.broadcast_to(s.weights[:, :1], P.shape[:2])
    yield "extrusion", S.Surface(ruled, s.udeg, s.vdeg, uknots=s.uknots, vknots=s.vknots, weights=w)

    # Circle in the mean section's least-squares plane. Use its angular
    # extent and orientation to build the rational arc once.
    profile = x.mean(1)
    profile -= profile.mean(0)
    frame = np.linalg.svd(profile, full_matrices=False)[2]
    xy = profile @ frame[:2].T
    centre, _, rank, _ = np.linalg.lstsq(np.c_[2*xy, np.ones(len(xy))], (xy**2).sum(1), rcond=None)
    if rank < 3:
        return
    dx, dy = (xy - centre[:2]).T
    theta = np.unwrap(np.arctan2(dy, dx))
    angle = theta[-1] - theta[0]
    if not 0 < abs(angle) <= 2*np.pi:
        return
    arc = S.arc([0, 0, 0], 1., *frame[:2], start=theta[0], angle=angle)
    # Each sampled section is centre + radius * unit arc. Recover the
    # radius from its centred samples, then the centre from their mean.
    unit = arc(u)
    d = unit - unit.mean(0)
    radius = ((x - x.mean(0)) * d[:, None]).sum(axis=(0, 2)) / (d*d).sum()
    if np.min(radius) <= 0:
        return
    centres = x.mean(0) - radius[:, None] * unit.mean(0)
    _, _, B, w = primitivefit._section(s, "v", v)
    path = np.linalg.lstsq(B, centres, rcond=None)[0]
    net = path + arc.poles[:, None] * radius.mean()
    weights = np.broadcast_to(arc.weights[:, None], net.shape[:2])
    if w is not None:
        weights = weights * w
    yield "circular_sweep", S.Surface(net, 2, s.vdeg, uknots=arc.knots, vknots=s.vknots, weights=weights)


def _candidates(s, u, v):
    points = s(u, v)
    yield "plane", primitivefit._plane(s, points, midrange=True)
    yield from primitivefit._candidates(s, points, u, v)
    yield from _sections(s, u, v)
    for kind, candidate in _sections(primitivefit._orient(s, True), v, u):
        yield kind, primitivefit._orient(candidate, True)


def _seed(patch, join, candidate, side):
    """Start on the exact target curve where the bases agree. Projecting
    old endpoints may land inside the edge, leaving short unjoined tails."""
    k, p, _ = patch._axis(E._along(join))
    t, q, _ = candidate._axis(E._along(side))
    reverse = E._reversed(patch, join, candidate, side)
    if p != q or not np.array_equal(k, 1-t[::-1] if reverse else t):
        return patch
    net = patch.poles.copy()
    curve = E._fwd(candidate.poles, side)[0]
    E._fwd(net, join)[0] = curve[::-1] if reverse else curve
    return patch.with_poles(net)


def _sites(s):
    return tuple(E._span_grid(s.breaks(k), 2 * s._axis(k)[1]+1) for k in "uv")


def _oriented(a, b, u, v):
    # Include the midpoint of each span to catch a central pinch.
    def mids(t):
        return np.sort(np.r_[t, (t[1:] + t[:-1])/2])

    u, v = mids(u), mids(v)

    return np.all((primitivefit._normal(a, u, v) * primitivefit._normal(b, u, v)).sum(2) > 0)


def _plane_contact(work, other, snapped, side, tolerance):
    """On a previously joined strip the same plane projection maps both
    rims identically. Put four rows on the plane for third-order contact
    when three fixed rows remain. Exact projection avoids amplifying small
    solver residuals in the curvature comb at zero curvature."""
    if work._axis(other[0])[1] < 3:
        return None
    while E._fwd(work.poles, other).shape[0] < 6:
        work = E.refine(work, other[0])
    P = snapped.poles.reshape(-1, 3)
    normal = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][-1]
    ref = E._SurfRef(snapped, side)
    tol = E.default_tolerances()
    for count in (4, 3):
        if E._fwd(work.poles, other).shape[0] < count + 3:
            continue
        Q = work.poles.copy()
        rows = E._fwd(Q, other)[:count]
        rows -= ((rows - P.mean(0)) @ normal)[..., None] * normal
        trial = work.with_poles(Q)
        after = E._measure_ref(trial, other, ref)
        if not E._within(after, 2, tol) or after["alpha_min"] <= 0:
            continue
        if _bound(work, trial, tolerance) <= tolerance and _oriented(work, trial, *_sites(work)):
            return trial
    return None


def snap(surface, tolerance, neighbours=(), *, samples=None, kinds=None):
    """Return a replacement and G2-matched neighbours or the original inputs.

    Each neighbour is (panel side, neighbour Surface, neighbour side).
    Supply full, smooth joins only. Sharp design edges must stay separate.
    The displacement budget in mm applies to each surface independently.
    'trials' records sampled errors and the bound for candidate fits within
    budget. Missing bounds indicate rejection on the samples alone.
    Set samples to fit on a uniform grid and still inspect every span.
    Optional kinds restricts the candidate families.
    """
    from . import classa

    neighbours = list(neighbours)
    original = [p for _, p, _ in neighbours]
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a positive finite tolerance in mm")
    if any(p.uperiodic or p.vperiodic for p in [surface, *original]):
        raise ValueError("expected open clamped patches")
    if len({side for side, _, _ in neighbours}) != len(neighbours):
        raise ValueError("expected one neighbour per side")
    for side, patch, join in neighbours:
        E._check_side(surface, side)
        E._check_side(patch, join)
        primitiveblend._check_crease(surface, side, patch, join)
    u, v = fit_u, fit_v = _sites(surface)
    if samples is not None:
        if not isinstance(samples, (int, np.integer)) or samples < 3:
            raise ValueError("need at least three samples")
        fit_u = fit_v = np.linspace(0, 1, samples)
        u, v = np.union1d(u, fit_u), np.union1d(v, fit_v)
    source = surface(u, v)
    trials, fits = [], []
    order = ("plane", "cylinder", "cone", "sphere", "torus", "extrusion", "generalizedCone",
             "circular_sweep", "tangentDevelopable")
    if kinds is not None:
        kinds = {kinds} if isinstance(kinds, str) else set(kinds)
        if not kinds or not kinds.issubset(order):
            raise ValueError(f"expected kinds from {order}")
    for kind, candidate in _candidates(surface, fit_u, fit_v):
        if kinds is not None and kind not in kinds:
            continue
        distance = np.linalg.norm(candidate(u, v) - source, axis=2)
        row = dict(kind=kind, maxMm=float(distance.max()), rmsMm=float(np.sqrt(np.mean(distance**2))))
        trials.append(row)
        if row["maxMm"] <= tolerance:
            row["boundMm"] = _bound(surface, candidate, tolerance)
            if row["boundMm"] <= tolerance:
                fits.append((row, candidate))

    for row, candidate in sorted(fits, key=lambda x: (order.index(x[0]["kind"]), x[0]["maxMm"])):
        if S._opened_seams(surface, candidate) or not _oriented(surface, candidate, u, v):
            continue
        edited, moves = [], []
        for side, patch, join in neighbours:
            try:
                new = _plane_contact(patch, join, candidate, side, tolerance) if row["kind"] == "plane" else None
                if new is None:
                    seed = _seed(patch, join, candidate, side)
                    new = primitiveblend.reblend(candidate, seed, side, join, tolerance=tolerance)
                else:
                    primitiveblend._verify(candidate, side, new, join)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row["reason"] = str(exc)
                break
            if S._opened_seams(patch, new):
                break
            moves.append(_bound(patch, new, tolerance))
            if not moves[-1] <= tolerance or not _oriented(patch, new, *_sites(new)):
                break
            edited.append(new)
        if len(edited) != len(neighbours):
            continue
        if edited:
            edges, info = classa.edge_metrics(S.sew([candidate, *edited]))
            if (len(edges) != len(edited) or info["open"] != 4 + 2*len(edited)
                    or not all(E._within(e, 2, E.default_tolerances()) for e in edges)):
                continue
        return dict(ok=True, surface=candidate, neighbours=edited, kind=row["kind"], boundMm=row["boundMm"],
                    neighbourBoundsMm=moves, trials=trials)
    return dict(ok=False, surface=surface, neighbours=original, kind=None, trials=trials)
