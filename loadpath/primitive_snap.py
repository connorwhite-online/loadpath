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

from . import surfaceedit as E, surfacing as S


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
    return v.transpose(2, 0, 3, 1, 4)                  # spans, poles, xyz+w


def _bound(old, new):
    """Convex hull bound for A/a - B/b = (Ab - Ba)/(ab), weights positive.
    The degree-sum binomial coefficients cancel in each Cartesian pole."""
    cuts = [np.union1d(old.breaks(k), new.breaks(k)) for k in "uv"]
    a, b = [_beziers(s, cuts, old.poles[0, 0]) for s in (old, new)]
    u, v, m, n, _ = b.shape
    total = np.zeros((u, v, m+a.shape[2]-1, n+a.shape[3]-1, 4))
    for i, j in np.ndindex(a.shape[2:4]):
        p = a[:, :, i:i+1, j:j+1]
        part = total[:, :, i:i+m, j:j+n]
        part += p * b[..., 3:]
        part[..., :3] -= b[..., :3] * p[..., 3:]
    return float(np.max(np.linalg.norm(total[..., :3], axis=-1) / total[..., 3]))


def _swap(s):
    return S.Surface(s.poles.transpose(1, 0, 2), s.vdeg, s.udeg, uknots=s.vknots, vknots=s.uknots,
                     weights=None if s.weights is None else s.weights.T)


def _tangent_strip(s, u, v, x):
    """X = C(u) + (alpha+v) C'(u)/beta. With P = X(u,0) and R = X(u,1)-P
    we have P' = alpha R' + beta R. The singular curve v=-alpha must
    stay strictly outside the strip."""
    p = s.udeg
    if p < 3:
        return
    R = x[:, -1] - x[:, 0]
    du = s.derivative(u, [0., 1.], du=1)
    A = np.column_stack(((du[:, 1] - du[:, 0]).ravel(), R.ravel()))
    (alpha, beta), _, rank, _ = np.linalg.lstsq(A, du[:, 0].ravel(), rcond=None)
    if rank < 2 or beta == 0 or -1 <= alpha <= 0:
        return
    # Fit a single Bezier directrix. Elevate its derivative to degree p
    # so both edge curves use exactly the same basis.
    B = S.basis(p+1, p, False, u)
    D = S.basis(p+1, p, False, u, 1)
    rows = B[:, None] + D[:, None] * ((alpha+v)/beta)[None, :, None]
    controls, _, rank, _ = np.linalg.lstsq(rows.reshape(-1, p+1), (x-x[0, 0]).reshape(-1, 3), rcond=None)
    if rank < p+1:
        return
    d = p * np.diff(controls, axis=0)
    t = np.arange(1, p)[:, None]/p
    elevated = np.vstack((d[0], t*d[:-1] + (1-t)*d[1:], d[-1]))
    net = x[0, 0] + controls[:, None] + elevated[:, None] * ((alpha + np.arange(2))/beta)[:, None]
    yield "tangent_developable", S.Surface(net, p, 1)


def _sections(s, u, v):
    """Try u sections translated along v or scaled about a common axis."""
    x = s(u, v)
    # Project each pole column to the best common ruling direction.
    P = s.poles
    mid = P.mean(1, keepdims=True)
    direction = np.linalg.svd((P - mid).reshape(-1, 3), full_matrices=False)[2][0]
    ruled = mid + ((P - mid) @ direction)[..., None] * direction
    w = None if s.weights is None else np.broadcast_to(s.weights[:, :1], P.shape[:2])
    yield "extrusion", S.Surface(ruled, s.udeg, s.vdeg, uknots=s.uknots, vknots=s.vknots, weights=w)

    yield from _tangent_strip(s, u, v, x)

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
    B = s._basis("v", v, 0)
    path = np.linalg.lstsq(B, centres, rcond=None)[0]
    axis = frame[2]
    base = path.mean(0)
    height = (path - base) @ axis
    line = base + height[:, None]*axis
    slope, intercept = np.linalg.lstsq(np.c_[B @ height, np.ones(len(v))], radius, rcond=None)[0]
    for name, spine, r in (("cylinder", line, radius.mean()), ("cone", line, slope*height + intercept),
                           ("circular_sweep", path, radius.mean())):
        if np.min(r) > 0:
            net = spine + arc.poles[:, None] * np.asarray(r)[..., None]
            yield name, S.Surface(net, 2, s.vdeg, uknots=arc.knots, vknots=s.vknots,
                                  weights=np.broadcast_to(arc.weights[:, None], net.shape[:2]))


def _candidates(s, u, v):
    x = s(u, v).reshape(-1, 3)
    mean = x.mean(0)
    normal = np.linalg.svd(x - mean, full_matrices=False)[2][-1]
    delta = (s.poles - mean) @ normal
    yield "plane", s.with_poles(s.poles - delta[..., None]*normal)
    yield from _sections(s, u, v)
    for kind, candidate in _sections(_swap(s), v, u):
        yield kind, _swap(candidate)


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

    def normals(s):
        return np.cross(s.derivative(u, v, du=1), s.derivative(u, v, dv=1))
    return np.all((normals(a) * normals(b)).sum(2) > 0)


def snap(surface, tolerance, neighbours=()):
    """Return a replacement and G2-matched neighbours or the original inputs.

    Each neighbour is (panel side, neighbour Surface, neighbour side).
    Supply full, smooth joins only. Sharp design edges must stay separate.
    The displacement budget in mm applies to each surface independently.
    'trials' records sampled errors and the bound for candidate fits within
    budget. Missing bounds indicate rejection on the samples alone.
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
    u, v = _sites(surface)
    source = surface(u, v)
    trials, fits = [], []
    order = ("plane", "cylinder", "cone", "extrusion", "circular_sweep", "tangent_developable")
    for kind, candidate in _candidates(surface, u, v):
        distance = np.linalg.norm(candidate(u, v) - source, axis=2)
        row = dict(kind=kind, maxMm=float(distance.max()), rmsMm=float(np.sqrt(np.mean(distance**2))))
        trials.append(row)
        if row["maxMm"] <= tolerance:
            row["boundMm"] = _bound(surface, candidate)
            if row["boundMm"] <= tolerance:
                fits.append((row, candidate))

    for row, candidate in sorted(fits, key=lambda x: (order.index(x[0]["kind"]), x[0]["maxMm"])):
        if S._opened_seams(surface, candidate) or not _oriented(surface, candidate, u, v):
            continue
        edited, moves = [], []
        for side, patch, join in neighbours:
            seed = _seed(patch, join, candidate, side)
            result = E.match(seed, join, candidate, side, continuity="G2", verify=False)
            new = result["surface"]
            if not result["ok"] or S._opened_seams(patch, new):
                break
            moves.append(_bound(patch, new))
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
