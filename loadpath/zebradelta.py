"""Compare reflection peaks at matching light angles on two fixed probe sets.

Checked against analytic crossings missed by a 540-light sweep, direct
field samples, and the six reopened Carrera paint faces including cutouts.
The fused arc checks are compared with the original bounds and winning
lights on real fit trials and on those faces at two edge densities.
Deferred subdivisions and separate hull allocations are checked against
the same searches, including ties and unresolved denominator controls.
Shared weights for direction and spacing are checked against independent
control reductions and both losses on the reopened Carrera faces.
Reusing reference bounds is checked against fresh searches and both
continuous fit losses on all six Carrera panels.
Rate chord bounds are checked on parallel rates, interior extrema and
against the original subdivision on six reopened Carrera STEP windows.
"""
from math import comb

import numpy as np
from numba import njit

from . import classa, highlightfit, surfacing as S


_PRODUCT = np.array([[comb(6, i)*comb(6, j)/comb(12, i+j) for j in range(7)] for i in range(7)])


@njit(cache=True)
def _squares(vectors):
    """Degree-12 Bernstein products of degree-six vector controls.

    Unlike a peak of one surface, the worst change can occur at a zero
    of the reference. Subdividing an already squared polynomial there
    can lose half the available digits when taking the square root.
    Re-form each square on the smaller arc from its signed components.
    """
    net = np.zeros((len(vectors), 13, 4))
    for k in range(len(vectors)):
        for i in range(7):
            a = vectors[k, i]
            for j in range(i, 7):
                b = vectors[k, j]
                w = _PRODUCT[i, j] * (1 if i == j else 2)
                net[k, i+j, 0] += w*(a[0]*b[0] + a[1]*b[1])
                net[k, i+j, 1] += w*(a[2]*b[2] + a[3]*b[3])
                net[k, i+j, 2] += w*a[4]*b[4]
                net[k, i+j, 3] += w*a[5]*b[5]
    return net


@njit(cache=True)
def _envelope(net):
    """Bound both rate envelopes over an arc and keep possible winners."""
    low = np.zeros(2)
    high = np.zeros(2)
    ends = np.zeros((2, 2))
    top = np.empty((len(net), 2))
    for i in range(len(net)):
        lo_d = lo_s = np.inf
        hi_d = hi_s = 0.
        for j in range(13):
            w = net[i, j, 2]
            # Both rates have the same weight. The last column squares
            # the subdivided absolute denominator controls to detect
            # severe cancellation in the common frame near unit slope.
            if w <= np.sqrt(np.finfo(np.float64).eps)*net[i, j, 3]:
                if j == 0 or j == 12:
                    raise ValueError("unresolved common-frame stripe denominator")
                lo_d = lo_s = 0.
                hi_d = hi_s = np.inf
                continue
            direction, spacing = net[i, j, 0]/w, net[i, j, 1]/w
            if not np.isfinite(direction) or not np.isfinite(spacing):
                raise ValueError("nonfinite stripe control ratio")
            lo_d, hi_d = min(lo_d, direction), max(hi_d, direction)
            lo_s, hi_s = min(lo_s, spacing), max(hi_s, spacing)
            if j == 0 or j == 12:
                ends[j//12, 0] = max(ends[j//12, 0], direction)
                ends[j//12, 1] = max(ends[j//12, 1], spacing)
        top[i, 0], top[i, 1] = hi_d, hi_s
        low[0], low[1] = max(low[0], lo_d), max(low[1], lo_s)
        high[0], high[1] = max(high[0], hi_d), max(high[1], hi_s)
    # The best whole-arc lower bound beats every discarded site at
    # every light. Keep ties and sites with unresolved interior weights.
    keep = np.flatnonzero((top[:, 0] >= low[0]) | (top[:, 1] >= low[1]))
    return np.sqrt(low), np.sqrt(high), ends, keep


@njit(cache=True)
def _residual_bound(net, keep, line, lower):
    """Bound max_site(P/W - L) for an affine trend L in squared rate."""
    result = np.full(2, -np.inf)
    for i in keep:
        direction = spacing = np.inf if lower else -np.inf
        # Degree-13 Bernstein controls of (P - L W)/W. Elevate the
        # common denominator once. The factor of 1/13 cancels.
        for j in range(14):
            x = y = d = 0.
            if j:
                w = net[i, j-1, 2]
                x += j*(net[i, j-1, 0] - line[1, 0]*w)
                y += j*(net[i, j-1, 1] - line[1, 1]*w)
                d += j*w
            if j < 13:
                w = net[i, j, 2]
                x += (13-j)*(net[i, j, 0] - line[0, 0]*w)
                y += (13-j)*(net[i, j, 1] - line[0, 1]*w)
                d += (13-j)*w
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(d)):
                # Only a resolved pair of hulls uses the residuals.
                return None
            if lower:
                direction, spacing = min(direction, x/d), min(spacing, y/d)
            else:
                direction, spacing = max(direction, x/d), max(spacing, y/d)
        result[0] = max(result[0], direction)
        result[1] = max(result[1], spacing)
    return result


@njit(cache=True)
def _reference_bounds(x):
    """Release the squared reference net before building the candidate's."""
    a = _squares(x)
    al, ah, ae, ai = _envelope(a)
    floor = _residual_bound(a, ai, ae, True) if np.isfinite(ah).all() else None
    # Keep one array signature when the bounds cross the JIT boundary.
    # A missing floor only matters if both hulls resolve on this arc.
    return al, ah, ae, ai, np.empty(0) if floor is None else floor


@njit(cache=True)
def _visit(x, y, start, width, sign, margin, best, upper, lights):
    """Update both witnesses and return the sites to subdivide, if any.

    Keep the small hull reductions and endpoint comparisons together.
    A tie retains the first endpoint visited, including at quadrant seams.
    """
    return _compare(_reference_bounds(x), y, start, width, sign, margin, best, upper, lights)


@njit(cache=True)
def _chord_cap(ae, be, al, bl, floor, ceiling, k):
    """Bound B - A by the change between rate chords plus two errors."""
    a0, a1 = np.sqrt(ae[0, k]), np.sqrt(ae[1, k])
    b0, b1 = np.sqrt(be[0, k]), np.sqrt(be[1, k])
    # For a rate R and its endpoint chord C, the chord of R² exceeds
    # C² by t(1-t)(R1-R0)². This helps the reference lower bound.
    # Charge the candidate the largest possible excess, at t = 1/2.
    # Divide the squared errors by lower bounds on R+C.
    da, db = al[k] + min(a0, a1), bl[k] + min(b0, b1)
    if da <= 0 or db <= 0:
        return np.inf
    dip = max(0., -floor[k])/da
    rise = (max(0., ceiling[k]) + (.5*(b1-b0))**2)/db
    return max(b0-a0, b1-a1) + dip + rise


@njit(cache=True)
def _compare(bounds, y, start, width, sign, margin, best, upper, lights):
    al, ah, ae, ai, floor = bounds
    b = _squares(y)
    bl, bh, be, bi = _envelope(b)
    behind = True
    for end in range(2):
        for k in range(2):
            change = np.sqrt(be[end, k]) - np.sqrt(ae[end, k])
            if change >= best[k] - margin:
                behind = False
            if change > best[k]:
                t = start + end*width
                lights[k, 0], lights[k, 1] = sign*t, 1-t
                best[k] = change
    if not (np.isfinite(ah).all() and np.isfinite(bh).all()):
        return ai, bi

    # For nearly parallel envelopes A and B, subtract the chord of A²
    # from both squares before bounding B² - A². Divide by B + A,
    # using its upper bound for a negative numerator. The independent
    # bound also covers zero sums.
    ceiling = _residual_bound(b, bi, ae, False)
    if not len(floor) or ceiling is None:
        raise ValueError("nonfinite stripe residual")
    delta = ceiling - floor
    cap = bh - al
    for k in range(2):
        den = ah[k] + bh[k] if delta[k] < 0 else al[k] + bl[k]
        if den > 0:
            cap[k] = np.minimum(cap[k], delta[k]/den)

    if not (cap[0] <= best[0] + margin and cap[1] <= best[1] + margin):
        # Subtracting two nearly parallel rate chords can be sharper
        # than bounding the squared difference and the sum separately.
        # Only skip a split if both rates trail their witnesses by the
        # full margin. Keep the original search near either winner.
        if not behind:
            return ai, bi
        own = _residual_bound(b, bi, be, False)
        if own is None:
            return ai, bi
        for k in range(2):
            if cap[k] < best[k] - margin:
                continue
            cap[k] = _chord_cap(ae, be, al, bl, floor, own, k)
            if not cap[k] < best[k] - margin:
                return ai, bi
    # Only a leaf contributes to the final upper bounds.
    for k in range(2):
        upper[k] = max(upper[k], cap[k])
    return None


def _child(matrix, net, indices):
    """Subdivide one side, limiting temporary copies of active parents."""
    out = np.empty((len(indices), *net.shape[1:]))
    for block in highlightfit._zebra_blocks(net, len(indices)):
        np.matmul(matrix, net[indices[block]], out=out[block])
    return out


class _ReferenceCache:
    """Keep only the fixed half of repeated searches on one local model."""

    # In warmed two-trial comparisons the cost of crossing the JIT
    # boundary outweighed reuse below 16 reference sites per arc.
    min_sites = 16

    def __init__(self):
        self.key = None
        self.arcs = {}

    def prepare(self, reference, size):
        # The traversal reflects its control net in place. Neither those
        # controls nor a mutable view of the input can identify the model.
        if len(reference) < self.min_sites or reference.nbytes >= S._BASIS_CACHE_MAX_ENTRY:
            return None
        key = float((classa.STRIPE_PITCH/size)**2), reference.tobytes()
        if key != self.key:
            self.arcs.clear()
            self.key = key
            self.room = S._BASIS_CACHE_MAX_ENTRY - len(key[1])
        return self

    def bounds(self, node, x):
        bounds = self.arcs.get(node)
        if bounds is None:
            bounds = _reference_bounds(x)
            cost = sum(v.nbytes for v in bounds)
            if cost <= self.room:
                self.arcs[node] = bounds
                self.room -= cost
        return bounds


def _changes(before, after, atol, cache=None):
    halves = classa._halves(6)
    left, right = halves[:7], halves[7:]
    limit = S._BASIS_CACHE_MAX_ENTRY // before[0].nbytes
    best = np.full(2, -np.inf)
    upper = best.copy()
    lights = np.empty((2, 2))
    margin = float(atol/2)
    for root, sign in enumerate((1, -1), 1):
        if sign < 0:
            # Reflect the second light coordinate for the other quadrant.
            for net in (before, after):
                net[:, 1::2, :5] *= -1
        pending = [(before, after, 0., 1., None, root)]
        while pending:
            x, y, start, width, deferred, node = pending.pop()
            if deferred is not None:
                x = _child(right, x, deferred[0])
                y = _child(right, y, deferred[1])
            if cache is None or len(x) < cache.min_sites:
                active = _visit(x, y, start, width, sign, margin, best, upper, lights)
            else:
                active = _compare(cache.bounds(node, x), y, start, width, sign, margin, best, upper, lights)
            if active is None:
                continue
            if width <= np.finfo(float).eps:
                raise ValueError("could not resolve peak change at this tolerance")
            ai, bi = active
            width *= .5
            # Visit the left half first. For large arcs retain the parents
            # and active indices until the right half is actually needed.
            # The reference winners depend only on the reference path.
            # Encode left/right and separate/batched matrix products so
            # even a change in subdivision layout cannot reuse a bound.
            node *= 4
            if len(ai) + len(bi) > limit:
                pending.append((x, y, start + width, width, active, node+3))
                pending.append((_child(left, x, ai), _child(left, y, bi), start, width, None, node+2))
            else:
                # flatnonzero keeps sites in order. Below the root
                # each 7x6 matrix is contiguous even in a sibling view.
                a = halves @ (x if len(ai) == len(x) and x[0].flags.c_contiguous else x[ai])
                b = halves @ (y if len(bi) == len(y) and y[0].flags.c_contiguous else y[bi])
                pending.append((a[:, 7:], b[:, 7:], start + width, width, None, node+1))
                pending.append((a[:, :7], b[:, :7], start, width, None, node))

    # Preserve NumPy's scalar arctan2 rounding for the mirror-law recheck.
    angles = np.array([np.arctan2(v, u) % np.pi for v, u in lights])
    angles[angles >= np.pi] = 0.
    return best, upper, angles


def zebra_change(reference, candidate, size, atol, *, _cache=None):
    """Bound the largest signed change in each peak over a half turn.

    At each light take the maximum over each surface's probes separately,
    then subtract the reference from the candidate. The sites may differ.
    Both arrays use zebra_field's physical derivatives in the same frame.
    Absolute tolerance and rates are in rad/mm and 1/mm. Negative upper
    bounds mean improvement at every angle on these probes. Floating-point
    bounds apply to light angles only, not the space between probes.
    Raise ValueError for an unresolved denominator or when the direct
    mirror law cannot reproduce the change within the requested accuracy.
    """
    if not np.isfinite(atol) or atol <= 0:
        raise ValueError("expected positive finite peak change tolerance")

    def probes(values):
        values = np.asarray(values)
        if not values.size or not np.isrealobj(values):
            raise ValueError("expected nonempty real stripe probes")
        highlightfit._check_field(values, size, np.zeros(1))
        return values.astype(float, copy=False)

    def controls(values):
        net = highlightfit._zebra_controls(values, size, common_frame=True)
        if not np.isfinite(net).all():
            raise ValueError("nonfinite stripe controls")
        return net

    reference = probes(reference)
    before = controls(reference)
    candidate = probes(candidate)
    # A rejected fit can leave the same field on both sides. Still
    # validate its controls and locate the first winner for each rate.
    same = np.array_equal(reference, candidate)
    if same:
        best = upper = angles = np.zeros(2)
    else:
        if _cache is not None:
            _cache = _cache.prepare(reference, size)
        best, upper, angles = _changes(before, controls(candidate), atol, _cache)

    # Recheck every site in the original mirror law, including ties and
    # sites discarded on earlier arcs. Reserve half the tolerance for this.
    a, ia = highlightfit._light_maxima(reference, size, angles)
    b, ib = (a, ia) if same else highlightfit._light_maxima(candidate, size, angles)
    result = {}
    for k, key in enumerate(("direction", "logSpacing")):
        old, new = float(np.sqrt(a[k, k])), float(np.sqrt(b[k, k]))
        change = new - old
        if not (abs(change - best[k]) <= atol/2 and upper[k] <= change + atol):
            raise ValueError("could not reproduce peak change in the original frame")
        result[key] = dict(lower=change, upper=max(change, float(upper[k])), angle=float(angles[k]),
                           reference=old, candidate=new, referenceIndex=int(ia[k, k]),
                           candidateIndex=int(ib[k, k]))
    return result
