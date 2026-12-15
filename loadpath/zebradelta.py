"""Compare reflection peaks at matching light angles on two fixed probe sets.

Checked against analytic crossings missed by a 540-light sweep, direct
field samples, and the six reopened Carrera paint faces including cutouts.
The fused arc checks are compared with the original bounds and winning
lights on real fit trials and on those faces at two edge densities.
Deferred subdivisions and separate hull allocations are checked against
the same searches, including ties and unresolved denominator controls.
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
    top = np.zeros((len(net), 2))
    for i in range(len(net)):
        for k in range(2):
            lower, upper = np.inf, 0.
            for j in range(13):
                w = net[i, j, 2]
                # The last column squares the subdivided absolute
                # denominator controls. A positive weight can result from
                # severe cancellation in the common frame near unit slope.
                if w <= np.sqrt(np.finfo(np.float64).eps)*net[i, j, 3]:
                    if j == 0 or j == 12:
                        raise ValueError("unresolved common-frame stripe denominator")
                    lower, upper = 0., np.inf
                    continue
                value = net[i, j, k]/w
                if not np.isfinite(value):
                    raise ValueError("nonfinite stripe control ratio")
                lower = min(lower, value)
                upper = max(upper, value)
                if j == 0 or j == 12:
                    ends[j//12, k] = max(ends[j//12, k], value)
            top[i, k] = upper
            low[k] = max(low[k], lower)
            high[k] = max(high[k], upper)
    # The best whole-arc lower bound beats every discarded site at
    # every light. Keep ties and sites with unresolved interior weights.
    keep = np.flatnonzero((top[:, 0] >= low[0]) | (top[:, 1] >= low[1]))
    return np.sqrt(low), np.sqrt(high), ends, keep


@njit(cache=True)
def _residual_bound(net, keep, line, lower):
    """Bound max_site(P/W - L) for an affine trend L in squared rate."""
    result = np.full(2, -np.inf)
    for i in keep:
        for k in range(2):
            limit = np.inf if lower else -np.inf
            # Degree-13 Bernstein controls of (P - L W)/W. The common
            # factor of 1/13 in numerator and denominator cancels.
            for j in range(14):
                n, d = 0., 0.
                if j:
                    w = net[i, j-1, 2]
                    n += j*(net[i, j-1, k] - line[1, k]*w)
                    d += j*w
                if j < 13:
                    w = net[i, j, 2]
                    n += (13-j)*(net[i, j, k] - line[0, k]*w)
                    d += (13-j)*w
                if not np.isfinite(n) or not np.isfinite(d):
                    # Only a resolved pair of hulls uses the residuals.
                    return None
                value = n/d
                limit = min(limit, value) if lower else max(limit, value)
            result[k] = max(result[k], limit)
    return result


@njit(cache=True)
def _reference_bounds(x):
    """Release the squared reference net before building the candidate's."""
    a = _squares(x)
    al, ah, ae, ai = _envelope(a)
    floor = _residual_bound(a, ai, ae, True) if np.isfinite(ah).all() else None
    return al, ah, ae, ai, floor


@njit(cache=True)
def _visit(x, y, start, width, sign, margin, best, upper, lights):
    """Update both witnesses and return the sites to subdivide, if any.

    Keep the small hull reductions and endpoint comparisons together.
    A tie retains the first endpoint visited, including at quadrant seams.
    """
    al, ah, ae, ai, floor = _reference_bounds(x)
    b = _squares(y)
    bl, bh, be, bi = _envelope(b)
    for end in range(2):
        for k in range(2):
            change = np.sqrt(be[end, k]) - np.sqrt(ae[end, k])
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
    if floor is None or ceiling is None:
        raise ValueError("nonfinite stripe residual")
    delta = ceiling - floor
    cap = bh - al
    for k in range(2):
        den = ah[k] + bh[k] if delta[k] < 0 else al[k] + bl[k]
        if den > 0:
            cap[k] = np.minimum(cap[k], delta[k]/den)
        if not cap[k] <= best[k] + margin:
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


def _changes(before, after, atol):
    halves = classa._halves(6)
    left, right = halves[:7], halves[7:]
    limit = S._BASIS_CACHE_MAX_ENTRY // before[0].nbytes
    best = np.full(2, -np.inf)
    upper = best.copy()
    lights = np.empty((2, 2))
    margin = float(atol/2)
    for sign in (1, -1):
        if sign < 0:
            # Reflect the second light coordinate for the other quadrant.
            for net in (before, after):
                net[:, 1::2, :5] *= -1
        pending = [(before, after, 0., 1., None)]
        while pending:
            x, y, start, width, deferred = pending.pop()
            if deferred is not None:
                x = _child(right, x, deferred[0])
                y = _child(right, y, deferred[1])
            active = _visit(x, y, start, width, sign, margin, best, upper, lights)
            if active is None:
                continue
            if width <= np.finfo(float).eps:
                raise ValueError("could not resolve peak change at this tolerance")
            ai, bi = active
            width *= .5
            # Visit the left half first. For large arcs retain the parents
            # and active indices until the right half is actually needed.
            if len(ai) + len(bi) > limit:
                pending.append((x, y, start + width, width, active))
                pending.append((_child(left, x, ai), _child(left, y, bi), start, width, None))
            else:
                a, b = halves @ x[ai], halves @ y[bi]
                pending.append((a[:, 7:], b[:, 7:], start + width, width, None))
                pending.append((a[:, :7], b[:, :7], start, width, None))

    # Preserve NumPy's scalar arctan2 rounding for the mirror-law recheck.
    angles = np.array([np.arctan2(v, u) % np.pi for v, u in lights])
    angles[angles >= np.pi] = 0.
    return best, upper, angles


def zebra_change(reference, candidate, size, atol):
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
    jets = []
    nets = []
    for values in (reference, candidate):
        values = np.asarray(values)
        if not values.size or not np.isrealobj(values):
            raise ValueError("expected nonempty real stripe probes")
        highlightfit._check_field(values, size, np.zeros(1))
        jets.append(values.astype(float, copy=False))
        net = highlightfit._zebra_controls(jets[-1], size, common_frame=True)
        if not np.isfinite(net).all():
            raise ValueError("nonfinite stripe controls")
        nets.append(net)
    if np.array_equal(*jets):
        best = upper = angles = np.zeros(2)
    else:
        best, upper, angles = _changes(*nets, atol)

    # Recheck every site in the original mirror law, including ties and
    # sites discarded on earlier arcs. Reserve half the tolerance for this.
    (a, ia), (b, ib) = [highlightfit._light_maxima(x, size, angles) for x in jets]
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
