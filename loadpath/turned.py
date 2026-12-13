"""Read a simple axisymmetric form from the fitted cage's limit surface.

Even a perfect circle ripples in polynomial cubic patches. Average the fitted
pole-to-pole sections at equal arclength and revolve the result as exact
rational quadrants. Only a single smooth profile with two poles qualifies.
"""
import numpy as np


def _section_loop(vertices, faces, distance):
    """Intersect an oriented triangle shell with a plane. Each cut edge
    identifies one node by its negative and positive vertex IDs. Walking
    the directed segments avoids welding neighbouring hits by proximity
    (a cut passing close to a vertex can have arbitrarily short segments).
    A second cycle or an open chain disqualifies the entire profile.
    Checked against trimesh plane sections of a tilted icosphere."""
    positive = distance >= 0
    a, b, c = (positive[faces[:, k]] for k in range(3))
    cut = faces[(a != b) | (a != c)]
    if not len(cut):
        raise ValueError("expected one closed section")
    side = positive[cut]
    following = np.roll(cut, -1, axis=1)
    start = ~side & positive[following]
    end = side & ~positive[following]
    # Adjacent triangles traverse their shared edge in opposite directions.
    n = len(vertices)
    src = cut[start] * n + following[start]
    dst = following[end] * n + cut[end]
    links = dict(zip(src.tolist(), dst.tolist()))
    current = first = int(src[0])
    order = []
    while current in links:
        order.append(current)
        current = links.pop(current)
    if current != first or len(order) != len(cut):
        raise ValueError("expected one closed section")
    i, j = np.divmod(np.asarray(order), n)
    fraction = distance[j] / (distance[j] - distance[i])
    p = vertices[j] + fraction[:, None] * (vertices[i] - vertices[j])
    # A plane through a vertex can visit that position on multiple edges.
    return p[np.any(p != np.roll(p, 1, axis=0), axis=1)]


def _sections(surface, origin, axis):
    """Meridians in (radius, height). Keep both halves and their exact
    intersections with the axis. A torus or second shell is ineligible."""
    from .brep import _frame

    x, y = _frame(axis)
    v = np.asarray(surface.vertices) - origin
    f = np.asarray(surface.faces, dtype=np.int64)
    # Sample between symmetry planes to avoid coincident triangle edges.
    for angle in (np.arange(8) + 0.5) * np.pi / 8:
        ray = np.cos(angle) * x + np.sin(angle) * y
        loop = _section_loop(v, f, v @ np.cross(axis, ray))
        p = loop @ np.stack([ray, axis], axis=1)
        sides = p[:, 0] >= 0
        hits = np.flatnonzero(sides != np.roll(sides, -1))
        if len(hits) != 2:
            raise ValueError("expected exactly two poles")
        a, b = p[hits], p[(hits + 1) % len(p)]
        ends = a + (b - a) * (a[:, :1] / (a[:, :1] - b[:, :1]))
        ends[:, 0] = 0
        for k in range(2):
            i, j = hits[k], hits[1 - k]
            arc = p[(np.arange((j - i) % len(p)) + i + 1) % len(p)]
            path = np.vstack([ends[k], arc, ends[1 - k]])
            path[:, 0] = np.abs(path[:, 0])
            yield path if path[0, 1] < path[-1, 1] else path[::-1]


def _rings(curve, tolerance):
    """Bound a near-cylindrical run by design rings. The whole cubic
    span's Bernstein hull must fit one radius to tolerance, and its
    axial length must exceed that uncertainty band."""
    t = np.unique(curve.t)
    r, z = curve(t).T
    h = np.diff(t) / 3
    dr = curve(t, 1)[:, 0]
    radii = np.stack([r[:-1], r[:-1] + h * dr[:-1], r[1:] - h * dr[1:], r[1:]])
    axial = (np.ptp(radii, axis=0) <= 2 * tolerance) & (np.abs(np.diff(z)) > 2 * tolerance)
    return t[1:-1][axial[:-1] != axial[1:]]


def _fair(curve, rings, n):
    """Check the curvature comb on each design band, including its knots.
    Narrow spans can hide a ripple between regular grid samples."""
    from . import classa

    eps = np.radians(classa.KINK_DEG)
    bounds = np.r_[0, rings, 1]
    for a, b in zip(bounds, bounds[1:]):
        samples = np.linspace(a, b, max(12, int(np.ceil(n * (b - a)))))
        t = np.unique(np.r_[samples, curve.t[(curve.t > a) & (curve.t < b)]])
        v, acc = curve(t, 1), curve(t, 2)
        speed = np.linalg.norm(v, axis=1)
        if not np.all(speed > 0):
            return False
        k = (v[:, 0] * acc[:, 1] - v[:, 1] * acc[:, 0]) / speed ** 3
        ds = np.diff(t) * (speed[1:] + speed[:-1]) / 2
        turns = classa._turns(k, ds, eps)
        if len(turns) > classa.EXTREMA_OPEN:
            if classa._most_between_rests(k, ds, turns, eps) > classa.EXTREMA_OPEN:
                return False
    return True


def _profiles(mean, u, tolerance):
    """Adaptive knots for variable blends. Also try uniform arclength
    with clamped radial slopes for broad arcs. A semicircle needs at
    least pi / span_turn_limit() cubic spans to avoid visible ripple."""
    from scipy.interpolate import BSpline, make_interp_spline, splprep
    from .sparsecage import span_turn_limit

    n = len(u)
    budget = n * tolerance ** 2
    while budget >= n * (tolerance / 10) ** 2:
        (knots, coeff, degree), _ = splprep(mean.T, u=u, s=budget)
        budget /= 2
        poles = np.array(coeff).T
        poles[[0, -1], 0] = 0
        poles[[1, -2], 1] = poles[[0, -1], 1]
        yield BSpline(knots, poles, degree)

    length = np.linalg.norm(np.diff(mean, axis=0), axis=1).sum()
    spans = 2 ** int(np.ceil(np.log2(np.pi / span_turn_limit())))
    while spans < n:
        x = np.linspace(0, 1, spans + 1)
        points = np.column_stack([np.interp(x, u, col) for col in mean.T])
        yield make_interp_spline(x, points, bc_type=([(1, [length, 0])], [(1, [-length, 0])]))
        spans *= 2


def meridians(surface, origin, axis, tolerance):
    """Radial endpoint tangents give smooth poles. Skip fits whose worst
    section moves by more than the original fit tolerance in RMS."""
    from .sparsecage import _resample
    from .turnedstep import simple

    paths = list(_sections(surface, origin, axis))
    n = max(4, max(map(len, paths)))
    sections = np.array([_resample(p, n) for p in paths])
    mean = sections.mean(axis=0)
    u = np.linspace(0, 1, n)
    for curve in _profiles(mean, u, tolerance):
        if not np.isfinite(curve.c).all() or np.any(curve.c[1:-1, 0] <= 0):
            continue
        rms = float(np.sqrt(np.mean(np.sum((sections - curve(u)) ** 2, axis=2), axis=1).max()))
        if rms > tolerance:
            continue
        rings = _rings(curve, tolerance)
        if _fair(curve, rings, n) and simple(curve):
            yield curve, rings, rms


def grade(shape, target):
    """Veto a pass if a denser comb reveals a ripple between the
    twelve samples along a design band."""
    from . import classa

    basic = classa.check(shape, target=target)
    return classa.check(shape, target=target, grid=36) if basic["pass"] else basic


def turned_surface(surface, symmetry, tolerance, target):
    """One valid, closed, graded NURBS solid, or no candidate."""
    from .turnedstep import revolve

    origin = np.asarray(symmetry.point, float)
    axis = np.asarray(symmetry.normal, float)
    axis = axis / np.linalg.norm(axis)
    for curve, rings, rms in meridians(surface, origin, axis, tolerance):
        shape, faces, free, valid = revolve(curve, origin, axis, rings)
        if valid and not free and grade(shape, target)["pass"]:
            return shape, faces, dict(layout="revolution", rings=len(rings), meridianPoles=len(curve.c),
                                      maxSectionRms=round(rms, 5))
    return None
