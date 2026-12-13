"""Recover a rolled rectangular cover from a tessellated parting plane.

Assumes a single convex roll section around a flat centre with the mould
split parallel to a coordinate plane, straight-draw stepped pockets and
optional chamfered obround tabs. Fit the roll to the front, never to
the back of the pocket. Checked on an enclosure in all six coordinate
orientations and the Dream Recorder front, including its recess, stepped
cable relief and raised tabs. The caller still measures the
written solid against the original triangles and grades its highlight lines.
"""
import numpy as np

from . import surfacing as S


def _loops(F):
    """Keep winding. A branch or an open chain is not a trim loop."""
    edges = np.column_stack((F.ravel(), np.roll(F, -1, axis=1).ravel()))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = edges[first[counts == 1]]
    nxt = dict(boundary)
    if len(nxt) != len(boundary) or set(nxt) != set(nxt.values()):
        raise ValueError("branching trim")
    result = []
    while nxt:
        start = i = next(iter(nxt))
        loop = []
        while True:
            loop.append(i)
            i = nxt.pop(i)
            if i == start:
                break
        result.append(np.asarray(loop))
    return result


def _bernstein(degree, s):
    from scipy.special import comb
    i = np.arange(degree + 1)
    return comb(degree, i) * s[:, None]**i * (1 - s[:, None])**(degree - i)


def _meridian(profile, floor, reach, tolerance):
    """Fit measured sections up to each possible G3 landing. Reject a
    reversal, a collapsed corner or a centre that sits off the plane.
    """
    from .classa import SINGULAR
    best, error = None, tolerance
    tail = np.maximum.accumulate((profile[::-1, 1] - floor))[::-1]
    for n in range(8, len(profile)+1):
        width = profile[n-1, 0]
        if width >= reach:
            break
        if tail[n-1] > error:
            continue
        P = np.zeros((8, 2))
        P[0, 1] = profile[0, 1]
        P[-1] = width, floor
        P[-4:, 1] = floor
        A = _bernstein(7, S.chord_params(profile[:n]))
        for i, k in enumerate((1, 4)):
            P[1:-k, i] = np.linalg.lstsq(A[:, 1:-k], profile[:n, i] - A @ P[:, i], rcond=None)[0]
        diff = np.max(np.linalg.norm(A @ P - profile[:n], axis=1))
        if diff > error or np.min(np.diff(P[:, 0])) <= 0:
            continue
        # The angular speed factor runs from 1/sqrt(2) to 1 as
        # q' goes from zero to 1/2. Even its minimum at the landing
        # must stay measurable against the median on the patch.
        r = _bernstein(7, np.linspace(0., 1., n)) @ P
        if reach - width < np.sqrt(2.) * SINGULAR * np.median(reach-r[:, 0]) or (np.diff(r[:, 1]) >= 0).any():
            continue
        best, error = P, diff
    return best


def _roll(V, rim, tolerance):
    """Median section of the straight run, parameterised by chord length.
    Choose the start of the centre by fitting the possible landings.
    The last four poles share its height, giving a G3 join.
    """
    lo, hi = rim[:, :2].min(0), rim[:, :2].max(0)
    deck = rim[0, 2]
    floor = V[:, 2].min()
    d = np.minimum(V[:, :2] - lo, hi - V[:, :2])
    width = min(hi - lo)
    side = d.max(1) > width / 2
    if width <= 0 or not np.any(side):
        return None
    # Bin at the input's own boundary spacing to avoid weighting a small
    # area where the tessellator happened to insert many extra vertices.
    pitch = np.linalg.norm(rim - np.roll(rim, 1, axis=0), axis=1).mean()
    t = d[side].min(1)
    z = V[side, 2]
    order = np.argsort(t)
    groups = np.split(order, np.flatnonzero(np.diff(np.floor(t[order] / pitch))) + 1)
    profile = [[0., deck]]
    for g in groups:
        profile.append([np.median(t[g]), np.median(z[g])])
    profile = np.asarray(profile)
    # A diagonal section of each deck corner fixes where the straight
    # runs stop. Use the median of the four, then fit how that rounding
    # changes down the roll using measured points on all four corners.
    delta = np.minimum(rim[:, :2] - lo, hi - rim[:, :2])
    diff = delta[:, 0] - delta[:, 1]
    cross = (diff > 0) != (np.roll(diff, -1) > 0)
    h = diff[cross] / (diff[cross] - np.roll(diff, -1)[cross])
    diag = delta[cross] * (1 - h[:, None]) + np.roll(delta, -1, axis=0)[cross] * h[:, None]
    if len(diag) != 4:
        return None
    narrow, broad = _rounding(6), _rounding(4)
    reach = np.median(diag) / broad(0.)
    P = _meridian(profile, floor, reach, tolerance)
    if P is None or reach >= width / 2:
        return None
    corners = (d.max(1) <= reach) & (V[:, 2] > floor + tolerance)
    a = np.linspace(0., 1., len(profile))
    r = _bernstein(7, a) @ P
    v = np.interp(V[corners, 2], r[::-1, 1], a[::-1])
    t = _bernstein(7, v) @ P[:, 0]
    span = reach - t
    u = (d[corners, 0] - d[corners, 1]) / span
    if not len(u):
        return None
    u = np.clip(u, -1., 1.)  # Outside the patch, the continuation is straight.
    # A convex blend keeps corner curvature of one sign. It returns to
    # the measured deck planform at the rim and the flat centre.
    residual = d[corners].mean(1) - t - span * broad(u)
    shift = 4 * v * (1-v) * span * (narrow(u) - broad(u))
    weight = np.clip(np.linalg.lstsq(shift[:, None], residual, rcond=None)[0][0], 0., 1.)
    # This tensor polynomial is degree 14 across and 9 down. Change basis
    # to its exact Bezier net. No positional or derivative seam penalty.
    a, b = np.linspace(0., 1., 15), np.linspace(0., 1., 10)
    u = 2*a[:, None] - 1
    t, z = (_bernstein(7, b) @ P).T
    mid = broad(u) + 4*weight*b*(1-b)*(narrow(u) - broad(u))
    x = t + (reach-t)*(mid + u/2)
    poles = np.linalg.solve(_bernstein(9, b), np.linalg.solve(_bernstein(14, a), x).T).T
    corner = np.stack((poles, poles[::-1], np.broadcast_to(np.linalg.solve(_bernstein(9, b), z), poles.shape)), -1)
    # Eliminate roundoff from the G3 boundary constraints.
    corner[:4, :, 0] = corner[0, :, 0]
    corner[-4:, :, 1] = corner[0, :, 0]
    corner[:, -4:, 2] = floor
    ring = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        start = np.where(np.array([sx, sy]) > 0, lo, hi)
        q = corner[::sx*sy] * [sx, sy, 1] + [*start, 0.]
        ring.append(q)
    return [patch for i, q in enumerate(ring) for patch in (q, np.stack((q[-1], ring[(i+1) % 4][0])))]


def _rounding(n):
    """The two inset coordinates are q(u)+u/2, q(u)-u/2 on [-1,1].
    q'' proportional to (1-u²)^n rounds a corner without an inflection.
    q(1)=q'(1)=1/2 makes the ends tangent to the adjacent straight runs.
    """
    from numpy.polynomial import Polynomial
    u = Polynomial([0., 1.])
    q = ((1 - u*u)**n).integ(2)
    q = q / (2 * q.deriv()(1))
    return q + .5 - q(1)


def _wire(curves):
    return S.wire_of([S.Curve(q, len(q)-1).edge() for q in curves])


def _plane(curves):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    return BRepBuilderAPI_MakeFace(_wire(curves), True).Face()


def _patch(P):
    return S.Surface(P, P.shape[0]-1, P.shape[1]-1).face()


def _segments(p):
    return [np.stack((a, b)) for a, b in zip(p, np.roll(p, -1, axis=0))]


def _trim(p, tolerance):
    """A straight-draw pocket. Ease tangent runs to zero curvature and
    curvature slope. Sweep the same curves up to meet the deck.
    """
    e = np.roll(p, -1, axis=0) - p
    ids = np.flatnonzero(np.any(e[:, :2] == 0., axis=1))
    if not len(ids):
        raise ValueError("no straight rail")
    result = []
    for i, j in zip(ids, np.r_[ids[1:], ids[0] + len(p)]):
        result.append(p[[i, (i+1) % len(p)]])
        if j > i + 1:
            q = p[np.arange(i+1, j+1) % len(p)]
            result.append(q if len(q) == 2 else _blend(q, e[i], e[j % len(e)], tolerance))
    return result


def _blend(q, incoming, outgoing, tolerance):
    def contact(p, rail):
        # Treat the rail as tangent if turning onto it costs less than
        # one measured tessellation step of the curved run.
        d = np.diff(p[:3], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        axis = abs(rail[:2]).argmin()
        return axis if abs(d[0, axis]) <= np.linalg.norm(d[0] - d[1]) else None

    left = contact(q, incoming)
    right = contact(q[::-1], outgoing)
    s = S.chord_params(q)
    if (left is None) != (right is None):
        # Give the tangent end more parameter space for the G3 landing.
        if right is not None:
            s = 1 - s
        s = (3*s + np.sqrt(s)) / 4
        if right is not None:
            s = 1 - s
    for degree in range(4, min(len(q), 8)):
        A = _bernstein(degree, s)
        c = np.linspace(q[0], q[-1], degree+1)
        for axis in range(2):
            i, j = (4 if axis == left else 1), (-4 if axis == right else -1)
            c[:i, axis] = q[0, axis]
            c[j:, axis] = q[-1, axis]
            c[i:j, axis] += np.linalg.lstsq(A[:, i:j], q[:, axis] - A @ c[:, axis], rcond=None)[0]
        if np.max(np.linalg.norm(A @ c - q, axis=1)) <= tolerance:
            return c
    raise ValueError("pocket trim outside fit tolerance")


def _cover(V, F, deck, loops, front, tolerance):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.TopoDS import TopoDS
    from .obroundfit import cap_faces

    faces = [_patch(q) for q in front]
    faces.append(_plane([q[:, -1] for q in front]))
    backing = BRepBuilderAPI_MakeFace(_wire([q[:, 0] for q in front]), True)
    # Deck holes bound the pocket mouths or the bases of tabs. Separate
    # the two by whether triangles at the loop rise above the split.
    z = V[:, 2]
    tri = z[F]
    above = np.zeros(len(V), bool)
    above[F[tri.max(1) > deck]] = True
    high = np.unique(z[z > deck])
    tabs = 0
    tops = []
    if len(high):
        if len(high) != 2:
            return None
        tops = [V[k, :2] for k in _loops(F[tri.min(1) == high[-1]])]
    for loop in loops:
        p = V[loop]
        if above[loop].all():
            if not tops:
                return None
            k = int(np.argmin([np.linalg.norm(a.mean(0) - p[:, :2].mean(0)) for a in tops]))
            cap = cap_faces(p[:, :2], tops.pop(k), deck, *high, tolerance)
            if cap is None:
                return None
            wire, capfaces = cap
            faces.extend(capfaces)
            backing.Add(TopoDS.Wire(wire.Reversed()))
            tabs += 1
        else:
            backing.Add(_wire(_trim(p, tolerance)))
    if tops:
        return None
    faces.append(backing.Face())
    # Plane runs preserve internal steps where two pockets meet. Ruled
    # curved walls are made from the floor's curved trims.
    inner = F[(tri.max(1) <= deck) & (tri.min(1) < deck)]
    x, y = V[inner, 0], V[inner, 1]
    projected = (x[:, 1]-x[:, 0])*(y[:, 2]-y[:, 0]) - (x[:, 2]-x[:, 0])*(y[:, 1]-y[:, 0])
    floors = inner[(projected > 0.) & (np.ptp(z[inner], axis=1) == 0.)]
    pockets = _loops(floors)
    for k in pockets:
        curves = _trim(V[k], tolerance)
        faces.append(_plane(curves))
        for q in curves:
            if not np.any(q[0, :2] == q[-1, :2]):
                top = q.copy()
                top[:, 2] = deck
                faces.append(_patch(np.stack((q, top), axis=1)))
    walls = inner[projected == 0.]
    for axis in (0, 1):
        flat = walls[np.ptp(V[walls, axis], axis=1) == 0.]
        levels = V[flat[:, 0], axis]
        for h in np.unique(levels):
            faces.extend(_plane(_segments(V[k])) for k in _loops(flat[levels == h]))
    return S.sew_solid(faces, tol=1.e-6), dict(layout="rolled-cover", tabs=tabs, pocketFloors=len(pockets))


def _decks(V, F, tolerance):
    """A deck spans the part in its own plane. Its signed projected
    area selects the outward normal, even with a flipped sliver.
    Only try frames supported by measured coplanar triangles.
    """
    from .exterior import _up_matrix

    span = np.ptp(V, axis=0)
    if span.min() <= tolerance:
        return
    for axis in np.argsort(span):
        h = V[:, axis]
        a = h[F[:, 0]]
        flat = F[(a == h[F[:, 1]]) & (a == h[F[:, 2]])]
        if not len(flat):
            continue
        ij = [(axis + 1) % 3, (axis + 2) % 3]
        # Compute all spans in one pass, including on staircase meshes
        # with a different height at every ledge.
        flat = flat[np.argsort(h[flat[:, 0]], kind="stable")]
        levels, start, count = np.unique(h[flat[:, 0]], return_index=True, return_counts=True)
        points = V[flat.ravel()]
        extent = np.maximum.reduceat(points, 3*start) - np.minimum.reduceat(points, 3*start)
        candidates = np.flatnonzero((count >= 2) & np.all(span[ij] - extent[:, ij] <= tolerance, axis=1))
        for k in candidates[np.argsort(-count[candidates])]:
            facets = flat[start[k]:start[k]+count[k]]
            x, y = V[facets, ij[0]], V[facets, ij[1]]
            area = ((x[:, 1]-x[:, 0])*(y[:, 2]-y[:, 0]) - (x[:, 2]-x[:, 0])*(y[:, 1]-y[:, 0])).sum()
            if area == 0.:
                continue
            up = ("+" if area > 0 else "-") + "xyz"[axis]
            frame = _up_matrix(up)[:3, :3]
            yield facets, levels[k] * np.sign(area), frame


def recover(mesh, tolerance):
    """Fit a moulded cover and return the solid in the source frame."""
    source, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if not np.isfinite(tolerance) or tolerance <= 0 or not len(F):
        return None
    for facets, deck, frame in _decks(source, F, tolerance):
        aligned = frame[2, 2] == 1.
        V = source if aligned else source @ frame.T
        z = V[:, 2]
        if deck <= z.min() + tolerance:
            continue
        try:
            loops = _loops(facets)
            if not loops:
                continue
            rim = V[loops.pop(int(np.argmax([np.prod(np.ptp(V[k, :2], axis=0)) for k in loops])))]
            t = z[F]
            skin = F[(t.min(1) < deck) & (t.max(1) <= deck)]
            x, y = V[skin, 0], V[skin, 1]
            down = (x[:, 1]-x[:, 0])*(y[:, 2]-y[:, 0]) < (x[:, 2]-x[:, 0])*(y[:, 1]-y[:, 0])
            if not np.any(down):
                continue
            front = _roll(V[np.unique(skin[down])], rim, tolerance)
            if front is None:
                continue
            fitted = _cover(V, F, deck, loops, front, tolerance)
            if fitted is None:
                continue
            if aligned:
                return fitted
            from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
            from OCP.gp import gp_Trsf
            shape, report = fitted
            transform = gp_Trsf()
            transform.SetValues(*np.column_stack((frame.T, np.zeros(3))).ravel())
            return BRepBuilderAPI_Transform(shape, transform, True).Shape(), report
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
    return None
