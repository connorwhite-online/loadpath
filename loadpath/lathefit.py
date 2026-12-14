"""Fit the separate shells of an axial assembly from a common contour layout.

Between parallel seats assume a prismatic section, sampled at mid-height.
The planar arrangement of *all* sections determines where each wall starts
and ends. Fit it once and use its boundary curves to trim both seats, so
nested casings and clips need no union, offset or voxel seal. This is an
approximation at bevels and draft angles. productfit checks the resulting
STEP in both directions and rejects changed topology. Checked on an
assembly with through-bores and on a two-part knob with internal clips.
"""
from collections import defaultdict

import numpy as np

from . import brep, subd


def _sections(m, tol):
    """The fit error budget in the section plane is split between trace
    simplification, overlay snap, and the final control polygons."""
    import shapely as sh

    # Repeated support heights come from the same export axis. A shell
    # with a rounded end rather than a seat does not have this layout.
    levels, labels = np.unique(m.vertices[m.faces[:, 0], 2], return_inverse=True)
    planar = np.ptp(m.triangles[:, :, 2], axis=1) == 0
    z = levels[np.bincount(labels, weights=m.area_faces * planar) > tol**2]
    if len(z) < 2 or z[0] != m.bounds[0, 2] or z[-1] != m.bounds[1, 2]:
        raise ValueError("shell ends are not parallel seats")
    sections = []
    for h in (z[1:] + z[:-1]) / 2:
        cut = m.section([0, 0, 1], [0, 0, h])
        if cut is None or not cut.is_closed:
            raise ValueError("open section")
        loops = [sh.LineString(p[:, :2]).simplify(tol / 4) for p in cut.discrete]
        section = sh.build_area(sh.MultiLineString(loops))
        if section.is_empty or not section.is_valid:
            raise ValueError("ambiguous section")
        sections.append(section)
    return z, sections


def _sides(polygon):
    import shapely as sh

    for ring in sh.get_rings(polygon):
        points = list(ring.coords)
        for a, b in zip(points, points[1:]):
            yield (a, b) if a < b else (b, a)


def _seats(sections, tol):
    """Each cell in the planar arrangement carries its own material
    intervals. Cells thinner than the contour tolerance (twice area over
    perimeter for a long strip) adopt the wider neighbour sharing the
    most boundary, from large to small. This coalesces nearly coincident
    walls before constructing the wires, including partial overlaps."""
    import shapely as sh

    net = sh.union_all(sh.boundary(sections), grid_size=tol / 4)
    cells = sh.get_parts(sh.polygonize(sh.get_parts(net)))
    x, y = sh.get_coordinates(sh.point_on_surface(cells)).T
    filled = np.array([sh.contains_xy(s, x, y) for s in sections]).T
    width = 2 * sh.area(cells) / sh.length(cells)
    shared = defaultdict(lambda: defaultdict(float))
    incident = {}
    for i, cell in enumerate(cells):
        for a, b in _sides(cell):
            j = incident.setdefault((a, b), i)
            if i != j:
                length = np.hypot(a[0]-b[0], a[1]-b[1])
                shared[i][j] += length
                shared[j][i] += length
    for i in np.argsort(-width):
        if width[i] < tol:
            neighbours = [(w, j) for j, w in shared[i].items() if width[j] > width[i]]
            if neighbours:
                filled[i] = filled[max(neighbours)[1]]

    seats = []
    steps = np.diff(np.pad(filled.astype(int), ((0, 0), (1, 1))), axis=1)
    for i, change in enumerate(steps.T):
        for sign in (1, -1):
            for poly in sh.get_parts(sh.coverage_union_all(cells[change == sign])):
                if not poly.is_valid:
                    raise ValueError("intersecting seat trims")
                seats.append((i, poly))
    return seats


def _walls(seats):
    """Walking up each vertical boundary, the material on its two sides
    differs between alternating seat edges. Coalesce contiguous edges
    with the same ends into a single profile before fitting."""
    import shapely as sh

    incident = defaultdict(list)
    for index, (_, poly) in enumerate(seats):
        for edge in _sides(poly):
            incident[edge].append(index)
    groups = defaultdict(list)
    for edge, ends in incident.items():
        if len(ends) % 2:
            raise ValueError("unpaired contour")
        for lo, hi in zip(ends[::2], ends[1::2]):
            if seats[lo][0] == seats[hi][0]:
                raise ValueError("touching contours")
            groups[lo, hi].append(edge)
    return [(i, j, line) for (i, j), edges in groups.items()
            for line in sh.get_parts(sh.line_merge(sh.MultiLineString(edges)))]


def _pieces(p, closed, tol):
    """A line, a circle in rational quadrants, or a uniform cubic B-spline.
    Check chord midpoints as well as vertices so a flat across a circular
    case survives. Reflect end controls for zero curvature at open ends."""
    import shapely as sh

    if not closed:
        d = p[-1] - p[0]
        if np.linalg.norm(d) == 0:
            raise ValueError("collapsed wall")
        if np.max(np.abs((p - p[0]) @ [d[1], -d[0]])) <= tol * np.linalg.norm(d):
            return [(p[[0, -1]], None)]
        poles = np.vstack([2*p[0]-p[1], p, 2*p[-1]-p[-2]])
    else:
        v = p[:-1]
        centre = np.linalg.lstsq(np.c_[v, np.ones(len(v))], (v*v).sum(1), rcond=None)[0][:2] / 2
        radii = np.linalg.norm(np.vstack([v, (v+p[1:])/2]) - centre, axis=1)
        if np.ptp(radii) < tol:
            dx, dy = np.mean(radii) * np.eye(2)
            if not sh.is_ccw(sh.LineString(p)):
                dy = -dy
            return [(centre + [a, a+b, b], [1., np.sqrt(.5), 1.])
                    for a, b in ((dx, dy), (dy, -dx), (-dx, -dy), (-dy, dx))]
        poles = np.vstack([p[-2], p, p[1]])
    # Convert each span to Bezier controls; adjacent spans remain C2.
    bez = np.array([[1., 4., 1., 0], [0., 4., 2., 0], [0., 2., 4., 0], [0., 1., 4., 1.]])/6
    return [(bez @ poles[i:i+4], None) for i in range(len(poles)-3)]


def _profile(line, tol):
    p = np.asarray(line.simplify(tol / 2).coords)
    if line.is_ring:
        p = p[:-1]
    d = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(d, axis=1)
    if (lengths == 0).any():
        raise ValueError("collapsed contour")
    d /= lengths[:, None]
    corners = np.flatnonzero(np.sum(d * np.roll(d, 1, axis=0), axis=1) < np.cos(np.deg2rad(brep.CREASE)))
    if line.is_ring:
        if len(corners) < 2:
            return _pieces(np.r_[p, p[:1]], True, tol)
        cuts = np.r_[corners, corners[:1] + len(p)]
    else:
        cuts = np.unique(np.r_[0, corners, len(p)-1])
    return [piece for i, j in zip(cuts, cuts[1:])
            for piece in _pieces(p[np.arange(i, j+1) % len(p)], False, tol)]


def _align(walls, profiles, seats):
    """At a T junction, all overlapping walls continuing the same tangent
    line must agree, including those separated by a change of seat. Use
    squared arm lengths to minimize the control displacement. A quintic
    leaves three independent poles at each end to match position, tangent
    and zero normal curvature without changing the opposite end."""
    from scipy.sparse.csgraph import connected_components

    joints = defaultdict(list)
    for k, ((i, j, line), pieces) in enumerate(zip(walls, profiles)):
        if line.is_ring:
            continue
        for side in (0, -1):
            p = pieces[side][0][::1 if side == 0 else -1]
            v = p[1] - p[0]
            joints[line.coords[side]].append((k, side, (seats[i][0], seats[j][0]), v / np.linalg.norm(v)))
    directions = {}
    for incident in joints.values():
        links = np.eye(len(incident), dtype=bool)
        for i, (_, _, h, t) in enumerate(incident):
            for j, (_, _, b, u) in enumerate(incident[:i]):
                if min(h[1], b[1]) > max(h[0], b[0]) and t @ u < -np.cos(np.deg2rad(brep.CREASE / 2)):
                    links[i, j] = links[j, i] = True
        n, labels = connected_components(links)
        for g in range(n):
            indices = np.flatnonzero(labels == g)
            if len(indices) < 2:
                continue
            arms = []
            for k in indices:
                i, side, _, t = incident[k]
                segment = profiles[i][side][0]
                arms.append(t * np.sign(t @ incident[indices[0]][3]) * np.linalg.norm(segment[0]-segment[-1])**2)
            tangent = np.sum(arms, axis=0)
            tangent /= np.linalg.norm(tangent)
            for k in indices:
                i, side, _, t = incident[k]
                directions[i, side] = tangent * np.sign(tangent @ t)
    for (i, side), tangent in directions.items():
        poles, weights = profiles[i][side]
        while len(poles) < 6:
            d = np.arange(len(poles)+1)[:, None] / len(poles)
            poles = np.vstack([poles, poles[-1]]) * (1-d) + np.vstack([poles[0], poles]) * d
        profiles[i][side] = (poles, weights)
        q = poles[::1 if side == 0 else -1]
        q[1:3] = q[0] + np.linalg.norm(q[1:3]-q[0], axis=1)[:, None] * tangent


def _panel(p, w, low, high, frame):
    from OCP.Geom import Geom_BSplineSurface
    from OCP.OCP.collections import Array2_gp_Pnt, Array2_double
    from .classa import SINGULAR
    from .step import _pnt
    from .turnedstep import _knots

    # A long straight run beside a tight corner can have very unequal
    # endpoint speeds. Reparameterise exactly by t -> a*t/(1-t+a*t).
    # Bezier weights a**i implement the map. Its end derivatives are a
    # and 1/a, so a = sqrt(end/start) balances the speeds without moving
    # any geometry. Preserve the original polynomial on regular spans.
    if w is None and len(p) > 2:
        start = np.linalg.norm(p[1] - p[0])
        end = np.linalg.norm(p[-1] - p[-2])
        if min(start, end) == 0:
            raise ValueError("collapsed profile end")
        if min(start, end) < SINGULAR * max(start, end):
            w = (end / start)**(np.arange(len(p))/2)
    poles = Array2_gp_Pnt(1, len(p), 1, 2)
    weights = Array2_double(1, len(p), 1, 2)
    for i, x in enumerate(p, 1):
        for j, h in enumerate((low, high), 1):
            poles.SetValue(i, j, _pnt(np.array([*x, h]) @ frame))
            weights.SetValue(i, j, 1. if w is None else w[i-1])
    u, mu = _knots([0]*len(p) + [1]*len(p))
    v, mv = _knots([0, 0, 1, 1])
    return Geom_BSplineSurface(poles, weights, u, v, mu, mv, len(p)-1, 1)


def _build(z, sections, frame, tol):
    import shapely as sh
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
                                    BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing)
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    seats = _seats(sections, tol)
    walls = _walls(seats)
    profiles = [_profile(line, tol) for _, _, line in walls]
    _align(walls, profiles, seats)
    edges = {}
    sew = BRepBuilderAPI_Sewing(subd.SEW)
    for (i, j, line), pieces in zip(walls, profiles):
        panels = [_panel(p, w, z[seats[i][0]], z[seats[j][0]], frame) for p, w in pieces]
        c = list(line.coords)
        for panel in panels:
            sew.Add(BRepBuilderAPI_MakeFace(panel, Precision.Confusion_s()).Face())
        for k, side in ((i, 0.), (j, 1.)):
            # Replace a chain just once, in the direction of its ring.
            forward = [BRepBuilderAPI_MakeEdge(s.VIso(side)).Edge() for s in panels]
            edges[k, c[0], c[1]] = forward
            edges[k, c[-1], c[-2]] = [TopoDS.Edge(e.Reversed()) for e in reversed(forward)]
    for k, (_, poly) in enumerate(seats):
        wires = []
        for ring in sh.get_rings(poly):
            wire = BRepBuilderAPI_MakeWire()
            points = list(ring.coords)
            for a, b in zip(points, points[1:]):
                for edge in edges.get((k, a, b), ()):
                    wire.Add(edge)
                    if not wire.IsDone():
                        raise ValueError("disconnected seat profile")
            if not wire.IsDone():
                raise ValueError("empty seat profile")
            wires.append(wire.Wire())
        face = BRepBuilderAPI_MakeFace(wires[0], True)
        for w in wires[1:]:
            face.Add(w)
        sew.Add(face.Face())
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not ex.More() or sew.NbFreeEdges() or sew.NbMultipleEdges():
        raise ValueError("profile did not close")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid()
    ex.Next()
    if ex.More():
        raise ValueError("profile split a component")
    return brep._forward(solid), len(seats), sum(map(len, profiles))


def recover(mesh, tolerance):
    """Fit separate, positive-volume shells sharing an export axis.
    A physical overlap between their sections calls for a union instead."""
    try:
        import shapely as sh
    except ImportError:
        return None
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    if not hasattr(sh, "coverage_union_all") or mesh.body_count < 2 or not mesh.is_volume or tolerance <= 0:
        return None
    # Select the axis with the largest measured area of parallel seats.
    aligned = np.ptp(mesh.triangles, axis=1) == 0
    axis = int(np.argmax(mesh.area_faces @ aligned))
    up = np.eye(3)[axis]
    x = np.eye(3)[0 if axis else 1]
    frame = np.array([x, np.cross(up, x), up])
    local = mesh.copy()
    local.vertices = mesh.vertices @ frame.T
    shapes = local.split(only_watertight=False, repair=False)
    if len(shapes) < 2 or any(not m.is_volume for m in shapes):
        return None
    try:
        contours = [_sections(m, tolerance) for m in shapes]
        for i, (z, p) in enumerate(contours):
            for y, q in contours[:i]:
                # Walk both sorted interval lists once. The mating
                # parts may have completely different support levels.
                j = k = 0
                while j < len(p) and k < len(q):
                    # Two contours can each move by one tolerance.
                    # Decline if snapping could eliminate the clearance.
                    if (max(z[j], y[k]) <= min(z[j+1], y[k+1])
                            and p[j].distance(q[k]) <= 2 * tolerance):
                        return None
                    if z[j+1] < y[k+1]:
                        j += 1
                    else:
                        k += 1
        builder, compound = BRep_Builder(), TopoDS_Compound()
        builder.MakeCompound(compound)
        seats = panels = 0
        for z, sections in contours:
            solid, count, walls = _build(z, sections, frame, tolerance)
            builder.Add(compound, solid)
            seats += count
            panels += walls
        return compound, dict(layout="axial_sections", components=len(shapes), seats=seats, walls=panels)
    except (ValueError, sh.errors.GEOSException):
        return None
