"""Gap and flush across separate STEP panels, independent of the shared-edge grade.

At equal arc intervals on the first rim, intersect a section normal to its
tangent with the second rim. Endpoints bracket roots on the exact trim curve,
so a long chord doesn't invent flush on a curved edge. Choose a pitch fine
enough to resolve multiple crossings. Checked on offset planes and round rims.
"""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .classa import _dot, _topology, _unit


@dataclass
class _Rim:
    curves: list
    index: np.ndarray
    params: np.ndarray
    start: np.ndarray
    end: np.ndarray
    point: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    length: np.ndarray
    tree: cKDTree


def _frames(curves, indices, params):
    """The wire runs with the face interior on the left, including hole wires."""
    from OCP.gp import gp_Pnt, gp_Vec
    p, du, dv, t = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec()
    out = np.empty((4, len(params), 3))
    for k, (idx, u) in enumerate(zip(indices, params)):
        curve, trace, face, orientation = curves[idx]
        curve.D1(u, p, t)
        face.D1(*trace.Value(u).Coord(), p, du, dv)
        out[:, k] = p.Coord(), t.Coord(), du.Coord(), dv.Coord()
        out[1, k] *= orientation
    point, tangent, a, b = out
    normal = np.cross(a, b)
    if not np.isfinite(out).all() or not normal.any(axis=1).all() or not tangent.any(axis=1).all():
        raise ValueError("singular frame on an open panel rim")
    return point, _unit(tangent), _unit(normal)


def _rim(face, edges, pitch):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.GCPnts import GCPnts_AbscissaPoint, GCPnts_UniformAbscissa
    from OCP.TopAbs import TopAbs_REVERSED
    surface = BRepAdaptor_Surface(face)
    curves, indices, params, lengths, ends = [], [], [], [], []
    for edge in edges:
        curve = BRepAdaptor_Curve(edge, face)
        # A 3D curve is cheaper to integrate. Its parameters transfer to
        # the trim only when OCCT certifies both range and correspondence.
        # Locate intersections and evaluate all frames on the trim itself.
        metric = curve
        if BRep_Tool.SameParameter_s(edge) and BRep_Tool.SameRange_s(edge):
            metric = BRepAdaptor_Curve(edge)
        length = GCPnts_AbscissaPoint.Length_s(metric)
        count = max(1, math.ceil(length / pitch))
        if curve.IsClosed():
            count = max(3, count)  # at least a polygon around a closed trim
        # Some OCP builds resolve a positional integer as an arc length.
        stations = GCPnts_UniformAbscissa(metric, theNbPoints=2 * count + 1)
        if not stations.IsDone() or stations.NbPoints() != 2 * count + 1:
            raise ValueError("could not sample an open panel rim at the requested pitch")
        knots = [stations.Parameter(i) for i in range(1, 2 * count + 2)]
        points = [curve.Value(t).Coord() for t in knots[::2]]
        indices.extend([len(curves)] * count)
        lengths.extend([length / count] * count)
        params.extend(zip(knots[::2], knots[1::2], knots[2::2]))
        ends.extend(zip(points[:-1], points[1:]))
        reverse = (edge.Orientation() == TopAbs_REVERSED) != (face.Orientation() == TopAbs_REVERSED)
        curves.append((curve, BRepAdaptor_Curve2d(edge, face), surface, -1 if reverse else 1))
    indices, params = np.array(indices), np.array(params)
    start, end = np.array(ends).transpose(1, 0, 2)
    p, t, n = _frames(curves, indices, params[:, 1])
    return _Rim(curves, indices, params, start, end, p, t, n, np.array(lengths), cKDTree(p))


def _crossings(a, b, reach):
    # A root within reach lies at most another half arc from B's midpoint.
    nearby = a.tree.sparse_distance_matrix(b.tree, reach + b.length.max() / 2, output_type="ndarray")
    i, j = nearby["i"], nearby["j"]
    start = _dot(b.start[j] - a.point[i], a.tangent[i])
    end = _dot(b.end[j] - a.point[i], a.tangent[i])
    crosses = (start * end <= 0) & (start != end)
    i, j = i[crosses], j[crosses]
    if not len(i):
        return None
    roots = []
    for u, v in zip(i, j):
        curve = b.curves[b.index[v]][0]
        p, t = a.point[u], a.tangent[u]
        # Sum components in the same order as the bracketing test. A dot
        # product using FMA can flip the sign at an endpoint on the plane.
        roots.append(brentq(lambda r: ((curve.Value(r).Coord() - p) * t).sum(), b.params[v, 0], b.params[v, 2]))
    point, tangent, normal = _frames(b.curves, b.index[j], roots)
    dist = np.linalg.norm(point - a.point[i], axis=1)
    # Only the closest crossing counts, even if the far side of a narrow
    # panel happens to face A. Don't count a shared vertex twice.
    order = np.lexsort((dist, i))
    best = order[np.r_[True, np.diff(i[order]) != 0]]
    best = best[dist[best] <= reach]
    return i[best], point[best], tangent[best], normal[best], dist[best]


def _stats(values, lengths):
    order = np.argsort(values)
    cumulative = np.cumsum(lengths[order])
    median, p95 = values[order[np.searchsorted(cumulative, cumulative[-1] * np.array([0.5, 0.95]))]]
    return dict(min=float(values.min()), median=float(median), p95=float(p95), max=float(values.max()))


def _pair(a, b, reach, parallel_deg, detail):
    hits = _crossings(a, b, reach)
    if hits is None:
        return None
    i, point, tangent, normal, dist = hits
    t, n = a.tangent[i], a.normal[i]
    outward = np.cross(t, n)
    # Opposed co-normals reject two stacked panels with matching outlines.
    cosine = _dot(n, normal)
    keep = ((_dot(outward, np.cross(tangent, normal)) < 0) & (cosine != 0)
            & (np.abs(_dot(t, tangent)) >= math.cos(math.radians(parallel_deg))))
    if not keep.any():
        return None
    i = i[keep]
    point, t, n, normal, cosine = (v[keep] for v in (point, t, n, normal, cosine))
    delta = point - a.point[i]
    # Bisect the two normal lines in the section. Positive gap points
    # out of the first panel, independent of either face's orientation.
    aligned = np.sign(cosine)[:, None] * normal
    axis = _unit(n + _unit(aligned - _dot(aligned, t)[:, None] * t))
    gap = _dot(delta, np.cross(t, axis))
    flush = np.abs(_dot(delta, axis))
    turn = np.degrees(np.arctan2(np.linalg.norm(np.cross(n, normal), axis=1), np.abs(cosine)))
    length = a.length[i]
    values = dict(gapMm=gap, absFlushMm=flush, separationMm=dist[keep], normalDeg=turn)
    row = dict(samples=len(i), lengthMm=float(length.sum()), overlapMm=float(length[gap < 0].sum()))
    row.update({key: _stats(x, length) for key, x in values.items()})
    if detail:
        row["stations"] = [dict(start=a.point[k].tolist(), end=point[j].tolist(), lengthMm=float(length[j]),
                                **{key: float(x[j]) for key, x in values.items()}) for j, k in enumerate(i)]
    return row


def measure(shape, reach, pitch, *, parallel_deg=10.0, detail=False):
    """Measure pairs of facing rims within reach (mm), first face as datum.
    A station represents at most pitch mm of rim. No acceptance limits assumed.
    """
    started = time.perf_counter()
    if not all(math.isfinite(x) and x > 0 for x in (reach, pitch)):
        raise ValueError("panel gap reach and pitch must be positive and finite")
    if not 0 <= parallel_deg <= 90:
        raise ValueError("panel gap tangent tolerance must be between 0 and 90 degrees")
    free = {}
    faces, _, _ = _topology(shape, rims=free)
    rims = {i: _rim(faces[i], edges, pitch) for i, edges in sorted(free.items())}
    pairs = []
    for i, a in rims.items():
        for j, b in rims.items():
            if i < j:
                row = _pair(a, b, reach, parallel_deg, detail)
                if row:
                    pairs.append(dict(faces=[i, j], **row))
    return dict(reachMm=reach, pitchMm=pitch, parallelDeg=parallel_deg, pairs=pairs,
                seconds=round(time.perf_counter() - started, 3))
