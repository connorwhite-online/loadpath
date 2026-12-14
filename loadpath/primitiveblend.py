"""Rejoin an open neighbour or project shared support on a closed cage.

Checked on adjacent patches of the generated remote's top and a curved
quintic. The actual sharp perimeter of the remote is not a smooth join.
"""
import inspect

import numpy as np

from . import classa, surfaceedit as edit, surfacing as S


def _extend(source, matched, axis):
    """Minimize transverse jerk of the pole displacement between held jets.

    Endpoint value, slope and curvature use only the three outer rows at
    each end. With fixed rational weights the numerator displacement is
    polynomial too. Solve for all the remaining rows in one factorization.
    """
    knots, degree, _ = source._axis(axis)
    delta = matched.poles - source.poles
    if source.weights is not None:
        delta *= source.weights[:, :, None]
    D = delta if axis == 'u' else delta.swapaxes(0, 1)
    if len(D) <= 6:
        return matched
    gram = S._gram(len(D), degree, False, 3, 3, knots)
    free = slice(3, -3)
    rhs = gram[free] @ D.reshape(len(D), -1)
    D[free] -= np.linalg.solve(gram[free, free].toarray(), rhs).reshape(D[free].shape)
    if source.weights is not None:
        delta /= source.weights[:, :, None]
    return source.with_poles(source.poles + delta)


def _check_crease(snapped, edge, neighbour, other_edge):
    before = edit._measure_pair(snapped, edge, neighbour, other_edge)
    if before["G1"] > inspect.signature(classa.check).parameters["crease_deg"].default:
        raise ValueError("cannot reblend a design crease")


def _verify(snapped, edge, result, other_edge):
    # An incidental second sewn edge cannot certify the requested one.
    # Project both ways to catch partial overlaps and unmatched endpoints.
    for a, sa, b, sb in ((result, other_edge, snapped, edge), (snapped, edge, result, other_edge)):
        gap = edit._measure_ref(a, sa, edit._SurfRef(b, sb))
        if not edit._within(gap, 2, edit.default_tolerances()) or gap["alpha_min"] <= 0:
            raise ValueError("requested edges do not form a full G2 join")
    join = edit._occt(snapped, result)
    if not join or not edit._within(join, 2, edit.default_tolerances()):
        raise ValueError("sewn surfaces did not pass G2")
    return join


def reblend(snapped, neighbour, edge="u1", other_edge="u0", *, tolerance=.5):
    """Return a G2 neighbour, leaving the primitive and opposite jet fixed.

    The named edges must represent the same smooth join. The transverse
    side edges are free, so only use this for a strip with open ends.
    Reject design creases, failed joins, sampled folds and pole movements
    exceeding tolerance in model units. Inspect all edits after sewing.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a positive finite movement tolerance")
    edit._check_side(snapped, edge)
    edit._check_side(neighbour, other_edge)
    _check_crease(snapped, edge, neighbour, other_edge)
    axis, end = other_edge
    opposite = axis + str(1 - int(end))
    original = neighbour
    if original._axis(axis)[1] < 5:
        geom = original.geom.Copy()
        geom.IncreaseDegree(5 if axis == 'u' else original.udeg, 5 if axis == 'v' else original.vdeg)
        original = S.Surface.from_geom(geom)
    match = edit.match(original, other_edge, snapped, edge, continuity="G2",
                       hold={opposite: "G2"}, verify=False)
    if not match["ok"]:
        raise ValueError("cannot match snapped edge to G2")
    for _ in range(match["refined"]):
        original = edit.refine(original, edit._along(other_edge))
    result = _extend(original, match["surface"], axis)
    # Identical normalized positive basis functions make each displacement
    # a convex combination of the pole displacements, including between samples.
    bound = float(np.linalg.norm(result.poles - original.poles, axis=2).max())
    if not bound <= tolerance:
        raise ValueError(f"neighbour movement bound {bound:g} exceeds tolerance {tolerance:g}")
    u, v = (edit._span_grid(result.breaks(d), 2 * result._axis(d)[1]) for d in "uv")

    def normal(s):
        return np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1))

    if not np.all((normal(original) * normal(result)).sum(axis=2) > 0) or S._opened_seams(original, result):
        raise ValueError("reblend folds or opens the neighbour")
    join = _verify(snapped, edge, result, other_edge)
    result.fit = dict(edge=other_edge, held=opposite, movementBound=bound, join=join)
    return result


def plane_support(cage, seed, tolerance):
    """Project near-plane controls of a fitted cage onto a measured plane.

    `seed` selects a planar region of the control cage by vertex indices.
    Include its connected in-band neighbours, leaving all other controls
    untouched. Catmull-Clark masks are affine, so a patch supported entirely
    by projected controls is planar. Mixed masks blend back into the body.
    Keep marked creases fixed. Return (cage, plane) or None for a rejected
    proposal. Tested on a closed remote and a box with a raised top.
    The displacement bound applies to cage controls, hence to their convex
    combinations. Recheck extraordinary caps and the exported surface.
    """
    from . import families, subd

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a positive finite tolerance")
    mask = np.zeros(len(cage.V), bool)
    mask[seed] = True
    points = cage.V[mask]
    if points.ndim != 2 or len(points) < 3 or np.linalg.matrix_rank(points - points.mean(0)) < 2:
        raise ValueError("expected a noncollinear region")
    plane = families.fit_plane(points)
    projected = plane.closest(cage.V)
    within = np.linalg.norm(projected - cage.V, axis=1) <= tolerance
    within[cage.sharp.ravel()] = False
    if not within[mask].all():
        return None
    edges = cage.E[~cage.crease]
    while True:
        old = mask.sum()
        reached = edges[mask[edges].any(axis=1)].ravel()
        mask[reached] = within[reached]
        if mask.sum() == old:
            break
    # Seeding on the upper envelope biases the plane outwards. Refit
    # symmetrically on the connected support, subject to the same bound.
    plane = families.fit_plane(cage.V[mask])
    projected = plane.closest(cage.V)
    if not np.all(np.linalg.norm(projected[mask] - cage.V[mask], axis=1) <= tolerance):
        return None
    vertices = cage.V.copy()
    vertices[mask] = projected[mask]

    # A nearby return surface can be in band too. Reject a collapsed
    # or inverted corner anywhere in the edited control quads.
    edited = cage.Q[mask[cage.Q].any(axis=1)]

    def normals(V):
        q = V[edited]
        return np.cross(np.roll(q, -1, axis=1) - q, np.roll(q, 1, axis=1) - q)

    after = normals(vertices)
    # A tilted plane can preserve every local corner dot product while
    # projecting both sides of a thin solid onto each other. Fully
    # projected quads must also agree on the side of the plane they face.
    # Use the oriented area of the whole control quad for this test.
    # A concave cage can have opposing corners even before the edit.
    facing = after[mask[edited].all(axis=1)].mean(axis=1) @ plane.p["n"]
    if not facing.size or not (np.all(facing > 0) or np.all(facing < 0)):
        return None
    if not np.all(np.sum(normals(cage.V) * after, axis=-1) > 0):
        return None
    return subd.Cage(vertices, cage.Q, sharp=cage.sharp), plane


def _align(s, side, ref, geom, tol):
    """Project directly when the edge has a known continuation. Otherwise
    solve the normal and curvature constraints on the fixed CAD face."""
    from OCP.BRepTools import BRepTools
    from OCP.Geom import Geom_Plane, Geom_SurfaceOfLinearExtrusion
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.Precision import Precision

    poles = s.poles.copy()
    P = edit._fwd(poles, side)
    ends = ref.d([0., 1.])[0]
    reverse = np.dot(ends[1] - ends[0], P[0, -1] - P[0, 0]) < 0
    if reverse:
        ends = ends[::-1]

    if isinstance(geom, Geom_Plane) and ref.cu.GetType() == GeomAbs_Line:
        # Three coplanar rows give zero normal curvature across the
        # entire seam, including for arbitrary positive rational weights.
        a, b = ends
        normal = np.array(geom.Axis().Direction().Coord())
        P[:3] -= ((P[:3] - a) @ normal)[..., None] * normal
        t = (P[0] - a) @ (b - a) / np.sum((b - a)**2)
        t[0], t[-1] = 0., 1.
        if np.all(np.diff(t) > 0):
            P[0] = a + t[:, None] * (b - a)
            return s.with_poles(poles)
    if isinstance(geom, Geom_SurfaceOfLinearExtrusion) and s.weights is None:
        _, _, lo, hi = BRepTools.UVBounds_s(ref.face, ref.edge)
        if hi - lo <= Precision.Confusion_s():
            # Along a profile rim, continue each pole along a generator.
            # The curve may not fit this basis. Check it after the solve.
            axis = edit._along(side)
            t = s.greville(axis)
            P[0] = np.linalg.solve(s._basis(axis, t, 0), ref.d(1 - t if reverse else t)[0])
            d = np.array(geom.Direction().Coord())
            P[1:3] = P[0] + ((P[1:3] - P[0]) @ d)[..., None] * d
            return s.with_poles(poles)
    # Stay in this basis so the pole differences bound the displacement.
    far = side[0] + str(1 - int(side[1]))
    return edit.match(s, side, ref.face, ref.edge, "G2", tol=tol, hold={far: "G2"},
                   max_poles=P.shape[1], verify=False)["surface"]


def reblend_fixed(anchor, strips, *, max_move, tol=None, samples=64):
    """Join independent strips to an exact OpenCascade face, leaving it fixed.

    Each entry of strips is (edge of anchor, Surface, side name). For example,
    use (edge, patch, "v0") when the patch starts at the edge. Only the first
    three pole rows may move. Each strip needs at least six rows across the
    join, keeping the opposite boundary through second order. Refine first
    if necessary. Use full edges on a convex UV rectangle, with free ends
    and no other joins. No trimming or corner reconstruction is performed.

    max_move is a displacement budget in mm for each strip, separate from
    source-fit error. tol has the keys of surfaceedit.default_tolerances().
    Returns {ok, shape, surfaces, report}. A failed geometric check returns
    no proposed geometry. The report includes the reason, each seam's G0,
    G1 and G2 before and after, pole bounds and the sewn-edge measurements.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepTools import BRepTools
    from .stepedit import _trim_reason
    from OCP.Geom import (Geom_Plane, Geom_SphericalSurface, Geom_CylindricalSurface,
                          Geom_ConicalSurface, Geom_ToroidalSurface, Geom_SurfaceOfLinearExtrusion)

    geom = BRep_Tool.Surface_s(anchor)
    if not isinstance(geom, (Geom_Plane, Geom_SphericalSurface, Geom_CylindricalSurface,
                             Geom_ConicalSurface, Geom_ToroidalSurface, Geom_SurfaceOfLinearExtrusion)):
        raise ValueError("anchor must be a plane, sphere, cylinder, cone, torus or linear extrusion")
    if _trim_reason(anchor, BRepTools.UVBounds_s(anchor)):
        raise ValueError("need a full UV rectangle on the analytic face")
    strips = list(strips)
    tol = edit._tol(tol)
    if not strips or not np.isfinite(max_move) or max_move < 0 or samples < 2:
        raise ValueError("need strips, a nonnegative finite motion budget and at least two samples")
    if any(not np.isfinite(v) or v <= 0 for v in tol.values()):
        raise ValueError("join tolerances must be finite and positive")
    report = dict(primitive=geom.DynamicType().Name(), maxMove=float(max_move), tol=tol, strips=[])

    def reject(reason):
        report["reason"] = reason
        return dict(ok=False, shape=None, surfaces=[], report=report)

    rims = S.boundary_edges(anchor)
    surfaces = []
    for edge, s, side in strips:
        edit._check_side(s, side)
        if not any(e.IsSame(edge) for e in rims) or BRep_Tool.IsClosed_s(edge) or BRep_Tool.Degenerated_s(edge):
            raise ValueError("each strip needs its own open edge of the anchor")
        rims = [e for e in rims if not e.IsSame(edge)]
        if edit._fwd(s.poles, side).shape[0] < 6:
            raise ValueError("need six pole rows across the join to preserve the opposite side")
        ref = edit._FaceRef(anchor, edge)
        new = _align(s, side, ref, geom, tol)
        before = edit._measure_ref(s, side, ref, samples)
        after = edit._measure_ref(new, side, ref, samples)
        # A strip can lie along a subarc with perfect continuity and
        # still leave part of the requested edge uncovered.
        ends = ref.d([0., 1.])[0]
        corners = edit._fwd(new.poles, side)[0, [0, -1]]
        after["endpointGap"] = min(float(np.linalg.norm(corners - p, axis=1).max())
                                   for p in (ends, ends[::-1]))
        moved = edit._moved(s, new)
        report["strips"].append(dict(side=side, before=before, after=after, moved=moved))
        if moved["max_pole"] is None or moved["max_pole"] > max_move:
            return reject("pole displacement exceeds the supplied motion budget")
        if after["endpointGap"] > tol["g0"]:
            return reject("strip does not cover both endpoints of the requested edge")
        if not edit._within(after, 2, tol) or after["alpha_min"] <= 0 or S._opened_seams(s, new):
            return reject("missing G2, reversed cross slope or opened patch seam")
        try:
            edit._check_c3_orientation(s, new, len(surfaces))
        except ValueError:
            return reject("strip reversed or collapsed a tangent frame")
        surfaces.append(new)

    shape = S.sew([anchor, *surfaces], tol=tol["g0"])
    if shape.IsNull() or not BRepCheck_Analyzer(shape).IsValid():
        return reject("invalid sewn shape")
    faces, joins, free = classa._topology(shape)
    exact = [i for i, f in enumerate(faces) if BRep_Tool.Surface_s(f) == geom]
    # Each join consumes exactly two free edges. A partial match or an
    # accidental join between ends must not pass as a successful blend.
    if (len(exact) != 1 or len(faces) != len(strips) + 1 or len(joins) != len(strips)
            or free != len(rims) + 3 * len(strips)
            or {i for *_, pair in joins if exact[0] in pair for i in pair} != set(range(len(faces)))):
        return reject("sewing did not preserve the anchor and every requested whole-edge join")
    rows, _ = classa.edge_metrics(shape, samples)
    report.update(openEdges=free, sewn=[{k: r[k] for k in ("edge", "faces", "G0", "G1", "G2",
                                                         "G3", "stripeKink", "combKink")} for r in rows])
    if not all(edit._within(r, 2, tol) for r in rows):
        return reject("a sewn join misses G2")
    return dict(ok=True, shape=shape, surfaces=surfaces, report=report)
