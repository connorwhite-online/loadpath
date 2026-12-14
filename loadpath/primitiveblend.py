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
