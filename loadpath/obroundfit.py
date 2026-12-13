"""G3-ended stadium profiles for chamfered tabs on a planar deck.

A straight line joined to a semicircle is only tangent. Ease its curvature
in from zero over the end of each rail. The same unit curve on both levels
keeps the ruled chamfer smooth at those joins too. Checked on a sampled
obround and a rounded enclosure's raised tabs after STEP readback.
"""
import numpy as np

from . import surfacing as S


def _quarter():
    # Unit quarter from (0,-1) to (1,0). Four collinear poles give zero
    # curvature and curvature slope at the rail. At the tip x'=x'''=y''=0
    # so the reflected half has the same jet. Remaining coordinates are a
    # least squares radial fit (301 uniform parameter samples, first two
    # handles at .08 and .16 for nonvanishing end speed).
    d, e = .96878394, .16357289
    return np.array([[0., -1.], [.08, -1.], [.16, -1.], [.8, -1.],
                     [3*d-2, -.48503748], [d, -2*e], [1., -e], [1., 0.]])


def _profile(points, tolerance):
    xy = np.asarray(points, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4 or not np.isfinite(xy).all():
        return None
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    centre = (lo + hi) * .5
    half = (hi - lo) * .5
    axis = int(half.argmax())
    r = half[1-axis]
    h = half[axis] - r
    if min(r, h) <= tolerance:
        return None
    # Test chords too. Vertices alone would accept a rectangle with
    # corners at the tangent points, missing both rounded ends.
    trial = np.vstack((xy, .5 * (xy + np.roll(xy, 1, axis=0))))
    q = np.abs(trial - centre)
    q[:, axis] = np.maximum(q[:, axis] - h, 0.)
    # Unit radial error < .0015, checked independently in the tests.
    if np.max(np.abs(np.linalg.norm(q, axis=1) - r)) + .0015*r > tolerance:
        return None
    end = _quarter() * r + [h, 0.]
    rail = np.array([[-h, -r], [h, -r]])
    first = [rail, end, end[::-1] * [1., -1.]]
    loop = first + [-a for a in first]
    if axis:
        loop = [a[:, ::-1] * [-1., 1.] for a in loop]
    return axis, [a + centre for a in loop]


def _wire(curves):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    return S.wire_of([BRepBuilderAPI_MakeEdge(S._curve(c, len(c)-1)).Edge() for c in curves])


def cap_faces(base_xy, top_xy, z0, z1, z2, tolerance):
    """CCW deck wire and outward side, chamfer and lid faces, or None.

    Inputs are two ordered axis-aligned loops in the same local frame.
    The chamfer must retreat on all four sides. The deck owns the hole.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    if not z0 < z1 < z2 or tolerance <= 0:
        return None
    base, top = (_profile(p, tolerance) for p in (base_xy, top_xy))
    if base is None or top is None or base[0] != top[0]:
        return None
    if not (np.all(np.min(top_xy, axis=0) > np.min(base_xy, axis=0)) and
            np.all(np.max(top_xy, axis=0) < np.max(base_xy, axis=0))):
        return None

    def at(profile, z):
        return [np.column_stack((c, np.full(len(c), z))) for c in profile[1]]

    bottom, shoulder, lid = at(base, z0), at(base, z1), at(top, z2)
    sides = [S.Surface(np.stack((a, b), axis=1), len(a)-1, 1).face()
             for lo, hi in ((bottom, shoulder), (shoulder, lid)) for a, b in zip(lo, hi)]
    sides.append(BRepBuilderAPI_MakeFace(_wire(lid), True).Face())
    return _wire(bottom), sides
