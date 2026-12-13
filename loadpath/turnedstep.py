"""Turn a simple clamped cubic meridian into exact rational NURBS quadrants.

The profile runs from pole to pole, positive in radius inside, and meets
the axis normally at each end. Ring breaks preserve the original cubic.
"""
import numpy as np


def _knots(t):
    from OCP.OCP.collections import Array1_double, Array1_int

    values, counts = np.unique(t, return_counts=True)
    knots, mult = Array1_double(1, len(values)), Array1_int(1, len(values))
    for i, (x, n) in enumerate(zip(values, counts), 1):
        knots.SetValue(i, float(x))
        mult.SetValue(i, int(n))
    return knots, mult


def simple(profile):
    """A valid sewn solid can still come from a crossing meridian.
    Check intersections of the actual spline, including retraced arcs."""
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.Geom2dAdaptor import Geom2dAdaptor_Curve
    from OCP.Geom2dInt import Geom2dInt_GInter
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.Precision import Precision
    from OCP.gp import gp_Pnt2d

    poles = Array1_gp_Pnt2d(1, len(profile.c))
    for i, (r, h) in enumerate(profile.c, 1):
        poles.SetValue(i, gp_Pnt2d(r, h))
    curve = Geom2d_BSplineCurve(poles, *_knots(profile.t), profile.k)
    eps = Precision.Confusion_s()
    hits = Geom2dInt_GInter(Geom2dAdaptor_Curve(curve), eps, eps)
    return hits.IsDone() and not hits.NbPoints() and not hits.NbSegments()


def _bands(profile, breaks):
    """Insert each ring to multiplicity three. The adjacent clamped
    curves share a pole and retain the profile's original derivatives."""
    from scipy.interpolate import insert

    low, high = profile.t[3], profile.t[-4]
    if low != profile.t[0] or high != profile.t[-1]:
        raise ValueError("expected a clamped meridian")
    cuts = sorted(set(breaks))
    for u in cuts:
        if not low < u < high:
            raise ValueError("each break must be inside the meridian")
        copies = np.count_nonzero(profile.t == u)
        if copies < 3:
            profile = insert(u, profile, 3 - copies)
    for a, b in zip([low, *cuts], [*cuts, high]):
        i = profile.t.searchsorted(a, side="right") - 4
        j = profile.t.searchsorted(b)
        yield profile.c[i:j], np.r_[[a] * 4, profile.t[i + 4:j], [b] * 4]


def revolve(profile, origin, axis, breaks=(), *, depth_scale=1.0):
    """Clamped (radius, height) BSpline in mm about an axis through origin
    -> (outward solid, face count, free edge count, valid). Four quadrants
    keep each non-degenerate join between two distinct, inspectable faces.
    depth_scale stretches the local Y axis, giving exact elliptical sections.
    An optional third coordinate displaces their centres along local X.
    It shares the meridian's knots and must have zero slope at the poles."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Geom import Geom_BSplineSurface
    from OCP.OCP.collections import Array2_double, Array2_gp_Pnt
    from OCP.Precision import Precision
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .brep import _forward, _frame
    from .step import _pnt
    from .subd import SEW

    if profile.k != 3 or profile.c.shape[1:] not in ((2,), (3,)):
        raise ValueError("expected a cubic (radius, height[, offset]) meridian")
    origin, axis = np.asarray(origin, float), np.asarray(axis, float)
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length == 0:
        raise ValueError("invalid revolution axis")
    z = axis / length
    x, y = _frame(z)
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("expected positive depth scale")
    y = y * depth_scale
    ku, mu = _knots([0, 0, 0, 1, 1, 1])
    sw = BRepBuilderAPI_Sewing(SEW)
    faces = 0
    for controls, t in _bands(profile, breaks):
        kv, mv = _knots(t)
        centres = origin + controls[:, 1:2] * z
        if controls.shape[1] == 3:
            centres += controls[:, 2:3] * x
        poles = Array2_gp_Pnt(1, 3, 1, len(controls))
        weights = Array2_double(1, 3, 1, len(controls))
        # A quadratic quarter circle. The middle pole is at the tangent
        # intersection with weight cos(45 degrees). Each parallel has the
        # same weights so the meridian is the original cubic.
        for first, last in ((x, y), (y, -x), (-x, -y), (-y, x)):
            for i, radial in enumerate((first, first + last, last), 1):
                for j, point in enumerate(centres + controls[:, :1] * radial, 1):
                    poles.SetValue(i, j, _pnt(point))
                    weights.SetValue(i, j, np.sqrt(0.5) if i == 2 else 1.0)
            surface = Geom_BSplineSurface(poles, weights, ku, kv, mu, mv, 2, 3)
            sw.Add(BRepBuilderAPI_MakeFace(surface, Precision.Confusion_s()).Face())
            faces += 1
    sw.Perform()
    free = int(sw.NbFreeEdges())
    ex = TopExp_Explorer(sw.SewedShape(), TopAbs_SHELL)
    if not ex.More():
        raise RuntimeError("revolution did not sew into a shell")
    shell = TopoDS.Shell(ex.Current())
    ex.Next()
    if ex.More():
        raise RuntimeError("revolution produced more than one shell")
    solid = _forward(BRepBuilderAPI_MakeSolid(shell).Solid())
    return solid, faces, free, bool(BRepCheck_Analyzer(solid).IsValid())
