"""One orthographic silhouette to a smooth, symmetric product envelope.

The visible XZ contour is measured. Elliptical XY sections and the supplied
depth are design assumptions. Check against projected ellipses and measure
both sides of each input against the meridians of the STEP read back.
Requires the surface and render extras.
"""
import numpy as np


def _contour(image, outline):
    from shapely.geometry import Polygon
    from skimage.measure import find_contours
    from .viewlines import segment_image

    if outline is None:
        mask = segment_image(image)
        if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
            raise ValueError("expected one complete silhouette with background on all sides")
        loops = find_contours(mask, 0.5)
        if len(loops) != 1:
            raise ValueError("expected a single outline without holes or separate parts")
        xy = loops[0][:, ::-1]
    else:
        xy = np.asarray(outline, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
            raise ValueError("outline must contain finite (u, v) pixel coordinates")
    polygon = Polygon(xy)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("expected a simple, non-crossing outline with positive area")
    return np.asarray(polygon.exterior.coords)


def _profile(points, length, tolerance):
    """Fit both sides with the same radius. In a half turn from pole to
    pole, z varies as 1 - cos(theta). A sine series then starts with an
    ellipse, adds taper and shoulders, and stays smooth at the poles.
    Stop at the simplest fair fit inside the picture's uncertainty."""
    from scipy.interpolate import make_interp_spline
    from .sparsecage import span_turn_limit
    from .turned import _fair

    r, z = points.T
    theta = np.arccos(np.clip(1 - 2 * z / length, -1, 1))
    spans = 2 ** int(np.ceil(np.log2(np.pi / span_turn_limit())))
    t = np.linspace(0, np.pi, spans + 1)
    best, error = None, np.inf
    # Resolve each half-wave with at least two spans, below the sampling limit.
    for k in range(1, spans // 2 + 1):
        modes = np.arange(1, k + 1)
        basis = np.sin(np.outer(theta, modes))
        coeff = np.linalg.lstsq(basis, np.abs(r), rcond=None)[0]
        radii = np.sin(np.outer(t, modes)) @ coeff
        radii[[0, -1]] = 0
        heights = length * (1 - np.cos(t)) / 2
        slopes = np.cos(np.outer(t[[0, -1]], modes)) @ (modes * coeff)
        ends = ([(1, [slopes[0] * np.pi, 0])], [(1, [slopes[1] * np.pi, 0])])
        curve = make_interp_spline(t / np.pi, np.column_stack([radii, heights]), bc_type=ends)
        # The control hull guarantees positive interior radius and monotone z.
        if np.any(curve.c[1:-1, 0] <= 0) or np.any(np.diff(curve.c[1:-1, 1]) <= 0):
            continue
        rms = np.sqrt(np.mean((basis @ coeff - np.abs(r)) ** 2))
        if rms < error and _fair(curve, [], len(points)):
            best, error = curve, rms
            if rms <= tolerance:
                break
    if best is None:
        raise ValueError("could not fit a simple fair meridian")
    return best


def _read_outline(model, n):
    """The visible contours of the four quadrants are their two
    shared meridians in the XZ plane. Use the STEP's own spline edges."""
    from OCP.BRep import BRep_Tool

    sides = {}
    for face in model.faces:
        surface = BRep_Tool.Surface_s(face)
        u0, u1, v0, v1 = surface.Bounds()
        for u in (u0, u1):
            p = surface.Value(u, (v0 + v1) / 2)
            if abs(p.X()) <= abs(p.Y()):
                continue
            side = np.sign(p.X())
            if side not in sides:
                edge = surface.UIso(u)
                points = np.array([edge.Value(float(v)).Coord() for v in np.linspace(v0, v1, n)])
                if points[0, 2] > points[-1, 2]:
                    points = points[::-1]
                sides[side] = points[:, [0, 2]]
    if len(sides) != 2:
        raise ValueError("STEP is missing an outline meridian")
    return np.vstack([sides[1], sides[-1][::-1]])


def outline_step(image, out, *, length, depth, outline=None):
    """Fit a single product body. Length along the image's dominant axis
    and maximum depth in mm must be supplied. An ordered pixel trace
    overrides segmentation. Projection maps [X, Z, 1] to [u, v] pixels."""
    from scipy.interpolate import BSpline, PPoly
    from scipy.spatial import cKDTree
    from .resurface import SHAPE_SAMPLES
    from .sparsecage import _resample
    from .step import write_step
    from .stepedit import Model
    from .turned import grade
    from .turnedstep import revolve
    from .viewlines import UNCERT_PX

    length, depth = float(length), float(depth)
    if not np.isfinite([length, depth]).all() or min(length, depth) <= 0:
        raise ValueError("length and depth must be positive finite dimensions in mm")
    loop = _contour(image, outline)
    # Equal arclength weights keep the PCA independent of trace point density.
    perimeter = np.linalg.norm(np.diff(loop, axis=0), axis=1).sum()
    if perimeter < 2 * UNCERT_PX or not np.isfinite(perimeter):
        raise ValueError("outline is smaller than the marking uncertainty")
    # A half-pixel sample spacing, capped at the mesh shape gate's budget.
    n = int(min(SHAPE_SAMPLES, np.ceil(2 * perimeter)))
    pixels = _resample(loop, n + 1)[:-1]
    values, basis = np.linalg.eigh(np.cov(pixels.T))
    if values[0] <= 0:
        raise ValueError("outline has no measurable width")
    # Orient +Z toward the top of the image for portrait objects, right
    # for landscape. Keep a rotation between model and image (v down).
    axis = basis[:, 1]
    if (axis[0] if abs(axis[0]) > abs(axis[1]) else -axis[1]) < 0:
        axis = -axis
    basis = np.column_stack([[-axis[1], axis[0]], axis])
    centre = pixels.mean(axis=0)
    axial = (loop - centre) @ basis[:, 1]
    base = centre + axial.min() * basis[:, 1]
    if np.ptp(axial) <= UNCERT_PX:
        raise ValueError("outline is smaller than the marking uncertainty")
    scale = length / np.ptp(axial)
    projection = np.column_stack([basis / scale, base])
    curve = _profile((pixels - base) @ basis * scale, length, UNCERT_PX * scale)
    radius = BSpline(curve.t, curve.c[:, 0], curve.k)
    peaks = PPoly.from_spline(radius).derivative().roots(extrapolate=False)
    width = 2 * float(radius(peaks[np.isfinite(peaks)]).max())
    shape, _, free, valid = revolve(curve, np.zeros(3), [0, 0, 1], depth_scale=depth / width)
    if free or not valid:
        raise ValueError("could not form a closed solid from the outline")
    written = write_step(shape, str(out), verify=True, decimals=None)
    back = Model.read(str(out))
    valid = bool(written["readBackValid"] and back.solids == 1 and not back.open)
    quality = grade(back.shape, "A")
    projected = _read_outline(back, n) @ projection[:, :2].T + base
    fitted = _resample(projected, n + 1)[:-1]
    distances = np.r_[cKDTree(pixels).query(fitted)[0], cKDTree(fitted).query(pixels)[0]]
    rms = float(np.sqrt(np.mean(distances ** 2)))
    p99, worst = map(float, np.percentile(distances, [99, 100]))
    metrics = dict(rmsPx=rms, p99Px=p99, maxPx=worst, rmsMm=rms * scale,
                   p99Mm=p99 * scale, maxMm=worst * scale, limitPx=UNCERT_PX)
    metrics["pass"] = bool(p99 <= UNCERT_PX)
    return dict(step=str(out), valid=valid, freeEdges=back.open, faces=len(back.faces), quality=quality,
                projection=projection.tolist(), outline=metrics, mmPerPixel=float(scale),
                lengthMm=length, widthMm=width, depthMm=depth,
                assumption="Orthographic view, symmetric outline, elliptical sections. Depth is supplied.")
