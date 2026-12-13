"""One orthographic silhouette to a smooth product envelope.

The visible XZ contour is measured. Elliptical XY sections and the supplied
depth are design assumptions. Check against straight and bowed ellipses
and measure both sides against the meridians of the STEP read back.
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


def _meridians(curve):
    """Both XZ boundaries, from bottom to top, including any lateral shift."""
    from scipy.interpolate import BSpline

    r, z = curve.c[:, :2].T
    centre = curve.c[:, 2] if curve.c.shape[1] == 3 else 0
    return tuple(BSpline(curve.t, np.column_stack([centre + sign * r, z]), curve.k) for sign in (1, -1))


def _profiles(points, length, *, shifted=False):
    """A sine series gives the radius, starting with an ellipse. A cosine
    series can move the centre while keeping its pole derivatives zero."""
    from scipy.interpolate import make_interp_spline
    from .sparsecage import span_turn_limit
    from .turned import _fair

    x, z = points.T
    theta = np.arccos(np.clip(1 - 2 * z / length, -1, 1))
    if shifted:
        # Follow the two paths between poles. Both can lie on the same
        # side of the PCA axis. A signed angle gives opposite radii.
        lo, hi = sorted((z.argmin(), z.argmax()))
        theta[lo:hi] *= -1
        if np.dot(x, np.sin(theta)) < 0:
            theta *= -1
        # Minimise the displacement normal to the traced contour. Near a
        # horizontal tangent even a large X residual may be subpixel.
        tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        weight = tangent[:, 1] / np.linalg.norm(tangent, axis=1)
    spans = 2 ** int(np.ceil(np.log2(np.pi / span_turn_limit())))
    # On a miss allow two more subdivisions for narrower shoulders.
    # Keep at least two spans per half-wave and check both curvature combs.
    limit = min(2 * spans, (len(points) - 1) // 2) if shifted else spans // 2
    for k in range(1, limit + 1):
        if 2 * k > spans:
            spans *= 2
        t = np.linspace(0, np.pi, spans + 1)
        modes = np.arange(1, k + 1)
        basis = np.sin(np.outer(theta, modes))
        if shifted:
            offsets = np.arange(k + 1)
            design = np.column_stack([basis, np.cos(np.outer(theta, offsets))])
            fit, _, rank, _ = np.linalg.lstsq(weight[:, None] * design, weight * x, rcond=None)
            if rank < design.shape[1]:
                continue
            coeff = fit[:k]
        else:
            coeff = np.linalg.lstsq(basis, np.abs(x), rcond=None)[0]
        radii = np.sin(np.outer(t, modes)) @ coeff
        radii[[0, -1]] = 0
        heights = length * (1 - np.cos(t)) / 2
        slopes = np.cos(np.outer(t[[0, -1]], modes)) @ (modes * coeff)
        columns = [radii, heights]
        if shifted:
            columns.append(np.cos(np.outer(t, offsets)) @ fit[k:])
        ends = tuple([(1, [s * np.pi] + [0] * (len(columns) - 1))] for s in slopes)
        curve = make_interp_spline(t / np.pi, np.column_stack(columns), bc_type=ends)
        # The control hull guarantees positive interior radius and monotone z.
        if np.any(curve.c[1:-1, 0] <= 0) or np.any(np.diff(curve.c[1:-1, 1]) <= 0):
            continue
        if shifted:
            if all(_fair(side, [], len(points)) for side in _meridians(curve)):
                yield curve, None
        elif _fair(curve, [], len(points)):
            yield curve, np.sqrt(np.mean((basis @ coeff - np.abs(x)) ** 2))


def _profile(points, length, tolerance):
    """Stop at the simplest fair symmetric fit inside the picture's uncertainty."""
    best, error = None, np.inf
    for curve, rms in _profiles(points, length):
        if rms < error:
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
    from OCP.Precision import Precision

    sides = {}
    for face in model.faces:
        surface = BRep_Tool.Surface_s(face)
        u0, u1, v0, v1 = surface.Bounds()
        for u in (u0, u1):
            p = surface.Value(u, (v0 + v1) / 2)
            if abs(p.Y()) > Precision.Confusion_s():
                continue
            if all(abs(p.X() - x) > Precision.Confusion_s() for x in sides):
                edge = surface.UIso(u)
                points = np.array([edge.Value(float(v)).Coord() for v in np.linspace(v0, v1, n)])
                if points[0, 2] > points[-1, 2]:
                    points = points[::-1]
                sides[p.X()] = points[:, [0, 2]]
    if len(sides) != 2:
        raise ValueError("STEP is missing an outline meridian")
    return np.vstack([sides[max(sides)], sides[min(sides)][::-1]])


def _improves(trial, original):
    return (trial["p99Px"] < original["p99Px"] and trial["rmsPx"] < original["rmsPx"]
            and trial["maxPx"] <= original["maxPx"])


def _candidates(points, length, tolerance, measure):
    """Rank inexpensive XZ projections before sewing or exporting a solid.
    A symmetric fit inside the uncertainty needs no extra freedom."""
    t = np.linspace(0, 1, len(points))

    def project(curve):
        right, left = _meridians(curve)
        return measure(np.vstack([right(t), left(t[::-1])]))

    original = _profile(points, length, tolerance)
    baseline = project(original)
    if not baseline["pass"]:
        trials = []
        for curve, _ in _profiles(points, length, shifted=True):
            score = project(curve)
            if _improves(score, baseline):
                if score["pass"]:
                    # Try the simplest passing order first. If STEP or
                    # dense grading vetoes it, resume at the next order.
                    yield curve, baseline
                else:
                    trials.append((score["p99Px"], curve))
        for _, curve in sorted(trials, key=lambda pair: pair[0]):
            yield curve, baseline
    yield original, None


def _solid(curve, depth, out):
    """Scale depth by the widest section. On a bowed body the full
    projected width can be larger, with extrema at different heights."""
    from scipy.interpolate import BSpline, PPoly
    from .step import write_step
    from .stepedit import Model
    from .turnedstep import revolve

    def peak(controls):
        f = BSpline(curve.t, controls, curve.k)
        roots = PPoly.from_spline(f).derivative().roots(extrapolate=False)
        return float(f(np.r_[0, roots[np.isfinite(roots)], 1]).max())

    r = curve.c[:, 0]
    diameter = 2 * peak(r)
    width = diameter
    if curve.c.shape[1] == 3:
        centre = curve.c[:, 2]
        width = peak(r + centre) + peak(r - centre)
    shape, _, free, valid = revolve(curve, np.zeros(3), [0, 0, 1], depth_scale=depth / diameter)
    if free or not valid:
        raise ValueError("could not form a closed solid from the outline")
    written = write_step(shape, str(out), verify=True, decimals=None, keep_readback=True)
    back = Model(written["readBackShape"]) if "readBackShape" in written else Model.read(str(out))
    valid = bool(written["readBackValid"] and back.solids == 1 and not back.open)
    return back, valid, width


def outline_step(image, out, *, length, depth, outline=None):
    """Fit a single product body. Length along the image's dominant axis
    and maximum depth in mm must be supplied. An ordered pixel trace
    overrides segmentation. Projection maps [X, Z, 1] to [u, v] pixels."""
    from scipy.spatial import cKDTree
    from .resurface import SHAPE_SAMPLES
    from .sparsecage import _resample
    from .turned import grade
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
    tree = cKDTree(pixels)

    def measure(xz):
        projected = xz @ projection[:, :2].T + base
        fitted = _resample(projected, n + 1)[:-1]
        distances = np.r_[tree.query(fitted)[0], cKDTree(fitted).query(pixels)[0]]
        rms = float(np.sqrt(np.mean(distances ** 2)))
        p99, worst = map(float, np.percentile(distances, [99, 100]))
        metrics = dict(rmsPx=rms, p99Px=p99, maxPx=worst, rmsMm=rms * scale,
                       p99Mm=p99 * scale, maxMm=worst * scale, limitPx=UNCERT_PX)
        metrics["pass"] = bool(p99 <= UNCERT_PX)
        return metrics

    points = (pixels - base) @ basis * scale
    for curve, baseline in _candidates(points, length, UNCERT_PX * scale, measure):
        try:
            back, valid, width = _solid(curve, depth, out)
            metrics = measure(_read_outline(back, n))
            quality = grade(back.shape, "A")
        except (ValueError, RuntimeError):
            if baseline is None:
                raise
            continue
        shifted = baseline is not None
        if shifted and not (valid and quality["pass"] and _improves(metrics, baseline)):
            continue
        layout = "variable centreline" if shifted else "symmetric outline"
        return dict(step=str(out), valid=valid, freeEdges=back.open, faces=len(back.faces), quality=quality,
                    projection=projection.tolist(), outline=metrics, mmPerPixel=float(scale),
                    lengthMm=length, widthMm=width, depthMm=depth, shiftedCenterline=shifted,
                    assumption=f"Orthographic view, {layout}, elliptical sections. Depth is supplied.")
