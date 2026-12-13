"""A direct meridian fit for smooth parts with a measured rotation axis.

The same cuts as turned.py, taken on the mesh before laying a cage. A
generator's lumps change the length of the cuts, so align them by closest
point after the first arclength average. A straight span within the noise
can then be fitted as a plane or cylinder, with a C2 join to the blend.
Designed for the generated bottle bench. Assumes one smooth, two-pole
section, no marked edges, and an independent gate on the original upload.
"""
import numpy as np


def _mean_section(paths, tolerance):
    """A local closest point update removes tangential drift of the cuts.
    Keep both poles on the axis and the samples at equal arclength."""
    from .families import _poly_closest
    from .sparsecage import _resample

    n = max(4, max(map(len, paths)))
    mean = np.mean([_resample(p, n) for p in paths], axis=0)
    # Stop at the chord budget used for the STEP inspection, or when
    # another projection ceases to reduce the motion.
    previous = np.inf
    # Limit the projection rounds to those needed by a linearly
    # converging update halving a whole-section error each time.
    chord = tolerance / 10
    rounds = max(1, int(np.ceil(np.log2(1 + np.ptp(mean, axis=0).max() / chord))))
    for _ in range(rounds):
        updated = np.mean([_poly_closest(p, mean) for p in paths], axis=0)
        updated[[0, -1]] = np.mean([p[[0, -1]] for p in paths], axis=0)
        updated = _resample(updated, n)
        change = np.linalg.norm(updated - mean, axis=1).max()
        if change >= previous:
            return mean
        if change <= chord:
            return updated
        mean, previous = updated, change
    return mean


def _straighten(curve, u, mean, allowance, *, by_pole=False):
    """A cubic span is straight in one coordinate when the four active
    poles agree in it. Tie them and refit the remaining degrees of freedom.
    Shared poles keep the blends tangent and curvature continuous.

    A short flat span can have poles well into an adjacent blend. Try
    grouping adjacent poles by the measured profile at their Greville
    abscissae instead. Two measurements within 2 * allowance admit a
    common coordinate to tolerance. This only proposes ties. The refit
    must still pass the full section, curvature and mesh checks."""
    from scipy.interpolate import BSpline
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    knots = curve.t
    basis = BSpline.design_matrix(u, knots, 3)
    if by_pole:
        sites = (knots[1:-3] + knots[2:-2] + knots[3:-1]) / 3
    else:
        spans = list(zip(u.searchsorted(knots[3:-4]), u.searchsorted(knots[4:-3], side="right")))
    poles = np.zeros_like(curve.c)
    for k in (0, 1):
        if by_pole:
            joined = np.abs(np.diff(np.interp(sites, u, mean[:, k]))) <= 2 * allowance
        else:
            joined = np.zeros(len(poles) - 1, bool)
            for i, (a, b) in enumerate(spans):
                data = mean[a:b]
                if len(data) > 1 and np.std(data[:, k]) <= allowance < np.std(data[:, 1 - k]):
                    joined[i:i + 3] = True
        if k == 1:
            joined[[0, -1]] = True                    # radial tangents at the two poles
        group = np.r_[0, np.cumsum(~joined)]
        tie = csr_matrix((np.ones(len(group)), (np.arange(len(group)), group)))
        if k == 0:
            tie = tie[:, 1:-1]                      # zero radius at both ends
        if tie.shape[1]:
            design = basis @ tie
            poles[:, k] = tie @ spsolve(design.T @ design, design.T @ mean[:, k])
    return BSpline(knots, poles, 3)


def _refits(initial, u, mean, tolerance):
    yield _straighten(initial, u, mean, tolerance)
    yield initial
    yield _straighten(initial, u, mean, tolerance, by_pole=True)


def direct_candidate(mesh, symmetry, sigma, tolerance, target):
    """A closed, graded solid or None. The angular average must fit to
    tolerance and the independent area-weighted mesh residual must fit
    within the noise and form error in quadrature (resurface.shape_gate).
    The caller still checks that gate on the original source and STEP."""
    from .families import _poly_closest
    from .resurface import source_samples
    from .turned import _fair, _profiles, _rings, _sections, grade
    from .turnedstep import revolve, simple

    noise = float(np.hypot(sigma or 0, tolerance))
    if not (np.isfinite(noise) and tolerance > 0 and mesh.is_watertight and mesh.euler_number == 2):
        return None
    origin = np.asarray(symmetry.point, float)
    axis = np.asarray(symmetry.normal, float)
    scale = np.linalg.norm(axis)
    if not np.isfinite(scale) or scale == 0 or not np.isfinite(origin).all():
        return None
    axis = axis / scale
    try:
        paths = list(_sections(mesh, origin, axis))
    except ValueError:                              # multiple sections, axis misses a pole
        return None
    mean = _mean_section(paths, tolerance)
    n = len(mean)
    u = np.linspace(0, 1, n)
    points = source_samples(mesh)[0] - origin
    height = points @ axis
    samples = np.column_stack([np.linalg.norm(points - np.outer(height, axis), axis=1), height])
    length = np.linalg.norm(np.diff(mean, axis=0), axis=1).sum()
    for initial in _profiles(mean, u, tolerance):
        # Past the resolution of the measured profile, more knots only
        # reproduce its scatter and the cage fit is the safer choice.
        if len(initial.c) >= n or (len(initial.c) - 3) * 2 * noise > length:
            continue
        for curve in _refits(initial, u, mean, tolerance):
            if not np.isfinite(curve.c).all() or np.any(curve.c[1:-1, 0] <= 0):
                continue
            profile = curve(u)
            fit = np.sqrt(np.mean(np.sum((mean - profile) ** 2, axis=1)))
            if fit > tolerance:
                continue
            rings = _rings(curve, tolerance)
            if not _fair(curve, rings, n) or not simple(curve):
                continue
            # Distance to the surface of revolution is distance to its
            # meridian in the radial half-plane through the sample.
            d = samples - _poly_closest(profile, samples)
            rms = np.sqrt(np.mean(np.sum(d ** 2, axis=1)))
            if rms > noise:
                continue
            shape, faces, free, valid = revolve(curve, origin, axis, rings)
            if valid and not free and grade(shape, target)["pass"]:
                return shape, faces, dict(layout="revolution", direct=True, rings=len(rings),
                                          meridianPoles=len(curve.c), meanSectionRms=round(float(fit), 5),
                                          meshRms=round(float(rms), 5))
    return None
