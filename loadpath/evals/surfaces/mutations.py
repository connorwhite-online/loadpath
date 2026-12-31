"""Surfaces with one planted defect of known size, to check the STEP grader."""
import math

import numpy as np
from scipy.interpolate import make_interp_spline

from ... import surfacing


def join(angle_deg=0., curvature=0.):
    """Left half flat, right z = x tan(angle) + curvature x²/2.

    Change one derivative at a time. At zero slope the second derivative
    is the normal curvature in 1/mm. The seam is the line x = z = 0.
    """
    if angle_deg and curvature:
        raise ValueError("Inject either a tangent or a curvature break")
    width = 10.
    rise = width * math.tan(math.radians(angle_deg))
    # Quadratic Bezier coefficients of t and t² are (0, 1/2, 1) and (0, 0, 1).
    def panel(section):
        return surfacing.Surface([[[x, y, z] for y in (-width, width)] for x, z in section], 2, 1)

    left = panel([(-width, 0.), (-width/2, 0.), (0., 0.)])
    right = panel([(0., 0.), (width/2, rise/2), (width, rise + curvature * width**2 / 2)])
    return surfacing.sew([left, right])


def dome(add=None):
    """Two quintic patches of one doubly curved sheet, 100 x 80 mm, radii 80
    and 120 mm, joined at x = 0. `add(x, y)` (mm, x > 0) is the defect.

    With none the sheet is one polynomial, so every continuity holds.
    """
    def base(x, y):
        return -(x * x / 160 + y * y / 240)

    def panel(height, x0, x1):
        x, y = np.linspace(x0, x1, 33), np.linspace(-40., 40., 97)
        along = make_interp_spline(np.linspace(0, 1, len(x)), height(x[:, None], y[None]), 5)
        across = make_interp_spline(np.linspace(0, 1, len(y)), along.c.T, 5)
        # Greville abscissae: a spline whose poles sit there is the parameter itself.
        gu, gv = (np.array([t[i + 1:i + 6].mean() for i in range(len(t) - 6)]) for t in (along.t, across.t))
        poles = np.stack(np.broadcast_arrays(x0 + (x1 - x0) * gu[:, None], 80 * gv[None] - 40, across.c.T), -1)
        return surfacing.Surface(poles, 5, 5, uknots=along.t, vknots=across.t)

    right = base if add is None else lambda x, y: base(x, y) + add(x, y)
    return surfacing.sew([panel(base, -50., 0.), panel(right, 0., 50.)])


def dent(depth, sigma, at=(25., 7.3)):
    """A round Gaussian dent inside the right patch. The join stays smooth."""
    return lambda x, y: -depth * np.exp(-((x - at[0])**2 + (y - at[1])**2) / (2 * sigma**2))


def wave(amplitude, length):
    """A few crests inside the right patch, gone before its edges."""
    return lambda x, y: amplitude * np.sin(2 * np.pi * x / length) * np.exp(-((x - 25) / 10)**4) + 0 * y


def step(height):
    """The right patch lifted bodily: a gap of known width at the join."""
    return lambda x, y: height + 0 * x * y
