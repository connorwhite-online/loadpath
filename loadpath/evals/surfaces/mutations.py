"""Check the STEP grader against exact plane and parabolic-cylinder joins."""
import math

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
