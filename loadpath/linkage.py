"""Planar four-bars and Watt six-bars with rigid links and ideal pins.

Three-position synthesis places each fixed pivot at the circumcentre of
its moving pin's three positions. Forward motion intersects two circles.
Checked against a translating parallelogram, the cosine law for an unequal
linkage and two stages sharing one rocker (tests/test_linkage.py).

Coordinates are in mm. Angles are in radians, positive counterclockwise
from +x. Transmission is the acute angle between the coupler and output
link (zero at a toggle). Results cover the requested stations only, with
no collision, strength or between-station travel guarantee.
"""
from dataclasses import dataclass

import numpy as np


def _point(xy):
    p = np.asarray(xy, float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError("expected a finite planar point")
    return complex(*p)


def _xy(z):
    return np.stack((z.real, z.imag), axis=-1)


def _circle(points):
    # Subtract the first circle equation to remove the squared centre.
    delta = points[1:] - points[0]
    matrix = _xy(delta)
    if np.linalg.matrix_rank(matrix) < 2:
        raise ValueError("collinear or repeated pin positions have no unique fixed pivot")
    offset = np.linalg.solve(2 * matrix, abs(delta)**2)
    return points[0] + complex(*offset), float(np.linalg.norm(offset))


@dataclass(frozen=True)
class FourBar:
    """Ground pivots, three link lengths and tracing point in the coupler frame.

    The local origin is the crank pin A and +x points to rocker pin B.
    branch=1 puts B to the left of the line from A to the output pivot.
    """
    input_pivot: tuple
    output_pivot: tuple
    crank: float
    coupler: float
    rocker: float
    point: tuple = (0., 0.)
    branch: int = 1

    def __post_init__(self):
        if _point(self.input_pivot) == _point(self.output_pivot):
            raise ValueError("ground pivots must be distinct")
        _point(self.point)
        lengths = np.asarray([self.crank, self.coupler, self.rocker])
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("link lengths must be finite and positive")
        if self.branch not in (-1, 1):
            raise ValueError("branch must be -1 or 1")

    def trace(self, angles):
        """Read the same assembly branch at each input angle."""
        angles = np.asarray(angles, float)
        if not np.isfinite(angles).all():
            raise ValueError("input angles must be finite")
        a = _point(self.input_pivot) + self.crank * np.exp(1j * angles)
        output = _point(self.output_pivot)
        line = output - a
        d = abs(line)
        b, c = self.coupler, self.rocker
        # Heron's product gives twice the triangle area, including near a toggle.
        outer, inner = (b+c)**2 - d**2, d**2 - (b-c)**2
        tol = 16 * np.finfo(float).eps * (b+c)**2
        if np.any(d <= 16 * np.finfo(float).eps * (b+c)) or np.any(outer < -tol) or np.any(inner < -tol):
            raise ValueError("input has no unique closure on this branch")
        cross = np.sqrt(np.maximum(0., outer) * np.maximum(0., inner)) / 2
        pin = a + line * ((d**2 + b*b - c*c)/2 + 1j*self.branch*cross) / d**2
        direction = (pin - a) / b
        return {"crankPin": _xy(a), "rockerPin": _xy(pin),
                "path": _xy(a + _point(self.point) * direction),
                "rockerAngle": np.angle(pin - output), "couplerAngle": np.angle(direction),
                "transmission": np.arctan2(cross, abs((b*b + c*c - d**2)/2))}


def synthesize(path, orientations, coupler, point):
    """Return (four-bar, input angles) for three specified tracing-point poses.

    Choose the coupler length and tracing point in its local frame. A pose
    fixes both pins. Reject a branch change or an ambiguous toggle.
    """
    path, angles = np.asarray(path, float), np.asarray(orientations, float)
    if not np.isfinite(coupler) or coupler <= 0:
        raise ValueError("coupler length must be finite and positive")
    if path.shape != (3, 2) or angles.shape != (3,) or not np.isfinite(angles).all() or not np.isfinite(path).all():
        raise ValueError("need three finite planar points and three coupler angles")
    direction = np.exp(1j * angles)
    a = path[:, 0] + 1j*path[:, 1] - _point(point)*direction
    b = a + coupler*direction
    start, crank = _circle(a)
    end, rocker = _circle(b)
    side = ((end - a).conj() * direction).imag
    tol = 64 * np.finfo(float).eps * (coupler + rocker)
    if not (np.all(side > tol) or np.all(side < -tol)):
        raise ValueError("the three poses require a branch change or toggle")
    bar = FourBar(tuple(_xy(start)), tuple(_xy(end)), crank, coupler, rocker,
                  tuple(point), int(np.sign(side[0])))
    return bar, np.angle(a - start)


def six_bar(first, second, angles, offset=0.):
    """Trace two four-bars sharing ground and a rigid ternary rocker.

    The first output link drives the second crank at a fixed angular offset.
    The two pin radii can differ. Return both traces and the limiting angle.
    """
    distance = abs(_point(first.output_pivot) - _point(second.input_pivot))
    if np.ndim(offset) or not np.isfinite(offset):
        raise ValueError("the shared rocker needs one fixed angular offset")
    if distance > 64 * np.finfo(float).eps * max(first.rocker, second.crank):
        raise ValueError("the two stages must share a fixed pivot")
    one = first.trace(angles)
    two = second.trace(one["rockerAngle"] + offset)
    return {"first": one, "second": two, "path": two["path"],
            "transmission": np.minimum(one["transmission"], two["transmission"])}


def synthesize_six_bar(first, angles, path, orientations, coupler, point):
    """Synthesize an output stage for three poses driven by an existing four-bar.

    Return the second four-bar and the fixed offset for six_bar. The chosen
    poses must give a crank concentric and in phase with the first rocker
    up to one rigid rotation. This is an exact construction, not a best fit.
    """
    second, crank_angles = synthesize(path, orientations, coupler, point)
    drivers = first.trace(angles)["rockerAngle"]
    if np.shape(drivers) != (3,):
        raise ValueError("need three first-stage angles")
    offset = float(crank_angles[0] - drivers[0])
    trace = six_bar(first, second, angles, offset)
    error = np.linalg.norm(trace["path"] - path, axis=1)
    if np.any(error > np.sqrt(np.finfo(float).eps) * (second.crank + second.coupler + abs(_point(point)))):
        raise ValueError("the output poses require a variable rocker offset")
    return second, offset
