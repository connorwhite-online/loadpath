"""Upper half of examples/freeform/pod.py, drawn from sections without a mesh."""
import numpy as np
from scipy.interpolate import CubicSpline

from ... import curvenet, surfacing


def build(sections, join):
    """Compare the standard Gordon fit and its single-span alternative."""
    z, a, b, lift = np.asarray(sections, float).T
    stations = (z - z[0]) / np.ptp(z)
    cut = (join - z[0]) / np.ptp(z)
    # Interpolating the three dimensions is equivalent to interpolating
    # every rail point by point, since each coordinate is linear in them.
    dimensions = CubicSpline(stations, np.column_stack((a, b, lift)))

    def network(u, v):
        rx, ry, h = dimensions(v).T
        theta = np.pi * u[:, None]
        return np.stack([rx*np.cos(theta), h + ry*np.sin(theta),
                         np.broadcast_to(z[0] + v*np.ptp(z), (len(u), len(v)))], axis=-1)

    rails = np.linspace(0, 1, 5)
    cubic = surfacing.network([lambda u, y=y: network(u, np.array([y]))[:, 0] for y in stations],
                              [lambda v, x=x: network(np.array([x]), v)[0] for x in rails],
                              rails, stations)
    # Split the existing fit exactly so both builds have the same joins.
    baseline = []
    for lo, hi in [(0., cut), (cut, 1.)]:
        geom = cubic.geom.Copy()
        geom.Segment(0., 1., lo, hi)
        baseline.append(surfacing.Surface.from_geom(geom))
    yield "cubic", baseline
    yield "quintic", curvenet.quintic_strip(network, [cut], samples=(161, 161))
