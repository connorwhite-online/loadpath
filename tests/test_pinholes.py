# ci-group: resurface
"""Holes worn through a thin web are found and closed with a web as thick as a member; notches, pits, wide and drawn holes stay."""
import numpy as np
from scipy import ndimage

from loadpath import pinholes


def _plate(*holes, pit=None, t=3.0, step=1.0):
    """Density of a plate `t` thick with round holes (y, z, diameter) through x."""
    x, y, z = np.meshgrid(*(np.arange(n) * step for n in (16, 40, 30)), indexing="ij")
    d = np.abs(x - 7.5) - 0.5 * t
    for cy, cz, w in holes:
        d = np.maximum(d, 0.5 * w - np.hypot(y - cy, z - cz))
    if pit:
        d = np.maximum(d, np.minimum(0.5 * pit[2] - np.hypot(y - pit[0], z - pit[1]), x - 7.5))
    return np.clip(0.5 - d / (4.0 * step), 0.0, 1.0)


def test_only_a_narrow_hole_right_through_is_found():
    f = _plate((10.3, 15.2, 1.4), (28.0, 15.0, 5.0), pit=(20.0, 7.0, 1.6))
    found = pinholes.plugs(f, 1.0, 0.5, 2.0)
    assert len(found) == 1 and np.allclose(found[0][0].mean(axis=0), [7.5, 10.3, 15.2], atol=0.5)
    assert 2.0 < found[0][1] < 4.0, found[0][1]


def test_it_is_closed_as_thick_as_a_member_and_a_drawn_one_is_left():
    f = _plate((10.0, 15.0, 1.4))
    out, n = pinholes.close(f, 1.0, 0.5, 2.0, 3.0)
    assert n == 1 and not pinholes.plugs(out, 1.0, 0.5, 2.0) and (out >= f).all()
    line = ndimage.map_coordinates(out, [np.arange(0, 15, 0.05), np.full(300, 10.0), np.full(300, 15.0)], order=1)
    assert 2.7 < 0.05 * (line >= 0.5).sum() < 4.5
    far = np.hypot(*np.meshgrid(np.arange(40) - 10.0, np.arange(30) - 15.0, indexing="ij")) > 9
    assert np.array_equal(out[:, far], f[:, far])
    same, n = pinholes.close(f, 1.0, 0.5, 2.0, 3.0, drawn=lambda q: np.hypot(q[:, 1] - 10, q[:, 2] - 15) - 1.5)
    assert n == 0 and same is f
