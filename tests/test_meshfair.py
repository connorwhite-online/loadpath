"""meshfair.fair_mesh (2026-12-25, after zebra stripes showed ripples on free struts of
delivered parts): ripple comes off, no vertex moves past the cap, and vertices near drawn
shapes stay exactly where they were."""
import numpy as np
import trimesh

from loadpath.meshfair import fair_mesh
from loadpath.shapes import Box


def _rod(seed=0, amp=0.05):
    m = trimesh.creation.cylinder(radius=1.5, height=20.0, sections=24, segments=1)
    m = m.subdivide_to_size(1.0)
    rng = np.random.default_rng(seed)
    ripple = amp * np.sin(2 * np.pi * m.vertices[:, 2] / 4.0)           # wavelength a few edges long
    r = np.linalg.norm(m.vertices[:, :2], axis=1, keepdims=True)
    side = (np.abs(m.vertices[:, 2:3]) < 9.99)
    m.vertices = m.vertices + np.where(side, m.vertices * np.r_[1, 1, 0] / np.maximum(r, 1e-9) * (ripple + 0.01 * rng.standard_normal(len(r)))[:, None], 0)
    return m


def _radius_spread(m, zmax=7.0):
    z = m.vertices[:, 2]
    keep = (z > -7) & (z < zmax)
    r = np.linalg.norm(m.vertices[keep, :2], axis=1)
    return float(r.std())


def test_ripple_comes_off_within_the_cap_and_drawn_ends_stay():
    m = _rod()
    cap = 0.1
    end = Box([-5, -5, 7], [5, 5, 12])                                   # a drawn seat on the +z end
    f, rep = fair_mesh(m, [end], max_move=cap, hold=0.4, blend=3.0)
    assert rep["maxMove"] <= cap * (1 + 1e-6)
    # only where the fairing is free to act: the seat's face is at z = 7 and holds the surface
    # for hold + blend (3.4 mm) from it, so ripple is meant to stay there
    free_z = 7.0 - (0.4 + 3.0)
    assert _radius_spread(f, free_z) < 0.4 * _radius_spread(m, free_z)
    d = np.abs(end.sdf(m.vertices))
    pinned = d < 0.4
    assert pinned.any()
    assert np.allclose(f.vertices[pinned], m.vertices[pinned], atol=1e-9)
    assert abs(f.volume - m.volume) / m.volume < 0.01


def test_no_shapes_still_bounded():
    m = _rod(1)
    f, rep = fair_mesh(m, [], max_move=0.05)
    assert rep["maxMove"] <= 0.05 * (1 + 1e-6)


def test_axial_takes_off_a_long_ripple_and_keeps_the_volume():
    from loadpath.meshfair import fair_axial
    m = trimesh.creation.cylinder(radius=2.3, height=26.0, sections=24, segments=1).subdivide_to_size(1.0)
    z = m.vertices[:, 2]
    r = np.linalg.norm(m.vertices[:, :2], axis=1, keepdims=True)
    side = np.abs(z) < 12.99
    m.vertices = m.vertices + np.where(side[:, None], m.vertices * np.r_[1, 1, 0] / r * (0.03 * np.sin(2 * np.pi * z / 4.9))[:, None], 0)
    f, rep = fair_axial(m, [], max_move=0.3)
    def spread(x):
        k = np.abs(x.vertices[:, 2]) < 6
        return float(np.linalg.norm(x.vertices[k, :2], axis=1).std())
    assert spread(f) < 0.35 * spread(m)
    assert rep["maxMove"] <= 0.3 + 1e-6
    assert abs(f.volume - m.volume) / m.volume < 1e-3


def test_a_neck_is_not_thinned():
    """A rod waisted to a third over a few edges: the low-pass reads the
    waist's crests as ripple and pulls the shoulders in, and left alone it
    thins what sits beside them. With `keep_necks` the thinnest section stays."""
    from loadpath.meshfair import thickness
    m = trimesh.creation.cylinder(radius=1.0, height=24.0, sections=24, segments=1).subdivide_to_size(0.5)
    v = m.vertices.copy()
    z = v[:, 2]
    side = np.abs(z) < 11.99
    # a neck with a sharp groove at its middle, and ripple either side
    r = 1.0 - 0.6 * np.exp(-(z / 1.2) ** 2) + 0.04 * np.sin(2 * np.pi * z / 2.0)
    v[side, :2] *= r[side, None]
    m = trimesh.Trimesh(v, m.faces, process=False)
    neck = np.abs(z) < 2.0
    f, rep = fair_mesh(m, max_move=0.15)
    assert thickness(f)[neck].min() >= 0.95 * thickness(m)[neck].min()
    assert rep["maxMove"] > 0.02
