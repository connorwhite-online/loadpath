"""How round a snap's arm is where it meets its wall, read off the solid, and drawn so."""
# ci-group: seats
import numpy as np
import pytest

from loadpath.snaproot import ROOT, needed, radius, rise

T = 1.2


def hook(r=0.0, step=0.0):
    import manifold3d as m3
    block = lambda size, lo: m3.Manifold.cube(size).translate(lo)
    arm = block((T, 6, 7.5), (0, -3, -7)) + block((1, 6, 1.5), (-0.9, -3, -7))
    if step:                                                     # the arm only gets a little thicker on its way
        return arm + block((T + step, 6, 20), (-step, -3, 0))
    body = arm + block((8, 10, 1.5), (-4, -5, 0))
    return body + block((r, 6, r), (-r, -3, -r)) - m3.Manifold.cylinder(6.2, r, r, 48, True).rotate((90, 0, 0)).translate((-r, 0, -r)) if r else body


def read(k):
    return radius(k, (-0.45, 0, -5.6), (1, 0, 0), (0, 0, 1), T, 0.1)


@pytest.mark.parametrize("r", [0.0, 0.2, 0.72, 1.0])
def test_the_radius_drawn_is_the_radius_read(r):
    got, thick = read(hook(r))
    assert got == pytest.approx(r, abs=0.01) and thick == pytest.approx(T, abs=1e-3)


def test_a_small_step_in_a_long_wall_is_no_root():
    assert read(hook(step=0.8)) is None


def test_a_corner_where_the_arm_is_already_twice_as_thick_is_not_its_root():
    import manifold3d as m3
    k = hook(1.0) + m3.Manifold.cube((6, 6, 5)).translate((-9, -3, -1.5))          # another feature's square corner, 3 mm behind its face
    assert read(k)[0] == pytest.approx(1.0, abs=0.01)


def test_what_radius_a_strain_needs_is_the_one_whose_notch_it_bears():
    for use in (0.5, 0.8, 1.0):
        assert use * rise(needed(use)) == pytest.approx(1.0)
    assert needed(1.1) is None and rise(ROOT) == pytest.approx(1.076, abs=1e-3)


def test_a_drawn_hook_has_its_root_rounded():
    """A puck's cover met its four hooks in square corners on the side that stretches."""
    from loadpath.shapes import shape_from_spec
    from loadpath.shells import _Frame, _snap_shapes
    f = _Frame(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    S = {"thickness": T, "width": 6.0, "undercut": 0.9, "clearance": 0.25, "length": 6.6, "leadAngle": 30.0, "ledge": 1.5, "root": 2.0,
         "anchor": 1.0, "play": 0.05, "room": 0.5}
    for r in (0.0, ROOT * T):
        k = shape_from_spec(_snap_shapes(f, {**S, "round": r})["hook"]).to_manifold()
        at = np.array([0.9, 0.0, -6.6])                          # on the barb's catching face, which looks up at the rim
        assert radius(k, at, f.u, f.n, T, 0.1)[0] == pytest.approx(r, abs=0.02)
