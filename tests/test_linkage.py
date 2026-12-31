# ci-group: study
"""Planar linkage synthesis against rigid motion and the cosine law."""
import numpy as np
import pytest

from loadpath.linkage import FourBar, six_bar, synthesize, synthesize_six_bar


def circle(radius, t):
    return radius * np.column_stack((np.cos(t), np.sin(t)))


def test_three_positions_give_the_entire_parallelogram_path():
    t = np.deg2rad([25, 75, 135])
    bar, angles = synthesize(circle(20, t) + [12, 8], [0]*3, 60, (12, 8))
    np.testing.assert_allclose(angles, t)
    np.testing.assert_allclose(bar.input_pivot, [0, 0], atol=1e-12)
    np.testing.assert_allclose(bar.output_pivot, [60, 0], atol=1e-12)
    sweep = np.deg2rad(np.arange(1, 180))
    trace = bar.trace(sweep)
    np.testing.assert_allclose(trace["path"], circle(20, sweep) + [12, 8], atol=1e-11)
    np.testing.assert_allclose(trace["transmission"], np.minimum(sweep, np.pi-sweep), atol=1e-12)


def test_nonparallel_motion_both_assemblies_and_synthesis():
    t = np.array([.4, 1., 1.8])
    for side in (-1, 1):
        bar = FourBar((0, 0), (50, 0), 15, 45, 30, (25, -10), side)
        trace = bar.trace(t)
        diagonal2 = 50**2 + 15**2 - 2*50*15*np.cos(t)
        angle = np.arccos(abs((45**2 + 30**2 - diagonal2)/(2*45*30)))
        np.testing.assert_allclose(trace["transmission"], angle)
        np.testing.assert_allclose(np.linalg.norm(trace["rockerPin"] - [50, 0], axis=1), 30)
        fit, angles = synthesize(trace["path"], trace["couplerAngle"], 45, (25, -10))
        assert fit.branch == side
        np.testing.assert_allclose([fit.crank, fit.rocker], [15, 30])
        np.testing.assert_allclose(fit.trace(angles)["path"], trace["path"])


def test_six_bar_rocker_drives_a_second_parallelogram():
    first = FourBar((0, 0), (60, 0), 20, 60, 20)
    t = np.array([.4, 1., 2.])
    target = circle(15, t+.3) + [75, 3]
    second, offset = synthesize_six_bar(first, t, target, [0]*3, 40, (15, 3))
    assert offset == pytest.approx(.3)
    sweep = np.linspace(.2, 2.6, 41)
    out = six_bar(first, second, sweep, offset)
    np.testing.assert_allclose(out["path"], circle(15, sweep+.3) + [75, 3])
    np.testing.assert_allclose(out["transmission"], np.minimum(sweep, np.pi-sweep-.3))
    with pytest.raises(ValueError, match="variable"):
        synthesize_six_bar(first, t + [0, .1, 0], target, [0]*3, 40, (15, 3))


def test_toggle_and_impossible_assemblies():
    bar = FourBar((0, 0), (4, 0), 1, 2, 1)
    assert bar.trace(0.)["transmission"] == 0
    with pytest.raises(ValueError, match="closure"):
        bar.trace(np.pi)
    with pytest.raises(ValueError, match="fixed pivot"):
        six_bar(bar, bar, [0])
    with pytest.raises(ValueError, match="collinear"):
        synthesize([[0, 0], [1, 0], [2, 0]], [0]*3, 5, (0, 0))
    with pytest.raises(ValueError, match="branch"):
        synthesize(circle(2, np.array([.3, 1., -1.])), [0]*3, 5, (0, 0))
    with pytest.raises(ValueError, match="toggle"):
        synthesize(circle(2, np.array([0., .5, 1.])), [0]*3, 5, (0, 0))
    with pytest.raises(ValueError, match="closure"):
        FourBar((0, 0), (1, 0), 1, 2, 2).trace(0.)
