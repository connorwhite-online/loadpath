"""The size of a wave inside one face, on faces whose answer is known."""
# ci-group: step
import numpy as np
import pytest

from loadpath import classa, facewiggle, surfacing
from loadpath.evals.surfaces import mutations


def _reopened(shape, path):
    from loadpath.step import read_step
    surfacing.write_step(shape, str(path))
    return classa._topology(read_step(str(path)))[0]


def _sheet(height, x=60.0, y=40.0, n=(241, 5)):
    """z = height(x) as one quintic spline face, x by y mm."""
    from scipy.interpolate import make_interp_spline
    t = np.linspace(0, 1, n[0])
    fit = make_interp_spline(t, height(x * t), 5)
    greville = np.array([fit.t[i + 1:i + 6].mean() for i in range(len(fit.c))])
    poles = np.stack([np.stack([x * greville, np.full(len(greville), w), fit.c], -1) for w in np.linspace(0, y, 6)], 1)
    return surfacing.Surface(poles, 5, 5, uknots=fit.t).face()


def test_exact_forms_hold_no_wave(tmp_path):
    from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere,
                                 BRepPrimAPI_MakeTorus)
    for i, made in enumerate((BRepPrimAPI_MakeBox(10.0, 20.0, 30.0), BRepPrimAPI_MakeCylinder(8.0, 30.0),
                              BRepPrimAPI_MakeSphere(15.0), BRepPrimAPI_MakeTorus(20.0, 5.0))):
        for face in _reopened(made.Shape(), tmp_path / f"{i}.step"):
            assert facewiggle.face_wiggle(face) is None


@pytest.mark.parametrize("height, length", [(0.005, 10.0), (0.05, 10.0), (0.2, 20.0), (0.02, 6.0)])
def test_a_planted_sine_reads_its_own_size(tmp_path, height, length):
    k = 2 * np.pi / length
    # on a cylinder of radius 100 the crests and troughs stay whole and the mean curvature is not zero
    face, = _reopened(_sheet(lambda x: height * np.sin(k * x) - x * (60 - x) / 200), tmp_path / "wave.step")
    found = facewiggle.face_wiggle(face)
    assert found["direction"] == "u" and not found["closed"]
    # the surface leans up to 17 degrees at its ends, which costs normal curvature a few percent
    assert found["peakToPeak"] == pytest.approx(2 * height * k * k, rel=0.12)
    assert found["halfWaveMm"] == pytest.approx(length / 2, rel=0.08)
    assert found["heightUm"] == pytest.approx(1e3 * height, rel=0.15)
    assert found["ripple"] == (np.degrees(2 * height * k * k * length / 2) > 1 and height > 0.004)


def test_one_more_bump_is_form_and_a_repeated_one_is_not():
    def bumps(count):
        """A flat sheet with `count` rounded ribs 0.3 mm high, 12 mm apart."""
        at = 30 + 12.0 * (np.arange(count) - (count - 1) / 2)
        return _sheet(lambda x: 0.3 * np.exp(-(x[:, None] - at) ** 2 / 8).sum(1) - x * (60 - x) / 200)
    # one bump has three turns, or five with its side lobes, on any fair comb
    assert not (facewiggle.face_wiggle(bumps(1)) or {}).get("ripple")
    assert facewiggle.face_wiggle(bumps(4))["ripple"]


def _tube(radius):
    t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    r = radius(t)
    # 144 poles: knots on every crest and trough of twelve waves
    rings = np.stack([np.stack([r * np.cos(t), r * np.sin(t), np.full(len(t), z)], -1) for z in np.linspace(0, 30, 6)], 1)
    return surfacing.fit_surface(rings, (144, 5), uperiodic=True, fair=0.0).face()


def test_a_rounded_square_tube_is_form():
    # eight turns: four corners and the four cushioned sides between them
    assert not (facewiggle.face_wiggle(_tube(lambda t: 20 + 0.6 * np.cos(4 * t))) or {}).get("ripple")
    found = facewiggle.face_wiggle(_tube(lambda t: 20 + 0.03 * np.cos(12 * t)))
    assert found["ripple"] and found["closed"]
    assert found["heightUm"] == pytest.approx(30, rel=0.1)


@pytest.mark.parametrize("height, ripples", [(0.0, 0), (0.001, 0), (0.05, 1)])
def test_the_surface_check_names_it(tmp_path, height, ripples):
    path = tmp_path / "dome.step"
    # 8 mm waves over the middle 30 mm of the right patch
    surfacing.write_step(mutations.dome(lambda x, y: height * np.sin(2 * np.pi * x / 8) * np.exp(-((x - 25) / 20) ** 8) + 0 * y),
                         str(path))
    report = classa.check_file(str(path))
    assert report["faceWiggle"]["faces"] == ripples
    if ripples:
        worst = report["faceWiggle"]["worst"]
        assert not report["pass"] and worst["ripple"]
        assert worst["halfWaveMm"] == pytest.approx(4.0, rel=0.1)
        assert 0 < worst["from"][0] < 50        # on the patch that carries the wave
