"""curvenet: sections no fair curve can follow mark the lines a face must end on."""
import numpy as np
import trimesh

from loadpath import curvenet


def test_fair_curve_stays_in_band_and_flattens_ripple():
    s = np.linspace(0, 100, 201)
    X = np.c_[s, 0.05 * np.sin(s / 2.0)]               # 0.05 mm ripple on a straight line
    c, L = curvenet.fair_curve(X, band=0.1)
    Y = c(L)
    assert np.abs(Y[:, 1] - X[:, 1]).max() <= 0.1 + 1e-3
    assert np.abs(Y[:, 1]).max() < 0.02                 # the ripple fits inside the band: fairing removes it
    assert curvenet.curvature_turns(c, L[-1])[0] <= 2


def test_cuts_at_the_corners_of_a_rounded_profile():
    # flat, a 2 mm round turning 90 degrees, flat, another round, flat: two crisp lines on a 120 mm section
    t = np.linspace(0, np.pi / 2, 20)
    P = np.vstack([np.c_[np.linspace(-60, -2, 60), np.zeros(60)],
                   np.c_[-2 + 2 * np.sin(t), 2 - 2 * np.cos(t)][1:],
                   np.c_[np.zeros(40), np.linspace(2, 40, 40)][1:]])
    P = np.vstack([P, (P[::-1] * [-1, 1])[1:] + [0, 0]])  # not needed to be closed; mirrored profile
    X = curvenet._resample(P[: len(P) // 2 + 1], 0.5, False)
    cuts = curvenet.fair_cuts(X, band=0.05)
    assert cuts, "a 90 degree 2 mm round on a straight section is a line"
    near = np.linalg.norm(X[cuts] - [0, 0], axis=1).min()
    assert near < 4.0


def test_box_edges_are_lines():
    m = trimesh.creation.box(extents=[120, 80, 60])
    for _ in range(4):
        m = m.subdivide()
    lines, rep = curvenet.character_lines(m, band=0.1, spacing=6.0, axes=np.eye(3))
    assert rep["lines"] >= 8
    # every line lies on an edge of the box: two coordinates at their extremes
    half = np.array([60, 40, 30])
    for ln in lines:
        P = np.abs(np.asarray(ln["points"]))
        on = (np.abs(P - half) < 1.0).sum(1) >= 2
        assert on.mean() > 0.8
        assert ln["kind"] == "crease"


def test_quintic_strip_unequal_spans():
    # A truncated cubic is C2 at each station and exactly representable.
    def network(u, v):
        x, y = np.meshgrid(u, v, indexing="ij")
        z = x**5*y + np.maximum(y-.2, 0)**3 - np.maximum(y-.7, 0)**3
        return np.stack((x, y, z), axis=-1)

    breaks = [0., .2, .7, 1.]
    faces = curvenet.quintic_strip(network, breaks[1:-1])
    assert len(faces) == 3
    t = np.linspace(0, 1, 27)
    for face, a, b in zip(faces, breaks, breaks[1:]):
        assert face.poles.shape == (6, 6, 3)
        assert face.udeg == face.vdeg == 5
        np.testing.assert_allclose(face(t, t), network(t, a+(b-a)*t), atol=1e-12)


def test_quintic_strip_refuses_unresolved_spans():
    import pytest

    def flat(u, v):
        return np.zeros((len(u), len(v), 3))

    with pytest.raises(ValueError, match="increase"):
        curvenet.quintic_strip(flat, [.4, .4])
    with pytest.raises(ValueError, match="too few"):
        curvenet.quintic_strip(flat, [.5], samples=(8, 8))


if __name__ == "__main__":
    test_fair_curve_stays_in_band_and_flattens_ripple()
    test_cuts_at_the_corners_of_a_rounded_profile()
    test_box_edges_are_lines()
    print("ok")
