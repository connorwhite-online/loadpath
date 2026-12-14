"""The generated-mesh bench: closed meshes, lumps of the size asked."""
import numpy as np

from loadpath.benchmarks import generated as g


def test_generate_is_closed_and_off_truth_by_its_lumps():
    m, info = g.generate("remote", pitch=1.0)
    assert m.is_watertight and m.volume > 0
    d = g.to_truth(m, "remote", pitch=1.0, n=4000)
    # lumps 0.4 mm RMS plus melt at the edges and the warp
    assert 0.25 < d["rms"] < 0.8, d
    assert info["mirrors"] and info["lumps"] == 0.4


def test_truth_keeps_the_forms_symmetry():
    t = g.truth("mouse", pitch=1.0)
    assert t.is_watertight
    V = t.vertices
    assert abs(V[:, 1].max() + V[:, 1].min()) < 1.0
    assert np.all(V[:, 2] > -1.0)


def test_averaging_registration_restores_a_moved_remote():
    from scipy.spatial.transform import Rotation
    from loadpath.benchmarks.averaging import WINDOWS, heights, register

    anchor = g.truth("remote", pitch=1.5)
    moved = anchor.copy()
    moved.vertices = moved.vertices @ Rotation.from_rotvec([.02, .01, -.03]).as_matrix() + [2, 3, 1]
    fitted = register(moved, anchor)
    np.testing.assert_allclose(heights(fitted, WINDOWS["remote"], 1.), 16., atol=.01)
    np.testing.assert_allclose(fitted.vertices, anchor.vertices, atol=.01)


def test_ripple_band_preserves_sine_rms_and_rejects_tilt():
    from loadpath.benchmarks.averaging import ripple

    i, j = np.indices((96, 96))
    assert ripple(i - j, 1, 12) < 1e-10
    wave = np.sin(i * 2 * np.pi / 12)
    assert abs(ripple(wave + i - j, 1, 12) - 1 / np.sqrt(2)) < 1e-4
    assert ripple(np.sin(i * 2 * np.pi / 3), 1, 12) < 1e-3


if __name__ == "__main__":
    test_generate_is_closed_and_off_truth_by_its_lumps()
    test_truth_keeps_the_forms_symmetry()
    test_averaging_registration_restores_a_moved_remote()
    test_ripple_band_preserves_sine_rms_and_rejects_tilt()
    print("ok")
