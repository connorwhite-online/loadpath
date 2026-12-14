"""The resurface bench's metrics against cases with a known answer."""
import numpy as np
import trimesh

from loadpath.benchmarks import resurface_bench as R


def test_curvature_variation_is_zero_for_a_sphere_and_sees_a_bump():
    s = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
    bumped = s.copy()
    v = bumped.vertices
    d = np.linalg.norm(v - np.array([20.0, 0, 0]), axis=1)
    bumped.vertices = v * (1 + 0.03 * np.exp(-(d / 6.0) ** 2))[:, None]
    a, b = R.curvature_variation(s), R.curvature_variation(bumped)
    assert b > 20 * max(a, 1e-9), (a, b)


def test_symmetry_error_reads_a_shift_and_a_perfect_mirror():
    box = trimesh.creation.box(extents=(10, 20, 30))
    info = dict(mirrors=[((0, 0, 0), (0, 1, 0))], axis=None)
    assert R.symmetry_error(box, info, n=3000) < 1e-6
    e = []
    for dy in (0.5, 1.0):                                 # the plane cuts 2 dy off centre: the error grows with it
        moved = box.copy()
        moved.apply_translation([0, dy, 0])
        e.append(R.symmetry_error(moved, info, n=6000))
    assert 0.1 < e[0] < e[1] < 2.0 and abs(e[1] / e[0] - 2) < 0.4, e
    cyl = trimesh.creation.cylinder(radius=5, height=20, sections=64)
    assert R.symmetry_error(cyl, dict(mirrors=[], axis=((0, 0, 0), (0, 0, 1))), n=3000) < 0.05


def test_truth_scores_zero_and_the_noisy_input_scores_its_lumps():
    rows = R.run(["truth", "input", "resurface"], forms=["remote"], levels=["typical"], seeds=[0], pitch=1.0,
                 progress=None)
    by = {r["method"]: r for r in rows}
    assert by["truth"]["to_truth_rms"] < 1e-6 and by["truth"]["s2t_rms"] < 1e-6
    assert 0.25 < by["input"]["to_truth_rms"] < 0.8                 # the lumps (tests/test_generated_bench)
    assert by["input"]["sym_rms"] > by["truth"]["sym_rms"]          # lumps are independent on the two sides
    assert by["resurface"]["status"] in ("ok", "skipped")           # skipped while the pipeline does not exist
    md = R.table(rows)
    assert "remote / typical" in md and "| input |" in md


def test_signed_deviation_and_heatmap(tmp_path=None):
    import os
    import tempfile
    s = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    big = trimesh.creation.icosphere(subdivisions=3, radius=21.0)
    d = R.signed_deviation(big, s)
    assert abs(d.mean() - 1.0) < 0.1 and d.min() > 0.8, (d.mean(), d.min())       # outside the input = positive
    d = R.signed_deviation(trimesh.creation.icosphere(subdivisions=3, radius=19.0), s)
    assert abs(d.mean() + 1.0) < 0.1 and d.max() < -0.8
    p = os.path.join(tempfile.mkdtemp(), "h.png")
    st = R.heatmap(big, s, p)
    assert os.path.getsize(p) > 5000 and abs(st["rms"] - 1.0) < 0.1, st


def test_tiny_prior_preserves_affine_and_world_axes():
    from loadpath.benchmarks import tiny_prior as prior

    rng = np.random.default_rng(5)
    X = rng.normal(size=(3, 4, 121))
    model = prior._train(X, X.mean(axis=0))
    u, v = np.mgrid[0:1:11j, 0:1:11j]
    poles = (2 + 3*u - v).reshape(1, -1) @ model
    net = prior._nets("bottle", np.array([[-8., 60.]]), poles)[0]
    a, b = np.mgrid[0:1:4j, 0:1:4j]
    expected = np.stack((-8 + 16*a, 2 + 3*a - b, 60 + 16*b), axis=-1)
    np.testing.assert_allclose(net, expected, atol=1.e-10, rtol=0.)
    xy = np.array([[0., 60.], [0., 140.]])
    np.testing.assert_allclose(prior._truth("bottle", xy), [30., 12.], atol=1.e-9, rtol=0.)


if __name__ == "__main__":
    test_tiny_prior_preserves_affine_and_world_axes()
    test_signed_deviation_and_heatmap()
    test_curvature_variation_is_zero_for_a_sphere_and_sees_a_bump()
    test_symmetry_error_reads_a_shift_and_a_perfect_mirror()
    test_truth_scores_zero_and_the_noisy_input_scores_its_lumps()
    print("ok")
