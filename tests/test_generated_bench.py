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


if __name__ == "__main__":
    test_generate_is_closed_and_off_truth_by_its_lumps()
    test_truth_keeps_the_forms_symmetry()
    print("ok")
