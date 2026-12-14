"""linenet: found lines closed into four-cornered disks (a box: its six faces)."""
import numpy as np
import trimesh

from loadpath import curvenet, linenet


def test_box_closes_into_its_six_faces():
    m = trimesh.creation.box(extents=[120, 80, 60])
    for _ in range(4):
        m = m.subdivide()
    lines, _ = curvenet.character_lines(m, band=0.1, spacing=6.0, axes=np.eye(3))
    net, lab, rep = linenet.build(m, lines, spacing=6.0)
    assert rep["regions"] == 6
    out = linenet.to_json(net, lab)
    assert len(out["regions"]) == 6
    half = np.array([60, 40, 30])
    for R in out["regions"]:
        C = np.abs(np.asarray(R["corners"]))
        assert np.allclose(C, half, atol=2.0)            # the corners are the box's corners
        assert len(R["sides"]) == 4


if __name__ == "__main__":
    test_box_closes_into_its_six_faces()
    print("ok")
