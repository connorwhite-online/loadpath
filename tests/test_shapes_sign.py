"""MeshShape._side: the pseudo-normal sign agrees with ray parity (speed push)."""
import numpy as np
import trimesh
from trimesh.proximity import closest_point

from loadpath.shapes import MeshShape


def test_pseudo_normal_sign_matches_ray_parity():
    rng = np.random.default_rng(0)
    for m in (trimesh.creation.box((30, 20, 10)), trimesh.creation.icosphere(2, radius=20),
              trimesh.creation.torus(20, 6)):
        s = MeshShape(m)
        b = m.bounds
        pts = np.vstack([rng.uniform(b[0] - 3, b[1] + 3, (1500, 3)),
                         m.sample(1500) + rng.normal(0, 0.05, (1500, 3))])
        c, _, tid = closest_point(m, pts)
        assert np.array_equal(s._side(pts, c, tid), np.where(m.contains(pts), -1.0, 1.0))


if __name__ == "__main__":
    test_pseudo_normal_sign_matches_ray_parity()
    print("all 1 passed")
