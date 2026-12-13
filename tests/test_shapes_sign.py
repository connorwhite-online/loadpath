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


def test_a_shell_keeps_its_answer_for_a_read_only_grid_only():
    """The Flipper One mesh stage asked one skin shell for the same 4.4M-point
    grid 96 times a pass; a read-only grid is answered once, the values the
    same, and a writable one is never remembered."""
    from loadpath.shapes import Shell, shape_from_spec
    outer = shape_from_spec({"type": "box", "min": [0, 0, 0], "max": [10, 10, 10]}, None)
    inner = shape_from_spec({"type": "box", "min": [1, 1, 1], "max": [9, 9, 9]}, None)
    sh = Shell(outer, inner)
    g = np.stack(np.meshgrid(*[np.linspace(-1, 11, 70)] * 3, indexing="ij"), -1).reshape(-1, 3)
    assert g.shape[0] >= 300_000
    ref = sh._sdf(g)
    g.setflags(write=False)
    a = sh.sdf(g)
    calls = []
    sh._sdf = lambda p: calls.append(1) or np.zeros(len(p))
    b = sh.sdf(g)
    assert not calls and np.array_equal(a, ref) and np.array_equal(b, ref)
    b[:] = 5.0                                  # a caller editing its copy leaves the memory alone
    assert np.array_equal(sh.sdf(g), ref)
    h = g.copy()                                # writable: asked again every time
    sh.sdf(h)
    sh.sdf(h)
    assert len(calls) == 2


if __name__ == "__main__":
    test_pseudo_normal_sign_matches_ray_parity()
    test_a_shell_keeps_its_answer_for_a_read_only_grid_only()
    print("all 2 passed")
