"""Quad cages sized place by place (subdsize.py). Run: `python3 tests/test_subdsize.py` (seconds)."""
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import subd, subdsize           # noqa: E402


def test_a_constant_size_is_the_mesh_scaled():
    m = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    X, ratio = subdsize.immerse(m.vertices, m.faces, np.full(len(m.vertices), 2.0))
    assert np.abs(ratio - 1).max() < 1e-6
    assert abs(trimesh.Trimesh(X, m.faces, process=False).area / m.area - 4.0) < 1e-6


def test_the_size_field_is_the_two_rules_on_a_sphere_and_no_steeper_than_asked():
    # a sphere bends 1/r everywhere: 0.64 rad of it an edge at a ripple of 1 degree (under the distance rule's
    # edge at this tolerance), wherever the 96-face floor is not finer
    m = trimesh.creation.icosphere(subdivisions=4, radius=4.0)
    h = subdsize.size_field(m, 0.1, 1.0)
    want = min(subd.span_angle(1.0) * 4.0, (384 * 0.09 * 4.0 ** 3) ** 0.25, (m.area / 96) ** 0.5)
    assert np.abs(h / want - 1).max() < 0.05, (h.min(), h.max(), want)
    # one tight spot on a large sphere: the size grows away from it at GRADE and no faster
    s = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    g = subdsize.graded(s, np.where(s.vertices[:, 2] > 29.0, 1.0, 12.0))
    E, L = s.edges_unique, s.edges_unique_length
    assert (np.abs(g[E[:, 0]] - g[E[:, 1]]) / L).max() <= subdsize.GRADE + 1e-9 and g.min() == 1.0 and g.max() > 6.0


def test_a_cage_laid_on_a_sized_copy_has_the_edges_asked_where_asked():
    m = trimesh.creation.icosphere(subdivisions=5, radius=20.0)
    h = 2.0 + 2.0 * (m.vertices[:, 2] + 20.0) / 40.0            # 2 mm at one pole, 4 mm at the other
    h0 = float(np.median(h))
    X, ratio = subdsize.immerse(m.vertices, m.faces, h0 / h)
    assert np.percentile(np.abs(ratio - 1), 99) < 0.1
    copy = trimesh.Trimesh(X, m.faces, process=False)
    cage = subdsize.lay(m, {"copy": copy, "faces": int(copy.area / h0 ** 2), "h": h}, int(copy.area / h0 ** 2))
    assert np.abs(np.linalg.norm(cage.V, axis=1) - 20.0).max() < 0.05          # carried back onto the sphere
    e = np.linalg.norm(cage.V[cage.E[:, 0]] - cage.V[cage.E[:, 1]], axis=1)
    z = 0.5 * (cage.V[cage.E[:, 0], 2] + cage.V[cage.E[:, 1], 2])
    lo, hi = np.median(e[z < -12]), np.median(e[z > 12])
    assert abs(lo / 2.3 - 1) < 0.25 and abs(hi / 3.7 - 1) < 0.25, (lo, hi)
    # the whole count as sized, against the even cage the fine pole alone would ask for
    assert len(cage.Q) < 0.6 * m.area / 2.0 ** 2, len(cage.Q)



def test_the_edge_is_cut_only_where_the_cage_missed_and_by_the_error_rate():
    m = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    top = np.flatnonzero(m.vertices[:, 2] > 29.0)
    X = np.concatenate([m.vertices[top] * 1.001, m.vertices[m.vertices[:, 2] < 0][::5]])
    d = np.r_[np.full(len(top), 1.6), np.full(len(X) - len(top), 0.05)]       # 16 times the aim at the pole
    h = subdsize.finer_where_missed(m, np.full(len(m.vertices), 8.0), X, d, 0.1, rate=4.0)
    assert np.allclose(h[top], 4.0) and np.allclose(np.delete(h, top), 8.0)     # (1/16)^(1/4)
    h = subdsize.finer_where_missed(m, np.full(len(m.vertices), 8.0), X, d, 0.1, rate=2.0)
    assert np.allclose(h[top], 4.0)                                            # at most twice finer a round
    size = subdsize.for_field(m, h)
    assert size["h"].min() == 4.0 and size["h"].max() == 8.0 and size["floor"] is None
    assert size["faces"] < 0.5 * m.area / 4.0 ** 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
