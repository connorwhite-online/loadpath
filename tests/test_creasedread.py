"""Clean shells with sharp lines cut along them (creasedread) and rebuilt a face a region (primitivesolid)."""
import numpy as np
import trimesh

from loadpath import creasedread as D
from loadpath import primitivesolid
from loadpath.resurface import canonical


def _lens(faces=40):
    """Two domes of 40 and 30 mm radius meeting in one sharp rim of 24 mm radius, by its own points: no solver's facets."""
    t = np.linspace(0, 2 * np.pi, 6 * faces, endpoint=False)
    V, rings = [], []
    for R, s in ((40.0, 1), (30.0, -1)):
        top = np.arcsin(24.0 / R)
        for a in np.linspace(top, 0, faces // 2)[0 if s > 0 else 1:-1]:
            rings.append(len(V))
            V += [[R * np.sin(a) * np.cos(x), R * np.sin(a) * np.sin(x), s * R * (np.cos(a) - np.cos(top))] for x in t]
        rings.append(len(V))
        V.append([0, 0, s * R * (1 - np.cos(top))])
    n, F, rim = len(t), [], rings[0]
    i, j = np.arange(n), (np.arange(n) + 1) % n
    half = faces // 2
    for k, flip in ((rings[:half], False), ([rim] + rings[half:], True)):
        for a, b in zip(k[:-2], k[1:-1]):
            q = np.r_[np.c_[a + i, a + j, b + j], np.c_[a + i, b + j, b + i]]
            F.append(q[:, ::-1] if flip else q)
        q = np.c_[k[-2] + i, k[-2] + j, np.full(n, k[-1])]
        F.append(q[:, ::-1] if flip else q)
    m = trimesh.Trimesh(np.array(V), np.concatenate(F), process=False)
    assert m.is_watertight and m.volume > 0
    return m


def _mesh(m):
    return D._Mesh(np.asarray(m.vertices, float), np.asarray(m.faces).astype(np.int64), np.asarray(m.face_normals, float))


def test_two_domes_meet_in_one_exact_rim(tmp_path):
    from loadpath.stepedit import Model

    m = canonical(_lens())
    r = primitivesolid.recover(m, tmp_path / "lens.step", None, "A", False, None)
    assert r["valid"] and r["patches"]["layout"] == "creases" and r["freeEdges"] == 0
    assert len(Model(r["shape"]).faces) == r["faces"] <= 6
    V = r["surface"].vertices
    rim = V[np.abs(V[:, 2]) < 1e-3]
    assert len(rim) and np.abs(np.linalg.norm(rim[:, :2], axis=1) - 24.0).max() < 0.02
    # off the rim, the domes themselves; the mesh's own facets sag 0.005 mm
    for s, R in ((1, 40.0), (-1, 30.0)):
        X = V[s * V[:, 2] > 0.5]
        assert np.abs(np.linalg.norm(X + [0, 0, s * np.sqrt(R * R - 24.0 ** 2)], axis=1) - R).max() < 0.03


def test_a_smooth_mesh_and_a_noisy_one_have_no_whole_lines():
    assert D.read(trimesh.creation.icosphere(4, 20.0)) is None
    for noise in (0.02, 0.05, 0.15):                     # from lines in pieces to a net of them with few ends
        m = _lens()
        m.vertices = m.vertices + np.random.default_rng(0).normal(0, noise, m.vertices.shape)
        assert D.read(m) is None


def test_a_line_with_one_region_on_both_sides_gets_a_second_border():
    m = _mesh(trimesh.creation.torus(20.0, 6.0, major_sections=64, minor_sections=32))
    phi = np.arctan2(m.V[:, 1], m.V[:, 0])
    cut = (np.abs(phi[m.u]) < 1e-6).all(1) & (m.V[m.u][:, :, 0] > 0).all(1)     # once round the tube
    assert D.R._parts(m.f, ~cut, len(m.F))[0] == 1
    two = D._parted(m, cut, np.radians(26))
    assert (two | ~cut).all() and D.R._parts(m.f, ~two, len(m.F))[0] == 2
    # the shortest border is another loop round the tube, no longer than round its outside
    assert m.length[two & ~cut].sum() < 1.1 * m.length[cut].sum()


def test_a_borders_hook_is_straightened_and_the_rest_kept():
    line = np.c_[np.linspace(0, 10, 41), np.zeros((41, 2))]
    h = np.array([0.5, 0.5])
    np.testing.assert_allclose(primitivesolid._unhooked(line, h), line, atol=1e-12)
    a = np.linspace(0, 1.5 * np.pi, 9)
    hook = np.c_[0.3 - 0.3 * np.cos(a), -0.3 * np.sin(a), 0 * a]
    X = np.r_[hook, hook[-1] + np.c_[np.linspace(0.25, 10, 40), np.zeros((40, 2))]]
    Y = primitivesolid._unhooked(X, h)
    turned = np.linalg.norm(np.diff(Y, axis=0), axis=1).sum() / np.linalg.norm(Y[-1] - Y[0])
    assert np.allclose(Y[[0, -1]], X[[0, -1]]) and turned < 1.02


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
