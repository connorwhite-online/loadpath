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


def test_a_rounding_is_cut_from_what_it_runs_into():
    a, n = np.linspace(0, np.pi / 2, 17), 20             # a disc of 60 mm radius, its top edge rounded to 2 mm
    line = np.r_[[[0, 0]], np.c_[np.linspace(4, 60, n), np.zeros(n)], np.c_[np.full(5, 60), np.linspace(2, 13, 5)],
                 np.c_[58 + 2 * np.cos(a), 13 + 2 * np.sin(a)][1:], np.c_[np.linspace(54, 4, n), np.full(n, 15.0)], [[0, 15]]]
    m = trimesh.creation.revolve(line, sections=160)
    m = _mesh(canonical(trimesh.Trimesh(m.vertices, m.faces)))
    sharp = m.angle > np.radians(45)                     # the bottom's edge
    m.want = np.full(len(m.V), 0.7)
    cut = D._bands(m, sharp, D._radius(m, sharp)) & ~sharp
    r, z = np.linalg.norm(m.V[m.u[cut]][..., :2], axis=2), m.V[m.u[cut]][..., 2]
    # two lines round it and no more, each within a facet (0.2 mm) of where the rounding starts
    assert (np.minimum(np.abs(z - 13), np.abs(r - 58)) < 0.25).all()
    assert D.R._parts(m.f, ~(cut | sharp), len(m.F))[0] == 4 and m.length[cut].sum() < 1.1 * 2 * np.pi * (60 + 58)


def test_walls_that_run_through_each_other_are_taken_as_one_solid():
    a, b = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((10, 4, 4))
    b.apply_translation((8, 0.5, 0.3))
    two = trimesh.Trimesh(np.r_[a.vertices, b.vertices], np.r_[a.faces, b.faces + len(a.vertices)], process=False)
    one, was = D.untangled(two)
    assert was and one.is_watertight and one.euler_number == 2 and abs(one.volume - (1000 + 160 - 2 * 16)) < 1e-6
    same, was = D.untangled(a)
    assert same is a and not was


def test_an_opening_with_no_width_is_a_pinch_and_a_real_one_stays():
    for r, chi in ((1e-5, 2), (0.05, 0)):
        m = trimesh.creation.annulus(r_min=r, r_max=5.0, height=2.0, sections=12)
        out = D._pointless(np.asarray(m.vertices, float), np.asarray(m.faces).astype(np.int64), 1e-4)
        assert m.euler_number == 0 and out.is_watertight and out.euler_number == chi and abs(out.volume - m.volume) < 1e-6


def test_a_crumb_goes_to_the_surface_beside_it_and_not_to_a_flat():
    m = _mesh(trimesh.creation.box((4, 4, 4)).subdivide().subdivide().subdivide().subdivide())
    top, side = m.N[:, 2] > 0.5, m.N[:, 0] > 0.5
    c = np.where(top, 0, np.where(side, 1, 2))
    edge = np.flatnonzero(side & (m.V[m.F][..., 2] > 2 - 1e-9).any(1))[:1]
    c[edge] = 3                                          # between the flat top and the side
    out = D._swept(m, c, np.array([0, -2, -3, -4]))
    assert out[edge] == 1 and (np.delete(out, edge) == np.delete(c, edge)).all()


def test_a_needles_tip_goes_whole_and_a_blunt_corner_stays():
    n = 41                                               # two flat triangles' worth of ground, a wedge on it from nothing to its full width in 8 mm
    x = np.linspace(0, 8, n)
    for full, gone in ((0.4, True), (8.0, False)):
        rows = [np.c_[x, np.full(n, -4.0)], np.c_[x, -x * full / 16], np.c_[x, 0 * x], np.c_[x, x * full / 16], np.c_[x, np.full(n, 5.0)]]
        V = np.c_[np.concatenate(rows), np.zeros(5 * n)]
        i = (np.arange(4)[:, None] * n + np.arange(n - 1)).ravel()
        F = np.r_[np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]
        F = np.r_[F, F[:, ::-1] + len(V)]                # its back, 1 mm down, and the sides
        rim = np.r_[np.arange(n), np.arange(1, 5) * n + n - 1, 4 * n + np.arange(n - 2, -1, -1), np.arange(3, 0, -1) * n]
        a, b = rim, np.roll(rim, -1)
        F = np.r_[F, np.c_[a, a + len(V), b], np.c_[b, a + len(V), b + len(V)]]
        m = _mesh(trimesh.Trimesh(np.r_[V, V - [0, 0, 1]], F, process=False))
        C, up = m.V[m.F].mean(1), (m.F < len(V)).all(1)
        wedge = up & (np.abs(C[:, 1]) < C[:, 0] * full / 16)
        m.c = np.where(wedge, 1, np.where(up, 0, 2))
        left = C[D._blunt(m) == 1]
        thin = 2 * (primitivesolid.GAP + primitivesolid.DRAWN) * 8 / full        # as far as it is too thin to draw
        assert (left[:, 0].min() > 0.5 * thin) if gone else len(left) == wedge.sum()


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
