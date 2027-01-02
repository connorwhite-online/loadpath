# ci-group: resurface
"""Generated surfaces come out fair: ripples gone, flats one plane, sections kept."""
import numpy as np
import pytest
import trimesh

from loadpath import fairform
from loadpath.shapes import Box


def _rod(r=2.5, ripple=0.0, n=61, m=36, length=30.0):
    z = np.linspace(0, length, n)
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    R = r + ripple * np.sin(2 * np.pi * z / 3.0)
    v = np.stack([np.outer(R, np.cos(a)), np.outer(R, np.sin(a)), np.repeat(z[:, None], m, 1)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    p, q = (i * m + j).ravel(), (i * m + (j + 1) % m).ravel()
    f = np.vstack([np.c_[p, q, q + m], np.c_[p, q + m, p + m]])
    c = len(v)
    v = np.vstack([v, [[0, 0, 0], [0, 0, length]]])
    k = np.arange(m)
    f = np.vstack([f, np.c_[np.full(m, c), (k + 1) % m, k],
                   np.c_[np.full(m, c + 1), (n - 1) * m + k, (n - 1) * m + (k + 1) % m]])
    return v, f


def test_ripples_go_and_the_section_stays():
    v, f = _rod(ripple=0.15)
    free = ((v[:, 2] > 3) & (v[:, 2] < 27)).astype(float)
    x = fairform.fair(v, f, free, 1.0, 1.0 / 3)
    mid = (x[:, 2] > 8) & (x[:, 2] < 22)
    r = np.hypot(x[mid, 0], x[mid, 1])
    assert r.std() < 0.03                        # 0.106 before
    assert r.mean() == pytest.approx(2.5, abs=0.04)
    assert np.allclose(x[free == 0], v[free == 0], atol=1e-5)


def _slab(wave=0.0, n=61):
    """A rounded slab whose top carries dimples."""
    m = trimesh.creation.box(extents=(24, 24, 6))
    while m.edges_unique_length.max() > 0.8:
        m = m.subdivide()
    v = np.asarray(m.vertices).copy()
    core = np.clip(v, [-9, -9, 0], [9, 9, 0])    # rounded by 3 all round
    d = v - core
    v = core + 3.0 * d / np.linalg.norm(d, axis=1)[:, None]
    top = v[:, 2] > 2.5
    v[top, 2] += wave * np.sin(v[top, 0] * 1.7) * np.sin(v[top, 1] * 1.3)
    return trimesh.Trimesh(v, m.faces, process=False)


def test_a_dimpled_flat_becomes_one_plane():
    m = _slab(wave=0.1)
    before = np.asarray(m.vertices).copy()
    fairform.fair_iso(m, 1.0)
    v = np.asarray(m.vertices)
    mid = (np.abs(before[:, :2]).max(1) < 7) & (before[:, 2] > 2)
    assert np.ptp(v[mid, 2]) < 1e-3              # 0.2 before
    assert m.is_watertight and np.linalg.norm(v - before, axis=1).max() < 0.7


def test_a_tongue_of_a_flat_is_let_go():
    """A disc with a strip three and a half cells wide running out of it, in a surface that falls away beside both."""
    x, y = np.meshgrid(np.linspace(-20, 20, 81), np.linspace(-20, 20, 81), indexing="ij")
    off = np.minimum(np.hypot(x, y) - 8.0, np.where(x > 0, np.abs(y) - 1.75, 99.0)).clip(0.0)
    v = np.stack([x, y, -0.3 * off], -1).reshape(-1, 3)
    i = (np.arange(80)[:, None] * 81 + np.arange(80)).ravel()
    f = np.concatenate([np.stack([i, i + 81, i + 82], 1), np.stack([i, i + 82, i + 1], 1)])
    free = (np.abs(v[:, :2]).max(1) < 18).astype(float)
    flat, _ = fairform.flats(v, f, free, 1.0, 1.0 / 3)
    assert flat[np.hypot(v[:, 0], v[:, 1]) < 3].all() and not flat[(v[:, 0] > 11) & (np.abs(v[:, 1]) < 1)].any()


def test_a_wide_curve_is_not_flattened():
    s = trimesh.creation.icosphere(subdivisions=5, radius=15.0)
    v, f = np.asarray(s.vertices), np.asarray(s.faces)
    flat, _ = fairform.flats(v, f, np.ones(len(v)), 1.0, 1.0 / 3)
    x = fairform.fair(v, f, np.ones(len(v)), 1.0, 1.0 / 3)
    assert not flat.any()
    assert np.abs(np.linalg.norm(x, axis=1) - 15.0).max() < 0.03


def test_it_stays_inside_the_design_space():
    v, f = _rod(ripple=0.3)
    space = Box([-10, -2.45, -5], [10, 10, 40])
    v[:, 1] = np.maximum(v[:, 1], -2.45)
    x = fairform.fair(v, f, np.ones(len(v)), 1.0, 1.0 / 3, within=[space])
    assert space.sdf(x).max() < 0.02


def test_a_chip_is_named_and_a_smooth_form_is_not():
    from types import SimpleNamespace

    from loadpath import surfaceread
    from loadpath.unevenness import read

    space = Box([-30, -30, -30], [30, 30, 30])
    study = SimpleNamespace(preserve=[], keep_out=[], design_space=[space])
    m = trimesh.creation.icosphere(subdivisions=5, radius=10.0)
    assert read(study, m, 3.0)["spots"] == []
    v = np.asarray(m.vertices).copy()
    chip = np.linalg.norm(v - [0, 0, 10], axis=1)
    v[:, 2] -= 1.2 * np.maximum(1 - chip / 1.6, 0)
    m = trimesh.Trimesh(v, m.faces, process=False)
    assert surfaceread._ragged(m) == ([], False)      # drawn or generated: not known
    m.metadata["generatedSurface"] = read(study, m, 3.0)
    found, read_ = surfaceread._ragged(m)
    assert read_ and np.linalg.norm(np.array(found[0]["at"]) - [0, 0, 9]) < 2.5


def test_a_thin_strut_is_not_pinched_at_its_ends():
    from skimage.measure import marching_cubes

    h = 0.25
    g = np.stack(np.meshgrid(*[np.arange(-n, n + h / 2, h) for n in (9, 4, 4)], indexing="ij"), -1)
    strut = np.hypot(g[..., 1], g[..., 2]) - 0.7                       # 1.4 cells thick
    ends = np.min([np.linalg.norm(g - [x, 0, 0], axis=-1) - 3.0 for x in (-5.5, 5.5)], axis=0)
    d = np.where(np.abs(g[..., 0]) < 5.5, np.minimum(strut, ends), ends)
    v, f, _, _ = marching_cubes(d, 0.0, spacing=(h, h, h))
    m = trimesh.Trimesh(v - [9, 4, 4], f[:, ::-1])
    if m.volume < 0:
        m.invert()
    v = np.asarray(m.vertices).copy()
    waist = np.abs(v[:, 0]) < 2.0
    half = fairform.half_thickness(v, np.asarray(m.faces), 5.0)
    # the mesh's own steps make a strut this thin read low, never high
    assert half[waist] == pytest.approx(0.65, abs=0.12) and np.median(half[np.abs(v[:, 0]) > 5.5]) > 2.5
    before = np.hypot(v[waist, 1], v[waist, 2]).min()
    fairform.fair_iso(m, 1.0)
    after = np.asarray(m.vertices)
    assert np.hypot(after[waist, 1], after[waist, 2]).min() > 0.93 * before


def test_the_wavy_edge_of_a_thin_plate_is_smoothed_along_it():
    from skimage.measure import marching_cubes

    h = 0.25
    g = np.stack(np.meshgrid(np.arange(-9, 9.1, h), np.arange(-6, 6.1, h), np.arange(-2, 2.1, h), indexing="ij"), -1)
    edge = g[..., 1] - 0.15 * np.sin(2 * np.pi * g[..., 0] / 3.0)              # three cells a wave, one cell thick
    q = np.stack([np.maximum(edge, -4.0 - g[..., 1]), np.abs(g[..., 0]) - 8.0, np.abs(g[..., 2]) - 0.5], -1) + 0.4
    d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - 0.4
    v, f, _, _ = marching_cubes(d, 0.0, spacing=(h, h, h))
    m = trimesh.Trimesh(v - [9, 6, 2], f[:, ::-1])
    if m.volume < 0:
        m.invert()
    v, volume = np.asarray(m.vertices).copy(), m.volume
    rim = (np.abs(v[:, 0]) < 5) & (np.abs(v[:, 2]) < 0.1) & (v[:, 1] > -1)
    fairform.fair_iso(m, 1.0)
    after = np.asarray(m.vertices)
    assert after[rim, 1].std() < 0.65 * v[rim, 1].std()      # 0.54; 0.83 smoothed by the plate's thickness alone
    assert m.volume == pytest.approx(volume, rel=0.02)


def test_edges_are_turned_to_run_along_a_ridge():
    from skimage.measure import marching_cubes

    g = np.stack(np.meshgrid(*[np.arange(-8.0, 9.0)] * 3, indexing="ij"), -1)
    k = np.array([2.0, 1.0, 0.0]) / 5 ** 0.5
    x = np.clip(g @ k, -4, 4)
    v, f, _, _ = marching_cubes(np.linalg.norm(g - x[..., None] * k, axis=-1) - 2.0, 0.0)      # a rod two cells in radius
    before = trimesh.Trimesh(v, f, process=False)
    after = trimesh.Trimesh(v, fairform.lay_edges(v, f), process=False)
    assert after.is_watertight and after.is_winding_consistent and np.array_equal(after.vertices, v)

    def off(m):    # degrees the faces are off the rod's own surface
        c = m.triangles_center - 8.0
        r = c - np.clip(c @ k, -4, 4)[:, None] * k
        a = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", m.face_normals, r)) / np.linalg.norm(r, axis=1), 0, 1)))
        return np.average(a, weights=m.area_faces), np.percentile(a[m.area_faces > 0.05], 95)

    assert off(after)[0] < 0.85 * off(before)[0] and off(after)[1] < off(before)[1], (off(before), off(after))
