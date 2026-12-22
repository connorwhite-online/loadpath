"""
Symmetry of generated meshes (loadpath/symmetry.py): find the mirror planes
and axis of revolution of the bench forms (loadpath/benchmarks/generated.py)
to within the lump sigma, reject a form with none, find a partial symmetry,
take no axis that is far worse than a mirror of the same mesh (one lump
level), and average a mesh with its images (distance to the clean form
must fall). About a minute.

Run: `python3 tests/test_symmetry.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import trimesh  # noqa: E402
from scipy import ndimage  # noqa: E402

from loadpath import symmetry as S  # noqa: E402
from loadpath.benchmarks.generated import _march, _smax, generate, to_truth  # noqa: E402

_CACHE = {}


def _mesh(form, level="typical", seed=0):
    if (form, level, seed) not in _CACHE:
        _CACHE[(form, level, seed)] = generate(form, level, seed, pitch=1.0)
    return _CACHE[(form, level, seed)]


def _syms(form, level="typical", seed=0):
    key = ("syms", form, level, seed)
    if key not in _CACHE:
        _CACHE[key] = S.find_symmetries(_mesh(form, level, seed)[0])
    return _CACHE[key]


def _plane_err(sym, info):
    """(angle deg, offset mm) to the nearest true mirror."""
    best = None
    for p, n in info["mirrors"]:
        n = np.asarray(n, float)
        ang = np.degrees(np.arccos(min(1.0, abs(sym.normal @ n))))
        off = abs((sym.point - np.asarray(p)) @ n)
        if best is None or ang < best[0]:
            best = (ang, off)
    return best


def test_mouse_mirror_found_within_noise():
    m, info = _mesh("mouse")
    syms = _syms("mouse")
    assert [s.kind for s in syms] == ["mirror"], [(s.kind, s.normal) for s in syms]
    ang, off = _plane_err(syms[0], info)
    # the bench's warp moves the true plane by up to `warp` mm; the lumps by sigma / sqrt(N_eff)
    assert off < info["warp"] and ang < 1.0, (ang, off)
    # per-side sigma implied by the mismatch is the lump level (less: the gradient of the lumped field
    # displaces the surface by lumps / |grad F|, and the plane is fitted)
    assert 0.5 * info["lumps"] < syms[0].noise < 1.2 * info["lumps"], syms[0].noise
    assert syms[0].coverage > 0.95


def test_remote_two_mirrors():
    m, info = _mesh("remote")
    syms = [s for s in _syms("remote") if s.kind == "mirror"]
    for p, n in info["mirrors"]:
        n = np.asarray(n, float)
        near = [s for s in syms if abs(s.normal @ n) > 0.999]
        assert near, ("mirror not found", n)
        assert abs((near[0].point - np.asarray(p)) @ n) < info["warp"] + 0.2


def test_bottle_axis_and_no_axis_mirrors():
    m, info = _mesh("bottle")
    syms = _syms("bottle")
    assert [s.kind for s in syms] == ["axis"], [(s.kind, s.normal) for s in syms]
    p, a = info["axis"]
    s = syms[0]
    assert abs(s.normal @ np.asarray(a, float)) > 0.998
    q = s.point - np.asarray(p)
    assert np.linalg.norm(q - (q @ np.asarray(a)) * np.asarray(a)) < info["warp"] + 0.2


def test_asymmetric_form_has_none():
    # a box, a sphere and a tilted cylinder, unevenly placed: no mirror, no axis (a pebble within a lump's
    # size of symmetric would be a symmetric form to this test, as it should)
    box = trimesh.creation.box((40, 22, 12))
    sph = trimesh.creation.icosphere(subdivisions=3, radius=13.0)
    sph.apply_translation([22, 9, 8])
    cyl = trimesh.creation.cylinder(radius=5.0, height=36.0, sections=48)
    cyl.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 2, 0.3]))
    cyl.apply_translation([-14, -6, 10])
    m = trimesh.util.concatenate([box.subdivide().subdivide().subdivide(), sph, cyl.subdivide().subdivide()])
    assert S.find_symmetries(m) == []


def _lumped(sdf, seed, mirror_exact, half=(30, 30, 52), pitch=1.0):
    """A form as the bench's generator hands it over (melt 0.8, lumps 0.4 mm at 12 mm, march, jitter 0.03),
    on a grid whose y nodes mirror about y = 0 so the lumps can be made mirror-exact, as some generators
    make a character's two halves."""
    rng = np.random.default_rng(seed)
    n = (2 * np.ceil(np.asarray(half) / pitch)).astype(int) + 1
    lo = -(n - 1) / 2 * pitch + np.array([0.37, 0.0, 0.37]) * pitch
    G = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * pitch for i in range(3)], indexing="ij"), -1)
    F = ndimage.gaussian_filter(sdf(G.reshape(-1, 3)).reshape(n), 0.8 / pitch)
    N = ndimage.gaussian_filter(rng.standard_normal(n), 12.0 / (2 * np.pi) / pitch)
    if mirror_exact:
        N = N + N[:, ::-1]
    m = _march(F + N * 0.4 / N.std(), lo, pitch)
    m.vertices = m.vertices + rng.normal(0, 0.03, m.vertices.shape)
    return m


def _ellipsoid(P, c, r):
    return (np.linalg.norm((P - np.asarray(c, float)) / np.asarray(r, float), axis=1) - 1.0) * min(r)


def test_mirror_exact_figure_takes_no_axis():
    # an elongated figure, body and head of elliptic section (13 x 17 mm: no revolution), a stalk and a leaf
    # on one side; mirror-exact as a generated character came (pikmin: mirror 0.044 mm, a false axis 32x
    # worse that made the fit a spindle). The axis fit leans to the leaf, out of the mirror plane.
    def figure(P):
        d = _ellipsoid(P, (0, 0, -18), (13, 17, 28))
        for c, r in [((0, 0, 24), (14, 16, 17)), ((0, 2, 42), (2, 2, 5)), ((0, 14, 47), (3, 9, 2.5))]:
            d = -_smax(-d, -_ellipsoid(P, c, r), 2.0)
        return d
    syms = S.find_symmetries(_lumped(figure, 0, mirror_exact=True))
    assert [s.kind for s in syms] == ["mirror"], [(s.kind, s.normal, s.scale) for s in syms]
    assert abs(syms[0].normal[1]) > 0.999


def test_lumped_revolution_keeps_its_axis():
    def revolution(P):
        z = P[:, 2]
        return np.maximum(0.9 * (np.hypot(P[:, 0], P[:, 1]) - 14.0 - 4.0 * np.sin(z / 12.0) + 0.002 * z ** 2),
                          np.abs(z) - 45.0)
    syms = S.find_symmetries(_lumped(revolution, 0, mirror_exact=False))
    assert [s.kind for s in syms] == ["axis"], [(s.kind, s.normal, s.scale) for s in syms]
    assert abs(syms[0].normal[2]) > 0.998


def _revolution(P):
    z = P[:, 2]
    return np.maximum(0.9 * (np.hypot(P[:, 0], P[:, 1]) - 14.0 - 4.0 * np.sin(z / 12.0) + 0.002 * z ** 2),
                      np.abs(z) - 45.0)


def test_revolution_keeps_its_axis_where_the_neff_test_dropped_it():
    # pitch 1.5, seed 1: the F test on a 1/e N_eff against the best mirror (0.396 against the axis's 0.532)
    # dropped the axis of a true revolution and kept seven mirrors through it
    syms = S.find_symmetries(_lumped(_revolution, 1, mirror_exact=False, pitch=1.5))
    assert [s.kind for s in syms] == ["axis"], [(s.kind, s.scale) for s in syms]


def test_twisted_elliptic_section_is_no_axis():
    # a section r = R(z) + 1 mm cos(2 theta - z / 30): matches at pi (2-fold), 3x worse at the other turns, no
    # mirror through the axis. Its pi-mismatch alone is lump level; the axis must hold at every turn.
    def twisted(P):
        z = P[:, 2]
        R = 14.0 + 4.0 * np.sin(z / 12.0) - 0.002 * z ** 2 + 1.0 * np.cos(2 * np.arctan2(P[:, 1], P[:, 0]) - z / 30.0)
        return np.maximum(0.9 * (np.hypot(P[:, 0], P[:, 1]) - R), np.abs(z) - 45.0)
    syms = S.find_symmetries(_lumped(twisted, 0, mirror_exact=False))
    assert all(s.kind != "axis" for s in syms), [(s.kind, s.scale) for s in syms]


def test_block_rank_search_matches_explicit_resampling():
    # Unequal patch sizes and ties exercise both central ranks.
    rng = np.random.default_rng(37)
    for n in (157, 160):
        points = rng.normal(size=(n, 3))
        fields = [rng.normal(size=n), rng.integers(-4, 5, n).astype(float)]
        parts = S._blocks(points, S.N_BLOCKS)
        draws = np.random.default_rng(19)
        expected = []
        for _ in range(S.N_BOOT):
            k = draws.integers(0, len(parts), len(parts))
            idx = np.concatenate([parts[j] for j in k])
            expected.append([S._scale(field[idx]) for field in fields])
        np.testing.assert_array_equal(S._boot_scales(points, fields, 19), expected)


def test_block_bootstrap_sees_correlation():
    # a field with correlation length l on a sheet: the bootstrap spread of ln scale is larger than for the
    # same number of white samples, in the ratio sqrt(N_white / N_eff) the correlation implies
    from scipy import ndimage
    rng = np.random.default_rng(0)
    n = 160
    P = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2).astype(float)
    P = np.column_stack([P, np.zeros(len(P))])

    class C:
        pass
    ctx = C()
    ctx.S = P
    sds = {}
    for name, sig in (("white", 0.0), ("corr", 4.0)):
        f = rng.standard_normal((n, n))
        if sig:
            f = ndimage.gaussian_filter(f, sig, mode="wrap")
        sds[name] = S._ln_stat_sd(ctx, [f.ravel() / f.std()])[1]
    assert sds["corr"] > 2.0 * sds["white"], sds


def test_partial_symmetry_has_coverage_below_one():
    m, info = _mesh("mouse")
    box = trimesh.creation.box((14, 10, 8))
    box.apply_translation([5, 17, 40.0 - 4 + 4])      # an asymmetric detail on top, one side only
    both = trimesh.util.concatenate([m, box])
    syms = S.find_symmetries(both)
    assert syms and syms[0].kind == "mirror" and abs(syms[0].normal[1]) > 0.99
    assert syms[0].coverage < _syms("mouse")[0].coverage - 0.01


def test_symmetrize_halves_lump_variance_and_is_exact():
    m, info = _mesh("mouse")
    syms = _syms("mouse")
    before = to_truth(m, "mouse", pitch=0.5, n=6000)["rms"]
    out = S.symmetrize(m, syms)
    assert out.is_watertight and out.volume > 0
    after = to_truth(out, "mouse", pitch=0.5, n=6000)["rms"]
    assert before / after > 1.25, (before, after)          # sqrt(2) in the lump-dominated part
    from scipy.spatial import cKDTree
    P = out.vertices
    assert cKDTree(P).query(syms[0].image(P))[0].max() < 1e-4


def test_lump_spectrum_adds_up_and_peaks_near_the_wavelength():
    m, info = _mesh("mouse")
    sym = _syms("mouse")[0]
    sp = S.lump_spectrum(m, sym)
    power = (sp["rms"] ** 2).sum() + sp["below"] ** 2 + sp["above"] ** 2
    assert abs(np.sqrt(power) - sp["total"]) / sp["total"] < 0.05
    # an octave band holds the bench's wavelength (12 mm) around its peak
    k = int(np.argmax(sp["rms"]))
    lo, hi = sp["edges"][k], sp["edges"][k + 1]
    assert lo / 1.5 < info["wavelength"] < hi * 1.5, (lo, hi)


def test_a_low_pad_on_one_side_is_not_mirrored():
    """A pad 2 mm high on the top only, at 0.4 mm lumps: under the shape gate's bound (3.8 mm) and far
    wider than a lump, so the plane is found but does not carry the whole part (resurface.whole_symmetries)."""
    import manifold3d as mf
    import trimesh

    from loadpath.resurface import whole_symmetries
    from loadpath.symmetry import Symmetry

    def part(pad):
        m = mf.Manifold.cube((60, 40, 30), True)
        if pad:
            m = m + mf.Manifold.cube((24, 24, 4), True).translate((14, 0, 15))
        o = m.refine_to_length(2.0).to_mesh()
        return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts, process=False)

    top = Symmetry("mirror", np.zeros(3), np.array([0.0, 0.0, 1.0]), rms=0.57, noise=0.4, coverage=0.95, significance=10.0)
    assert whole_symmetries(part(False), [top], 0.05)[0] == [top]
    held, unheld = whole_symmetries(part(True), [top], 0.05)
    assert not held and unheld[0][1]["features"]


if __name__ == "__main__":
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"ok {name} ({time.time() - t:.1f}s)")
