"""
Symmetry of generated meshes (loadpath/symmetry.py): find the mirror planes
and axis of revolution of the bench forms (loadpath/benchmarks/generated.py)
to within the lump sigma, reject a form with none, find a partial symmetry,
and average a mesh with its images (distance to the clean form must fall).
About a minute.

Run: `python3 tests/test_symmetry.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import trimesh  # noqa: E402

from loadpath import symmetry as S  # noqa: E402
from loadpath.benchmarks.generated import generate, to_truth  # noqa: E402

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


if __name__ == "__main__":
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"ok {name} ({time.time() - t:.1f}s)")
