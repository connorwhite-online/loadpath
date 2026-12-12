"""
Primary surface families (loadpath/families.py) against the generated-mesh
bench (loadpath/benchmarks/generated.py): the planes of the remote are found
at the truth offsets, the bottle is one revolution about z, the mouse's
dome is freeform and its base a plane, the lump sigma is measured within the
bench's `lumps`, and projecting onto the found surfaces brings the vertices
closer to the clean form.

Run: `python3 tests/test_families.py`. About a minute (meshes at pitch 1.0).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import trimesh  # noqa: E402

from loadpath import families  # noqa: E402
from loadpath.benchmarks import generated  # noqa: E402

_CACHE = {}


def _run(name, level="typical", seed=0):
    key = (name, level, seed)
    if key not in _CACHE:
        mesh, info = generated.generate(name, level, seed, pitch=1.0)
        _CACHE[key] = (mesh, info, families.surface_families(mesh, n_samples=12000))
    return _CACHE[key]


def _plane_near(fam, point, normal):
    """The plane region closest to (point, normal): (offset mm, angle deg)."""
    best = None
    n0 = np.asarray(normal, float)
    n0 /= np.linalg.norm(n0)
    for r in fam.regions:
        if r.kind != "plane":
            continue
        n, c = r.params["normal"], r.params["point"]
        ang = np.degrees(np.arccos(min(abs(n @ n0), 1.0)))
        off = abs((np.asarray(point, float) - c) @ n)
        if ang < 10 and (best is None or off < best[0]):
            best = (off, ang)
    return best


def _denoise(name, mesh, fam, n=6000):
    T = generated.truth(name)
    V = np.asarray(mesh.vertices)
    vreg = -np.ones(len(V), int)
    for i, r in enumerate(fam.regions):
        vreg[mesh.faces[r.faces].ravel()] = i
    rng = np.random.default_rng(0)
    vs = rng.choice(len(V), min(n, len(V)), replace=False)
    Vp = V[vs].copy()
    nf = np.zeros(len(vs), bool)
    for i, r in enumerate(fam.regions):
        if r.kind == "freeform":
            continue
        m = vreg[vs] == i
        if m.any():
            Vp[m] = fam.project(V[vs][m], i)
            nf |= m
    d0 = np.abs(trimesh.proximity.closest_point(T, V[vs][nf])[1])
    d1 = np.abs(trimesh.proximity.closest_point(T, Vp[nf])[1])
    return np.sqrt((d0 ** 2).mean()), np.sqrt((d1 ** 2).mean())


def test_remote_planes_and_sigma():
    mesh, info, fam = _run("remote")
    top = _plane_near(fam, (0, 0, 16), (0, 0, 1))
    bot = _plane_near(fam, (0, 0, 0), (0, 0, 1))
    assert top and top[0] < 0.3 and top[1] < 1.0, top
    assert bot and bot[0] < 0.3 and bot[1] < 1.0, bot
    assert _plane_near(fam, (0, 22, 8), (0, 1, 0)) is not None
    # the sigma is the lump RMS (plus the small warp and jitter): within 30 %
    assert abs(fam.sigma - info["lumps"]) < 0.3 * info["lumps"], (fam.sigma, info["lumps"])
    # the top plane must not be called anything but a plane
    ar = sum(r.area for r in fam.regions if r.kind == "plane")
    assert ar > 0.7 * mesh.area


def test_bottle_is_one_revolution_about_z():
    mesh, info, fam = _run("bottle")
    rev = [r for r in fam.regions if r.kind == "revolution"]
    assert rev, [r.kind for r in fam.regions]
    big = max(rev, key=lambda r: r.area)
    ax = big.params["axis"]
    assert np.degrees(np.arccos(abs(ax[2]))) < 1.0
    assert big.area > 0.7 * mesh.area
    assert _plane_near(fam, (0, 0, 0), (0, 0, 1)) is not None


def test_mouse_dome_is_freeform_base_is_plane():
    mesh, info, fam = _run("mouse")
    base = _plane_near(fam, (0, 0, 0), (0, 0, 1))
    assert base and base[0] < 0.3
    C = mesh.triangles_center
    dome = C[:, 2] > 8
    for i, r in enumerate(fam.regions):
        share = np.isin(np.flatnonzero(dome), r.faces).mean()
        if share > 0.5:
            assert r.kind == "freeform", (r.kind, share)
    assert abs(fam.sigma - info["lumps"]) < 0.4 * info["lumps"]


def test_projection_denoises():
    for name in ("remote", "bottle"):
        mesh, info, fam = _run(name)
        before, after = _denoise(name, mesh, fam)
        assert after < 0.8 * before, (name, before, after)


def test_noise_argument_and_labels():
    mesh, info, fam = _run("remote")
    fam2 = families.surface_families(mesh, noise=info["lumps"], n_samples=12000)
    assert fam2.labels.shape == (len(mesh.faces),)
    assert abs(fam2.sigma_used - info["lumps"]) < 1e-9
    assert (fam2.labels >= 0).all()
    pts = np.random.default_rng(0).normal(size=(5, 3))
    free = [i for i, r in enumerate(fam2.regions) if r.kind == "freeform"]
    for i in free:
        assert np.allclose(fam2.project(pts, i), pts)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
