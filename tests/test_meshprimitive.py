"""A primitive must explain the entire patch, including triangle interiors."""
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import meshprimitive as snap, step


def _grid(kind, n=17):
    u, v = np.meshgrid(np.linspace(-.7, .7, n), np.linspace(-.6, .6, n), indexing="ij")
    if kind == "plane":
        x, y, z = 10*u, 10*v, 0*u
    elif kind == "cylinder":
        x, y, z = 10*np.cos(u), 10*np.sin(u), 20*v
    elif kind == "cone":
        x, y, z = (10+2*v)*np.cos(u), (10+2*v)*np.sin(u), 20*v
    elif kind == "sphere":
        x, y, z = 10*np.cos(v)*np.cos(u), 10*np.cos(v)*np.sin(u), 10*np.sin(v)
    elif kind == "torus":
        x, y, z = (15+5*np.cos(v))*np.cos(u), (15+5*np.cos(v))*np.sin(u), 5*np.sin(v)
    elif kind == "extrusion":
        x, y, z = 12*u, 10*v, 12*u**3 + 2*u**2
    else:
        x, y, z = 12*u, 10*v, 7*u*v
    rotation = trimesh.transformations.rotation_matrix(.63, [1., 2., 3.])[:3, :3]
    return np.stack((x, y, z), axis=-1) @ rotation + np.array([30., -7., 16.])


def _mesh(grid):
    m, n = grid.shape[:2]
    a = np.arange(m*n).reshape(m, n)[:-1, :-1].ravel()
    faces = np.vstack((np.column_stack((a, a+n, a+1)), np.column_stack((a+1, a+n, a+n+1))))
    return trimesh.Trimesh(grid.reshape(-1, 3), faces, process=False)


def test_exact_supports_in_a_rotated_frame():
    for kind in snap.KINDS:
        grid = _grid(kind)
        fit = snap.fit_primitive(grid, 1e-5)
        assert fit is not None and fit.kind == kind, kind
        np.testing.assert_allclose(fit.project(grid), grid, rtol=0., atol=1e-5)
        uv = fit.uv(grid)
        np.testing.assert_allclose(fit.geom.Value(*uv[4, 8]).Coord(), grid[4, 8], rtol=0., atol=1e-5)
        # Arbitrary, asymmetric interior rectangle. Check between arc poles.
        lo, hi = uv.min((0, 1)), uv.max((0, 1))
        lo, hi = lo+.14*(hi-lo), hi-.23*(hi-lo)
        surface = fit.surface(lo, hi)
        t = np.array([[.14, .8], [.66, .25], [.7, .32]])
        expected_uv = lo + t*(hi-lo)
        angular = 2 if kind in ("sphere", "torus") else int(kind in ("cylinder", "cone"))
        for i in range(angular):
            x = (2*t[:, i]-1)*np.tan((hi[i]-lo[i])/4)
            expected_uv[:, i] = .5*(lo[i]+hi[i]) + 2*np.arctan(x)
        np.testing.assert_allclose(surface(*t.T, grid=False), fit.evaluate(expected_uv), rtol=0., atol=1e-10)


def test_trimmed_faces_and_triangle_displacement_bound():
    for kind in snap.KINDS:
        mesh = _mesh(_grid(kind))
        pair = snap.snap_panel(mesh, .1, kinds=(kind,))
        assert pair is not None, kind
        fit, face = pair
        assert step.shape_valid(face)
        uv = fit.uv(mesh.vertices)
        assert fit.peak <= fit.bound + 1e-12 and fit.bound <= .1
        for b in [[.5, .5, 0.], [.1, .2, .7], [.3, .4, .3]]:
            sample = fit.evaluate(np.einsum("k,nkj->nj", b, uv[mesh.faces]))
            reference = np.einsum("k,nkj->nj", b, mesh.triangles)
            assert np.linalg.norm(sample-reference, axis=1).max() <= fit.bound + 1e-11


def test_exact_vertices_do_not_prove_interior_agreement():
    grid = _grid("cylinder", 6)
    assert snap.fit_primitive(grid, 1e-6).kind == "cylinder"
    rows = []
    assert snap.snap_panel(_mesh(grid), .01, kinds=("cylinder",), diagnostics=rows) is None
    assert rows[0]["bound"] >= rows[0]["peak"] > .01 and not rows[0]["accepted"]


def test_crown_and_outlier_respect_the_peak_budget():
    u, v = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 9))
    points = np.stack((10*u, 20*v, .45*(1-u*u)*(1-v*v)), axis=-1)
    fit = snap.fit_primitive(points, .25)
    assert fit.kind == "plane"
    np.testing.assert_allclose(fit.project(points)[..., 2], .225)
    cloud = points.reshape(-1, 3)
    assert snap.fit_primitive(cloud, .25, kinds=("plane",)).kind == "plane"
    cloud[len(cloud)//2, 2] = 1.
    assert snap.fit_primitive(cloud, .25, kinds=("plane",)) is None
    assert snap.fit_primitive(_grid("saddle"), .1) is None


def test_invalid_inputs_and_folded_winding_are_rejected():
    grid = _grid("plane", 5)
    with np.testing.assert_raises(ValueError):
        snap.fit_primitive(grid, np.inf)
    with np.testing.assert_raises(ValueError):
        snap.fit_primitive(np.zeros((8, 3)))
    with np.testing.assert_raises(ValueError):
        snap.fit_primitive(grid, kinds=("invalid",))
    mesh = _mesh(grid)
    mesh.faces[0] = mesh.faces[0, ::-1]
    assert snap.snap_panel(mesh, kinds=("plane",)) is None


def test_minimax_retry_and_independent_validation():
    x, y = np.meshgrid(np.arange(-5., 6.), np.arange(-5., 6.))
    cap = np.c_[x.ravel(), y.ravel(), np.sqrt(100 - x.ravel()**2 - y.ravel()**2)]
    cap[len(cap)//2, 2] += .18
    kw = dict(kinds=("sphere",))
    assert snap.fit_primitive(cap, .1, **kw) is None
    report = []
    s = snap.fit_primitive(cap, .1, minimax=True, validation=[[0., 0., 10.]], diagnostics=report, **kw)
    assert s is not None and s.peak <= .1 and report[0]["validationPeak"] <= .1
    assert snap.fit_primitive(cap, .1, minimax=True, validation=[[0., 0., 9.82]], **kw) is None
    with np.testing.assert_raises(ValueError):
        snap.fit_primitive(cap, .1, validation=np.empty((0, 3)))

    # A dense cluster around one edge skews the PCA normal. The four
    # corners and the interior all lie within a flat slab of width .18.
    corners = np.array([[i, j, .09] for i in (-5, 5) for j in (-5, 5)])
    cloud = np.vstack([corners, np.c_[x.ravel(), y.ravel(), .09*np.sign(x.ravel())]])
    assert snap.fit_primitive(cloud, .1, kinds=("plane",)) is None
    plane = snap.fit_primitive(cloud, .1, kinds=("plane",), minimax=True)
    assert plane and plane.peak <= .1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)


def test_partial_panel_field_tapers_into_unread_faces():
    from loadpath.primitiveread import Mesh

    grid = _grid("plane")
    mesh = _mesh(grid)
    measured = Mesh(mesh)
    delta = np.zeros_like(measured.C)
    # Half the panel carries a translation, the other half has no support.
    read = mesh.faces.max(axis=1) < len(mesh.vertices) // 2
    delta[read] = mesh.face_normals[read]
    shift = snap._panel_field(measured, delta)
    motion = shift @ mesh.face_normals[0]
    assert np.isclose(motion[0], 1)
    assert 0 < motion[len(motion) // 2] < 1
    assert motion[-1] == 0
    np.testing.assert_array_equal(snap.denoise_primitives(mesh).vertices, mesh.vertices)


def test_panel_motion_backs_off_before_inverting_a_face():
    mesh = trimesh.creation.box()
    original = mesh.vertices.copy()
    shift = np.zeros_like(original)
    shift[0] = -3 * original[0]
    result = snap._move_panels(mesh, shift)
    np.testing.assert_array_equal(mesh.vertices, original)
    np.testing.assert_array_equal(result.faces, mesh.faces)
    assert (np.sum(mesh.face_normals * result.face_normals, axis=1) > 0).all()
    assert 0 < np.linalg.norm(result.vertices[0] - original[0]) < 3 * np.linalg.norm(original[0])


def test_coarse_panel_fit_uses_only_trusted_regions(monkeypatch):
    from loadpath import primitiveread as reader

    mesh = trimesh.creation.box()
    original = mesh.vertices.copy()
    top = mesh.face_normals[:, 2] > 0
    plane = reader.Surface("plane", [0, 0, .4], [0, 0, 1])
    labels = np.where(top, 0, -1)
    monkeypatch.setattr(reader, "noise_level", lambda m: (.1, labels, [plane], True))
    monkeypatch.setattr(reader, "trusted", lambda *args: (labels, [plane], .1, 1.))
    result = snap.denoise_primitives(mesh)
    np.testing.assert_array_equal(mesh.vertices, original)
    np.testing.assert_array_equal(result.vertices[:, :2], original[:, :2])
    assert result.is_volume
    # The unread bottom only sees the correction through the spatial kernel.
    dz = result.vertices[:, 2] - original[:, 2]
    assert dz[original[:, 2] > 0].mean() < dz[original[:, 2] < 0].mean() < 0
