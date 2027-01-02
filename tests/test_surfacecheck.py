"""The exterior check: the surface that comes out is the surface that went in."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import surfacecheck as S                 # noqa: E402
from loadpath import surfacequality as Q               # noqa: E402
from loadpath.raster import Camera                     # noqa: E402
from loadpath.surfacing import Surface                 # noqa: E402


class _Panel(Surface):
    def _build(self):
        # Rendering uses the spline basis directly. Keep this test group
        # independent of the optional OpenCascade copy of the surface.
        return None


def test_zebra_quadratic_split_across_the_reflections():
    def parabola(a, b):
        return _Panel([[[x, a, .2*a*a], [x, (a+b)/2, .2*a*b], [x, b, .2*b*b]]
                       for x in (-1., 1.)], 1, 2)

    cam = Camera(direction="top", width=81, height=81, ortho=81 / 40)
    whole = Q.zebra_surface(parabola(-1., 1.), cam, n=(5, 17))
    split = Q.zebra_surfaces([parabola(-1., 0.), parabola(0., 1.)], cam, n=(5, 9))
    assert np.all(split < 255)
    np.testing.assert_allclose(split, whole, atol=1)


def test_zebra_crease_has_two_one_sided_reflections():
    # z = .04 |y|, with the two sides either separate or joined at a
    # C0 knot. No pixel centre is exactly on the fold.
    cam = Camera(direction="top", width=80, height=80, ortho=2.)
    poles = np.array([[[x, y, .04 * abs(y)] for y in (-1., 0., 1.)] for x in (-1., 1.)])
    split = [_Panel(poles[:, i:i+2], 1, 1) for i in (0, 1)]
    fold = _Panel(poles, 1, 1, vknots=[0., 0., .73, 1., 1.])
    for surfaces in (split, [fold]):
        for spline in (False, True):
            image = Q.zebra_surfaces(surfaces, cam, n=(2, 2), spline_normals=spline)
            assert np.all(image[:40] < 41) and np.all(image[40:] > 238)


def test_zebra_subdivides_curved_edges_without_a_dense_interior():
    # The two boundaries x = ±1/2 + y²/4 admit a pixel-centre test.
    # At n=2 the span midpoint gives two intervals. With 64 chords
    # per interval every pixel centre lands on an edge sample in y.
    poles = [[[x + dx, y, 0.] for y, dx in ((-1., .25), (0., -.25), (1., .25))]
             for x in (-.5, .5)]
    cam = Camera(direction="top", position=(0., 0., 3.), width=64, height=64, ortho=2.)
    j, i = np.indices((64, 64))
    expected = np.abs((i - 31.5)/32 - .25*((31.5 - j)/32)**2) < .5
    for panel in (_Panel(poles, 1, 2), _Panel(np.transpose(poles, (1, 0, 2)), 2, 1)):
        coarse = Q.zebra_surface(panel, cam, n=(2, 2))[:, :, 0] != 255
        assert np.any(coarse & ~expected) and np.any(~coarse & expected)
        grids, faces = Q._zebra_mesh(panel, (2, 2), 64, {})
        assert sum(len(u)*len(v) for u, v, _, _ in grids) == 9 + 8*63
        assert sum(map(len, faces)) == 8 + 8*63
        for steps in (0, 2):
            image = Q.zebra_surface(panel, cam, n=(2, 2), boundary_factor=64, ray_steps=steps)
            np.testing.assert_array_equal(image[:, :, 0] != 255, expected)
    for bad in (0, -1, 1.5, True, np.bool_(False)):
        with np.testing.assert_raises_regex(ValueError, "boundary_factor"):
            Q.zebra_surface(panel, cam, boundary_factor=bad)


def test_zebra_shares_only_matching_grid_layouts_and_preserves_triangle_order():
    # Both requests use 5 by 5 samples. Duplicating the crease gives
    # 5 by 6 sites on one patch and 6 by 5 on the other.
    poles = np.array([[[x, y, abs(y)] for y in (-1., 0., 1.)] for x in (-1., 1.)])
    knots = [0., 0., .5, 1., 1.]
    along_v = _Panel(poles, 1, 1, vknots=knots)
    along_u = _Panel(poles.transpose(1, 0, 2), 1, 1, uknots=knots)
    layouts = {}
    _, first = Q._zebra_mesh(along_v, (5, 5), 1, layouts)
    _, other = Q._zebra_mesh(along_u, (5, 5), 1, layouts)
    _, repeat = Q._zebra_mesh(along_v, (5, 5), 1, layouts)
    assert first is repeat
    blocks = [(30*i, block) for i, mesh in enumerate((first, other, repeat)) for block in mesh]
    faces = Q._zebra_indices(blocks, 90)
    # All lower triangles precede all upper triangles within a patch.
    # Equal depth keeps the earlier triangle, so the order matters.
    expected = []
    for base, stride in [(0, 6), (30, 5), (60, 6)]:
        corners = [base + i for i in range(30 - stride) if (i+1) % stride]
        expected.extend((i, i+stride, i+stride+1) for i in corners)
        expected.extend((i, i+stride+1, i+1) for i in corners)
    np.testing.assert_array_equal(faces, expected)


def test_zebra_indices_widen_before_a_vertex_offset_overflows():
    limit = int(np.iinfo(np.int32).max)
    triangle = np.array([[0, 1, 2]])
    for last, dtype in [(limit, np.int32), (limit + 1, np.int64)]:
        faces = Q._zebra_indices([(last - 2, triangle)], last + 1)
        assert faces.dtype == dtype
        np.testing.assert_array_equal(faces, [[last - 2, last - 1, last]])


def test_zebra_owners_allow_the_last_global_triangle_and_background():
    # One stored layout can stand for many more triangles in draw order.
    faces = np.array([[0, 1, 2]])
    limit = int(np.iinfo(np.int32).max)
    for last, dtype in [(0, np.int32), (limit, np.int32), (limit + 1, np.int64)]:
        mapping = None if not last else (np.array([last, last + 1]), np.array([0, last]), np.array([0, 3]))
        owner = Q._zebra_owners((1, 2), faces, mapping)
        assert owner.dtype == dtype
        owner[0, 1] = last
        np.testing.assert_array_equal(owner, [[-1, last]])


def test_zebra_reuses_sampling_grids_only_for_matching_native_knots():
    from unittest.mock import patch

    def panel(cls, i, knot):
        poles = [[[x + i, y, .1*abs(y) + .03*i*y] for y in (-1., 0., 1.)] for x in (0., 1.)]
        return cls(poles, 1, 1, vknots=[0., 0., knot, 1., 1.])

    # Equal grid sizes can place the two sides of a fold at different
    # parameters. The subclass must still get its own input arrays.
    knots = (.3, .7, .3, .7, .3)
    reference = [panel(_Panel, i, k) for i, k in enumerate(knots)]
    with patch.object(Surface, "_build", return_value=None):
        panels = [panel(Surface, i, k) for i, k in enumerate(knots[:-1])] + reference[-1:]
    cam = Camera(direction="top", width=81, height=37)
    for factor, spline in ((1, False), (3, True)):
        opts = dict(n=(4, 5), spline_normals=spline, boundary_factor=factor)
        expected = Q.ZebraView(reference, cam, **opts)._rays
        with patch.object(Q, "_zebra_mesh", wraps=Q._zebra_mesh) as mesh:
            actual = Q.ZebraView(panels, cam, **opts)._rays
        assert [call.args[0] for call in mesh.call_args_list] == [panels[0], panels[1], panels[4]]
        np.testing.assert_array_equal(actual, expected)


def test_zebra_repeated_layout_keeps_global_triangle_owners_and_interpolation():
    from unittest.mock import patch
    from loadpath import raster

    def panel(x0, slope, knot=None):
        ys = (-1., 1.) if knot is None else (-1., 0., 1.)
        poles = [[[x + x0, y, slope*abs(y)] for y in ys] for x in (-.5, .5)]
        return _Panel(poles, 1, 1, vknots=None if knot is None else [0., 0., knot, 1., 1.])

    # The middle patch has fewer triangles. The two creases share a
    # layout but have different UVs. The final copy loses every depth tie.
    left = panel(-1., .1, .25)
    panels = [left, panel(0., 0.), panel(1., .3, .5), left]
    cam = Camera(direction="top", width=33, height=23, position=(0., 0., 4.), fov=50.)
    opts = dict(n=(5, 9), boundary_factor=3, edge_supersample=3, sample_pattern="rotated")

    def expanded(meshes, count):
        return np.concatenate([block + start for start, layout in meshes for block in layout]), None

    for spline in (False, True):
        with patch.object(raster, "_raster", wraps=raster._raster) as draw:
            with patch.object(Q, "_zebra_topology", expanded):
                expected = Q.ZebraView(panels, cam, spline_normals=spline, **opts)
            actual = Q.ZebraView(panels, cam, spline_normals=spline, **opts)
        full, full_edge, packed, packed_edge = draw.call_args_list
        ends = packed.kwargs["face_map"][0]
        assert len(packed.kwargs["faces"]) == ends[1] < ends[-1]
        owner = packed.args[4]
        assert owner.dtype == packed_edge.args[4].dtype == packed_edge.args[7].dtype == np.int32
        assert set(np.searchsorted(ends, owner[owner >= 0], side="right")) == {0, 1, 2}
        for before, after in ((full, packed), (full_edge, packed_edge)):
            np.testing.assert_array_equal(before.args[3], after.args[3])
            np.testing.assert_array_equal(before.args[4], after.args[4])
        np.testing.assert_array_equal(actual._rays, expected._rays)


def test_zebra_shares_only_matching_derivative_grids_across_creased_patches():
    from unittest.mock import patch

    # Equal grid dimensions, different knot locations. The second copy of
    # each grid belongs to a different part of the projected mesh.
    panels = []
    for i, knot in enumerate((.3, .3, .7, .3, .7)):
        poles = [[[x + i, y, y*y*.1 + x*y*.03] for y in (-1., -.5, 0., .5, 1.)]
                 for x in (0., 1.)]
        panels.append(_Panel(poles, 1, 2, vknots=[0., 0., 0., knot, knot, 1., 1., 1.]))

    def expanded(patches):
        full = [np.column_stack((np.repeat(a, len(b)), np.tile(b, len(a))))
                for grids in patches for a, b in grids]
        return np.concatenate(full), None

    cam = Camera(direction="top", width=91, height=43)
    opts = dict(n=(4, 5), spline_normals=True, boundary_factor=3, edge_supersample=2)
    with patch.object(Q, "_zebra_parameters", wraps=Q._zebra_parameters) as pack:
        rays = Q.ZebraView(panels, cam, **opts)._rays
    grids, = pack.call_args.args
    uv, _ = Q._zebra_parameters(grids)
    np.testing.assert_array_equal(uv, expanded([grids[0], grids[2]])[0])
    with patch.object(Q, "_zebra_parameters", expanded):
        np.testing.assert_array_equal(rays, Q.ZebraView(panels, cam, **opts)._rays)


def test_zebra_packs_grid_normals_into_the_interpolation_table():
    from unittest.mock import patch

    # A rational fold and its two boundary fans need different derivative
    # sites from the flat patch. Preserve both sides of the repeated knot.
    poles = [[[x, y, x*abs(y)/4] for y in (-1., 0., 1.)] for x in (-1., 0.)]
    fold = dict(vknots=[0., 0., .43, 1., 1.], weights=[[1., .75, 1.], [1., 1.5, 1.]])
    panels = [_Panel(poles, 1, 1, **fold), _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (0., 1.)], 1, 1)]
    expected = []
    for panel, settings in zip(panels, (fold, {})):
        local = _Panel(Q._normal_poles(panel), 1, 1, **settings)
        grids, _ = Q._zebra_mesh(panel, (7, 9), 3, {})
        for _, _, a, b in grids:
            expected.append(Q._zebra_normals(local.derivative(a, b, du=1), local.derivative(a, b, dv=1)))

    camera = Camera(direction="top", width=31, height=27)
    with patch.object(Q, "_scan_cross", wraps=Q._scan_cross) as cross, patch.object(Q, "_raster_rays") as draw:
        sample = Q._project_zebra(panels, camera, (7, 9), False, 0, 3, 1, "grid")
        sample(1)
    values = draw.call_args.args[2]
    np.testing.assert_array_equal(values, np.concatenate(expected))
    assert cross.call_count == len(expected)
    for call in cross.call_args_list:
        assert np.shares_memory(values, call.kwargs["out"])


def test_zebra_custom_derivative_cannot_broadcast_one_normal_across_a_grid():
    class ShortGrid(_Panel):
        def derivative(self, *args, **kwargs):
            return super().derivative(*args, **kwargs)[:1, :1]

    panel = ShortGrid([[[x, y, 0.] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    with np.testing.assert_raises_regex(ValueError, "one value per vertex"):
        Q.zebra_surface(panel, Camera(direction="top", width=9, height=9), n=(3, 3))


def test_zebra_boundary_fans_preserve_crease_sides_and_patch_indices():
    cam = Camera(direction="top", width=48, height=48, ortho=2.)
    flat = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-1., 0.)], 1, 1)
    fold = _Panel([[[x, y, .04*abs(y)] for y in (-1., 0., 1.)] for x in (0., 1.)],
                  1, 1, vknots=[0., 0., .73, 1., 1.])
    for spline in (False, True):
        options = dict(n=(5, 7), boundary_factor=3, spline_normals=spline)
        image = Q.zebra_surfaces([flat, fold], cam, **options)
        assert np.all(image[:, :24] == 140)
        assert np.all(image[:24, 24:] < 41) and np.all(image[24:, 24:] > 238)
        first = next(Q.zebra_sweep([fold, flat], cam, 2, **options))
        np.testing.assert_array_equal(first, image)


def test_zebra_scan_and_camera_resolve_nearly_vertical_strip_lights():
    # z = -m*y reflects toward (0, 2m, 1-m²), almost along the strip.
    # Subtracting sin² from 1 in the projected up vector can turn a
    # white stripe dark. Probe both sides of vertical and the fallback
    # to camera right inside the near-parallel interval.
    m = 1 - 2.**-25
    panel = _Panel([[[x, y, -m*y] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    cam = Camera(direction="top", width=8, height=8, ortho=2.)
    angles = [89.999999, 90.000001, 89.9999999, -90.0000001]
    lights = Q.zebra_scan(panel, 8, 8, angles, 10.5, phase=.31)
    for image, deg, sign in zip(lights, angles, [1., -1., -1., 1.], strict=True):
        theta = np.deg2rad(deg)
        angle = np.arctan2(sign * 2*m*np.cos(theta), sign * (1-m*m))
        gray = int(140 + 100*np.tanh(6*np.sin(10.5*angle + .31)))
        assert np.all(image == gray)
        axis = [np.cos(theta), np.sin(theta), 0.]
        projected = Q.zebra_surface(panel, cam, 10.5, axis, n=(2, 2), phase=.31)
        assert np.all(projected == gray)


def test_zebra_strip_frame_stays_perpendicular_in_an_oblique_view():
    cam = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    # Just outside the switch to projecting camera right, the up
    # residual is small but still determines the orientation.
    delta = 2*np.sqrt(np.finfo(float).eps)
    for sign in (-1., 1.):
        axis = cam.up + sign*delta*cam.right
        up, side = Q._stripe_axes(cam, axis)
        frame = np.stack([axis/np.linalg.norm(axis), up, side])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), rtol=0., atol=8*np.finfo(float).eps)
        assert sign * (up @ cam.right) < 0.


def test_zebra_stripe_angles_bound_projection_scratch_and_keep_the_branch_cut():
    from unittest.mock import patch
    from loadpath import surfacing

    cam = Camera(direction=(.2, .5, -1.), up=(0, 1, 0))
    rays = np.random.default_rng(2400).normal(size=(65, 3))
    rays[31:34] = [[1., 0., z] for z in (-1e-20, 0., 1e-20)]
    rays.setflags(write=False)
    for up, side in (Q._stripe_axes(cam, cam.right + cam.up),
                     (np.array([0., 0., 1.]), np.array([-1., 0., 0.]))):
        expected = np.arctan2(rays @ up, rays @ side)
        # Room for 32 rays and their side projections. A lone final ray
        # could take a different dot product path and round differently.
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*4*rays.itemsize), \
                patch.object(np, "arctan2", wraps=np.arctan2) as atan:
            angles = Q._stripe_angles(rays, (up, side))
        assert angles.tobytes() == expected.tobytes()
        assert atan.call_count > 1
        for call in atan.call_args_list:
            assert 1 < len(call.args[0]) <= 33
            assert np.shares_memory(angles, call.kwargs["out"])


def test_zebra_scan_shares_side_projections_without_flipping_grazing_rays():
    from unittest.mock import patch
    from loadpath import surfacing

    rays = np.random.default_rng(17).normal(size=(65, 3))
    rays[30:35] = [(-1., -0., -0.), (1., 0., -0.), (-0., -1., 0.),
                   (0., 1., -1e-20), (0., -1., 1e-20)]
    rays.setflags(write=False)
    lights = list(Q._scan_lights([35., 90., 0., 125., 35., 89.9999999], 10.5))
    for strip in (rays, rays.T.copy().T):
        def render(batch):
            return Q._scan_images(batch, [(slice(0, 13), strip)], (5, 13), 1, 10.5, .31)

        # Interleave both side directions across a projection block and its
        # tail. Fractional stripes expose a sign change at the atan2 cut.
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*4*strip.itemsize):
            expected = [render([light])[0] for light in lights]
            with patch.object(np, "arctan2", wraps=np.arctan2) as atan:
                actual = render(lights)
        np.testing.assert_array_equal(actual, expected)
        for block in (slice(0, 32), slice(32, 65)):
            chunk = strip[block]
            sides = [c.args[1] for c in atan.call_args_list if len(c.args[1]) == len(chunk)]
            assert len(sides) == len(lights)
            assert len({s.ctypes.data for s in sides}) == 2
            assert {s.tobytes() for s in sides} == {(chunk @ axis).tobytes() for _, axis in lights}


def test_zebra_scan_shares_reflections_across_lights_and_strips():
    from unittest.mock import patch
    from loadpath import surfacing

    # On z = uv/2 the reflected ray is proportional to (-v, -u, z')
    # with z' = 1 - (u²+v²)/4. At 90° the stripe axis is camera up,
    # so the angle uses camera right and the reversed Z axis.
    u, v = np.mgrid[0:2, 0:2]
    panel = _Panel(np.stack((u, v, u*v/2), axis=2), 1, 1)
    w, h = 17, 13
    u = (np.arange(w) + .5)/w
    v = 1 - (np.arange(h)[:, None] + .5)/h
    z = 1 - (u*u + v*v)/4
    angles = [90., 0., 135., 90.]
    phases = [np.arctan2(-v, -z), np.arctan2(-u, z), np.arctan2(-(u+v)/np.sqrt(2), -z)]
    # Force four-column blocks and a one-column tail.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*v.nbytes), \
            patch.object(Q, "_scan_rays", wraps=Q._scan_rays) as rays:
        images = Q.zebra_scan(panel, w, h, angles, stripes=17)
        assert rays.call_count == 5
    assert len(images) == len(angles) and not np.shares_memory(images[0], images[-1])
    for image, phase in zip(images, phases + [phases[0]]):
        assert image.dtype == np.uint8
        expected = 140 + 100*np.tanh(6*np.sin(17*phase))
        np.testing.assert_array_equal(image, expected.astype(np.uint8))
    for args in [(0, h, angles), (w, False, angles), (w, h, []), (w, h, [np.nan]), (w, h, angles, 0)]:
        with np.testing.assert_raises(ValueError):
            Q.zebra_scan(panel, *args)


def test_zebra_scan_views_shares_each_strip_before_sampling_the_next():
    from unittest.mock import patch
    from loadpath import surfacing

    x, y = np.mgrid[:3, :2]
    panel = _Panel(np.stack((x, y, 3*x*y), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    top = Camera(direction="top")
    tilted = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    cameras = [tilted, top, tilted]
    angles = [35., 90., -45., 35.]
    opts = dict(supersample=3, sample_pattern="rotated", crop=(2, 1, 11, 8))
    grid = Q.ZebraGrid(panel, 13, 11, **opts)
    expected = [grid.images(angles, 10.5, camera=c, phase=.31) for c in cameras]

    # Two four-column strips and a one-column tail at each offset.
    events = []
    partials, reflect = panel._partials, Q._scan_reflect

    def sample(*args, **kwargs):
        events.append("sample")
        return partials(*args, **kwargs)

    def view(normals, basis):
        events.append("view")
        return reflect(normals, basis)

    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8), \
            patch.object(panel, "_partials", sample), patch.object(Q, "_scan_reflect", view):
        views = Q.zebra_scan_views(panel, 13, 11, iter(cameras), angles, 10.5, phase=.31, **opts)
    assert events == (["sample"] + ["view"] * len(cameras)) * (3*9)
    np.testing.assert_array_equal(views, expected)
    assert not np.shares_memory(views[0][0], views[-1][0])
    assert not np.shares_memory(views[0][0], views[0][-1])


def test_zebra_scan_reuses_strip_sums_across_offsets_and_a_short_tail():
    from unittest.mock import patch
    from loadpath import surfacing

    x, y = np.mgrid[:3, :2]
    panel = _Panel(np.stack((x, y, x*y/3), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    cameras = [Camera(direction="top"), Camera(direction=(.2, -.3, -1.))]
    angles = [35., 80.]
    opts = dict(supersample=3, sample_pattern="rotated", crop=(2, 1, 11, 8), phase=.31)
    # Use full-frame sums as the reference. Force 4 + 4 + 1 columns in
    # the batch, checking that every view allocates its wide sums once.
    expected = [list(Q.zebra_scan_frames(panel, 13, 11, angles, 10.5, camera=c, **opts))
                for c in cameras]
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8), \
            patch.object(Q, "_scan_buffer", wraps=Q._scan_buffer) as allocate:
        images = Q.zebra_scan_views(panel, 13, 11, cameras, angles, 10.5, **opts)
    sums = [call.args[0] for call in allocate.call_args_list if call.args[1] > 1]
    assert sums == [(7, 4)] * (len(cameras)*len(angles))
    np.testing.assert_array_equal(images, expected)
    assert all(image.flags.c_contiguous and image.dtype == np.uint8 for view in images for image in view)


def test_zebra_scan_cached_frames_reuse_strip_sums_and_keep_independent_outputs():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, u*v/3), axis=2), 2, 1)
    args = panel, 13, 11
    opts = dict(crop=(2, 1, 11, 8), supersample=3, sample_pattern="rotated")
    expected = Q.zebra_scan(*args, [35., 90.], 10.5, **opts)
    # Two four-column strips plus a one-column tail. Each frame should
    # allocate only one strip of wide sums, even on the first still.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8):
        scan = Q.ZebraScan(*args, 35., **opts)
        rotation = Q.zebra_scan_frames(*args, [35., 90.], 10.5, **opts)
        sweep = Q.zebra_scan_sweep(*args, 35., 3, 10.5, **opts)
        with patch.object(Q, "_scan_buffer", wraps=Q._scan_buffer) as allocate:
            images = [scan.image(10.5), scan.image(10.5), next(scan.sweep(3, 10.5)),
                      next(sweep), *rotation]
        assert [call.args[0] for call in allocate.call_args_list] == [(7, 4)] * len(images)
    for image, reference in zip(images, [expected[0]]*4 + expected, strict=True):
        assert image.flags.c_contiguous and image.dtype == np.uint8
        np.testing.assert_array_equal(image, reference)
        image.fill(0)


def test_zebra_scan_releases_uncached_gray_strips_before_shading_more():
    from unittest.mock import patch
    from weakref import ref

    panel = _Panel([[[x, y, x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    scan = Q.ZebraScan(panel, 5, 7, 35., supersample=2)
    shade = Q._scan_shades
    strips = []

    def check(*args):
        assert not strips or strips[-1]() is None
        gray = shade(*args)
        strips.append(ref(gray))
        return gray

    with patch.object(Q, "_scan_shades", check):
        still = scan.image()
        sweep = next(scan.sweep(2))
    assert len(strips) == 2*4
    np.testing.assert_array_equal(still, sweep)


def test_zebra_scan_keeps_full_sums_when_a_strip_would_cost_more():
    from unittest.mock import patch
    from loadpath import surfacing

    panel = _Panel([[[x, y, x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    # Four uint16 sums and a five-byte output row cost more than
    # accumulating all five columns before narrowing the result.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8), \
            patch.object(Q, "_scan_buffer", wraps=Q._scan_buffer) as allocate:
        image, = Q.zebra_scan(panel, 5, 7, [35.], supersample=2)
    allocate.assert_called_once_with((7, 5), 4)
    reference, = Q.zebra_scan_frames(panel, 5, 7, [35.], supersample=2)
    np.testing.assert_array_equal(image, reference)


def test_zebra_scan_views_handles_grazing_normals_and_checks_cameras():
    x, y = np.mgrid[:2, :2]
    panel = _Panel(np.stack((x*0, y, x), axis=2), 1, 1)
    top = Camera(direction="top")
    angles = [0., 90.]
    for k in [1, 2]:
        images, = Q.zebra_scan_views(panel, 9, 5, [top], angles, 10.5, supersample=k)
        expected = Q.zebra_scan(panel, 9, 5, angles, 10.5, supersample=k)
        np.testing.assert_array_equal(images, expected)
    perspective = Camera(position=(0., 0., 2.), look_at=(0., 0., 0.), fov=45.)
    for cameras in [[], [top, perspective]]:
        with np.testing.assert_raises_regex(ValueError, "camera"):
            Q.zebra_scan_views(panel, 9, 5, cameras, angles)
    panel.poles[:] = 0.
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        Q.zebra_scan_views(panel, 9, 5, [top], angles)


def test_zebra_grid_reuses_normals_across_cameras_and_lights():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    cam = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    basis = np.stack([cam.right, cam.up, -cam.forward])
    rotated = _Panel(panel.poles @ basis.T, 2, 1, weights=panel.weights)
    angles = [35., 90., 89.9999999, -45., 35.]
    opts = dict(supersample=2, sample_pattern="rotated")
    top = Q.zebra_scan(panel, 13, 11, angles, 10.5, phase=.31, **opts)
    oblique = Q.zebra_scan(rotated, 13, 11, angles, 17, **opts)
    # Four offsets, each with two four-column strips and one tail.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8), \
            patch.object(panel, "_partials", wraps=panel._partials) as sample:
        grid = Q.ZebraGrid(panel, 13, 11, crop=(2, 1, 11, 8), **opts)
        assert sample.call_count == 12
        panel.poles[:] = 0.
        images = grid.images(angles, 10.5, phase=.31)
        np.testing.assert_array_equal(images, np.array(top)[:, 1:8, 2:11])
        assert not np.shares_memory(images[0], images[-1])
        images[0][:] = 0
        tilted = grid.images(angles, 17, camera=cam)
        np.testing.assert_array_equal(tilted, np.array(oblique)[:, 1:8, 2:11])
        again = grid.images([35.], 10.5, phase=.31)
        np.testing.assert_array_equal(again[0], top[0][1:8, 2:11])
        assert sample.call_count == 12


def test_zebra_grid_matches_analytic_reflection_in_camera_frame():
    # z = uv/2. Compare against the reflection in world coordinates,
    # including an axial light whose projected up vector vanishes.
    x, y = np.mgrid[:2, :2]
    panel = _Panel(np.stack((x, y, x*y/2), axis=2), 1, 1)
    grid = Q.ZebraGrid(panel, 17, 9)
    u, v = np.meshgrid((np.arange(17)+.5)/17, 1-(np.arange(9)+.5)/9)
    n = np.stack((-v/2, -u/2, np.ones_like(u)), axis=2)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    cam = Camera(direction=(-.5, .3, -1.), up=(.2, 1., .4))
    reflected = cam.forward - 2*(n @ cam.forward)[..., None]*n
    images = grid.images([0., 90.], 11.5, camera=cam, phase=.2)
    for image, up, side in zip(images, [cam.up, cam.right], [-cam.forward, cam.forward]):
        angle = np.arctan2(reflected @ up, reflected @ side)
        gray = 140 + 100*np.tanh(6*np.sin(11.5*angle + .2))
        np.testing.assert_array_equal(image, gray.astype(np.uint8))


def test_zebra_grid_sweep_projects_each_strip_once_in_the_selected_view():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    cam = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    args = panel, 13, 11
    opts = dict(crop=(2, 1, 11, 8), supersample=2, sample_pattern="rotated")
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8):
        grid = Q.ZebraGrid(*args, **opts)
        for camera in (None, cam):
            expected = [grid.images([90.], 10.5, camera=camera, phase=2*np.pi*i/5)[0]
                        for i in range(5)]
            direct = Q.zebra_scan_sweep(*args, 90., 5, 10.5, camera=camera, **opts)
            np.testing.assert_array_equal(list(direct), expected)
            with patch.object(panel, "_partials", side_effect=AssertionError), \
                    patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as project:
                frames = grid.sweep(90., 5, 10.5, camera=camera)
                for frame, ref in zip(frames, expected, strict=True):
                    np.testing.assert_array_equal(frame, ref)
                    frame.fill(0)
                assert project.call_count == 4*3  # Four offsets, two strips and a tail.


def test_zebra_scan_from_grid_projects_once_and_keeps_an_independent_snapshot():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    cam = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    args = panel, 13, 11
    opts = dict(crop=(2, 1, 11, 8), supersample=2, sample_pattern="rotated")
    # Two full strips and a one-column tail at each of four offsets.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8):
        grid = Q.ZebraGrid(*args, **opts)
        expected = [Q.ZebraScan(*args, angle, camera=c, **opts)
                    for angle, c in [(90., None), (35., cam)]]
        with patch.object(panel, "_partials", side_effect=AssertionError), \
                patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as project:
            top = Q.ZebraScan.from_grid(grid, 90.)
            tilted = Q.ZebraScan.from_grid(grid, 35., camera=cam)
            cam.up[:] = 0.
            for _, normals in grid._normals:
                normals.fill(0.)
            for scan, ref in zip((top, tilted), expected, strict=True):
                frames = scan.sweep(5, 10.5)
                np.testing.assert_array_equal(scan.image(90, phase=-.23), ref.image(90, phase=-.23))
                np.testing.assert_array_equal(list(frames), list(ref.sweep(5, 10.5)))
            assert project.call_count == 2*4*3


def test_zebra_scan_from_grid_rejects_invalid_lights_and_perspective():
    u, v = np.mgrid[:2, :2]
    grid = Q.ZebraGrid(_Panel(np.stack((u, v, u*v), axis=2), 1, 1), 7, 5)
    with np.testing.assert_raises_regex(ValueError, "angle"):
        Q.ZebraScan.from_grid(grid, np.nan)
    cam = Camera(position=(0., 0., 2.), look_at=(0., 0., 0.), fov=45.)
    with np.testing.assert_raises_regex(ValueError, "orthographic"):
        Q.ZebraScan.from_grid(grid, 35., camera=cam)


def test_zebra_scan_tilt_matches_rotating_the_control_net():
    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, u*v/2), axis=2), 1, 1)
    cam = Camera(direction=(-.5, .3, -1.), up=(.2, 1., .4))
    basis = np.stack([cam.right, cam.up, -cam.forward])
    rotated = _Panel(panel.poles @ basis.T, 1, 1)
    angles = [35., 90.]
    for preview in (False, True):
        opts = dict(supersample=3, sample_pattern="rotated", interpolate_rays=preview)
        args = 17, 9, angles, 11.5
        expected = Q.zebra_scan(rotated, *args, phase=.2, **opts)
        images = Q.zebra_scan(panel, *args, camera=cam, phase=.2, **opts)
        frames = Q.zebra_scan_frames(panel, *args, camera=cam, phase=.2, **opts)
        np.testing.assert_array_equal(images, expected)
        np.testing.assert_array_equal(list(frames), expected)
        scan = Q.ZebraScan(panel, 17, 9, 35., camera=cam, **opts)
        np.testing.assert_array_equal(scan.image(11.5, phase=.2), expected[0])
        sweep = Q.zebra_scan_sweep(rotated, 17, 9, 35., 4, 144, **opts)
        np.testing.assert_array_equal(list(scan.sweep(4, 144)), list(sweep))

    perspective = Camera(position=(0., 0., 2.), look_at=(0., 0., 0.), fov=45.)
    grid = Q.ZebraGrid(panel, 17, 9)
    with np.testing.assert_raises_regex(ValueError, "orthographic"):
        Q.zebra_scan_sweep(panel, 17, 9, 35., 4, camera=perspective)
    with np.testing.assert_raises_regex(ValueError, "orthographic"):
        grid.sweep(35., 4, camera=perspective)
    for params in [(35., 0, 14), (np.nan, 4, 14), (35., 4, 0)]:
        with np.testing.assert_raises(ValueError):
            grid.sweep(*params, camera=cam)


def test_zebra_grid_checks_camera_normals_and_lights():
    x, y = np.mgrid[:2, :2]
    panel = _Panel(np.stack((x, y, x*0), axis=2), 1, 1)
    grid = Q.ZebraGrid(panel, 7, 5)
    with np.testing.assert_raises_regex(ValueError, "orthographic"):
        grid.images([0.], camera=Camera(position=(0., 0., 2.), look_at=(0., 0., 0.), fov=45.))
    for args in [dict(angles=[]), dict(angles=[np.nan]), dict(angles=[0.], phase=np.inf),
                 dict(angles=[0.], stripes=0)]:
        with np.testing.assert_raises(ValueError):
            grid.images(**args)
    with np.testing.assert_raises_regex(ValueError, "crop"):
        Q.ZebraGrid(panel, 7, 5, crop=(0, 0, 8, 5))
    panel.poles[:] = 0.
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        Q.ZebraGrid(panel, 7, 5)


def test_zebra_scan_frames_share_rays_and_shade_only_requested_lights():
    from unittest.mock import patch
    from loadpath import surfacing

    # A steep saddle flips the reflected Z. Fractional stripes make the
    # sign at the atan2 cut observable, including near vertical lights.
    u, v = np.mgrid[0:2, 0:2]
    panel = _Panel(np.stack((u, v, 2*u*v), axis=2), 1, 1)
    angles = [35., 90., 89.9999999, -45., 35.]
    w, h = 13, 7
    # Three four-column strips plus a one-column tail.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*h*8):
        expected = Q.zebra_scan(panel, w, h, angles, stripes=10.5)
        with patch.object(Q, "_scan_rays", wraps=Q._scan_rays) as rays, \
                patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as shade:
            frames = Q.zebra_scan_frames(panel, w, h, angles, stripes=10.5)
            assert shade.call_count == 0
            first = next(frames)
            assert shade.call_count == 4
            np.testing.assert_array_equal(first, expected[0])
            first.fill(0)
            rest = list(frames)
            assert rays.call_count == 4 and shade.call_count == 4*len(angles)
    np.testing.assert_array_equal(rest, expected[1:])
    assert not np.any(first) and not np.shares_memory(rest[0], rest[-1])


def test_zebra_scan_samples_match_selected_full_resolution_pixels():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    w, h, angles = 9, 7, [31., 90., 31.]
    for k in (1, 2, 3):
        for pattern in ("grid", "rotated"):
            n = k if pattern == "grid" else k*k
            high = np.array(Q.zebra_scan(panel, n*w, n*h, angles, 10.5))
            blocks = high.reshape(len(angles), h, n, w, n).transpose(0, 1, 3, 2, 4)
            # Index in screen order, where rows go down.
            y, x = np.divmod(np.arange(k*k), k)
            if pattern == "rotated":
                x, y = x*k + y, y*k + (k-1-x)
            samples = blocks[..., y, x]
            expected = (samples.sum(axis=-1) + k*k//2) // (k*k)
            opts = dict(supersample=np.int64(k), sample_pattern=pattern)
            # Include a one-column tail. Every light shares the same k²
            # rays per pixel, including in the rotated case.
            with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*h*8), \
                    patch.object(Q, "_scan_rays", wraps=Q._scan_rays) as rays:
                batch = Q.zebra_scan(panel, w, h, angles, 10.5, **opts)
                frames = list(Q.zebra_scan_frames(panel, w, h, angles, 10.5, **opts))
                assert sum(call.args[0].size//3 for call in rays.call_args_list) == 2*k*k*w*h
            for images in (batch, frames):
                assert all(a.dtype == np.uint8 and a.flags.c_contiguous for a in images)
                np.testing.assert_array_equal(images, expected)
                assert not np.shares_memory(images[0], images[-1])


def test_zebra_hammersley_selects_the_same_fine_rays_in_scan_and_projected_views():
    import trimesh

    # Independent screen-space oracle. Reverse the *whole* fine column
    # into a row and flip its low bits, then average those shaded pixels.
    w, h = 9, 8

    def resolve(image, k):
        n = k*k
        blocks = image.reshape(h, n, w, n, -1).transpose(0, 2, 1, 3, 4)
        x = np.arange(n)
        y = [int(bin(i)[2:].zfill(n.bit_length()-1)[::-1], 2) ^ (k-1) for i in x]
        samples = blocks[:, :, y, x]
        return (samples.sum(axis=2) + n//2) // n

    panel = _Panel([[[x, y, x*y/3] for y in (-.7, .7)] for x in (-.9, .9)], 1, 1)
    for k in (2, 4):
        high, = Q.zebra_scan(panel, w*k*k, h*k*k, [35.], 144)
        opts = dict(supersample=np.int64(k), sample_pattern="hammersley", crop=(1, 2, w, h))
        grid = Q.ZebraGrid(panel, w, h, **opts)
        scan, = grid.images([35.], 144)
        np.testing.assert_array_equal(scan, resolve(high, k)[2:, 1:, 0])

    lens = dict(direction="top", position=(0., 0., 3.), fov=46.)
    cam = Camera(width=w, height=h, **lens)
    fine = Camera(width=w*16, height=h*16, **lens)
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=.8)
    for draw, obj, opts in [(Q.zebra_surface, panel, dict(n=(4, 5), ray_steps=2)),
                            (Q.zebra_image, mesh, dict(smooth=0))]:
        expected = resolve(draw(obj, fine, 37, **opts), 4)
        actual = draw(obj, cam, 37, supersample=4, sample_pattern="hammersley", **opts)
        np.testing.assert_array_equal(actual, expected)


def test_zebra_hammersley_requires_binary_factors_before_sampling():
    with np.testing.assert_raises_regex(ValueError, "power of two"):
        Q.zebra_scan(None, 2, 3, [0.], supersample=3, sample_pattern="hammersley")
    with np.testing.assert_raises_regex(ValueError, "power of two"):
        Q.zebra_surface(None, None, supersample=2, edge_supersample=6, sample_pattern="hammersley")
    with np.testing.assert_raises_regex(ValueError, "power of two"):
        Q.zebra_image(None, None, supersample=5, sample_pattern="hammersley")


def test_zebra_scan_interpolates_directions_across_the_angle_cut():
    from unittest.mock import patch

    # On z = .3*u*(v-.51), the 90° stripe angle wraps inside a pixel.
    # Blending angles or already-shaded bytes would give different bands.
    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, .3*u*(v-.51)), axis=2), 1, 1)
    w, h = 7, 5

    def ray(x, y):
        p = .3*((np.arange(h)[:, None] + y)/h - .51)
        q = .3*(np.arange(w) + x)/w
        r = p*p + q*q
        return (-2*p + 1j*(1-r))/(1+r)

    for k, pattern in [(3, "grid"), (4, "rotated")]:
        n = k*k if pattern == "rotated" else k
        lo, hi = .5/n, 1-.5/n
        a, b, c, d = [ray(x, y) for y in (lo, hi) for x in (lo, hi)]
        total = np.zeros((h, w), int)
        for j, i in np.ndindex(k, k):
            x, y = (i*k+k-1-j, j*k+i) if pattern == "rotated" else (i, j)
            s, t = x/(n-1), y/(n-1)
            r = (1-t)*(a+s*(b-a)) + t*(c+s*(d-c))
            phase = 10.5*np.arctan2(r.real, -r.imag) + .31
            total += (140 + 100*np.tanh(6*np.sin(phase))).astype(np.uint8)
        expected = (total[::-1]+k*k//2)//(k*k)
        opts = dict(supersample=k, sample_pattern=pattern, interpolate_rays=True)
        with patch.object(Q, "_scan_rays", wraps=Q._scan_rays) as rays:
            images = Q.zebra_scan(panel, w, h, [90., 0.], 10.5, phase=.31, **opts)
            assert rays.call_count == 4
        np.testing.assert_array_equal(images[0], expected)
        frames = Q.zebra_scan_frames(panel, w, h, [90., 0.], 10.5, phase=.31, **opts)
        np.testing.assert_array_equal(list(frames), images)
        sweep = Q.zebra_scan_sweep(panel, w, h, 90., 5, 10.5, crop=(2, 1, 7, 4), **opts)
        for i, frame in enumerate(sweep):
            full, = Q.zebra_scan(panel, w, h, [90.], 10.5, phase=2*np.pi*i/5, **opts)
            np.testing.assert_array_equal(frame, full[1:4, 2:7])


def test_zebra_scan_interpolation_resolves_narrow_bands_with_four_normals():
    # Independently integrate z = uv/5 at 32 × 32 subpixel centres.
    w, h, stripes = 23, 13, 180
    x = (np.arange(w*32)+.5)/(w*32)
    y = 1 - (np.arange(h*32)[:, None]+.5)/(h*32)
    phase = stripes*np.arctan2(-.4*x, 1-.04*(x*x+y*y))
    gray = (140 + 100*np.tanh(6*np.sin(phase))).astype(np.uint8)
    reference = gray.reshape(h, 32, w, 32).mean(axis=(1, 3))

    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, u*v/5), axis=2), 1, 1)
    opts = dict(stripes=stripes, sample_pattern="rotated")
    four, = Q.zebra_scan(panel, w, h, [0.], supersample=2, **opts)
    preview, = Q.zebra_scan(panel, w, h, [0.], supersample=4, interpolate_rays=True, **opts)
    assert np.mean((preview-reference)**2) < np.mean((four-reference)**2)

    # At the same 16 shades per pixel, rearranging the subpixel positions
    # reduces aliasing further on this mirror.
    shifted, = Q.zebra_scan(panel, w, h, [0.], stripes, supersample=4,
                            sample_pattern="hammersley", interpolate_rays=True)
    assert np.mean((shifted-reference)**2) < np.mean((preview-reference)**2)


def test_zebra_scan_streams_oversized_shifted_rows_without_filling_the_basis_cache():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :3]
    panel = _Panel(np.stack((u, v, u*v/3), axis=2), 2, 2, weights=1. + u + v)
    opts = dict(crop=(3, 2, 12, 9), supersample=4, sample_pattern="hammersley")
    args = panel, 15, 13, [35., 90.], 23.5
    expected = Q.zebra_scan(*args, **opts)
    # One strip fits, but the 16 fine offsets together exceed the
    # matrix budget on both axes. Each row is used exactly once.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 9*7*3*8), \
            patch.object(surfacing, "_BASIS_CACHE", {}) as cache, \
            patch.object(surfacing, "_open_basis", wraps=surfacing._open_basis) as rows:
        actual = Q.zebra_scan(*args, **opts)
        assert not cache
        assert [len(call.args[2]) for call in rows.call_args_list] == [9, 7]*16
    np.testing.assert_array_equal(actual, expected)


def test_zebra_scan_streams_only_u_across_strips_and_respects_custom_bases():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:4, :3]
    panel = _Panel(np.stack((u, v, u*v), axis=2), 2, 2, weights=1. + v + u,
                   uknots=[0., 0., 0., .37, 1., 1., 1.])

    def rays(preview):
        blocks, _, _ = Q._scan_geometry(panel, 15, 13, 4, "rotated", (3, 2, 12, 9),
                                        Q._scan_rays, preview)
        return np.concatenate([r for _, r in blocks]).view(np.uint64)

    # A custom basis takes the full-table path on the same strip layout.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*7*3*8):
        for preview in (False, True):
            with patch.object(panel, "_basis", wraps=panel._basis) as custom:
                expected = rays(preview)
                assert custom.called
            with patch.object(surfacing, "_open_basis", wraps=surfacing._open_basis) as rows:
                np.testing.assert_array_equal(rays(preview), expected)
            if not preview:
                # Three u strips, including a one-column tail. The v basis
                # and its derivative are each computed once for all strips.
                sizes = [len(call.args[2]) for call in rows.call_args_list]
                assert sizes == [7*16]*2 + [4]*32 + [1]*16


def test_zebra_scan_smooth_preview_uses_only_the_two_ends_per_axis():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, u*v/5), axis=2), 1, 1)
    # A cropped scan split into three strips, including a one-column tail.
    for k, pattern in ((5, "grid"), (5, "rotated"), (8, "hammersley")):
        opts = dict(supersample=k, sample_pattern=pattern, interpolate_rays=True)
        full, = Q.zebra_scan(panel, 13, 9, [35.], 180, **opts)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 3*3*5*8), \
                patch.object(panel, "_basis", wraps=panel._basis) as basis:
            crop, = Q.zebra_scan(panel, 13, 9, [35.], 180, crop=(2, 1, 9, 6), **opts)
        np.testing.assert_array_equal(crop, full[1:6, 2:9])
        # Two sites per pixel for each of the basis and its derivative.
        assert sum(len(call.args[1]) for call in basis.call_args_list) == 2*2*(7+5)


def test_zebra_scan_preview_restricts_direct_samples_to_the_steep_span():
    from unittest.mock import patch
    from loadpath import surfacing

    # z = 2u²/3 reflects below horizontal for u > 3/4. Only the last
    # quarter needs direct sampling. Force that region into a later strip.
    panel = _Panel([[[x, y, z] for y in (0., 1.)] for x, z in [(0., 0.), (.5, 0.), (1., 2/3)]], 2, 1)
    opts = dict(supersample=4, sample_pattern="hammersley")
    for w in (4, 8, 12):
        args = panel, w, 5, [35.], 180
        exact, = Q.zebra_scan(*args, **opts)
        smooth, = Q.zebra_scan(*args, interpolate_rays=True, crop=(0, 0, 3*w//4, 5), **opts)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", (w//2)*3*5*8), \
                patch.object(Q, "_scan_rays", wraps=Q._scan_rays) as rays:
            image, = Q.zebra_scan(*args, interpolate_rays=True, **opts)
        np.testing.assert_array_equal(image[:, :3*w//4], smooth)
        np.testing.assert_array_equal(image[:, 3*w//4:], exact[:, 3*w//4:])
        widths = [call.args[0].shape[0] for call in rays.call_args_list]
        # Retain matrix arithmetic even for a single steep column.
        assert widths == [w//2]*8 + [max(2, w//4)]*16
        steep, = Q.zebra_scan(*args, interpolate_rays=True, crop=(3*w//4, 0, w, 5), **opts)
        np.testing.assert_array_equal(steep, exact[:, 3*w//4:])


def test_zebra_scan_preview_masks_partial_columns_and_releases_direct_rays():
    from weakref import ref

    # Five columns of four rays. Only one corner reaches the horizon
    # in each flagged pixel, with a clean column between the two groups.
    cols = slice(7, 12)
    corners = np.ones((4, 20, 3))
    corners[0, 5, 2] = 0.
    corners[3, [12, 15], 2] = -1.
    direct = -np.arange(60.).reshape(20, 3)
    expected = corners.mean(axis=0)
    expected[[5, 12, 15]] = direct[[5, 12, 15]]

    for order in ("C", "F"):
        seen = []

        def rays(part, x, y):
            if (x, y) == (1, 1):
                assert part == slice(8, 11)
                values = direct[4:16].copy(order=order)
                seen.append(ref(values))
                return values
            assert part == cols
            return corners[y + x//2].copy(order=order)

        blocks = Q._scan_bilinear(rays, cols, 3, [(1, 1)])
        region, actual = next(blocks)
        assert region == cols and len(seen) == 1 and seen[0]() is None
        np.testing.assert_array_equal(actual, expected)


def test_zebra_scan_fully_steep_strip_keeps_only_reusable_corners():
    from weakref import ref

    panel = _Panel([[[x, y, 2*x] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    for pattern in ("grid", "rotated", "hammersley"):
        seen = []

        def evaluate(a, b):
            rays = Q._scan_rays(a, b)
            assert np.all(rays[:, 2] < 0)
            seen.append(ref(rays))
            return rays

        blocks, _, _ = Q._scan_geometry(panel, 5, 3, 4, pattern, None, evaluate, True)
        _, first = next(blocks)
        if pattern == "grid":
            assert first is seen[0]()
        else:
            assert all(corner() is None for corner in seen[:4])
        assert all(np.array_equal(first, rays) for _, rays in blocks)
        assert len(seen) == (16 if pattern == "grid" else 20)


def test_zebra_scan_interpolation_keeps_direct_samples_on_creases_and_steep_pixels():
    fold = _Panel([[[x, y, z] for y, z in [(0., .1), (.73, 0.), (1., .1)]]
                   for x in (0., 1.)], 1, 1, vknots=[0., 0., .73, 1., 1.])
    u, v = np.mgrid[:2, :2]
    saddle = _Panel(np.stack((u, v, 1.3*u*v), axis=2), 1, 1)
    for pattern in ("grid", "rotated"):
        opts = dict(supersample=4, sample_pattern=pattern, stripes=90)
        for panel in (fold, saddle):
            full, = Q.zebra_scan(panel, 9, 6, [35.], **opts)
            preview, = Q.zebra_scan(panel, 9, 6, [35.], interpolate_rays=True, **opts)
            if panel is fold:
                np.testing.assert_array_equal(preview, full)
            else:
                # u > 1/1.3 reflects below horizontal, even at v=0.
                np.testing.assert_array_equal(preview[:, 7:], full[:, 7:])
                assert np.any(preview != full)
                crop, = Q.zebra_scan(panel, 9, 6, [35.], crop=(0, 4, 2, 6),
                                     interpolate_rays=True, **opts)
                np.testing.assert_array_equal(crop, preview[4:, :2])
    with np.testing.assert_raises_regex(ValueError, "interpolate_rays"):
        Q.zebra_scan(saddle, 9, 6, [35.], interpolate_rays="false")


def test_zebra_scan_crop_keeps_full_frame_sample_positions():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    w, h, angles = 13, 11, [35., 90.]
    for pattern in ("grid", "rotated"):
        opts = dict(supersample=2, sample_pattern=pattern, stripes=10.5)
        full = Q.zebra_scan(panel, w, h, angles, phase=.7, **opts)
        sweep = list(Q.zebra_scan_sweep(panel, w, h, angles[0], 5, **opts))
        for box in [(3, 1, 10, 7), (0, 5, 7, h), (w-1, 0, w, 1)]:
            left, top, right, bottom = box
            rows, cols = slice(top, bottom), slice(left, right)
            # Three-column strips leave a single-column tail in the wider crops.
            with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 3*3*(bottom-top)*8):
                for scan in (Q.zebra_scan, Q.zebra_scan_frames):
                    images = scan(panel, w, h, angles, phase=.7, crop=np.array(box), **opts)
                    np.testing.assert_array_equal(list(images), np.array(full)[:, rows, cols])
                frames = Q.zebra_scan_sweep(panel, w, h, angles[0], 5, crop=box, **opts)
                np.testing.assert_array_equal(list(frames), np.array(sweep)[:, rows, cols])


def test_zebra_scan_single_column_tail_keeps_grazing_stripes():
    from unittest.mock import patch
    from loadpath import surfacing

    # Viewed along the cylinder, reflections lie on the atan2 cut.
    # A fractional stripe count makes a change of side visible.
    u, v = np.mgrid[:7, :3]
    theta = 2*np.pi*u/7
    panel = _Panel(np.stack((np.cos(theta), np.sin(theta), v), axis=2), 3, 2, uperiodic=True)
    args = panel, 81, 43, [35., 90.], 90.5
    opts = dict(supersample=4, sample_pattern="hammersley")
    box = (9, 5, 72, 34)
    full = np.array(Q.zebra_scan(*args, crop=box, **opts))
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 31*29*3*8):
        strips = Q.zebra_scan(*args, crop=box, **opts)
    np.testing.assert_array_equal(strips, full)
    column = Q.zebra_scan(*args, crop=(71, 5, 72, 34), **opts)
    np.testing.assert_array_equal(column, full[:, :, -1:])


def test_zebra_scan_singleton_crops_keep_spline_tangents():
    u, v = np.mgrid[:4, :5]
    panel = _Panel(np.stack((u, v, u*v/3), axis=2), 3, 3, weights=1. + u + v)

    def tangents(crop):
        def capture(a, b):
            return np.stack((a, b))

        blocks, _, _ = Q._scan_geometry(panel, 11, 7, 1, "grid", crop, capture)
        return next(blocks)[1]

    full = tangents(None)
    for box in [(3, 0, 4, 7), (0, 2, 11, 3), (3, 2, 4, 3)]:
        left, top, right, bottom = box
        expected = full[:, left:right, 7-bottom:7-top]
        np.testing.assert_array_equal(tangents(box), expected)


def test_zebra_scan_one_pixel_keeps_oblique_reflection():
    camera = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    basis = Q._scan_basis(camera)
    normals = np.array([[1., 2., 3.], [-2., 1., 1.], [1., -1., 2.]])
    normals /= np.linalg.norm(normals, axis=0)
    full = Q._scan_reflect(normals, basis)
    for i in range(normals.shape[1]):
        pixel = Q._scan_reflect(normals[:, i:i+1].copy(), basis)
        np.testing.assert_array_equal(pixel, full[i:i+1])


def test_zebra_scan_crop_visits_only_the_requested_rectangle():
    from unittest.mock import patch

    # The rightmost column of a four-pixel scan is singular at u=7/8.
    panel = _Panel([[[x, y, 0.] for y in (0., 1.)] for x in (0., .875, .75)], 2, 1)
    with patch.object(Q, "_scan_rays", wraps=Q._scan_rays) as rays:
        image, = Q.zebra_scan(panel, 4, 9, [0.], crop=(1, 2, 3, 5))
        assert image.shape == (3, 2)
        assert rays.call_count == 1
        assert rays.call_args.args[0].shape == (2, 3, 3)
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        Q.zebra_scan_sweep(panel, 4, 9, 0., 5, crop=(3, 2, 4, 5))


def test_zebra_scan_rejects_invalid_crops():
    for box in (1, (1, 2, 3), (0, 0, 2, 3, 4), (False, 1, 3, 4), (0, 1., 3, 4),
                (-1, 0, 1, 1), (0, 0, 6, 4), (0, 1, 4, 5), (2, 0, 2, 3), (0, 3, 4, 2)):
        with np.testing.assert_raises_regex(ValueError, "crop"):
            Q.zebra_scan_frames(None, 5, 4, [0.], crop=box)


def test_zebra_scan_snapshot_reuses_angles_across_densities_and_interleaved_sweeps():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    for opts in ({}, dict(supersample=2),
                 dict(supersample=4, sample_pattern="rotated", interpolate_rays=True)):
        panel = _Panel(np.stack((u, v, .2*u*(v-.5)), axis=2), 2, 1,
                       weights=[[1., 1.], [2., 2.], [3., 3.]])
        args = panel, 13, 10
        opts = dict(opts, crop=(2, 1, 11, 8))
        # A one-column tail and a light whose reflected angle crosses
        # the atan2 cut. Fractional density makes its sign observable.
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8):
            still, = Q.zebra_scan(*args, [90.], 10.5, phase=-.73, **opts)
            counts = (10.5, 180)
            expected = [list(Q.zebra_scan_sweep(*args, 90., 3, n, **opts)) for n in counts]
            with patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as project:
                scan = Q.ZebraScan(*args, 90., **opts)
                panel.poles[:] = 0.
                a, b = (scan.sweep(3, n) for n in counts)
                for i, (first, second) in enumerate(zip(a, b, strict=True)):
                    np.testing.assert_array_equal(first, expected[0][i])
                    np.testing.assert_array_equal(second, expected[1][i])
                    image = scan.image(10.5, phase=-.73)
                    np.testing.assert_array_equal(image, still)
                    image.fill(0)
                    first.fill(0)
                assert i == 2 and project.call_count == 3*opts.get("supersample", 1)**2


def test_zebra_scan_snapshot_keeps_unscaled_angles_and_validates_each_request():
    from unittest.mock import patch

    # Exercise both sides of shade transitions on indexed strips.
    density, phase = 23.5, .314
    edge = np.arcsin(np.arctanh((np.arange(41., 240.)-140)/100)/6)
    a = (np.r_[edge, np.pi-edge] - phase)/density
    angles = np.resize(np.r_[a, np.nextafter(a, -np.inf), np.nextafter(a, np.inf)], 80*64)
    panel = _Panel([[[x, y, 0.] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    with patch.object(Q, "_stripe_angles", return_value=angles.copy()):
        scan = Q.ZebraScan(panel, 80, 64, 0.)
    for n in (density, density, 1., 1e9, 1e9, density):
        value = 140 + 100*np.tanh(6*np.sin(n*angles + phase))
        np.testing.assert_array_equal(scan.image(n, phase=phase), value.astype(np.uint8).reshape(80, 64).T[::-1])
    # Frame three puts every sample in the guard at once. Include a
    # density outside the index range and a one-frame request.
    angles += (phase - 2*np.pi*3/7)/density
    with patch.object(Q, "_stripe_angles", return_value=angles.copy()):
        scan = Q.ZebraScan(panel, 80, 64, 0.)
    for count, n in ((7, density), (7, 1e9), (1, 1.)):
        for i, image in enumerate(scan.sweep(count, n)):
            value = 140 + 100*np.tanh(6*np.sin(n*angles + 2*np.pi*i/count))
            np.testing.assert_array_equal(image, value.astype(np.uint8).reshape(80, 64).T[::-1])
    for bad in (0., -1., np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, "stripe count"):
            scan.image(bad)
        with np.testing.assert_raises_regex(ValueError, "stripe count"):
            scan.sweep(2, bad)
    with np.testing.assert_raises_regex(ValueError, "phase"):
        scan.image(phase=np.nan)
    with np.testing.assert_raises_regex(ValueError, "frames"):
        scan.sweep(0)


def test_zebra_scan_snapshot_reuses_indices_across_arbitrary_phase_changes():
    from unittest.mock import Mock, patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, .25*u*(v-.5)), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    # Two full strips and a one-column tail per offset. Check a negative
    # phase that can round to a whole turn in half precision.
    args = panel, 129, 64
    opts = dict(supersample=2, sample_pattern="rotated")
    phases = (.31, np.float16(-.0001), 17., -.63)
    densities = [10.5, 90., 10.5]
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 64*3*64*8):
        with patch.object(Q, "_scan_bins", return_value=None):
            expected = [[Q.zebra_scan(*args, [35.], d, phase=p, **opts)[0]
                         for p in phases] for d in densities]
        list(Q._sweep_grays(np.linspace(-1., 1., Q._STRIPE_BINS), 2))
        cold = Mock(signatures=[], side_effect=AssertionError)
        for kernels in ((cold, None), (None, None), Q._sweep_kernels()):
            scan = Q.ZebraScan(*args, 35., **opts)
            with patch.object(Q, "_sweep_kernels", return_value=kernels), \
                    patch.object(Q, "_scan_bins", wraps=Q._scan_bins) as index:
                for d, images in zip(densities, expected):
                    index.reset_mock()
                    for p, image in zip(phases, images):
                        actual = scan.image(d, phase=p)
                        np.testing.assert_array_equal(actual, image)
                        actual.fill(0)
                    # First still, then one index build shared by later stills.
                    assert sum(call.args[0].size == 64*64 for call in index.call_args_list) == 2*2*4


def test_zebra_scan_shares_angles_and_indices_with_interleaved_sweeps():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, .25*u*(v-.5)), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    args = panel, 129, 64, 35.
    # Two indexed strips and one direct tail. A later density change
    # must leave both iterators' indices and scratch intact.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 64*3*64*8):
        with patch.object(Q, "_scan_bins", return_value=None):
            expected = [list(Q.zebra_scan_sweep(*args, 5, n)) for n in (10.5, 90)]
        scan = Q.ZebraScan(*args)
        with patch.object(Q, "_scan_patterns", wraps=Q._scan_patterns) as build:
            first = scan.sweep(5, 10.5)
            np.testing.assert_array_equal(scan.image(10.5), expected[0][0])
            second = scan.sweep(5, 10.5)
            assert build.call_count == 1
            other = scan.sweep(5, 90)
            assert build.call_count == 2
            # Index the original angles, without a scaled copy per sweep.
            assert all(call.args[0] is scan._angles for call in build.call_args_list)
        for i, (a, b, c) in enumerate(zip(first, second, other, strict=True)):
            np.testing.assert_array_equal(a, expected[0][i])
            a.fill(0)
            np.testing.assert_array_equal(b, expected[0][i])
            np.testing.assert_array_equal(c, expected[1][i])
        assert i == 4


def test_zebra_scan_sweep_reveals_a_tilt_inside_a_dark_band():
    # Reflection doubles the mirror tilt. A quarter period puts the
    # stripe edge on the lower plane, exposing the 0.1 degree break.
    tilt = np.pi/64 + np.deg2rad([.1, 0.])
    a, b = np.tan(tilt)
    panel = _Panel([[[x, -1, -b], [x, 0, 0], [x, 1, a]] for x in (-1., 1.)], 1, 1)
    images = list(Q.zebra_scan_sweep(panel, 6, 8, 0., 36, stripes=16))
    assert len(images) == 36 and np.all(images[0] == 40)
    assert images[9][-1, 0] > images[9][0, 0] + 30
    for i, frame in enumerate(images):
        expected = 140 + 100*np.tanh(6*np.sin(-32*tilt + 2*np.pi*i/36))
        np.testing.assert_allclose(frame[:, 0], np.repeat(expected, 4), atol=1)


def test_zebra_scan_sweep_reuses_phases_and_shades_before_averaging():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    opts = dict(stripes=10.5, supersample=2, sample_pattern="rotated")
    # Three strips including a one-column tail, four subpixel offsets.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*7*8), \
            patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as angles, \
            patch.object(Q, "_scan_gray", wraps=Q._scan_gray) as shade:
        sweep = Q.zebra_scan_sweep(panel, 9, 7, 90., np.int64(4), **opts)
        assert iter(sweep) is sweep and not shade.called
        frames = list(sweep)
        assert angles.call_count == 12 and shade.call_count == 12*4
    assert not np.shares_memory(frames[0], frames[1])
    for frame, phase in zip(frames, (2*np.pi, np.pi/2, np.pi, -np.pi/2), strict=True):
        still, = Q.zebra_scan(panel, 9, 7, [90.], phase=phase, **opts)
        rotation = Q.zebra_scan_frames(panel, 9, 7, [90.], phase=phase, **opts)
        np.testing.assert_array_equal(frame, still)
        np.testing.assert_array_equal(frame, next(rotation))
        high, = Q.zebra_scan(panel, 36, 28, [90.], 10.5, phase=phase)
        samples = high.reshape(7, 4, 9, 4).transpose(0, 2, 1, 3)
        total = samples[..., [1, 0, 3, 2], [0, 2, 1, 3]].sum(axis=-1)
        np.testing.assert_array_equal(frame, (total + 2)//4)

    for bad in (0, -1, True, 1.5):
        with np.testing.assert_raises_regex(ValueError, "frames"):
            Q.zebra_scan_sweep(panel, 9, 7, 0., bad)
    for scan in (Q.zebra_scan, Q.zebra_scan_frames):
        with np.testing.assert_raises_regex(ValueError, "phase"):
            scan(panel, 9, 7, [0.], phase=np.nan)


def test_zebra_scan_sweep_indexes_each_strip_once():
    from unittest.mock import patch

    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, 2*u*v), axis=2), 1, 1)
    opts = dict(stripes=10.5, supersample=2, sample_pattern="rotated")
    with patch.object(Q, "_scan_bins", wraps=Q._scan_bins) as index:
        frames = list(Q.zebra_scan_sweep(panel, 80, 64, 35., 7, **opts))
        assert index.call_count == 4  # One strip per subpixel offset.
    for i, frame in enumerate(frames):
        still, = Q.zebra_scan(panel, 80, 64, [35.], phase=2*np.pi*i/7, **opts)
        np.testing.assert_array_equal(frame, still)


def test_zebra_scan_guard_matches_shading_tables_without_building_them():
    from unittest.mock import patch

    # Include fractional and integral bin shifts and a partial final
    # block at the longest period eligible for compact storage.
    for frames in (7, 64, np.int64(164)):
        expected = np.zeros(Q._STRIPE_BINS, bool)
        for shift, table in Q._stripe_period(Q._stripe_frame_table, frames):
            expected |= np.roll(table, -int(shift)) == 0
        with patch.object(Q, "_stripe_frame_table", side_effect=AssertionError):
            guard = Q._scan_guard(frames)
            assert Q._scan_guard(frames) is guard and not guard.flags.writeable
        np.testing.assert_array_equal(guard, expected)
    assert Q._scan_guard(165) is None


def test_zebra_scan_repeats_compact_guards_only_at_whole_bin_offsets():
    from unittest.mock import patch

    # Beyond 164 frames, the distinct fractional offsets can still
    # fit the setup budget. Include a power of two and mixed factors.
    for frames in (166, np.int64(240), 256, 360):
        expected = np.zeros(Q._STRIPE_BINS, bool)
        for shift, table in Q._stripe_period(Q._stripe_frame_table, frames):
            expected |= np.roll(table, -int(shift)) == 0
        guard = Q._scan_guard(frames)
        assert guard is not None and not guard.flags.writeable
        np.testing.assert_array_equal(guard, expected)

    # Even a single fractional offset must not trigger a huge schedule.
    with patch.object(Q, "_stripe_period", side_effect=AssertionError):
        assert Q._scan_guard(330) is None  # 165 distinct offsets
        assert Q._scan_guard(Q._STRIPE_BINS) is None


def test_zebra_scan_long_compact_sweep_keeps_exact_transition_samples():
    frames = 240
    phase = 2*np.pi*137/frames
    up = np.arcsin(np.arctanh((np.arange(41., 240.)-140)/100)/6)
    edges = np.r_[up, np.pi-up] - phase
    source = np.r_[np.arange(Q._STRIPE_BINS)/Q._PHASE_SCALE, edges,
                   np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
    indexed = Q._scan_patterns([(slice(0, source.size), source)], frames=frames)
    (_, (index, exact), _), = indexed[0]
    assert index.nbytes + exact.nbytes < source.nbytes
    for i in (0, 1, 14, 15, 137, 239):
        offset = 2*np.pi*i/frames
        (_, gray), = Q._scan_frame_samples(indexed, offset, None, None)
        np.testing.assert_array_equal(gray, Q._scan_direct(source + offset))


def test_zebra_scan_aligned_table_matches_every_shifted_bin_and_guard():
    # Include a half-bin tie, negative guard positions, and a phase
    # that rounds up to a full turn even after phase normalization.
    bins = np.arange(Q._STRIPE_BINS, dtype=np.uint16)
    for phase in (0., 1.5/Q._PHASE_SCALE, -.5/Q._PHASE_SCALE, -.31,
                  np.nextafter(2*np.pi, 0.), 17.):
        shift, table = Q._stripe_frame_table(phase)
        offset, aligned = Q._stripe_frame_table(phase, align=True)
        assert offset == 0
        np.testing.assert_array_equal(aligned, table[bins + shift])


def test_zebra_scan_numpy_sweep_reuses_compact_indices_without_shifting():
    from unittest.mock import patch

    source = np.arange(Q._STRIPE_BINS) / Q._PHASE_SCALE
    cols = slice(0, source.size)
    indexed = Q._scan_patterns([(cols, source)], frames=7)
    (_, packed, bins), = indexed[0]
    assert isinstance(packed, tuple)
    bins.flags.writeable = False
    with patch.object(Q, "_scan_lookup", wraps=Q._scan_lookup) as lookup:
        for phase in Q._stripe_period(float, 7):
            (_, gray), = Q._scan_frame_samples(indexed, phase, None, None)
            assert lookup.call_args.args[1] is bins
            np.testing.assert_array_equal(gray, Q._scan_direct(source + phase))


def test_zebra_scan_short_sweeps_wrap_the_guard_table_without_copying_bins():
    from unittest.mock import patch

    bins = np.arange(Q._STRIPE_BINS, dtype=np.uint16)
    source = np.linspace(-9., 9., 8193)
    indexed = Q._scan_patterns([(slice(0, source.size), source)])
    (_, _, ids), = indexed[0]
    scratch = Q._scan_scratch(indexed, 1 << 20)
    for phase in (0., -1/Q._PHASE_SCALE, .5/Q._PHASE_SCALE, -.31, np.nextafter(2*np.pi, 0.)):
        table = Q._stripe_window(phase)
        assert np.shares_memory(table, Q._stripe_table())
        np.testing.assert_array_equal(table, Q._stripe_table()[bins + Q._stripe_shift(phase)])
        with patch.object(Q, "_scan_lookup", wraps=Q._scan_lookup) as lookup:
            (_, gray), = Q._scan_frame_samples(indexed, phase, None, None)
            assert lookup.call_args.args[1] is ids
        expected = Q._scan_direct(source + phase)
        np.testing.assert_array_equal(gray, expected)
        if scratch is not None:
            (_, compiled), = Q._scan_frame_samples(indexed, phase, scratch, None)
            np.testing.assert_array_equal(compiled, expected)


def test_zebra_scan_sweep_packs_only_possible_transitions():
    # Seven fractional shifts, with both sides of every byte boundary
    # mixed into a full revolution of unambiguous and guarded bins.
    frames = np.int64(7)
    phases = 2*np.pi*np.arange(frames)/frames
    up = np.arcsin(np.arctanh((np.arange(41., 240.)-140)/100)/6)
    edges = (np.r_[up, np.pi-up] - phases[:, None]).ravel()
    source = np.r_[np.arange(Q._STRIPE_BINS)/Q._PHASE_SCALE, edges,
                   np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
    cols = slice(0, source.size)
    indexed = Q._scan_patterns([(cols, source)], frames=frames)
    (_, (offsets, exact), _), = indexed[0]
    assert offsets.nbytes + exact.nbytes < source.nbytes
    images = Q._scan_period(indexed, (1, source.size), 1, frames)
    for phase, image in zip(phases, images, strict=True):
        np.testing.assert_array_equal(image[0], Q._scan_direct(source + phase))

    # Exercise the long-sweep kernels at the same seven exact phases.
    scratch = Q._scan_scratch(indexed, 1 << 20)
    if Q._sweep_kernels()[0] is not None:
        assert offsets.dtype in scratch[-1]
        for phase in phases:
            (_, gray), = Q._scan_frame_samples(indexed, phase, scratch, None)
            np.testing.assert_array_equal(gray, Q._scan_direct(source + phase))

    # Every phase is needed at the first frame. Packing would cost more.
    dense = np.resize(np.r_[up, np.pi-up], source.size)
    indexed = Q._scan_patterns([(cols, dense)], frames=frames)
    assert indexed[0][0][1] is dense


def test_zebra_scan_packed_offsets_cover_partial_groups_and_wide_indices():
    # Leave holes within and between groups, ending on a guarded sample.
    # The final offset has to survive both byte and word boundaries.
    for count in (255, 256, 65535, 65536, 65537):
        positions = np.arange(count) * 3
        source = np.arange(positions[-1] + 1) * .031
        bins = np.zeros(source.size, np.uint16)
        bins[positions] = 1
        packed = Q._scan_pack(source, bins, np.array([False, True]))
        index, exact = packed
        assert index.nbytes < source.size
        np.testing.assert_array_equal(exact, source[positions])
        gray = np.full(source.size, 40, np.uint8)
        actual = Q._scan_transitions(packed, gray, positions, .13)
        np.testing.assert_array_equal(actual[positions], Q._scan_direct(source[positions] + .13))
        gather = Q._scan_unpack_kernel(index.dtype)
        if gather is not None:
            values = np.empty(count)
            gather(index, exact, positions, Q._scan_ranks(), .13, values)
            np.testing.assert_array_equal(values, source[positions] + .13)


def test_zebra_scan_compiles_only_for_sufficient_work_at_each_packed_width():
    from unittest.mock import Mock, patch

    # A small tail with narrow offsets should not pay for a second
    # compilation. Dense strips do not contribute to either workload.
    def strip(size):
        bins = np.zeros(size, np.uint16)
        bins[::32] = 1
        packed = Q._scan_pack(np.arange(size, dtype=float), bins, np.array([False, True]))
        return slice(None), packed, bins

    tail, body = strip(4096), strip(65536)
    narrow, wide = (s[1][0].dtype for s in (tail, body))
    kernels = {dtype: Mock(signatures=[]) for dtype in (narrow, wide)}
    dense = (slice(None), np.empty(65536), np.empty(65536, np.uint16))
    patterns = [body] * 32 + [tail]
    with patch.object(Q, "_scan_unpack_kernel", side_effect=kernels.get):
        assert not Q._scan_unpackers([dense] * 32 + [tail], 512)
        assert not Q._scan_unpackers(patterns, 7)
        assert Q._scan_unpackers(patterns, 512) == {wide: kernels[wide]}
        kernels[wide].signatures = [object()]
        assert Q._scan_unpackers(patterns, 7) == {wide: kernels[wide]}


def test_zebra_scan_compacts_earlier_offsets_only_with_frame_tables():
    # Four offsets qualify together. An intervening uniform strip has
    # no phase index and must stay on the direct shading path.
    phase = np.linspace(-np.pi, np.pi, Q._STRIPE_BINS // 4)
    flat = np.zeros_like(phase)
    strips = [(slice(0, 128), p) for p in (phase, flat, phase, phase, phase)]
    short, _, _ = Q._scan_patterns(strips[:-1], frames=5)
    assert all(source is p for (_, source, _), (_, p) in zip(short, strips[:-1], strict=True))
    packed, _, _ = Q._scan_patterns(strips, frames=5)
    for _, source, bins in packed:
        if bins is None:
            assert source is flat
        else:
            assert isinstance(source, tuple)


def test_zebra_scan_compact_sweeps_use_the_requested_period_only():
    from unittest.mock import patch

    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, 2*u*v), axis=2), 1, 1)
    args = panel, 129, 128
    opts = dict(supersample=2, sample_pattern="rotated")
    grid = Q.ZebraGrid(*args, **opts)
    with patch.object(Q, "_scan_guard", wraps=Q._scan_guard) as guard:
        expected = list(Q.zebra_scan_sweep(*args, 35., 5, 90.5, **opts))
        guard.assert_not_called()
        # Only the final offset takes this scan over the frame table size.
        sweep = Q.zebra_scan_sweep(*args, 35., 5, 90.5, compact=True, **opts)
        assert guard.call_count == 1
        other = grid.sweep(35., 5, 90.5, compact=True)
        assert guard.call_count == 2
        for a, b, c in zip(expected, sweep, other, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, c)
    with np.testing.assert_raises_regex(ValueError, "compact"):
        grid.sweep(35., 5, compact="False")
    # A lazy sweep must not traverse an unbounded schedule at setup.
    assert Q._scan_guard(np.int64(2**62)) is None


def test_zebra_scan_sweep_shares_scratch_across_mixed_strips():
    from unittest.mock import patch
    from loadpath import surfacing

    # A preceding RGB sweep warms the shared lookup when Numba is available.
    list(Q._sweep_grays(np.linspace(-1., 1., Q._STRIPE_BINS), 2))
    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, .1*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    # Two indexed strips followed by a single column shaded directly.
    opts = dict(stripes=90, supersample=3, sample_pattern="rotated", interpolate_rays=True)
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 64*3*64*8):
        with patch.object(Q, "_scan_lookup", wraps=Q._scan_lookup) as numpy_lookup:
            frames = list(Q.zebra_scan_sweep(panel, 129, 64, 35., 7, **opts))
            if Q._sweep_kernels()[0] is not None:
                numpy_lookup.assert_not_called()
        with patch.object(Q, "_sweep_kernels", return_value=(None, None)):
            fallback = list(Q.zebra_scan_sweep(panel, 129, 64, 35., 7, **opts))
        with patch.object(Q, "_scan_bins", return_value=None):
            for i, (frame, other) in enumerate(zip(frames, fallback, strict=True)):
                direct, = Q.zebra_scan(panel, 129, 64, [35.], phase=2*np.pi*i/7, **opts)
                np.testing.assert_array_equal(frame, direct)
                np.testing.assert_array_equal(other, direct)


def test_zebra_scan_shares_one_phase_table_across_strips_and_offsets():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, .1*u*v), axis=2), 2, 1)
    phases = (.5/Q._PHASE_SCALE, -.5/Q._PHASE_SCALE, np.float16(-.0001), .31)
    # Four 64 x 64 strips at four offsets reach 65536 indexed samples.
    # Each final column stays on the direct path.
    opts = dict(supersample=2, sample_pattern="rotated")
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 64*3*64*8):
        with patch.object(Q, "_scan_bins", return_value=None):
            direct = [Q.zebra_scan(panel, 257, 64, [35.], 90.5, phase=p, **opts)[0]
                      for p in phases]
        scan = Q.ZebraScan(panel, 257, 64, 35., **opts)
        scan.image(90.5)  # Next still at this density will reuse indices.
        with patch.object(Q, "_stripe_frame_table", wraps=Q._stripe_frame_table) as build:
            for p, expected in zip(phases, direct, strict=True):
                np.testing.assert_array_equal(scan.image(90.5, phase=p), expected)
            assert build.call_count == len(phases)
            list(Q.zebra_scan_sweep(panel, 64, 64, 35., 3))
            assert build.call_count == len(phases)


def test_zebra_scan_sweep_skips_cold_lookup_for_short_sequences():
    from unittest.mock import Mock, patch

    u, v = np.mgrid[:2, :2]
    panel = _Panel(np.stack((u, v, u*v), axis=2), 1, 1)
    cold = Mock(signatures=[], side_effect=AssertionError)
    with patch.object(Q, "_sweep_kernels", return_value=(cold, None)):
        frames = list(Q.zebra_scan_sweep(panel, 80, 64, 35., 3))
    assert len(frames) == 3


def test_zebra_scan_sweep_keeps_exact_phases_at_byte_transitions():
    # Cover both flanks of every transition near the signed index limits.
    # Seven frames put the shifts between bins. At the chosen shift every
    # sample needs direct shading, which must leave the cached pattern intact.
    up = np.arcsin(np.arctanh((np.arange(41., 240.)-140)/100)/6)
    turns = np.arange(-32767, 32768, 4096)
    phases = 2*np.pi*np.arange(7)/7
    edge = (2*np.pi*turns[:, None] + np.r_[up, np.pi-up] - phases[3]).ravel()
    pattern = np.r_[edge, np.nextafter(edge, -np.inf), np.nextafter(edge, np.inf)]
    pattern.flags.writeable = False
    bins = Q._scan_bins(pattern)
    assert bins.dtype == np.uint16
    for phase in phases:
        shifted = bins + Q._stripe_shift(phase)
        actual = Q._scan_lookup(pattern, shifted, phase)
        expected = 140 + 100*np.tanh(6*np.sin(pattern + phase))
        np.testing.assert_array_equal(actual, expected.astype(np.uint8))


def test_zebra_scan_sums_contiguous_columns_and_returns_row_major_pixels():
    # Two full strips and a one-column tail. Each strip starts at the
    # bottom left and runs up each column, including for wide sums.
    h, w = 5, 7
    for area in (4, 9, 17**2):
        sums = Q._scan_buffer((h, w), area)
        i, x, y = np.ogrid[:area, :w, :h]
        samples = (228 + (3*x + y + i) % 12).astype(np.uint8)
        for start in range(0, w, 3):
            cols = slice(start, start + 3)
            assert sums[::-1, cols].T.flags.c_contiguous
            for strip in samples[:, cols]:
                Q._scan_samples(sums, cols, strip.ravel())
        image = Q._scan_finish(sums, area)
        expected = (samples.sum(axis=0) + area//2) // area
        np.testing.assert_array_equal(image, expected.T[::-1])
        assert image.dtype == np.uint8 and image.flags.c_contiguous


def test_zebra_scan_tiled_writes_keep_column_order_and_rounding_at_aligned_heights():
    # Cover 1, 2 and 4 KiB column strides, including byte samples and
    # uint32 sums. Each strip ends in a partial tile, the last is one column.
    for h, area, width in ((1024, 1, 67), (512, 4, 65), (1024, 4, 35),
                           (2048, 4, 17), (1024, 17**2, 17)):
        w = 2*width + 1
        x, y = np.ogrid[:w, :h]
        base = (228 + (3*x + y) % 11).astype(np.uint8)

        def strips(step):
            for start in range(0, w, step):
                cols = slice(start, min(start+step, w))
                low = base[cols].ravel()
                high = low + 1
                for i in range(area):
                    yield cols, high if i < area//2 else low

        # Exactly half a level rounds up, just under half rounds down.
        expected = base.T[::-1] + (area % 2 == 0)
        for step in (width, w):
            image = Q._scan_accumulate(strips(step), (h, w), area)
            assert image.dtype == np.uint8 and image.flags.c_contiguous
            np.testing.assert_array_equal(image, expected)


def test_zebra_scan_wide_sums_and_invalid_sampling():
    # A tilted plane reflects into a bright stripe. At 17² samples
    # the byte sum exceeds uint16 even before rounding.
    panel = _Panel([[[x, y, -y/3] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    image, = Q.zebra_scan(panel, 2, 1, [0.], 2, supersample=17)
    assert np.all(image == 239)
    for scan in (Q.zebra_scan, Q.zebra_scan_frames):
        with np.testing.assert_raises_regex(ValueError, "sample_pattern"):
            scan(panel, 2, 1, [0.], sample_pattern="unknown")
        for bad in (0, -1, True, np.bool_(False), 1.5):
            with np.testing.assert_raises_regex(ValueError, "supersample"):
                scan(panel, 2, 1, [0.], supersample=bad)


def test_zebra_scan_reuses_packed_cross_products_for_normal_planes():
    from unittest.mock import patch

    # Non-contiguous tangent grids must stay intact for other views.
    rng = np.random.default_rng(27)
    a, b = rng.normal(size=(2, 13, 17, 3))[:, ::-1, ::2]
    a.flags.writeable = b.flags.writeable = False
    expected = Q._zebra_normals(a, b)
    cross = Q._scan_cross(a, b)
    with patch.object(Q, "_scan_cross", return_value=cross):
        normals = Q._scan_normals(a, b)
    assert normals.flags.c_contiguous and np.shares_memory(normals, cross[1])
    np.testing.assert_array_equal(normals.T.view(np.uint64), expected.view(np.uint64))


def test_zebra_scan_recycles_only_disposable_tangent_grids():
    from unittest.mock import patch
    from loadpath import surfacing

    u, v = np.mgrid[:3, :3]
    poles = np.stack((u, v, (u-1)*(v-1)/2), axis=2)
    panel = _Panel(poles, 2, 2)
    camera = Camera(direction="top")
    # Two full strips and a padded singleton. Retain all the views to
    # catch aliasing across both strip boundaries and subpixel offsets.
    args = panel, 9, 5
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*5*8):
        reference, _, _ = Q._scan_geometry(*args, 2, "rotated", None, Q._zebra_normals)
        expected = list(reference)
        with patch.object(Q, "_scan_cross", wraps=Q._scan_cross) as cross:
            normals = Q.ZebraGrid(*args, supersample=2, sample_pattern="rotated")._normals
            _, blocks, _, _ = Q._scan_setup(*args, [35.], 10.5, 2, "rotated", None)
            rays = list(blocks)
        for (cols, n), (_, actual), (_, reflected) in zip(expected, normals, rays, strict=True):
            np.testing.assert_array_equal(actual.T.view(np.uint64), n.view(np.uint64))
            target = Q._reflected_rays(n, None, camera)
            np.testing.assert_array_equal(reflected.view(np.uint64), target.view(np.uint64))
        for (cols, values), call in zip(normals + rays, cross.call_args_list, strict=True):
            assert np.shares_memory(values, call.args[1]) == (cols.stop - cols.start == 4)

    # A custom evaluator may return borrowed planes. A rational grid
    # would keep a fourth plane alive for the lifetime of the snapshot.
    class Borrowed(_Panel):
        def _partials(self, *args, **kwargs):
            grid = super()._partials(*args, **kwargs)
            for part in grid.values():
                part.flags.writeable = False
            return grid

    for surface in (Borrowed(poles, 2, 2), _Panel(poles, 2, 2, weights=1.+u+v)):
        with patch.object(Q, "_scan_cross", wraps=Q._scan_cross) as cross:
            (_, values), = Q.ZebraGrid(surface, 9, 5)._normals
        assert all(not np.shares_memory(values, part) for part in cross.call_args.args)


def test_zebra_scan_preserves_camera_rays_and_gray_transitions():
    cam = Camera(direction="top")
    u, v = np.mgrid[:3, :2]
    panel = _Panel(np.stack((u, v, 3*u*v), axis=2), 2, 1,
                   weights=[[1., 1.], [2., 2.], [3., 3.]])
    grid = np.linspace(0., 1., 23)
    a = panel.derivative(grid, grid, 1, 0)
    b = panel.derivative(grid, grid, 0, 1)
    # Include horizontal and exactly grazing normals. Fractional counts
    # distinguish the signs of zero at the atan2 branch cut.
    a[0, :2] = [[1., 0., 0.], [0., 0., 1.]]
    b[0, :2] = [0., 1., 0.]
    normals = Q._zebra_normals(a, b)
    np.testing.assert_array_equal(Q._scan_normals(a, b).T.view(np.uint64), normals.view(np.uint64))
    expected = Q._reflected_rays(normals, None, cam)
    rays = Q._scan_rays(a, b)
    np.testing.assert_array_equal(rays.view(np.uint64), expected.view(np.uint64))

    # Probe each integer gray boundary and the adjacent floating values.
    angles = np.arcsin(np.arctanh((np.arange(41., 240.) - 140)/100)/6)
    angles = np.r_[angles, np.pi - angles] / 10.5
    t = np.concatenate([np.nextafter(angles, -np.inf), angles, np.nextafter(angles, np.inf)])
    rays = np.column_stack((np.zeros_like(t), np.sin(t), np.cos(t)))
    light = Q._stripe_axes(cam, cam.right)
    phase = 10.5 * Q._stripe_angles(rays, light)
    gray = (140 + 100*np.tanh(6*np.sin(phase))).astype(np.uint8)
    image = np.empty((3, len(t)//3), np.uint8)
    Q._scan_strip(image, slice(None), rays, light, 10.5)
    np.testing.assert_array_equal(image, gray.reshape(-1, 3).T[::-1])


def test_zebra_scan_fused_rays_match_packed_normals_or_fall_back():
    from unittest.mock import patch

    # Simulate an einsum build which adds X and Y first. Last-bit
    # differences must keep this installation on the NumPy path.
    def xyz(n, *, out=None):
        x, y, z = n.T
        return np.sqrt(x*x + y*y + z*z, out=out)

    with patch.object(Q, "_normal_lengths", xyz):
        assert Q._scan_ray_kernel.__wrapped__() is None

    kernel = Q._scan_ray_kernel()
    rng = np.random.default_rng(83)
    a, b = rng.normal(size=(2, 3, 53, 97)).transpose(0, 2, 3, 1)
    a[0, :3] = [[1., 0., 0.], [0., 0., 1.], [1., 0., -1.]]
    b[0, :3] = [0., 1., 0.]
    expected = Q._scan_rays(a, b)
    rays = Q._scan_rays(a.copy(order="K"), b.copy(order="K"), overwrite=True, kernel=kernel)
    np.testing.assert_array_equal(rays.view(np.uint64), expected.view(np.uint64))
    b[-1, -1] = a[-1, -1]
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        Q._scan_rays(a, b, overwrite=True, kernel=kernel)


def test_zebra_scan_fused_normal_planes_preserve_bits_and_reuse_storage():
    kernel = Q._scan_ray_kernel()
    rng = np.random.default_rng(28)
    a, b = rng.normal(size=(2, 3, 13, 17)).transpose(0, 2, 3, 1)
    a[0, :2] = [[1., 0., -0.], [0., 0., 1.]]
    b[0, :2] = [0., 1., 0.]
    expected = Q._zebra_normals(a, b)
    target = b.copy(order="K")
    normals = Q._scan_normals(a.copy(order="K"), target, overwrite=True, kernel=kernel)
    assert normals.flags.c_contiguous and np.shares_memory(normals, target)
    np.testing.assert_array_equal(normals.T.view(np.uint64), expected.view(np.uint64))

    b[-1, -1] = a[-1, -1]
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        Q._scan_normals(a, b, overwrite=True, kernel=kernel)


def test_zebra_scan_shares_normal_kernel_across_oblique_views_and_grids():
    from unittest.mock import Mock, call, patch
    from loadpath import surfacing

    panel = _Panel([[[x, y, 2*x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    camera = Camera(direction=(.24, -.37, -1.), up=(.15, 1., .08))
    args = panel, 9, 5
    opts = dict(supersample=2, sample_pattern="rotated")
    lights = [35., 125.], 10.5
    kernel = Q._scan_ray_kernel()
    traced = Mock(wraps=kernel) if kernel is not None else None
    # Two four-column strips and a padded singleton for each offset.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 4*3*5*8):
        with patch.object(Q, "_scan_ray_kernel_for_grid", return_value=None):
            expected = Q.ZebraGrid(*args, **opts)
        with patch.object(Q, "_scan_ray_kernel_for_grid", return_value=traced) as select:
            grid = Q.ZebraGrid(*args, **opts)
            tilted = Q.zebra_scan(*args, *lights, camera=camera, **opts)
            views = Q.zebra_scan_views(*args, [Camera(direction="top"), camera], *lights, **opts)
        assert select.call_args_list == [call(9*5*4, top=False)] * 3
        if traced is not None:
            assert traced.call_count == 3*2*4
    for (_, old), (_, new) in zip(expected._normals, grid._normals, strict=True):
        np.testing.assert_array_equal(old.view(np.uint64), new.view(np.uint64))
    reference = expected.images(*lights, camera=camera)
    np.testing.assert_array_equal(tilted, reference)
    np.testing.assert_array_equal(views, [expected.images(*lights), reference])


def test_zebra_scan_compiles_reflections_for_rays_only_once_across_lights():
    from functools import lru_cache
    from unittest.mock import Mock, patch
    from loadpath import surfacing

    panel = _Panel([[[x, y, 2*x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    args = panel, 80, 64, [35., 90., 125., 35.], 10.5
    opts = dict(phase=.31, supersample=2, sample_pattern="rotated")
    with patch.object(Q, "_scan_ray_kernel_for_grid", return_value=None):
        reference = Q.zebra_scan(*args, **opts)
    kernel = Q._scan_ray_kernel()
    with patch.object(Q, "_scan_ray_kernel_for_grid", return_value=kernel) as select:
        np.testing.assert_array_equal(Q.zebra_scan(*args, **opts), reference)
        select.assert_called_once_with(80*64*4, top=True)

    basis = lru_cache(maxsize=1)(lambda: Mock(signatures=[]))
    factory = lru_cache(maxsize=1)(lambda: Mock(signatures=[object()]))
    with patch.object(surfacing, "_quintic_basis_kernel", basis), patch.object(Q, "_scan_ray_kernel", factory):
        assert Q._scan_ray_kernel_for_grid(40_000_000) is None
        assert Q._scan_ray_kernel_for_grid(58_000_000, top=False) is None
        basis().signatures = [object()]
        assert Q._scan_ray_kernel_for_grid(80*64*4) is None
        assert Q._scan_ray_kernel_for_grid(40_000_000, top=False) is None
        assert Q._scan_ray_kernel_for_grid(40_000_000) is factory()
        assert Q._scan_ray_kernel_for_grid(80*64*4) is factory()
        assert Q._scan_ray_kernel_for_grid(80*64*4, top=False) is factory()
        factory.cache_clear()
        assert Q._scan_ray_kernel_for_grid(58_000_000, top=False) is factory()


def test_zebra_scan_lookup_keeps_quantization_across_turns():
    from unittest.mock import patch

    # Both flanks of every byte transition, including negative turns
    # and phases just inside the signed index range.
    edge = np.arcsin(np.arctanh((np.arange(41., 240.)-140)/100)/6)
    turns = np.array([-32767, -90, -1, 0, 1, 90, 32766])
    edges = (np.r_[edge, np.pi-edge] + 2*np.pi*turns[:, None]).ravel()
    phase = np.r_[np.linspace(-180*np.pi, 180*np.pi, Q._STRIPE_BINS),
                  edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
    expected = (140 + 100*np.tanh(6*np.sin(phase))).astype(np.uint8)
    with patch.object(Q, "_stripe_table", wraps=Q._stripe_table) as table:
        np.testing.assert_array_equal(Q._scan_gray(phase.copy()), expected)
        assert table.called
    kernel = Q._scan_shading_kernel()
    np.testing.assert_array_equal(Q._scan_gray(phase.copy(), kernel), expected)

    # A complete strip can fall on transitions. Large finite phases
    # must never be narrowed to a signed integer before wrapping.
    for p in (np.resize(edges, phase.size), phase*1e8):
        expected = (140 + 100*np.tanh(6*np.sin(p))).astype(np.uint8)
        with np.errstate(invalid="raise"):
            np.testing.assert_array_equal(Q._scan_gray(p.copy()), expected)
            np.testing.assert_array_equal(Q._scan_gray(p.copy(), kernel), expected)


def test_zebra_scan_only_compiles_for_large_batches_then_reuses_for_frames():
    from functools import lru_cache
    from unittest.mock import Mock, patch
    from loadpath import surfacing

    panel = _Panel([[[x, y, 2*x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    args = panel, 80, 64, [35., 125., 90.], 10.5
    opts = dict(phase=.31, supersample=2, sample_pattern="rotated")
    with patch.object(Q, "_scan_kernel_for_batch", return_value=None), \
            patch.object(Q, "_scan_bins", return_value=None):
        direct = Q.zebra_scan(*args, **opts)

    # Simulate a cold process even if earlier tests compiled both kernels.
    basis = lru_cache(maxsize=1)(lambda: Mock(signatures=[]))
    factory = lru_cache(maxsize=1)(Q._scan_shading_kernel.__wrapped__)
    with patch.object(surfacing, "_quintic_basis_kernel", basis), \
            patch.object(Q, "_scan_shading_kernel", factory), \
            patch.object(Q, "_SCAN_COMPILE_SAMPLES", 80*64*3*4):
        np.testing.assert_array_equal(Q.zebra_scan(*args, **opts), direct)
        assert not factory.cache_info().currsize
        basis().signatures = [object()]
        np.testing.assert_array_equal(list(Q.zebra_scan_frames(*args, **opts)), direct)
        assert not factory.cache_info().currsize
        np.testing.assert_array_equal(Q.zebra_scan(*args, **opts), direct)
        assert factory.cache_info().currsize
        if factory() is not None:
            with patch.object(Q, "_scan_bins", wraps=Q._scan_bins) as bins:
                np.testing.assert_array_equal(list(Q.zebra_scan_frames(*args, **opts)), direct)
                bins.assert_not_called()


def test_zebra_scan_preshifted_strip_rechecks_one_bin_per_byte_transition():
    from unittest.mock import patch

    phase = np.arange(Q._STRIPE_BINS) / Q._PHASE_SCALE
    expected = (140 + 100*np.tanh(6*np.sin(phase))).astype(np.uint8)
    changes = np.count_nonzero(expected != np.roll(expected, 1))
    with patch.object(Q, "_scan_direct", wraps=Q._scan_direct) as direct:
        np.testing.assert_array_equal(Q._scan_gray(phase), expected)
        assert sum(call.args[0].size for call in direct.call_args_list) == changes


def test_zebra_scan_frames_reject_a_singular_final_strip():
    from unittest.mock import patch
    from loadpath import surfacing

    # The last sample is u=7/8, where the derivative 1.75 - 2u vanishes.
    panel = _Panel([[[x, y, 0.] for y in (0., 1.)] for x in (0., .875, .75)], 2, 1)
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 3*8):
        with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
            Q.zebra_scan_frames(panel, 4, 1, [0., 90.])
    # The centre ray is regular, but a rotated subgrid hits 7/8.
    for scan in (Q.zebra_scan, Q.zebra_scan_frames):
        with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
            scan(panel, 1, 1, [0.], supersample=2, sample_pattern="rotated")


def test_zebra_scan_flat_mirror_at_a_distant_origin():
    # All pole differences survive the translation exactly. A horizontal
    # mirror reflects straight up at every pixel, with zero stripe phase.
    u, v = np.mgrid[:6, :6]
    poles = np.stack((u, v, 0*u), axis=2) * 2.**-10
    panel = _Panel(poles + [2.**34, -2.**33, 2.**32], 5, 5)
    image, = Q.zebra_scan(panel, 65, 41, [0.], stripes=90)
    assert np.all(image == 140)


def test_zebra_camera_flat_mirror_at_a_distant_origin():
    u, v = np.mgrid[:6, :6]
    poles = np.stack((u, v, 0*u), axis=2) * 2.**-10
    panel = _Panel(poles + [2.**34, -2.**33, 2.**32], 5, 5)
    cam = Camera(direction="top", width=65, height=41, ortho=5*2.**-10)
    image = Q.zebra_surface(panel, cam, stripes=90, n=(21, 21))
    # Differentiating the absolute coordinates makes this flat panel ripple.
    assert np.all(image == 140)


def test_zebra_camera_projection_preserves_depth_on_both_sides_of_the_eye():
    # Only the perspective divisor is clipped. The renderer needs the
    # original signed depth even for vertices within the near plane.
    origin = np.array([2.**40, -2.**39, 2.**38])
    local = np.array([[1., 2., -3.], [3., -1., -5e-7], [1., 1., 0.], [-1., 2., 4.]])
    for lens in (dict(fov=50.), dict(ortho=4.)):
        cam = Camera(position=origin, direction="top", width=51, height=33, **lens)
        points = np.asfortranarray(local)
        screen = cam.project(points, origin=origin)
        x, y, z = local.T
        scale = cam.focal if cam.perspective else cam.width / cam.ortho
        divisor = np.maximum(-z, 1e-6) if cam.perspective else 1.
        expected = np.column_stack((25.5 + scale*x/divisor, 16.5 - scale*y/divisor, -z))
        np.testing.assert_array_equal(screen, expected)
        np.testing.assert_array_equal(points, local)
        assert screen.flags.c_contiguous and not np.shares_memory(screen, points)


def test_zebra_camera_reuses_only_private_vertices_after_framing():
    origin = np.array([2.**34, -2.**33, 2.**32])
    points = np.array([[1., 2., -3.], [-3., 2., 0.], [1., -1., 2.], [-1., 2., 4.]])
    points.setflags(write=False)
    for lens in ({}, dict(position=origin + [0., 0., 1.], fov=48.)):
        reference = Camera(direction="top", width=31, height=19, **lens)
        expected = reference.project(points, origin=origin)
        assert not np.shares_memory(expected, points)
        for order in ("C", "F"):
            camera = Camera(direction="top", width=31, height=19, **lens)
            vertices = points.copy(order=order)
            screen = camera._project(vertices, origin, reuse=True)
            assert np.shares_memory(screen, vertices) and screen.flags.c_contiguous
            np.testing.assert_array_equal(screen, expected)
            np.testing.assert_array_equal(camera.position, reference.position)
            assert camera.ortho == reference.ortho


def test_zebra_projection_blocks_cross_grids_without_moving_vertices():
    from unittest.mock import patch
    from loadpath import surfacing

    origin = np.array([2.**32, -2.**33, 2.**34])
    poles = np.array([[[x, y, x*y/4] for y in (-1., 0., 1.)] for x in (-1., 1.)])
    panel = _Panel(poles + origin, 1, 1, vknots=[0., 0., .43, 1., 1.],
                   weights=[[1., .75, 1.], [1., 1.5, 1.]])
    grids, _ = Q._zebra_mesh(panel, (7, 9), 3, {})
    tasks = [(panel, u, v) for u, v, _, _ in grids]
    xyz = [panel._evaluate(u, v, 0, 0, True, False, values=panel.poles - origin)
           for _, u, v in tasks]
    points = np.concatenate([grid.reshape(-1, 3) for grid in xyz])
    for lens in ({}, dict(position=origin + [.2, -.3, 4.], fov=46.)):
        def view():
            return Camera(direction=(.2, .3, -1.), width=43, height=31, **lens)

        expected = view().project(points, origin=origin)
        camera = view()
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*3*8), \
                patch.object(camera, "_project", wraps=camera._project) as project:
            screen = Q._project_zebra_grids(tasks, camera, origin)
        assert (project.call_count > 1) == bool(lens)
        for call in project.call_args_list:
            assert np.shares_memory(screen, call.args[0])
        assert screen.flags.c_contiguous
        np.testing.assert_array_equal(screen, expected)


def test_zebra_automatic_frame_bounds_all_blocks_before_projecting():
    from unittest.mock import patch
    from loadpath import surfacing

    # The last patch extends the frame and sets the nearest depth.
    # Keep a short tail after three whole vector blocks.
    origin = np.array([2.**34, -2.**33, 2.**32])
    poles = np.array([[[x, y, x*y/4] for y in (-1., 1.)] for x in (-1., 1.)])
    tasks = [(_Panel(poles + origin + shift, 1, 1), np.linspace(0, 1, n), np.linspace(0, 1, m))
             for shift, n, m in [([-4., 0., 0.], 8, 8), ([7., 3., 5.], 7, 7)]]
    local = np.asfortranarray(np.concatenate([
        s._evaluate(u, v, 0, 0, True, False, values=s.poles - origin).reshape(-1, 3)
        for s, u, v in tasks]))
    for lens in ({}, dict(ortho=12.), dict(position=origin + [0., 0., 10.])):
        def view():
            return Camera(direction=(.2, .3, -1.), width=43, height=31, **lens)

        reference, camera = view(), view()
        expected = reference.project(local, origin=origin)
        sizes = []
        fit = camera._fit_blocks

        def observe(blocks, margin):
            def record():
                for block in blocks:
                    sizes.append(len(block))
                    yield block
            return fit(record(), margin)

        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*3*8), \
                patch.object(camera, "_fit_blocks", observe), \
                patch.object(camera, "_screen", wraps=camera._screen) as draw:
            screen = Q._project_zebra_grids(tasks, camera, origin)
        assert sizes == [32, 32, 49]
        assert [len(call.args[0]) for call in draw.call_args_list] == sizes
        np.testing.assert_array_equal(screen, expected)
        np.testing.assert_array_equal(camera.position, reference.position)
        assert not camera.frame and camera.ortho == reference.ortho


def test_zebra_automatic_frame_preserves_custom_fit():
    from unittest.mock import patch
    from loadpath import surfacing

    class Wide(Camera):
        def fit(self, points, margin=1.5):
            self.cloud = points
            return super().fit(points, margin)

    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-2., 2.)], 1, 1)
    sites = np.linspace(0., 1., 11)
    camera = Wide(direction="top", width=20, height=20)
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*3*8):
        Q._project_zebra_grids([(panel, sites, sites)], camera, np.zeros(3))
    assert camera.ortho == 6.
    np.testing.assert_array_equal(camera.cloud, panel(sites, sites).reshape(-1, 3))


def test_zebra_camera_translation_preserves_rational_seams_and_sweep():
    # Two rational patches share a sharp edge. All pole and camera
    # differences remain exact after shifting the whole scene.
    poles = np.array([[[x, y, .125*abs(y) + .0625*x*y] for y in (-1., 0., 1.)] for x in (-1., 1.)])

    def images(shift, perspective, spline):
        pair = [_Panel(poles[:, i:i+2] + shift, 1, 1, weights=[[1., 1.], [1.5, 1.5]]) for i in (0, 1)]
        lens = dict(position=shift + [.125, -.0625, 3.], fov=39.) if perspective else {}
        cam = Camera(direction="top", width=45, height=42, **lens)
        options = dict(n=(9, 13), spline_normals=spline, stripes=56)
        frames = list(Q.zebra_sweep(reversed(pair), cam, 3, **options))
        # Reuse the same camera after automatic framing, reversing draw order.
        np.testing.assert_array_equal(frames[0], Q.zebra_surfaces(pair, cam, **options))
        assert np.all(frames[0][4:-4, 6:-6] != 255)
        return frames

    for perspective in (False, True):
        for spline in (False, True):
            local = images(np.zeros(3), perspective, spline)
            moved = images(np.array([2.**41, -2.**40, 2.**39]), perspective, spline)
            np.testing.assert_array_equal(moved, local)


def test_zebra_camera_keeps_local_detail_with_distant_offscreen_patch():
    poles = np.array([[[x, y, 0.] for y in (-.5, .5)] for x in (-.5, .5)])
    near = _Panel(poles, 1, 1)
    far = _Panel(8*poles - [2.**52, 0., 0.], 1, 1)
    cam = Camera(position=(0., 0., 3.), direction="top", width=32, height=32, ortho=1.)
    assert np.all(Q.zebra_surfaces([far, near], cam, n=(2, 2)) == 140)


def test_zebra_fixed_camera_skips_only_hulls_outside_a_common_plane():
    from unittest.mock import patch
    # Every corner lies outside the view. The middle row pulls the rational
    # surface back into it, with a silhouette inside the sensor.
    poles = np.array([[[x, y, z] for y in (-.35, .35)]
                      for x, z in [(1.5, 0.), (-1., .2), (1.5, .4)]])
    panel = _Panel(poles, 2, 1, weights=[[1., 1.], [2., 2.], [1., 1.]])
    shifts = [(4, 0, 0), (-4, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 4)]
    outside = [_Panel(poles + shift, 2, 1) for shift in shifts]
    scene = outside[:2] + [panel] + outside[2:]
    for lens in (dict(ortho=2.), dict(fov=36.)):
        cam = Camera(direction="top", position=(0, 0, 3), width=40, height=20, **lens)
        opts = dict(n=(9, 5), ray_steps=1, supersample=2, sample_pattern="rotated",
                    edge_supersample=3)
        with patch.object(Q, "_outside_zebra_view", return_value=False):
            reference = Q.zebra_surfaces(scene, cam, **opts)
        assert np.any(reference != 255)
        with patch.object(Q, "_zebra_mesh", wraps=Q._zebra_mesh) as mesh:
            np.testing.assert_array_equal(Q.zebra_surfaces(scene, cam, **opts), reference)
            assert [call.args[0] for call in mesh.call_args_list] == [panel]


def test_zebra_perspective_hull_crosses_the_eye_plane():
    # Dividing each pole by signed depth would put all four to the
    # right of the image, yet the patch crosses the centre ray.
    panel = _Panel([[[x, y, z] for y in (-.5, .5)] for x, z in [(-2., 4.), (2., 0.)]], 1, 1)
    cam = Camera(direction="top", position=(0, 0, 3), width=21, height=17, fov=36.)
    image = Q.zebra_surface(panel, cam, n=(9, 5))
    assert np.all(image[8, 10] != 255)


def test_zebra_empty_fixed_view_and_automatic_framing():
    from unittest.mock import patch
    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (5., 7.)], 1, 1)
    camera = dict(direction="top", position=(0, 0, 3), width=19, height=13)
    bg = np.arange(13*19*3, dtype=np.uint8).reshape(13, 19, 3)
    with patch.object(Q, "_zebra_mesh", side_effect=AssertionError):
        view = Q.ZebraView([panel], Camera(**camera, ortho=1.), background=bg,
                           supersample=2, edge_supersample=4)
        np.testing.assert_array_equal(view.image(), bg)
        for frame in view.sweep(2):
            np.testing.assert_array_equal(frame, bg)
    # A nominal starting position does not make a framing camera fixed.
    auto = Camera(**camera)
    framed = Q.zebra_surface(panel, auto, n=(2, 2))
    assert np.all(framed[6, 9] == 140)
    # Once framed, the first pole is on screen and no hull scan is needed.
    with patch.object(Q, "_outside_zebra_view", side_effect=AssertionError):
        np.testing.assert_array_equal(Q.zebra_surface(panel, auto, n=(2, 2)), framed)


def test_zebra_scan_normal_is_independent_of_units():
    # Represent (u, v, uv/2) with denominator 1 + 2u. The homogeneous
    # X coefficients of u + 2u² are 0, 1/2, 3 in the quadratic basis.
    u, v = np.meshgrid([0., .25, 1.], [0., 1.], indexing="ij")
    poles = np.stack((u, v, u*v/2), axis=2)
    weights = [[1., 1.], [2., 2.], [3., 3.]]

    def scan(scale):
        panel = _Panel(poles*scale, 2, 1, weights=weights)
        return Q.zebra_scan(panel, 17, 13, [0., 35.], stripes=90)

    reference = Q.zebra_scan(_Panel(poles[::2], 1, 1), 17, 13, [0., 35.], stripes=90)
    for scale in (2.**-25, 2.**-300, 2.**300):
        np.testing.assert_array_equal(scan(scale), reference)
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        scan(0.)


def test_mesh_zebra_smoothing_keeps_unique_edge_weights_and_tracks_face_edits():
    import trimesh

    # Several faces share 0-1, including reversed and repeated faces.
    # A collapsed triangle contributes a self-edge, and vertex 5 is idle.
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                         [0., -1., 0.], [0., 0., 1.], [1., 1., 1.]])
    faces = [[0, 1, 2], [1, 0, 3], [0, 1, 4], [0, 1, 2], [2, 2, 0]]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    values = np.random.default_rng(43).normal(size=vertices.shape)

    def check():
        graph = Q._zebra_adjacency(mesh)
        assert Q._zebra_adjacency(mesh) is graph
        expected, _ = Q._adjacency(mesh)
        np.testing.assert_array_equal(graph.toarray(), expected.toarray())
        np.testing.assert_array_equal(Q._smooth(graph, values, 3), Q._smooth(expected, values, 3))
        return graph

    first = check()
    assert first[0, 1] == first[1, 0] == 1 and first[2, 2] == 2
    assert first[5].nnz == 0
    mesh.faces[0, 2] = 5
    assert check()[0, 5] == 1


def test_mesh_zebra_smoothing_alternates_private_buffers_in_vertex_order():
    from types import SimpleNamespace
    from unittest.mock import patch
    from loadpath import surfacing

    # A doubled self-edge, a nonuniform fan and an isolated vertex.
    mesh = SimpleNamespace(vertices=np.zeros((6, 3)),
                           edges_unique=np.array([[0, 1], [0, 3], [0, 4], [1, 2], [3, 3]]))
    graph = Q._zebra_adjacency(mesh)
    normals = np.random.default_rng(138).normal(size=mesh.vertices.shape)
    normals.flags.writeable = False
    original = normals.tobytes()
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", normals.nbytes - 1):
        for steps in (1, 2, 3, 6):
            expected = Q._smooth(graph, normals, steps)
            with patch.object(Q, "_smooth", wraps=Q._smooth) as fallback:
                actual = Q._smooth_zebra(graph, normals, steps)
                assert fallback.called == (Q._zebra_smooth_kernel() is None)
            assert actual.tobytes() == expected.tobytes()
            assert not np.shares_memory(actual, normals)
            assert normals.tobytes() == original


def test_mesh_zebra_smoothing_respects_custom_edges():
    from types import SimpleNamespace

    mesh = SimpleNamespace(vertices=np.eye(3), faces=np.array([[0, 1, 2]]),
                           edges_unique=np.array([[0, 1]]))
    graph = Q._zebra_adjacency(mesh)
    assert graph.nnz == 2 and graph[0, 1] == graph[1, 0] == 1


def test_mesh_zebra_preserves_framing_and_depth_ties_with_shared_vertices():
    from copy import copy
    from types import SimpleNamespace
    from loadpath.raster import render

    # Two triangles share a diagonal. A duplicate with different normals
    # must lose every tie. The unused outlier must not affect framing.
    vertices = np.array([[-1., -1., 0.], [1., -1., .5], [1., 1., .5], [-1., 1., 0.]])
    points = np.vstack([vertices, vertices[:3], [1e6, 2e6, 3e6]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int32)
    normals = np.array([[x, y, 2.] for x, y, _ in points])
    normals[4:7] *= -1
    points.flags.writeable = faces.flags.writeable = False
    mesh = SimpleNamespace(vertices=points, faces=faces, vertex_normals=normals,
                           face_normals=np.zeros((3, 3)))
    for lens in (dict(direction="top"), dict(position=(.1, .2, 3.), look_at=(0., 0., 0.), fov=45.)):
        cam = Camera(width=35, height=31, **lens)
        ref = render(mesh, copy(cam))
        expected = Q._pixel_interp(mesh, ref, normals, packed=True)
        actual, mask = Q._mesh_zebra_samples(mesh, cam, normals)
        assert mask.any() and set(ref["owner"][mask]) == {0, 1}
        np.testing.assert_array_equal(cam.position, ref["camera"].position)
        assert cam.ortho == ref["camera"].ortho
        np.testing.assert_array_equal(mask, ref["mask"])
        np.testing.assert_array_equal(actual, expected)


def test_mesh_zebra_checks_indices_before_compiled_rasterization():
    from types import SimpleNamespace

    cam = Camera(position=(0., 0., 2.), direction="top", width=11, height=9, ortho=2.)
    for index in (3, -4, np.uint64(2**64 - 1)):
        faces = np.array([[0, 1, index]], dtype=type(index))
        mesh = SimpleNamespace(vertices=np.eye(3), faces=faces, vertex_normals=np.eye(3))
        with np.testing.assert_raises(IndexError):
            Q.zebra_image(mesh, cam, smooth=0)


def test_mesh_zebra_keeps_separate_custom_camera_projections():
    from types import SimpleNamespace

    calls = []

    class CustomCamera(Camera):
        def project(self, points):
            calls.append(len(points))
            screen = super().project(points)
            screen.flags.writeable = False
            return screen

    vertices = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    mesh = SimpleNamespace(vertices=vertices, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                           face_normals=np.zeros((2, 3)), vertex_normals=np.tile([0., 0., 1.], (4, 1)))
    settings = dict(direction="top", width=13, height=11)
    for sampling in ({}, dict(supersample=2, sample_pattern="rotated")):
        calls.clear()
        image = Q.zebra_image(mesh, CustomCamera(**settings), smooth=0, **sampling)
        assert calls == [6, 4]
        np.testing.assert_array_equal(image, Q.zebra_image(mesh, Camera(**settings), smooth=0, **sampling))


def test_mesh_zebra_reflects_packed_blocks_at_the_original_sensor_pixels():
    from unittest.mock import patch
    from loadpath import surfacing

    # Strided coverage, missing rows and a lone sample after two blocks.
    mask = np.zeros((17, 19), bool).T
    mask[::4, 1::2] = True
    mask[1::4, 2::3] = True
    assert mask.sum() == 65
    normals = np.random.default_rng(142).normal(size=(65, 3))
    normals[31:34] = [[0., -0., 0.], [0., 0., 1e-13], [-1., 0., 0.]]
    normals.flags.writeable = mask.flags.writeable = False
    for lens in (dict(ortho=4.), dict(fov=47.)):
        cam = Camera(position=(1., 2., 3.), look_at=(0., 0., 0.), width=17, height=19, **lens)
        axis = cam.up + .25*cam.right
        rays = Q._reflected_rays(normals, mask, cam, normalize=True)
        up, side = Q._stripe_axes(cam, axis)
        expected = np.arctan2(rays @ up, rays @ side)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*4*rays.itemsize), \
                patch.object(Q, "_reflected_rays", wraps=Q._reflected_rays) as reflect:
            actual = Q._reflection_angles(normals, mask, cam, axis)
        sizes = [len(call.args[0]) for call in reflect.call_args_list]
        assert sizes == ([32, 33] if cam.perspective else [65])
        assert actual.tobytes() == expected.tobytes()


def test_mesh_zebra_reuses_private_normals_only_after_reflecting_each_block():
    from unittest.mock import patch
    from loadpath import surfacing

    # A strided mask with gaps and a lone final sample after four blocks.
    mask = np.zeros((22, 18), bool).T
    mask[::2, 1::3] = True
    mask[-1, :2] = True
    assert mask.sum() == 65
    normals = np.random.default_rng(381).normal(size=(65, 3))
    normals[15:18] = [[0., -0., 0.], [0., 0., 1e-13], [1., 0., -0.]]
    normals[-1] = [0., 0., 1.]
    for lens in (dict(ortho=4.), dict(fov=47.)):
        cam = Camera(position=(0., 0., 3.), direction="top", width=11, height=9, **lens)
        sensor = Q._zebra_sensor(cam, 2)
        offsets = Q._zebra_offsets(cam, 2, "rotated")
        rays = Q._reflected_rays(normals, mask, sensor, normalize=True, offsets=offsets)
        axis = cam.right + .25*cam.up
        up, side = Q._stripe_axes(sensor, axis)
        expected = np.arctan2(rays @ up, rays @ side)
        samples = normals.copy()
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 16*4*rays.itemsize), \
                patch.object(Q, "_mesh_zebra_normals", return_value=(samples, mask, sensor, offsets)), \
                patch.object(Q, "_stripe_frame") as frame:
            Q.zebra_image(None, cam, axis=axis, supersample=2, sample_pattern="rotated")
            actual = frame.call_args.args[0]
            assert np.shares_memory(actual, samples)
            assert actual.tobytes() == expected.tobytes()
            samples[:] = normals
            view = Q.ZebraView.from_mesh(None, cam, supersample=2, sample_pattern="rotated")
            assert np.shares_memory(view._rays, samples)
            assert view._rays.tobytes() == rays.tobytes()
            # A caller supplying normals to the angle helper keeps its input.
            samples[:] = normals
            borrowed = Q._reflection_angles(samples, mask, sensor, axis, offsets=offsets)
            assert samples.tobytes() == normals.tobytes()
            assert borrowed.tobytes() == expected.tobytes()


def test_mesh_zebra_streams_perspective_rays_only_with_matching_rounding():
    from unittest.mock import patch
    from loadpath import surfacing

    # An einsum build that adds X and Y first must retain the NumPy path.
    def xyz(expr, n, d):
        x, y, z = (n*d).T
        return x + y + z

    with patch.object(np, "einsum", xyz):
        assert Q._mesh_ray_kernel.__wrapped__() is None

    cam = Camera(position=(3., 1., 2.), look_at=(0., 0., 0.), width=13, height=17, fov=39.)
    mask = np.zeros((cam.height, cam.width), bool)
    mask[::3, 1::2] = True
    mask[-1, -1] = True
    n = np.random.default_rng(27).normal(size=(mask.sum(), 3))
    n[:3] = [[0., -0., 0.], [0., -1e-13, 0.], [-1., 0., 0.]]
    axes = Q._stripe_axes(cam, cam.up + .125*cam.right)
    kernel = Q._mesh_ray_kernel()
    for offsets in (None, Q._zebra_offsets(cam, 4, "hammersley")):
        expected = Q._reflected_rays(n, mask, cam, normalize=True, offsets=offsets)
        angles = np.arctan2(expected @ axes[0], expected @ axes[1])
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 12*4*n.itemsize), \
                patch.object(np, "flatnonzero", wraps=np.flatnonzero) as indices:
            rays = Q._mesh_reflections(n.copy(), mask, cam, offsets=offsets, overwrite=True)
            actual = Q._mesh_reflections(n.copy(), mask, cam, axes, offsets=offsets, overwrite=True)
            assert indices.called == (kernel is None)
        assert rays.tobytes() == expected.tobytes()
        assert actual.tobytes() == angles.tobytes()


def test_mesh_zebra_checks_orthographic_rounding_and_skips_the_mask():
    from unittest.mock import patch
    from loadpath import surfacing

    # Broadcasting a single direction can select a different einsum
    # reduction from the packed perspective dot products.
    def xyz(expr, n, d):
        assert d.shape == (3,)
        x, y, z = (n*d).T
        return x + y + z

    with patch.object(np, "einsum", xyz):
        assert Q._mesh_ray_kernel.__wrapped__(orthographic=True) is None

    cam = Camera(direction=(1., -2., 3.), width=13, height=9)
    normals = np.random.default_rng(17).normal(size=(49, 3))
    normals[:3] = [[-0., 0., 0.], [0., 1e-13, 0.], [2., 1., 0.]]
    expected = Q._reflected_rays(normals, None, cam, normalize=True)
    axes = Q._stripe_axes(cam, cam.right + .25*cam.up)
    angles = np.arctan2(expected @ axes[0], expected @ axes[1])
    kernel = Q._mesh_ray_kernel(orthographic=True)
    # Parallel rays need only the packed normals, including a short tail.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 12*4*normals.itemsize), \
            patch.object(Q, "_reflected_rays", wraps=Q._reflected_rays) as reference:
        rays = Q._mesh_reflections(normals.copy(), None, cam, overwrite=True)
        actual = Q._mesh_reflections(normals.copy(), None, cam, axes, overwrite=True)
        assert reference.called == (kernel is None)
    assert rays.tobytes() == expected.tobytes()
    assert actual.tobytes() == angles.tobytes()


def test_zebra_reflections_keep_xyz_rounding_and_read_only_normals():
    # Signed zeros can choose opposite sides of the atan2 cut. Include
    # vanishing interpolants and both sides of the normalization floor.
    mask = (np.arange(77).reshape(11, 7).T % 3 != 0)
    normals = np.random.default_rng(13).normal(size=(mask.sum(), 3))[::-1]
    normals[:4] = [[0., -0., 0.], [1., 0., -0.], [0., 0., 1e-13], [0., -2e-12, 0.]]
    normals.flags.writeable = False
    unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    for lens in (dict(ortho=2.), dict(fov=38.)):
        cam = Camera(position=(0., 0., 2.), direction="top", width=11, height=13, **lens)
        offsets = (np.arange(13) % 3 + .5) / 3 - .5
        rows, cols = np.nonzero(mask)
        rows += 4
        d = cam.forward
        if cam.perspective:
            x = (cols + .5 + offsets[rows] - cam.width/2) / cam.focal
            y = (cam.height/2 - (rows + .5 - offsets[cols])) / cam.focal
            d = d + x[:, None]*cam.right + y[:, None]*cam.up
        expected = d - 2.*np.einsum("...i,...i->...", unit, d)[:, None]*unit
        for opts in (dict(first_row=4), dict(sensor=(rows, cols))):
            actual = Q._reflected_rays(normals, mask, cam, normalize=True, offsets=offsets, **opts)
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            assert not np.shares_memory(actual, normals)


def test_zebra_rgb_preserves_quantization_and_mask_order():
    # Put the wave at integer gray levels where regrouping the floating
    # point operations can change the byte. Include a strided mask.
    levels = np.arange(41., 240.)
    pattern = np.arcsin(np.arctanh((levels - 140)/100)/6)
    pattern.flags.writeable = False
    mask = np.zeros((20, 20), bool).T
    mask[::2] = True
    mask[0, 0] = False
    background = np.arange(-100., 1100.).reshape(20, 20, 3)
    for phase in (0., -1.2, 7.):
        shifted = pattern + phase % (2*np.pi)
        response = .5 + .5*np.tanh(6*np.sin(shifted))
        expected = np.clip(background, 0, 255).astype(np.uint8)
        expected[mask] = (40 + 200*response)[:, None]
        np.testing.assert_array_equal(Q._stripe_frame(pattern, mask, background[None], phase), expected)
    empty = Q._stripe_frame(pattern[:0], np.zeros_like(mask), (-1, 127.5, 256), 0.)
    assert np.all(empty == [0, 127, 255])


def test_zebra_sweep_reuses_rgb_spans_across_rows_and_holes():
    from unittest.mock import patch

    # Run boundaries can straddle row ends. Cover both starting colours,
    # a strided mask, and empty and fully visible images.
    mask = np.zeros((6, 19), bool)
    mask[1:5] = True
    mask[2, 9] = False
    bg = (-1., 73.5, 300.)
    for visible in (mask[:, ::-1], ~mask, np.ones_like(mask), np.zeros_like(mask)):
        gray = np.arange(visible.sum(), dtype=np.uint8)
        render = Q._stripe_renderer(visible, bg, 1, sweep=True)
        for values in (gray, gray[::-1], gray):
            expected = np.empty((*mask.shape, 3), np.uint8)
            expected[:] = (0, 73, 255)
            expected[visible] = values[:, None]
            image = render(values)
            np.testing.assert_array_equal(image, expected)
            assert image.flags.c_contiguous
            image.fill(0)

    # A checkerboard costs more as run ends than as a mask. Keep the
    # NumPy path here, as for one-off stills and per-pixel backgrounds.
    check = np.indices(mask.shape).sum(axis=0) % 2 == 0
    with patch.object(Q, "_stripe_rgb", wraps=Q._stripe_rgb) as direct:
        for visible, color, sweep in [(check, bg, True), (mask, bg, False), (mask, expected, True)]:
            render = Q._stripe_renderer(visible, color, 1, sweep=sweep)
            render(np.zeros(visible.sum(), np.uint8))
            render(np.ones(visible.sum(), np.uint8))
        assert direct.call_count == 6

    # One still from a fresh view must not compile the sweep kernel.
    with patch.object(Q, "_stripe_span_kernel") as kernel:
        fill = kernel.return_value
        fill.signatures = []
        render = Q._stripe_renderer(mask, bg, 1, sweep=True)
        gray = np.zeros(mask.sum(), np.uint8)
        render(gray)
        fill.assert_not_called()
        with np.testing.assert_raises_regex(ValueError, "visible sample"):
            render(gray[:-1])
        render(gray)
        fill.assert_called_once()
        assert fill.call_args.args[1].nbytes < mask.nbytes


def test_zebra_stripe_table_matches_direct_shading_and_guards_every_transition():
    from unittest.mock import patch

    levels = Q._stripe_gray(np.arange(Q._STRIPE_BINS) / Q._PHASE_SCALE, 0.)
    expected = levels.copy()
    for shift in (-2, -1, 1, 2):
        expected[levels != np.roll(levels, shift)] = 0

    # A fresh table needs at most one sample per constant interval.
    runs = np.count_nonzero(levels != np.roll(levels, 1))
    Q._stripe_table.cache_clear()
    with patch.object(Q, "_stripe_gray", wraps=Q._stripe_gray) as direct:
        table = Q._stripe_table()
    assert table.dtype == np.uint8
    np.testing.assert_array_equal(table, expected)
    assert sum(call.args[0].size for call in direct.call_args_list) <= runs


def test_zebra_frame_table_guards_half_bin_ties_on_both_sides_of_zero():
    # An integer shift leaves one ambiguous bin per byte crossing.
    # At exactly half a bin the crossings at 0 and pi need both neighbours.
    bins = Q._STRIPE_BINS
    scale = Q._PHASE_SCALE
    _, table = Q._stripe_frame_table(0.)
    levels = Q._stripe_gray(np.arange(bins) / scale, 0.)
    assert np.count_nonzero(table == 0) == np.count_nonzero(levels != np.roll(levels, 1))
    shift, half = Q._stripe_frame_table(.5 / scale)
    assert shift == 0 and not half[[-1, 0, bins//2-1, bins//2]].any()

    # Stress the rounding allowance at both extremes of the int32 path.
    # Every source sample lies on a bin boundary or one float away.
    edge = (np.iinfo(np.int32).max - .5 - np.arange(bins)) / scale
    for a in (edge, -edge):
        source = np.r_[np.nextafter(a, -np.inf), a, np.nextafter(a, np.inf)]
        shade = Q._stripe_lookup(source)
        for phase in (0., .5 / scale, -.5 / scale, 1.5 / scale, -.314):
            expected = Q._stripe_gray(source, phase)
            np.testing.assert_array_equal(shade(phase), expected)
            np.testing.assert_array_equal(Q._stripe_still(source, 1., phase), expected)


def test_zebra_sweep_reuses_only_constant_gray_intervals():
    from unittest.mock import patch
    from loadpath import surfacing

    # Straddle every byte transition on both slopes of the wave.
    # An odd frame count also puts the shifts between table entries.
    levels = np.arange(41., 240.)
    up = np.arcsin(np.arctanh((levels - 140)/100)/6)
    edges = np.r_[up, np.pi - up]
    turns = np.linspace(-90*np.pi, 90*np.pi, Q._STRIPE_BINS)
    pattern = np.r_[turns, edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
    pattern.flags.writeable = False
    frames = 7
    expected = [Q._stripe_gray(pattern, 2*np.pi*i/frames) for i in range(frames)]
    # Put the exact transitions in the final, shorter block.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", turns.nbytes), \
            patch.object(Q, "_stripe_gray", wraps=Q._stripe_gray) as direct:
        actual = list(Q._sweep_grays(pattern, frames))
    np.testing.assert_array_equal(actual, expected)
    assert sum(call.args[0].size for call in direct.call_args_list) < frames * len(pattern)

    # These phases can still use the table, but exceed signed 32-bit
    # range before wrapping. Narrowing too soon would lose the low bits.
    wide = turns * 2.**17
    shade = Q._stripe_lookup(wide)
    assert shade is not None
    np.testing.assert_array_equal(shade(.41), Q._stripe_gray(wide, .41))

    # At very large angles adding a phase can lose more than one bin.
    distant = turns * 2.**44
    for i, gray in enumerate(Q._sweep_grays(distant, 3)):
        np.testing.assert_array_equal(gray, Q._stripe_gray(distant, 2*np.pi*i/3))


def test_zebra_rgb_sweep_aligned_tables_match_direct_across_index_widths():
    from unittest.mock import patch
    from loadpath import surfacing

    # Both index widths cross zero and wrap inside a short final block.
    bins = np.arange(Q._STRIPE_BINS + 7, dtype=float)
    near = (bins - .5) / Q._PHASE_SCALE
    wide = near - (2**16 * 2*np.pi)
    for kernels in (Q._sweep_kernels(), (None, None)):
        with patch.object(Q, "_sweep_kernels", return_value=kernels), \
                patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", Q._STRIPE_BINS * 8):
            for pattern in (near, wide):
                shade = Q._stripe_lookup(pattern)
                for phase in (1/Q._PHASE_SCALE, -.27, np.nextafter(2*np.pi, 0.)):
                    np.testing.assert_array_equal(shade(phase), Q._stripe_gray(pattern, phase))


def test_zebra_sweep_can_recheck_every_sample_in_a_lookup_block():
    from unittest.mock import patch
    from loadpath import surfacing

    # A flat mirror on a byte transition fills every index in the
    # scratch buffer. The next phase may need none of those indices.
    pattern = np.zeros(Q._STRIPE_BINS + 1)
    assert Q._stripe_table()[0] == 0
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", pattern.nbytes // 2):
        frames = list(Q._sweep_grays(pattern, 4))
    for i, gray in enumerate(frames):
        np.testing.assert_array_equal(gray, Q._stripe_gray(pattern, i*np.pi/2))


def test_zebra_supersample_resolves_a_quarter_pixel_of_mirror():
    # The mirror ends a quarter of the way across column four.
    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-1., 1/32)], 1, 1)
    cam = Camera(position=(0., 0., 3.), direction="top", width=8, height=8, ortho=1.)
    bg = np.broadcast_to(np.arange(8)[:, None, None] + [0., 99.5, 255.], (8, 8, 3))
    image = Q.zebra_surface(panel, cam, n=(2, 2), background=bg, supersample=np.int64(4))
    expected = np.clip(bg, 0, 255).astype(int)
    expected[:, :4] = 140
    expected[:, 4] = (140 + 3*expected[:, 4] + 2) // 4
    np.testing.assert_array_equal(image, expected)
    # Four rotated rays already have four distinct horizontal positions.
    rotated = Q.zebra_surface(panel, cam, n=(2, 2), background=bg, supersample=2,
                              sample_pattern="rotated")
    np.testing.assert_array_equal(rotated, expected)
    np.testing.assert_array_equal(Q.zebra_surface(panel, cam, n=(2, 2), sample_pattern="rotated"),
                                  Q.zebra_surface(panel, cam, n=(2, 2)))
    with np.testing.assert_raises_regex(ValueError, "sample_pattern"):
        Q.zebra_sweep([panel], cam, 1, sample_pattern="unknown")
    for bad in (0, -1, True, np.bool_(False), 1.5):
        with np.testing.assert_raises_regex(ValueError, "supersample"):
            Q.zebra_sweep([panel], cam, 1, supersample=bad)


def test_zebra_supersample_matches_wide_rgb_sums_with_varying_coverage():
    # At k=16 the rounded sum of white samples fits in uint16. At
    # k=17 the background and the reflected samples can each overflow it.
    h, w = 5, 7
    background = np.arange(h*w*3).reshape(h, w, 3) * 3
    background[0, 0] = 255
    for k in (2, 3, 4, 8, 16, 17):
        x, y = np.indices((w*k, h*k))
        mask = ((x + 2*y) % 3 != 0).T
        mask[:k, :k] = False
        mask[-k:, -k:] = True
        angles = np.linspace(-np.pi, np.pi, mask.size).reshape(mask.shape)
        angles[-k:, -k:] = np.pi/2
        pattern = angles[mask]
        render = Q._stripe_renderer(mask, background, k)
        sweep = Q._stripe_renderer(mask, background, k, sweep=True)
        for phase in (0., np.pi, 0.):
            full = background.clip(0, 255).repeat(k, axis=0).repeat(k, axis=1)
            full[mask] = Q._stripe_gray(pattern, phase)[:, None]
            sums = full.reshape(h, k, w, k, 3).sum(axis=(1, 3), dtype=np.int64)
            image = render(Q._stripe_gray(pattern, phase))
            assert image.dtype == np.uint8 and image.flags.c_contiguous
            np.testing.assert_array_equal(image, (sums + k*k//2) // (k*k))
            moving = sweep(Q._stripe_gray(pattern, phase))
            np.testing.assert_array_equal(moving, image)
            moving.fill(0)
            image.fill(0)


def test_zebra_supersample_strips_keep_packed_order_across_empty_rows():
    from unittest.mock import patch
    from loadpath import surfacing

    h, w, k = 7, 5, 3
    y, x = np.indices((h*k, w*k))
    mask = ((x + 2*y) % 3 != 0)[:, ::-1]
    mask[2*k:4*k] = False
    mask[4*k:6*k] = True
    gray = np.arange(mask.sum(), dtype=np.uint8)
    # Two output rows per strip, with a partial strip after a full one.
    budget = 2*w*(k*k + (k + 4)*np.dtype(np.uint16).itemsize)
    for bg in ((255, 255, 255), (-1., 127.5, 256.), np.arange(h*w*3).reshape(h, w, 3)):
        back = np.broadcast_to(np.clip(bg, 0, 255).astype(np.uint8), (h, w, 3))
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", budget), \
                patch.object(Q, "_sweep_kernels", return_value=(None, None)), \
                patch.object(Q, "_stripe_totals", wraps=Q._stripe_totals) as totals:
            render = Q._stripe_renderer(mask, bg, k, sweep=True)
            for values in (gray, gray[::-1]):
                full = back.repeat(k, axis=0).repeat(k, axis=1)
                full[mask] = values[:, None]
                sums = full.reshape(h, k, w, k, 3).sum(axis=(1, 3), dtype=np.int64)
                np.testing.assert_array_equal(render(values), (sums + k*k//2) // (k*k))
            assert max(len(call.args[0]) for call in totals.call_args_list) <= 2*k
            with np.testing.assert_raises_regex(ValueError, "visible sample"):
                render(gray[:-1])


def test_zebra_still_blends_colored_coverage_only_in_mixed_strips():
    from unittest.mock import patch
    from loadpath import surfacing

    # Empty, full and mixed strips, followed by a short mixed tail.
    h, w = 7, 11
    for k in (2, 3, 16, 17):
        mask = np.zeros((h*k, w*k), bool)[:, ::-1]
        mask[2*k:4*k] = True
        mask[4*k:, 1::k] = True
        gray = np.arange(mask.sum(), dtype=np.uint8)[::-1]
        color = np.arange(h*w*3).reshape(h, w, 3) + 47
        area = k*k
        budget = 2*w*(area + (k + 4)*Q._stripe_sum_dtype(area).itemsize)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", budget), \
                patch.object(Q, "_stripe_totals", wraps=Q._stripe_totals) as totals:
            render = Q._stripe_renderer(mask, color, k)
            totals.assert_not_called()
            for values in (gray, np.full_like(gray, 255)):
                totals.reset_mock()
                actual = render(values)
                covered = [len(a.args[0]) for a in totals.call_args_list if a.args[0].dtype == np.bool_]
                assert covered == [2*k, k]
                full = color.clip(0, 255).repeat(k, axis=0).repeat(k, axis=1)
                full[mask] = values[:, None]
                sums = full.reshape(h, k, w, k, 3).sum(axis=(1, 3), dtype=np.int64)
                np.testing.assert_array_equal(actual, (sums + area//2) // area)


def test_zebra_sweep_spans_follow_each_sensor_row_and_restart_each_frame():
    from unittest.mock import patch

    h, w = 5, 73
    for k in (2, 3, 4, 5, 16):
        mask = np.zeros((h*k, w*k), bool)
        mask[:k] = True
        # Same total on both sides, but the visible subrow changes.
        mask[k, :21*k] = True
        mask[2*k-1, 21*k:] = True
        mask[3*k:, 1:-1] = True
        mask[4*k:, ::k] = False
        mask = mask[:, ::-1]
        gray = np.arange(mask.sum(), dtype=np.uint8)
        with patch.object(Q, "_stripe_subrow_kernel", wraps=Q._stripe_subrow_kernel) as kernel:
            render = Q._stripe_renderer(mask, (-1., 73.5, 300.), k, sweep=True)
            if Q._sweep_kernels()[1] is not None:
                kernel.assert_called_once_with()
            for values in (gray, gray[::-1], gray):
                full = np.empty((*mask.shape, 3), np.uint8)
                full[:] = (0, 73, 255)
                full[mask] = values[:, None]
                sums = full.reshape(h, k, w, k, 3).sum(axis=(1, 3), dtype=np.int64)
                image = render(values)
                np.testing.assert_array_equal(image, (sums + k*k//2) // (k*k))
                image.fill(0)
            with np.testing.assert_raises_regex(ValueError, "visible sample"):
                render(gray[:-1])

        # Alternating whole pixels would expand the count table.
        mask[:] = (np.arange(w*k) // k) % 2 == 0
        with patch.object(Q, "_stripe_subrow_kernel") as kernel:
            render = Q._stripe_renderer(mask, (0, 0, 0), k, sweep=True)
            image = render(np.full(mask.sum(), 255, np.uint8))
            kernel.assert_not_called()
            np.testing.assert_array_equal(image[..., 0], mask[::k, ::k] * 255)


def test_zebra_sweep_spans_use_one_missing_count_and_preserve_rgb_rounding():
    from unittest.mock import patch

    if Q._sweep_kernels()[1] is None:
        return
    # A single 2x2 span needs one end, two row starts, two counts, a
    # uint16 missing count and three color bytes. With the change mask
    # it fits by one byte. Three uint16 biases would fill the budget.
    width = 3*np.dtype(np.intp).itemsize + 8
    with patch.object(Q, "_stripe_subrow_kernel", wraps=Q._stripe_subrow_kernel) as spans:
        render = Q._stripe_renderer(np.ones((2, 2*width), bool), (0, 0, 0), 2, sweep=True)
        spans.assert_called_once_with()
        assert np.all(render(np.full(4*width, 255, np.uint8)) == 255)

    # Alternate background, partial and opaque spans within one row.
    # At k=16 an empty pixel has 256 missing samples.
    for k in (2, 3, 16):
        area = k*k
        visible = np.repeat([0, 1, area, 0, area-1, area//2, 0], 67)
        mask = (np.arange(area) < visible[:, None]).reshape(-1, k, k)
        mask = mask.transpose(1, 0, 2).reshape(k, -1)
        for color in ((-2., 73.5, 300.), (127., 127., 127.)):
            full = np.empty((*mask.shape, 3), np.uint8)
            full[:] = np.clip(color, 0, 255)
            render = Q._stripe_renderer(mask, color, k, sweep=True)
            for values in (np.arange(mask.sum(), dtype=np.uint8), np.full(mask.sum(), 255, np.uint8)):
                full[mask] = values[:, None]
                sums = full.reshape(k, -1, k, 3).sum(axis=(0, 2), dtype=np.int64)
                np.testing.assert_array_equal(render(values)[0], (sums + area//2) // area)


def test_zebra_sweep_packs_odd_and_even_grids_at_every_rounding_boundary():
    from unittest.mock import patch

    for k in (3, 5, 6, 15, 16):
        area = k*k
        # One pixel just below and one exactly at each half-up transition.
        cuts = np.arange(1, 256)*area - area//2
        sums = np.r_[0, cuts - 1, cuts, 255*area]
        level, extra = np.divmod(sums, area)
        samples = level + (np.arange(area)[:, None] < extra)
        gray = samples.reshape(k, k, -1).transpose(0, 2, 1).astype(np.uint8).ravel()
        mask = np.ones((k, len(sums)*k), bool)
        with patch.object(Q, "_sweep_kernels", wraps=Q._sweep_kernels) as kernels:
            render = Q._stripe_renderer(mask, (0, 0, 0), k, sweep=True)
            kernels.assert_called_once_with()
        expected = (sums + area//2) // area
        np.testing.assert_array_equal(render(gray)[0], np.repeat(expected[:, None], 3, axis=1))


def test_zebra_supersample_matches_shaded_subpixels_across_occlusions():
    from unittest.mock import patch

    panels = [_Panel([[[x, y, z + x*y/4] for y in (-r, r)] for x in (-r, r)], 1, 1)
              for z, r in ((0., .9), (1., .3))]
    opts = dict(n=(4, 5), stripes=37, ray_steps=2, boundary_factor=2, background=(7, 29, 31))
    axes = [(1., .2, .3), (0., 1., 0.)]
    for k, lens in [(2, {}), (3, dict(position=(0., 0., 3.), fov=45.))]:
        cam = Camera(direction="top", width=23, height=19, **lens)
        high = Camera(direction="top", width=k*23, height=k*19, **lens)
        with patch.object(Q, "_visible_normals", wraps=Q._visible_normals) as normals:
            images = list(Q.zebra_sweep(iter(panels), cam, 3, axes=axes, supersample=k, **opts))
            assert normals.call_count == 1
        assert (cam.width, cam.height) == (23, 19)
        assert len(images) == 6
        for i, image in enumerate(images):
            ref = Q.zebra_surfaces(panels, high, axis=axes[i//3], phase=2*np.pi*(i%3)/3, **opts)
            mean = ref.reshape(19, k, 23, k, 3).mean(axis=(1, 3))
            np.testing.assert_array_equal(image, np.floor(mean + .5))
        np.testing.assert_array_equal(images[0], Q.zebra_surfaces(panels, cam, axis=axes[0],
                                                                 supersample=k, **opts))
        assert cam.ortho == high.ortho and (not lens or np.isclose(cam.focal*k, high.focal))


def test_zebra_rotated_samples_use_the_same_rays_for_visibility_and_shading():
    panels = [_Panel([[[x, y, z + x*y/4] for y in (-r, r)] for x in (-r, r)], 1, 1)
              for z, r in ((0., .9), (1., .3))]
    axes = [(1., .2, .3), (0., 1., 0.)]
    for k, steps, lens in [(2, 0, dict(ortho=2.)), (3, 2, dict(fov=42.))]:
        # Select the rotated lattice from an ordinary k² by k² raster.
        # Each fine row and column contributes exactly one sample.
        w, h = 13, 17
        view = dict(direction="top", position=(0., 0., 3.), **lens)
        cam = Camera(width=w, height=h, **view)
        high = Camera(width=w*k*k, height=h*k*k, **view)
        opts = dict(n=(4, 5), stripes=37, ray_steps=steps, background=(7, 29, 31))
        frames = list(Q.zebra_sweep(panels, cam, 2, axes=axes, supersample=k,
                                    sample_pattern="rotated", **opts))
        j, i = np.divmod(np.arange(k*k), k)
        for index, frame in enumerate(frames):
            ref = Q.zebra_surfaces(panels, high, axis=axes[index//2], phase=np.pi*(index%2), **opts)
            blocks = ref.reshape(h, k*k, w, k*k, 3).transpose(0, 2, 1, 3, 4)
            samples = blocks[:, :, j*k + (k-1-i), i*k + j]
            np.testing.assert_array_equal(frame, (samples.sum(axis=2) + k*k//2) // (k*k))


def test_zebra_row_batches_keep_global_rays_and_visibility():
    from unittest.mock import patch
    from loadpath import surfacing

    panels = [_Panel([[[x, y, z + x*y/4] for y in (-r, r)] for x in (-r, r)], 1, 1)
              for z, r in ((0., .8), (1., .3))]
    cam = Camera(width=19, height=23, direction="top", position=(0., 0., 3.), fov=50.)
    for pattern, steps in [("grid", 0), ("rotated", 2)]:
        # Five sensor rows cut through a 2 × 2 pixel, the overlap and
        # the empty margin. The last batch contains just one row.
        args = (panels, cam, (4, 5), False, steps, 2, 2, pattern)
        rays, mask = Q._surface_rays(*args)
        budget = 5 * mask.shape[1] * rays.shape[1] * rays.itemsize
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", budget), \
                patch.object(Q, "_reflected_rays", wraps=Q._reflected_rays) as reflect:
            actual, covered = Q._surface_rays(*args)
        assert reflect.call_count > 1
        assert max(call.args[1].shape[0] for call in reflect.call_args_list) <= 5
        np.testing.assert_array_equal(covered, mask)
        np.testing.assert_allclose(actual, rays, atol=1e-14, rtol=0.)


def test_zebra_visible_splines_are_prepared_once_across_strips_and_edges():
    from unittest.mock import patch
    from loadpath import classa, surfacing

    # A rational crease crosses the silhouette. The duplicate behind
    # it never wins a sample and should never need an evaluator.
    poles = np.array([[[x, y, .15*abs(y)] for y in (-1., 0., 1.)] for x in (-1., 1.)])
    panels = [_Panel(poles - [0., 0., z], 1, 1, weights=[[1., 2., 1.]]*2) for z in (0., 1.)]
    options = dict(n=(5, 7), spline_normals=True, supersample=2,
                   edge_supersample=3, sample_pattern="rotated")
    build = classa._BSplineFace.from_surface
    prepare = Q._zebra_evaluators

    def fresh(camera, steps):
        return lambda surface: prepare(camera, steps)(surface)

    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 3*38*3*8):
        for steps, height in [(0, 3.), (2, 3.), (2, 4.)]:
            cam = Camera(width=19, height=23, direction="top", position=(0., 0., height), fov=50.)
            with patch.object(Q, "_zebra_evaluators", fresh), \
                    patch.object(classa._BSplineFace, "from_surface", wraps=build) as calls:
                ref = Q.ZebraView(panels, cam, ray_steps=steps, **options)
            assert calls.call_count > 2
            with patch.object(classa._BSplineFace, "from_surface", wraps=build) as calls:
                view = Q.ZebraView(panels, cam, ray_steps=steps, **options)
            calls.assert_called_once_with(panels[0])
            np.testing.assert_array_equal(view._rays, ref._rays)


def test_zebra_visible_splines_share_one_storage_budget():
    from unittest.mock import patch
    from loadpath import surfacing

    poles = np.array([[[x, y, 0.] for y in (0., 1.)] for x in (0., 1.)])
    a, b = _Panel(poles, 1, 1), _Panel(poles + 1., 1, 1)
    # Room for both nets, but just one with its origin and identity bases.
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 2*poles.nbytes):
        prepare = Q._zebra_evaluators(None, 0)
        first, other = prepare(a), prepare(b)
        assert prepare(a)[0] is first[0]
        assert prepare(b)[0] is not other[0]


def test_zebra_final_pass_scales_from_original_projection():
    from unittest.mock import patch
    from loadpath import raster

    panel = _Panel([[[x, y, .1*x*y] for y in (-.7, .7)] for x in (-.7, .7)], 1, 1)
    cam = Camera(direction="top", width=17, height=15, ortho=2.)
    sample = Q._project_zebra([panel], cam, (4, 5), True, 0, 2, 3, "rotated", 5)
    draw = raster._raster
    buffers, snapshots = [], []

    def record(screen, *args, **kwargs):
        buffers.append(screen)
        snapshots.append(screen.copy())
        draw(screen, *args, **kwargs)

    with patch.object(raster, "_raster", record):
        sample(1)
        sample(3)
        sample(5, (np.array([7]), np.array([8])), final=True)
    assert not np.shares_memory(buffers[0], buffers[1])
    assert np.shares_memory(buffers[0], buffers[2])
    for k, screen in zip((3, 5), snapshots[1:]):
        np.testing.assert_array_equal(screen, snapshots[0] * (k, k, 1))
    with np.testing.assert_raises_regex(RuntimeError, "consumed"):
        sample(1)


def test_zebra_binary_supersampling_reuses_vertices_for_odd_edge_pass():
    from unittest.mock import patch

    panel = _Panel([[[x, y, .1*x*y] for y in (-.7, .7)] for x in (-.7, .7)], 1, 1)
    cam = Camera(direction=(.1, .2, -1.), width=17, height=15, ortho=2.)
    sample = Q._project_zebra([panel], cam, (4, 5), True, 0, 2, 4, "rotated", 7)
    with patch.object(Q, "_raster_rays", side_effect=lambda screen, *args: screen):
        original = sample(1).copy()
        primary = sample(4)
        np.testing.assert_array_equal(primary, original * (4, 4, 1))
        fine = sample(7, final=True)
        assert np.shares_memory(primary, fine)
        np.testing.assert_array_equal(fine, original * (7, 7, 1))


def test_zebra_custom_camera_can_return_readonly_screen_coordinates():
    class ReadOnlyCamera(Camera):
        def project(self, points):
            screen = super().project(points)
            screen.setflags(write=False)
            return screen

    panel = _Panel([[[x, y, .25*x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    lens = dict(direction="top", width=17, height=15, ortho=2.)
    opts = dict(n=(4, 5), supersample=3, edge_supersample=5, sample_pattern="rotated")
    expected = Q.zebra_surface(panel, Camera(**lens), **opts)
    actual = Q.zebra_surface(panel, ReadOnlyCamera(**lens), **opts)
    np.testing.assert_array_equal(actual, expected)


def test_zebra_rejects_incomplete_projection_before_indexing_vertices():
    class ShortCamera(Camera):
        def project(self, points):
            return super().project(points)[:-1]

    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    with np.testing.assert_raises_regex(ValueError, "projected point"):
        Q.zebra_surface(panel, ShortCamera(direction="top", width=9, height=9), n=(3, 3))


def test_zebra_subpixel_bounds_skip_empty_cells_and_keep_tolerated_edges():
    from loadpath.raster import _raster, _sample_bounds

    # This triangle lies between the most extreme rotated samples.
    ia, ib, ja, jb = _sample_bounds(1.95, 2.05, 3.95, 4.05, .01, .25)
    assert ia > ib and ja > jb
    # A long, almost collinear triangle needs the original inclusive box.
    assert _sample_bounds(.4, 8.1, .4, 8.1, 2e-12, .5) == (0, 9, 0, 9)

    size = 9
    for k in (1, 2, 3):
        offsets = (np.arange(size) % k + .5) / k - .5 if k > 1 else None
        # Probe just beyond each of the four edges at the outermost
        # sample positions. The opposite weight is -5e-10, inside the
        # rasterizer's tolerance. A duplicate checks the depth tie.
        triangles = []
        cells = [(0, 0), (k-1, 3), (3, k-1), (6, 6)]
        for (j, i), (dx, dy) in zip(cells, [(-1, 0), (1, 0), (0, -1), (0, 1)]):
            x = i + .5 + (offsets[j] if k > 1 else 0.)
            y = j + .5 - (offsets[i] if k > 1 else 0.)
            triangles.append([[x + a*dx - b*dy, y + a*dy + b*dx, z]
                              for a, b, z in [(1e-10, -.1, 2.), (1e-10, .1, 3.), (.2, 0., 4.)]])
        vertices = np.asarray(triangles).reshape(-1, 3)
        faces = np.vstack([np.arange(12).reshape(-1, 3), [0, 1, 2]])
        for perspective in (False, True):
            full = np.full((size, size), np.inf), np.full((size, size), -1)
            indexed = np.full_like(full[0], np.inf), np.full_like(full[1], -1)
            _raster(vertices[faces], size, size, *full, perspective, offsets)
            _raster(vertices, size, size, *indexed, perspective, offsets, faces=faces)
            assert [full[1][j, i] for j, i in cells] == list(range(4))
            for expected, actual in zip(full, indexed):
                np.testing.assert_array_equal(actual, expected)


def test_zebra_wide_rows_skip_empty_columns_and_keep_tolerated_edges():
    from loadpath.raster import _raster, _scan_bounds, _scan_edges

    # A narrow diagonal across the sensor needs only a few columns per row.
    edges = _scan_edges((0., 0., 2., 96., 16., 4., 92., 16., 3.), 64., .25)
    # Across y in [8.25, 8.75], the edges span x in [47.4375, 52.5].
    # Only columns 47 through 52 can sample inside that interval.
    assert _scan_bounds(edges, 8, 0, 95) == (47, 52)

    width, height = 96, 18
    for k in (1, 2, 3):
        offsets = (np.arange(width) % k + .5) / k - .5 if k > 1 else None
        # Place an edge just past each sample, cycling through a, b, c
        # and reversing winding. The opposite weight is -5e-10.
        triangles = []
        for n in range(6):
            j, i = 3*n + 1, 47
            x = i + .5 + (offsets[j] if k > 1 else 0.)
            y = j + .5 - (offsets[i] if k > 1 else 0.)
            sign = 1 if n % 2 else -1
            edge = x + sign * 3.2e-8
            tri = [[x + sign*64, y, 4.], [edge, y-1., 2.], [edge, y+1., 3.]]
            triangles.append(np.roll(tri, n % 3, axis=0))
        # Overlap with a clipped diagonal behind the probes. Include a
        # duplicate for depth ties and a nearly horizontal edge.
        triangles.append([[-4., 0., 8.], [100., 17., 9.], [94., 17. + 1e-14, 7.]])
        vertices = np.asarray(triangles).reshape(-1, 3)
        faces = np.vstack([np.arange(len(vertices)).reshape(-1, 3), [0, 1, 2]])
        for perspective in (False, True):
            full = np.full((height, width), np.inf), np.full((height, width), -1)
            indexed = np.full_like(full[0], np.inf), np.full_like(full[1], -1)
            _raster(vertices[faces], width, height, *full, perspective, offsets)
            _raster(vertices, width, height, *indexed, perspective, offsets, faces=faces)
            np.testing.assert_array_equal(full[1][1::3, 47], np.arange(6))
            for expected, actual in zip(full, indexed):
                np.testing.assert_array_equal(actual, expected)


def test_zebra_depth_floor_keeps_tolerated_corners_in_front_of_a_tie():
    from loadpath.raster import _raster

    width = 40
    # Just outside the nearest corner, *two* weights can be negative.
    # The sample then beats a previous depth equal to the closest vertex.
    # Exercise both the small box and the row-clipped path.
    for span in (3., 32.):
        for offsets in (None, np.tile([-.25, .25], width//2)):
            shift = 0. if offsets is None else offsets[0]
            x, y = .5 + shift + span*9e-10, .5 - shift + span*9e-10
            vertices = np.array([[x+span, y, 10.], [x, y+span, 10.], [x, y, 2.]])
            faces = np.array([[0, 1, 2], [0, 1, 2]])
            for perspective in (False, True):
                depth = np.full((width, width), 2.)
                owner = np.full(depth.shape, -1)
                expected = depth.copy(), owner.copy()
                _raster(vertices[faces], width, width, *expected, perspective, offsets)
                _raster(vertices, width, width, depth, owner, perspective, offsets, faces=faces, early_depth=True)
                assert depth[0, 0] < 2.
                assert owner[0, 0] == 0  # the duplicate cannot win a depth tie
                np.testing.assert_array_equal(depth, expected[0])
                np.testing.assert_array_equal(owner, expected[1])


def test_zebra_sparse_tiles_preserve_dense_depth_and_triangle_order():
    from loadpath.raster import _raster

    # Clipped triangles overlap inside a selected tile. Repeat the
    # first triangle to check that exact depth ties keep the first hit.
    vertices = np.array([[-2., -2., 2.], [14., -1., 6.], [.25, 10., 5.],
                         [2.5, 2., 1.], [12.3, 2., 2.], [10.9, 12.3, 4.]])
    faces = np.array([[0, 1, 2], [3, 4, 5], [0, 1, 2]])
    triangles = vertices[faces]
    k, width, height = 3, 12, 9
    selected = [(2, 3), (0, 0), (1, 2), (0, 3), (2, 0)]
    tiles = np.full((height//k, width//k), -1)
    for index, (y, x) in enumerate(selected):
        tiles[y, x] = index
    for perspective, offsets in [(False, None), (True, (np.arange(width) % k + .5) / k - .5)]:
        dense = np.full((height, width), np.inf), np.full((height, width), -1)
        sparse = np.full((len(selected)*k, k), np.inf), np.full((len(selected)*k, k), -1)
        _raster(triangles, width, height, *dense, perspective, offsets)
        _raster(triangles, width, height, *sparse, perspective, offsets, tiles)
        assert set(np.unique(sparse[1])) == {-1, 0, 1}
        for grid, actual in zip(dense, sparse):
            expected = np.vstack([grid[y*k:(y+1)*k, x*k:(x+1)*k] for y, x in selected])
            np.testing.assert_array_equal(actual, expected)

        # Shared vertices must give identical depth and triangle IDs in
        # both passes, even when a later face reuses all three corners.
        for reference, selection in ((dense, None), (sparse, tiles)):
            indexed = np.full_like(reference[0], np.inf), np.full_like(reference[1], -1)
            _raster(vertices, width, height, *indexed, perspective, offsets, selection, faces=faces)
            for actual, expected in zip(indexed, reference):
                np.testing.assert_array_equal(actual, expected)


def test_zebra_sparse_groups_keep_crossing_faces_and_original_owner_ids():
    from loadpath.raster import _patch_touches_tile, _raster, _tile_counts, _touches_tile

    # No corner of the large triangle is inside a selected tile. It covers
    # the centre tile, and the final partial group covers the sensor corner.
    vertices = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.],
                         [-3., -3., 2.], [21., -3., 4.], [-3., 21., 3.],
                         [17., 11., 1.], [25., 11., 1.], [17., 19., 1.]])
    faces = np.repeat(np.array([[0, 1, 2], [3, 4, 5], [0, 1, 2], [6, 7, 8]], np.int32),
                      [128, 128, 128, 1], axis=0)
    k, width, height = 3, 21, 15
    tiles = np.full((height//k, width//k), -1)
    tiles[2, 2], tiles[-1, -1] = 0, 1
    counts = _tile_counts(tiles)
    assert not _touches_tile(vertices, faces, 0, 128, counts, k)
    assert _touches_tile(vertices, faces, 128, 256, counts, k)
    # Pack the same draw as four patches. Skip the first and third,
    # keeping the crossing patch and a different layout at the end.
    grids = vertices.reshape(3, 3, 3)[[0, 1, 0, 2]]
    assert [_patch_touches_tile(g, counts, k) for g in grids] == [False, True, False, True]
    repeated = (faces[:128],)
    packed, mapping = Q._zebra_topology([(0, repeated), (3, repeated), (6, repeated),
                                         (9, (faces[:1],))], 12)
    for perspective, offsets in [(False, None), (True, (np.arange(width) % k + .5) / k - .5)]:
        dense = np.full((height, width), np.inf), np.full((height, width), -1)
        sparse = np.full((2*k, k), np.inf), np.full((2*k, k), -1)
        _raster(vertices[faces], width, height, *dense, perspective, offsets)
        _raster(vertices, width, height, *sparse, perspective, offsets, tiles, faces=faces)
        # Repeated faces tie at exactly the same depth. Keep the first.
        assert {128, 384} <= set(np.unique(sparse[1]))
        for full, actual in zip(dense, sparse):
            expected = np.vstack((full[2*k:3*k, 2*k:3*k], full[-k:, -k:]))
            np.testing.assert_array_equal(actual, expected)
        compact = np.full_like(sparse[0], np.inf), np.full_like(sparse[1], -1)
        _raster(grids.reshape(-1, 3), width, height, *compact, perspective, offsets, tiles,
                faces=packed, face_map=mapping)
        for actual, expected in zip(compact, sparse):
            np.testing.assert_array_equal(actual, expected)


def test_zebra_edge_supersampling_matches_dense_pixels_across_overlaps():
    from unittest.mock import patch
    from loadpath import raster, surfacing

    panels = [_Panel([[[x + dx, y, z + x*y/3] for y in (-r, r)] for x in (-r, r)], 1, 1)
              for z, r, dx in ((0., .8, 0.), (.7, .4, .45))]
    cam = Camera(width=19, height=17, direction="top", position=(0., 0., 3.), fov=50.)
    bg = np.arange(cam.width * cam.height * 3).reshape(cam.height, cam.width, 3) % 256
    for k, pattern, steps in [(1, "grid", 0), (2, "rotated", 2)]:
        opts = dict(n=(4, 5), stripes=37, sample_pattern=pattern, ray_steps=steps, background=bg)
        _, mask = Q._surface_rays(panels, cam, (4, 5), False, steps, 1, k, pattern)
        # Independently mark both pixels incident to each transition.
        edge = np.zeros(bg.shape[:2], bool)
        for i, j in np.ndindex(mask.shape):
            neighbours = mask[max(0, i-1):i+2, max(0, j-1):j+2]
            if np.any(neighbours != mask[i, j]):
                edge[i//k, j//k] = True
        assert edge.any() and not edge.all()
        np.testing.assert_array_equal(Q._silhouette_pixels(mask, k), edge)
        base = list(Q.zebra_sweep(panels, cam, 2, supersample=k, **opts))
        dense = list(Q.zebra_sweep(panels, cam, 2, supersample=5, **opts))
        # A row batch ends inside a tile. Both phases' sample positions
        # must still agree with the full sensor, even on the front patch.
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 137 * 3 * 8):
            actual = list(Q.zebra_sweep(iter(panels), cam, 2, supersample=k, edge_supersample=5, **opts))
        assert np.any(base[0][edge] != dense[0][edge])
        for image, low, high in zip(actual, base, dense, strict=True):
            np.testing.assert_array_equal(image, np.where(edge[..., None], high, low))
        # Both passes use one projected point per grid site and share
        # the index array instead of expanding a copy per triangle.
        with patch.object(raster, "_raster", wraps=raster._raster) as draw:
            still = Q.zebra_surfaces(panels, cam, supersample=k, edge_supersample=5, **opts)
        coarse, fine = draw.call_args_list
        assert coarse.args[0].shape == fine.args[0].shape == (2 * 4 * 5, 3)
        assert coarse.kwargs["faces"] is fine.kwargs["faces"]
        np.testing.assert_array_equal(still, actual[0])


def test_zebra_edge_supersampling_requires_a_denser_grid():
    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    cam = Camera(width=9, height=9, direction="top", ortho=1.)
    for bad in (True, 0, 1, 2, 2.5):
        with np.testing.assert_raises_regex(ValueError, "edge_supersample"):
            Q.zebra_surface(panel, cam, n=(2, 2), supersample=2, edge_supersample=bad)
    # No silhouette in the view.
    expected = Q.zebra_surface(panel, cam, n=(2, 2))
    np.testing.assert_array_equal(Q.zebra_surface(panel, cam, n=(2, 2), edge_supersample=3), expected)


def test_zebra_sweep_exposes_a_slope_change_inside_a_dark_band():
    from unittest.mock import patch

    # A 0.1° tangent jump on a tilted mirror. Both sides initially
    # quantize to the same dark level. A quarter period puts the edge
    # of a strip light on the lower half of the mirror.
    tilt = np.pi / 64 + np.deg2rad([.1, 0.])
    a, b = np.tan(tilt)
    panel = _Panel([[[x, -1, -b], [x, 0, 0], [x, 1, a]] for x in (-1., 1.)], 1, 1)
    cam = Camera(direction="top", width=48, height=48, ortho=2.4)
    settings = dict(stripes=16, n=(2, 2), spline_normals=True, background=(1, 3, 5))
    with patch.object(Q, "_visible_normals", wraps=Q._visible_normals) as normals:
        frames = list(Q.zebra_sweep(iter([panel]), cam, 36, **settings))
        assert normals.call_count == 1
    assert len(frames) == 36 and np.all(frames[0][4:-4, 4:-4] == 40)
    assert frames[9][32, 24, 0] > frames[9][16, 24, 0] + 30
    for i, image in enumerate(frames):
        assert image.dtype == np.uint8 and np.all(image[:, :4] == [1, 3, 5])
        expected = 140 + 100 * np.tanh(6 * np.sin(-32 * tilt + 2*np.pi*i/36))
        assert np.allclose(image[4:-4, 4:-4, 0], np.repeat(expected, 20)[:, None], atol=1)
    np.testing.assert_array_equal(frames[0], Q.zebra_surface(panel, cam, **settings))
    np.testing.assert_array_equal(frames[9], Q.zebra_surface(panel, cam, phase=np.pi/2, **settings))
    assert not np.shares_memory(frames[0], frames[1])


def test_zebra_sweep_perspective_and_phase_wrap():
    cam = Camera(position=(0, 0, 3), direction="top", width=41, height=41, fov=40)
    panels = [_Panel([[[x, y, z] for y in (-r, r)] for x in (-r, r)], 1, 1)
              for z, r in ((0., .9), (1., .3))]
    options = dict(n=(2, 2), axis=(.5, .2, 0.))
    frames = Q.zebra_sweep(panels, cam, 4, **options)
    assert iter(frames) is frames
    for phase in (2*np.pi, np.pi/2, np.pi, -np.pi/2):
        ref = Q.zebra_surfaces(panels, cam, phase=phase, **options)
        np.testing.assert_array_equal(next(frames), ref)
    assert next(frames, None) is None
    for bad in (0, -2, 2.5, True):
        with np.testing.assert_raises_regex(ValueError, "positive integer"):
            Q.zebra_sweep(panels, cam, bad)
    for bad in (np.inf, np.nan, [0., 1.]):
        with np.testing.assert_raises_regex(ValueError, "phase"):
            Q.zebra_surfaces(panels, cam, phase=bad, **options)


def test_mesh_zebra_supersampling_matches_dense_stills_and_preserves_framing():
    from copy import copy
    from unittest.mock import patch
    import trimesh
    from loadpath import surfacing

    # The small foreground sphere covers part of the larger one. Subpixels
    # in one output pixel can see both surfaces or miss the mesh entirely.
    near = trimesh.creation.icosphere(subdivisions=1, radius=.36)
    near.apply_translation((.22, .25, 1.1))
    mesh = trimesh.util.concatenate([trimesh.creation.icosphere(subdivisions=1), near])
    w, h = 21, 17
    bg = np.arange(h*w*3, dtype=np.uint8).reshape(h, w, 3)
    for k, pattern, lens in [(2, "grid", {}), (2, "rotated", {}),
                              (3, "grid", dict(position=(.3, .1, 4.), fov=48.)),
                              (2, "rotated", dict(position=(.3, .1, 4.), fov=48.))]:
        cam = Camera(direction="top", width=w, height=h, **lens)
        factor = k if pattern == "grid" else k*k
        high = Camera(direction="top", width=w*factor, height=h*factor, **lens)
        axes = [cam.up + .2*cam.right, cam.right]
        opts = dict(smooth=1, background=bg, supersample=np.int64(k), sample_pattern=pattern)
        # Split the perspective rays across blocks, including partially covered rows.
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*4*8):
            view = Q.ZebraView.from_mesh(mesh, cam, **opts)
            still = Q.zebra_image(mesh, copy(cam), 23.5, axes[0], **opts)
        high_bg = bg.repeat(factor, axis=0).repeat(factor, axis=1)
        for n, image in enumerate(view.sweep(2, 23.5, axes=axes)):
            ref = Q.zebra_image(mesh, high, 23.5, axes[n//2], 1, high_bg, phase=np.pi*(n%2))
            pixels = ref.reshape(h, factor, w, factor, 3).transpose(0, 2, 1, 3, 4)
            if pattern == "rotated":
                j, i = np.divmod(np.arange(k*k), k)
                pixels = pixels[:, :, j*k + k-1-i, i*k + j]
            total = pixels.reshape(h, w, k*k, 3).sum(axis=2)
            np.testing.assert_array_equal(image, (total + k*k//2) // (k*k))
            if n == 0:
                np.testing.assert_array_equal(still, image)
                np.testing.assert_array_equal(view.image(23.5, axes[0]), image)
        assert (cam.width, cam.height) == (w, h)
        assert cam.ortho == high.ortho and (not lens or np.isclose(cam.focal*factor, high.focal))


def test_mesh_zebra_validates_sampling_before_accessing_geometry():
    for draw in (Q.zebra_image, Q.ZebraView.from_mesh):
        for bad in (True, 0, 1.5):
            with np.testing.assert_raises_regex(ValueError, "supersample"):
                draw(None, None, supersample=bad)
        with np.testing.assert_raises_regex(ValueError, "sample_pattern"):
            draw(None, None, sample_pattern="random")


def test_mesh_zebra_view_matches_stills_after_source_edits_and_rasterizes_once():
    from copy import deepcopy
    from unittest.mock import patch
    import trimesh
    from loadpath import surfacing

    for lens, smooth in ((dict(direction="top"), 0),
                         (dict(position=(1., 2., 4.), look_at=(0., 0., 0.), fov=48.), 2)):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        cam = Camera(width=39, height=31, **lens)
        bg = np.array([13, 17, 29])
        axes = [cam.right.copy(), cam.up + .2*cam.right]

        def still(stripes, axis, phase):
            return Q.zebra_image(mesh, deepcopy(cam), stripes, axis, smooth, bg, phase=phase)

        expected = [still(10.5, axis, 2*np.pi*i/3) for axis in axes for i in range(3)]
        detail = still(37, None, -.7)
        assert not np.array_equal(expected[0], expected[3])
        # Force perspective rays through multiple blocks, including row gaps.
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 32*4*8), \
                patch.object(Q, "_mesh_zebra_samples", wraps=Q._mesh_zebra_samples) as sample, \
                patch.object(Q, "_smooth", wraps=Q._smooth) as smoothing:
            view = Q.ZebraView.from_mesh(mesh, cam, smooth=smooth, background=bg)
            mesh.vertices[:] = 0.
            bg[:] = 0
            cam.up[:] = cam.right[:] = 0.
            sweep = view.sweep(3, stripes=10.5, axes=axes)
            first = next(sweep)
            np.testing.assert_array_equal(first, expected[0])
            first.fill(0)
            np.testing.assert_array_equal(view.image(37, phase=-.7), detail)
            np.testing.assert_array_equal(list(sweep), expected[1:])
            np.testing.assert_array_equal(view.image(10.5), expected[0])
            assert sample.call_count == 1 and smoothing.call_count == int(bool(smooth))


def test_zebra_view_reuses_a_snapshot_for_stills_and_interleaved_sweeps():
    from unittest.mock import patch

    for sampling in ({}, dict(supersample=2, edge_supersample=4, sample_pattern="rotated")):
        cam = Camera(position=(0., 0., 3.), direction="top", width=19, height=17, fov=50.)
        panels = [_Panel([[[x+dx, y, z+x*y/3] for y in (-r, r)] for x in (-r, r)], 1, 1)
                  for z, r, dx in ((0., .8, 0.), (.7, .4, .45))]
        bg = np.arange(cam.width*cam.height*3).reshape(cam.height, cam.width, 3) % 256
        options = dict(n=(3, 4), ray_steps=2, background=bg, **sampling)
        axes = np.array([cam.right, cam.up])
        still = Q.zebra_surfaces(panels, cam, stripes=10.5, phase=-.7, **options)
        expected = list(Q.zebra_sweep(panels, cam, 3, axes=axes, **options))
        with patch.object(Q, "_project_zebra", wraps=Q._project_zebra) as project, \
                patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as shade:
            view = Q.ZebraView(iter(panels), cam, **options)
            bg[:] = 0
            cam.right[:] = cam.up[:] = 0.
            panels[0].poles[:] = 0.
            sweep = view.sweep(3, axes=iter(axes))
            axes[:] = 0.
            np.testing.assert_array_equal(view.image(10.5, phase=-.7), still)
            first = next(sweep)
            np.testing.assert_array_equal(first, expected[0])
            first.fill(0)
            other = view.sweep(3)
            assert shade.call_count == 1
            np.testing.assert_array_equal(list(sweep), expected[1:])
            np.testing.assert_array_equal(list(other), expected[:3])
            assert project.call_count == 1 and shade.call_count == 2
        with np.testing.assert_raises_regex(ValueError, "positive integer"):
            view.sweep(0)
        with np.testing.assert_raises_regex(ValueError, "stripe axis"):
            view.image(axis=(0., 0., 0.))


def test_zebra_view_shades_a_new_density_in_blocks_without_compiling_or_rounding_edges():
    from unittest.mock import patch
    from loadpath import surfacing

    cam = Camera(direction="top", width=256, height=256, ortho=1.)
    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    view = Q.ZebraView([panel], cam, n=(2, 2))
    density, phase = -21.5, -.73
    cuts = np.arcsin(np.arctanh((np.arange(41., 240.) - 140)/100)/6)
    edges = (np.r_[cuts, np.pi - cuts] - phase) / density
    angles = np.linspace(-np.pi, np.pi, len(view._rays))
    probes = np.r_[edges, np.nextafter(edges, np.inf), np.nextafter(edges, -np.inf)]
    angles[-len(probes):] = probes
    angles.flags.writeable = False
    # Include a final partial block and a density outside the lookup range.
    block = len(angles) // 3
    Q._stripe_table()
    with patch.object(Q, "_stripe_angles", return_value=angles), \
            patch.object(Q, "_sweep_kernels", side_effect=AssertionError), \
            patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 2*block*angles.itemsize):
        for count in (density, 2.**45):
            expected = view._render(Q._stripe_gray(count * angles, phase))
            with patch.object(Q, "_stripe_gray", wraps=Q._stripe_gray) as direct:
                actual = view.image(count, phase=phase)
            np.testing.assert_array_equal(actual, expected)
            sizes = [call.args[0].size for call in direct.call_args_list]
            assert 0 < max(sizes) <= block
            assert (sum(sizes) < len(angles)) == (count == density)

        # Every byte needs exact shading. Avoid gathering the entire block.
        full = np.resize(edges, len(angles))
        with patch.object(np, "flatnonzero", side_effect=AssertionError):
            actual = Q._stripe_still(full, density, phase)
        np.testing.assert_array_equal(actual, Q._stripe_gray(density * full, phase))


def test_zebra_still_reuses_only_a_warm_scan_kernel_and_keeps_rgb_rounding():
    from functools import lru_cache
    from unittest.mock import patch
    from loadpath import surfacing

    block = Q._STRIPE_BINS // 2
    count, phase = -17.5, -.31
    cuts = np.arcsin(np.arctanh((np.arange(41., 240.) - 140)/100)/6)
    edges = (np.r_[cuts, np.pi-cuts] - Q._stripe_phase(phase)) / count
    # One block entirely on transitions, one mixed block and a direct tail.
    angles = np.r_[np.resize(edges, block), np.linspace(-np.pi, np.pi, block+7)]
    angles.flags.writeable = False
    expected = Q._stripe_gray(count*angles, phase)
    factory = lru_cache(maxsize=1)(Q._scan_shading_kernel.__wrapped__)
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 2*block*angles.itemsize), \
            patch.object(Q, "_scan_shading_kernel", factory):
        np.testing.assert_array_equal(Q._stripe_still(angles, count, phase), expected)
        assert not factory.cache_info().currsize
        kernel = factory()
        if kernel is None:
            return
        # A cached dispatcher without compiled signatures is still cold.
        np.testing.assert_array_equal(Q._stripe_still(angles, count, phase), expected)
        assert not kernel.signatures
        Q._scan_gray(angles.copy(), kernel)
        signatures = list(kernel.signatures)
        with patch.object(Q, "_scan_bins", wraps=Q._scan_bins) as bins:
            np.testing.assert_array_equal(Q._stripe_still(angles, count, phase), expected)
            assert all(c.args[0].size == 7 for c in bins.call_args_list)
        assert kernel.signatures == signatures
        np.testing.assert_array_equal(Q._stripe_still(angles, 2.**40, phase),
                                      Q._stripe_gray(2.**40*angles, phase))


def test_zebra_view_indexes_repeated_phases_without_moving_byte_transitions():
    from unittest.mock import patch

    cam = Camera(direction="top", width=256, height=256, ortho=1.)
    panel = _Panel([[[x, y, 0.] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    view = Q.ZebraView([panel], cam, n=(2, 2))
    # Put both slopes of every gray transition at an off-grid phase,
    # with neighbouring floats on each side of the corresponding angle.
    density, offset = 23.5, -.314
    crossing = np.arcsin(np.arctanh((np.arange(41., 240.) - 140)/100)/6)
    a = (np.r_[crossing, np.pi - crossing] - offset) / density
    angles = np.resize(np.r_[a, np.nextafter(a, -np.inf), np.nextafter(a, np.inf)], 256**2)

    def check(count, phase, reference, axis=None):
        expected = Q._stripe_gray(count * reference, phase).reshape(256, 256, 1)
        image = view.image(count, axis=axis, phase=phase)
        np.testing.assert_array_equal(image, np.broadcast_to(expected, image.shape))
        image.fill(0)

    with patch.object(Q, "_stripe_angles", side_effect=[angles, -angles]), \
            patch.object(Q, "_stripe_lookup", wraps=Q._stripe_lookup) as index:
        check(density, .2, angles)
        assert index.call_count == 0
        for phase in (offset, 5.125, np.float32(-19.8), 1e20, offset):
            check(density, phase, angles)
        assert index.call_count == 1
        with np.testing.assert_raises_regex(ValueError, "finite angle"):
            view.image(density, phase=np.inf)
        for phase in (2., -3.):
            check(71, phase, angles)
        for phase in (1., 1.5, -8.):
            check(71, phase, -angles, cam.up)
        assert index.call_count == 3
        for phase in (0., .5):
            check(2.**45, phase, -angles, cam.up)


def test_zebra_view_releases_idle_angles_and_indices_before_replacing_them():
    from unittest.mock import patch
    from weakref import ref

    cam = Camera(direction="top", width=256, height=256, ortho=1.)
    panel = _Panel([[[x, y, x*y] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    view = Q.ZebraView([panel], cam, n=(2, 2))
    list(view.sweep(2, 17.5))
    old_angles = ref(view._last[1])
    old_shader = ref(view._index[2])
    lookup, project = Q._stripe_lookup, Q._stripe_angles

    def reindex(angles, **kw):
        assert angles is old_angles() and old_shader() is None
        return lookup(angles, **kw)

    with patch.object(Q, "_stripe_lookup", reindex):
        pending = view.sweep(2, 42.)
        next(pending)
    expected = view.image(42., phase=np.pi)
    held = ref(view._index[2])
    # A paused iterator owns its shader through the light change.
    view.image(23., axis=cam.up)
    assert held() is not None and old_angles() is not None
    np.testing.assert_array_equal(next(pending), expected)
    assert list(pending) == []
    assert held() is None and old_angles() is None

    view.image(23., axis=cam.up, phase=.1)
    old_angles = ref(view._last[1])
    old_shader = ref(view._index[2])

    def relight(rays, axes):
        assert old_angles() is None and old_shader() is None
        return project(rays, axes)

    with patch.object(Q, "_stripe_angles", relight):
        view.image(23., axis=cam.right)


def test_zebra_view_scales_angles_in_blocks_when_indexing_a_new_light():
    from unittest.mock import patch
    from loadpath import surfacing

    sizes = []

    class Density(float):
        def __mul__(self, angles):
            sizes.append(angles.size)
            return float(self) * angles

    cam = Camera(direction="top", width=256, height=256, ortho=1.)
    panel = _Panel([[[x, y, x*y] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    view = Q.ZebraView([panel], cam, n=(2, 2))
    block = len(view._rays) // 3
    density = Density(-17.5)
    for axis in (cam.right, cam.up):
        angles = Q._stripe_angles(view._rays, Q._stripe_axes(cam, axis))
        sizes.clear()
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", block * angles.itemsize):
            for i, image in enumerate(view.sweep(3, density, axis=axis)):
                expected = view._render(Q._stripe_gray(float(density) * angles, 2*np.pi*i/3))
                np.testing.assert_array_equal(image, expected)
        assert max(sizes) <= block


def test_zebra_view_shares_one_phase_index_across_sweeps_and_stills():
    from unittest.mock import patch

    cam = Camera(direction="top", width=256, height=256, ortho=1.)
    panel = _Panel([[[x, y, x*y] for y in (-1., 1.)] for x in (-1., 1.)], 1, 1)
    view = Q.ZebraView([panel], cam, n=(2, 2))

    def check(image, density, axis, phase):
        angles = Q._stripe_angles(view._rays, Q._stripe_axes(cam, axis))
        expected = view._render(Q._stripe_gray(density * angles, phase))
        np.testing.assert_array_equal(image, expected)
        image.fill(0)

    with patch.object(Q, "_stripe_lookup", wraps=Q._stripe_lookup) as index:
        first = view.sweep(3, 17.5)
        check(next(first), 17.5, cam.right, 0.)
        check(view.image(17.5, phase=-.73), 17.5, cam.right, -.73)
        replay = view.sweep(4, 17.5)
        check(next(replay), 17.5, cam.right, 0.)
        assert index.call_count == 1

        # Change scalar precision, then light, with both iterators suspended.
        other = view.sweep(2, np.float32(17.5), axes=[cam.right, cam.up])
        for axis in (cam.right, cam.up):
            for phase in (0., np.pi):
                check(next(other), np.float32(17.5), axis, phase)
        assert index.call_count == 3
        for i, frame in enumerate(first, 1):
            check(frame, 17.5, cam.right, 2*np.pi*i/3)
        for i, frame in enumerate(replay, 1):
            check(frame, 17.5, cam.right, 2*np.pi*i/4)
        # Stills can populate the same index for the next sweep.
        for phase in (1., 2.):
            check(view.image(23, phase=phase), 23, cam.right, phase)
        check(next(view.sweep(2, 23)), 23, cam.right, 0.)
        assert index.call_count == 4


def test_zebra_sweep_shares_camera_rays_across_light_axes():
    from unittest.mock import patch

    cam = Camera(position=(0., 0., 3.), direction="top", width=39, height=31, fov=45.)
    panels = [_Panel([[[x, y, z + x*y/4] for y in (-r, r)] for x in (-r, r)], 1, 1)
              for z, r in ((0., .9), (1., .3))]
    axes = [(1., .2, .3), (0., 1., 0.), (1., .2, .3)]
    options = dict(n=(4, 5), stripes=10.5, ray_steps=2, boundary_factor=3, background=(11, 9, 7))
    expected = [Q.zebra_surfaces(panels, cam, axis=axis, phase=2*np.pi*i/3, **options)
                for axis in axes for i in range(3)]
    assert not np.array_equal(expected[0], expected[3])
    with patch.object(Q, "_visible_normals", wraps=Q._visible_normals) as normals, \
            patch.object(Q, "_reflected_rays", wraps=Q._reflected_rays) as rays, \
            patch.object(Q, "_stripe_angles", wraps=Q._stripe_angles) as shade:
        directions = np.array(axes)
        sweep = Q.zebra_sweep(iter(panels), cam, 3, axes=iter(directions), **options)
        directions[:] = 0.  # All lights belong to the fixed view.
        assert normals.call_count == rays.call_count == 1 and shade.call_count == 0
        for i, ref in enumerate(expected):
            image = next(sweep)
            assert shade.call_count == 1 + i//3
            np.testing.assert_array_equal(image, ref)
            image.fill(0)
        assert next(sweep, None) is None
        assert normals.call_count == rays.call_count == 1


def test_zebra_sweep_one_still_per_axis_and_invalid_lights():
    panel = _Panel([[[x, y, x*y] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    cam = Camera(direction="top", width=32, height=24)
    axes = [cam.up, cam.right]
    images = list(Q.zebra_sweep([panel], cam, 1, axes=axes, n=(3, 3)))
    expected = [Q.zebra_surface(panel, cam, axis=a, n=(3, 3)) for a in axes]
    np.testing.assert_array_equal(images, expected)
    assert not np.shares_memory(*images)
    for bad in (dict(axes=[]), dict(axes=axes, axis=cam.right),
                dict(axes=[cam.right, [0., 0., 0.]]), dict(axes=[cam.up, [1., np.nan, 1.]])):
        with np.testing.assert_raises(ValueError):
            Q.zebra_sweep([panel], cam, 1, **bad)


def test_zebra_visible_spline_normals_follow_hidden_slope():
    # z = y/2 + .6(y³ - y/4). All three tessellation rows lie on
    # z = y/2, so the visible triangle's UV follows that plane exactly.
    poles = [[[x, y, y/2 + z] for y, z in zip(np.linspace(-.5, .5, 4), (0., .1, -.1, 0.))]
             for x in (-.5, .5)]
    sheet = _Panel(poles, 1, 3)
    for lens in (dict(ortho=1.), dict(fov=14.)):
        cam = Camera(position=(0, 0, 3), direction="top", width=81, height=81, **lens)
        rows = 40 - np.arange(81)
        ray = rows / cam.focal if cam.perspective else 0.
        y = 3 * ray / (1 + ray/2) if cam.perspective else rows / 81
        slope = .5 + .6 * (3*y*y - .25)
        angle = np.arctan(ray) - 2 * np.arctan(slope)
        ref = (140 + 100*np.tanh(6*np.sin(14*angle))).astype(np.uint8)
        precise = Q.zebra_surface(sheet, cam, n=(2, 2), spline_normals=True)
        assert np.allclose(precise[:, :, 0], ref[:, None], atol=1)
        preview = Q.zebra_surface(sheet, cam, n=(2, 2))
        assert np.any((preview[:, :, 0] >= 140) != (ref[:, None] >= 140))


def test_zebra_ray_steps_intersect_a_rational_parabola_once_per_sweep():
    from unittest.mock import patch

    # y = (3v - 1)/(1 + v), z = y²/4. Even in a top view, linear
    # interpolation of v gives the wrong y and therefore the wrong slope.
    poles = np.array([[[x, y, z] for y, z in ((-1., .25), (0., -.25), (1., .25))]
                      for x in (-1., 1.)])
    shift = np.array([2.**36, -2.**37, 2.**35])
    sheet = _Panel(poles + shift, 1, 2, weights=[[1., 2., 4.]]*2)
    for lens in (dict(ortho=1.5), dict(fov=25.)):
        cam = Camera(position=shift + [0., 0., 3.], direction="top", width=41, height=41, **lens)
        rows = 20 - np.arange(41)
        ray = rows / cam.focal if cam.perspective else 0.
        # The root of y = ray * (3 - y²/4) continuous through zero.
        y = 6*ray/(1 + np.sqrt(1 + 3*ray**2)) if cam.perspective else rows*1.5/41
        angle = np.arctan(ray) - 2*np.arctan(y/2)
        options = dict(n=(2, 2), ray_steps=5)
        with patch.object(Q, "_ray_normals", wraps=Q._ray_normals) as refine:
            frames = list(Q.zebra_sweep([sheet], cam, 4, **options))
            assert refine.call_count == 1
        for i, frame in enumerate(frames):
            expected = 140 + 100*np.tanh(6*np.sin(14*angle + i*np.pi/2))
            assert np.allclose(frame[:, :, 0], expected[:, None], atol=1.)
        np.testing.assert_array_equal(frames[0], Q.zebra_surface(sheet, cam, **options))
        coarse = Q.zebra_surface(sheet, cam, n=(2, 2), spline_normals=True)
        assert np.any((coarse < 140) != (frames[0] < 140))
        np.testing.assert_array_equal(coarse == 255, frames[0] == 255)


def test_zebra_ray_steps_stop_at_a_crease():
    # A rational parameterization puts the first Newton step beyond the
    # crease for some rays. Its left limit must still use the left slope.
    poles = [[[x, y, .04*abs(y)] for y in (-1., 0., 1.)] for x in (-1., 1.)]
    panel = _Panel(poles, 1, 1, weights=[[8., 1., 8.]]*2)
    cam = Camera(direction="top", position=[0., 0., 3.], width=48, height=48, ortho=2.)
    image = Q.zebra_surfaces([panel], cam, n=(2, 2), ray_steps=3)
    assert np.all(image[:24] < 41) and np.all(image[24:] > 238)
    for bad in (-1, 1.5, True, np.bool_(False)):
        with np.testing.assert_raises_regex(ValueError, "ray_steps"):
            Q.zebra_surface(panel, cam, ray_steps=bad)


def test_zebra_ray_steps_reject_a_reversed_projection_per_pixel():
    from unittest.mock import patch

    from loadpath.classa import _BSplineFace

    # Viewed along -Z, the graph y = z² folds at v = .5, where z = 0.
    # A step from z = .2 toward y = -.05 lands at z = -.025. It would
    # reduce the screen error by switching to the back of the fold.
    panel = _Panel([[[x, y, z] for y, z in ((.25, -.5), (-.25, 0.), (.25, .5))]
                    for x in (-.5, .5)], 1, 2)
    cam = Camera(direction="top", position=[0., 0., 3.], width=10, height=10, ortho=1.)
    ev = _BSplineFace.from_surface(panel)
    ev.origin -= cam.position
    uv = np.array([[.35, .7], [.45, .5], [.55, .9]])
    with np.errstate(divide="raise", invalid="raise"):
        normals = Q._ray_normals(ev, uv, np.array([53, 54, 45]), cam, [(np.empty(0), False)]*2, 1)
    # Keep the first and the singular second ray. The third ray improves.
    z = np.array([.2, 0., .4 - (.4**2 - .05)/.8])
    expected = np.column_stack((np.zeros(3), -np.ones(3), 2*z))
    np.testing.assert_allclose(normals, expected / np.linalg.norm(expected, axis=1)[:, None], atol=1e-14)

    # Model a batch that shrinks below the local evaluator's cutoff.
    # Neither frozen ray may be retried or pick up a rejected tangent.
    with patch.object(ev, "_local_pairs", side_effect=lambda size, order: size > 1), \
            patch.object(ev, "_local_derivs", wraps=ev._local_derivs) as evaluate:
        with np.errstate(divide="raise", invalid="raise"):
            refined = Q._ray_normals(ev, uv, np.array([53, 54, 45]), cam, [(np.empty(0), False)]*2, 3)
        assert [len(call.args[0]) for call in evaluate.call_args_list] == [3, 3, 1, 1]
    for _ in range(2):
        z[2] -= (z[2]**2 - .05) / (2*z[2])
    expected[:, 2] = 2*z
    np.testing.assert_allclose(refined, expected / np.linalg.norm(expected, axis=1)[:, None], atol=1e-14)


def test_zebra_visible_normals_at_knots_and_periodic_seams():
    # Interleave two visible patches with different local supports. Compare
    # to full basis derivatives in a local frame, including both limits
    # of a C0 knot and a linear periodic seam.
    rng = np.random.default_rng(101)
    poles = rng.normal(size=(8, 6, 3)) + [2.**34, -2.**33, 2.**32]
    fold = dict(udeg=3, vdeg=5, uknots=[0.]*4 + [.16, .63, .63, .63] + [1.]*4)
    loop = dict(udeg=1, vdeg=2, uperiodic=True, vperiodic=True)
    hidden = _Panel(np.zeros((2, 2, 3)), 1, 1)
    patches = [(_Panel(poles, **fold), 2), (hidden, 2), (_Panel(poles, **loop), 2)]
    uv = np.vstack((rng.random((17, 2)), [[0., 0.], [1., 1.], [np.nextafter(1., 0.), 1.],
                                         [np.nextafter(.63, 0.), .5], [.63, .5]]))
    visible = np.tile([5, 0], len(uv))
    normals = Q._visible_normals(patches, visible, np.repeat(uv, 2, axis=0))
    for index, settings in enumerate((loop, fold)):
        local = _Panel(poles - poles[0, 0], **settings)
        a = local.derivative(*uv.T, du=1, grid=False)
        b = local.derivative(*uv.T, dv=1, grid=False)
        np.testing.assert_allclose(normals[index::2], Q._zebra_normals(a, b), atol=1e-12, rtol=1e-11)
    with np.testing.assert_raises_regex(ValueError, "undefined surface normal"):
        Q._visible_normals(patches, np.array([2]), uv[:1])


def test_zebra_catches_a_ripple_between_uniform_samples():
    # One quadratic basis function is nonzero only between .46 and .54.
    knots = np.array([0, 0, 0, .46, .49, .51, .54, 1, 1, 1])
    y = (knots[1:-2] + knots[2:-1]) / 2 - .5
    poles = [[[x, t, .001 if i == 3 else 0.] for i, t in enumerate(y)] for x in (-.5, .5)]
    panel = _Panel(poles, 1, 2, vknots=knots)
    cam = Camera(direction="top", width=101, height=101, ortho=1.01)
    image = Q.zebra_surface(panel, cam, n=(2, 4))
    assert image[49, 50, 0] > 238 and image[51, 50, 0] < 41


def test_zebra_occlusion_uses_depth_in_either_order():
    def plane(r, h, slope):
        return _Panel([[[x, y, h + slope * y] for y in (-r, r)] for x in (-r, r)], 1, 1)

    cam = Camera(position=(0, 0, 3), direction="top", width=81, height=81, fov=40)
    front, rear = plane(.4, 1., -.04), plane(2., 0., .04)
    near = Q.zebra_surface(front, cam, n=(2, 2))
    far = Q.zebra_surface(rear, cam, n=(2, 2))
    assert near[40, 40, 0] > 238 and far[40, 40, 0] < 41
    expected = np.where(near < 255, near, far)
    for pair in ([front, rear], [rear, front]):
        for spline in (False, True):
            image = Q.zebra_surfaces(iter(pair), cam, n=(2, 2), spline_normals=spline)
            assert np.array_equal(image, expected)
    with np.testing.assert_raises_regex(ValueError, "at least one surface"):
        Q.zebra_surfaces([], cam)


def _pebble():
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=4)
    m.apply_scale([23, 53, 6])
    return m


def test_exact_distance():
    """Points a known distance off a unit cube's faces, edges and corners."""
    import trimesh
    d = S._Exact(trimesh.creation.box(extents=[2, 2, 2]), cap=5.0)
    P = np.array([[0, 0, 1.3], [0, 0, 0.6], [1.5, 1.5, 0], [2, 2, 2], [0.2, -0.4, 1.0]], float)
    want = [0.3, 0.4, np.sqrt(0.5), np.sqrt(3.0), 0.0]
    assert np.allclose(d(P), want, atol=1e-9), d(P)
    # a triangle with no area (booleans leave them) is ignored, not divided by
    box = trimesh.creation.box(extents=[2, 2, 2])
    v = np.vstack([box.vertices, [[5.0, 5.0, 5.0]]])
    f = np.vstack([box.faces, [[8, 8, 8]]])
    d = S._Exact(trimesh.Trimesh(v, f, process=False), cap=5.0)
    assert np.allclose(d(P), want, atol=1e-9), d(P)


def test_exterior_kept_or_not():
    """The same surface passes; a slot through it fails until it is declared;
    a 0.15 mm dent fails and reads 0.15 mm; a different form fails
    everywhere; a form scaled down passes against the scaled original."""
    import trimesh
    a = _pebble()
    px = 0.3
    same = S.compare_exterior(a, a.copy(), pixel=px)
    assert same["pass"] and same["maxDeviation"] == 0.0
    slot = trimesh.creation.box(bounds=[(-30, 9.25, -2), (30, 10.75, 2)])
    cut = trimesh.boolean.difference([a, slot], engine="manifold")
    r = S.compare_exterior(a, cut, pixel=px)
    assert not r["pass"] and r["views"]["right"]["missing"] > 3, r["views"]
    r = S.compare_exterior(a, cut, pixel=px, cuts=[((-30, 9.0, -2.2), (30, 11.0, 2.2))])
    assert r["pass"] and r["views"]["right"]["inCuts"] > 3, r["views"]
    dent = a.copy()
    v = dent.vertices.copy()
    k = (np.linalg.norm(v[:, :2] - [5, 20], axis=1) < 6) & (v[:, 2] > 0)
    v[k, 2] -= 0.15
    dent.vertices = v
    r = S.compare_exterior(a, dent, pixel=px)
    assert not r["pass"] and 0.13 < r["views"]["top"]["maxDeviation"] <= 0.151, r["views"]["top"]
    assert 80 < r["views"]["top"]["addedOrMoved"] < 130 and r["views"]["bottom"]["maxDeviation"] == 0.0
    box = trimesh.creation.box(extents=[46, 106, 12])
    with tempfile.TemporaryDirectory() as tmp:
        r = S.ortho_sheet(a, box, os.path.join(tmp, "sheet.png"), title="a box is not the pebble")
        assert os.path.getsize(os.path.join(tmp, "sheet.png")) > 20_000
    assert not r["pass"] and all(v["maxDeviation"] >= 1.0 for v in r["views"].values())
    small = a.copy()
    small.apply_scale(0.9)
    assert S.compare_exterior(a, small, pixel=px, scale=0.9)["pass"]
    assert not S.compare_exterior(a, small, pixel=px)["pass"]
    print("exterior check ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all surfacecheck tests passed")
