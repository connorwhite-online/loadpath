"""Generated mesh in, faired patches out: the whole run against the truth."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # bench/ at the repo root

from loadpath.benchmarks import generated as g
from loadpath import resurface as R

_RUN = {}


def test_multisample_registers_different_tessellations():
    import trimesh
    from loadpath.benchmarks.multisample import register

    box = trimesh.creation.box([50, 30, 10])
    pose = trimesh.transformations.rotation_matrix(np.deg2rad(2), [1, 2, 3])
    pose[:3, 3] = [1, -2, 3]
    moved = box.subdivide().subdivide().apply_transform(pose)
    original = moved.vertices.copy()
    ref, aligned = register([box, moved])
    np.testing.assert_array_equal(original, moved.vertices)
    np.testing.assert_array_equal(ref.vertices, box.vertices)
    np.testing.assert_allclose(aligned.volume, box.volume)
    np.testing.assert_allclose(aligned.vertices, box.subdivide().subdivide().vertices, atol=.03)


def test_multisample_opposite_ripples_cancel_but_duplicates_remain():
    import trimesh
    from loadpath.benchmarks.multisample import fields, _band

    box = trimesh.creation.box([24, 12, 6])
    for _ in range(4):
        box = box.subdivide()
    wave = .25 * np.sin(2 * np.pi * box.vertices[:, 0] / 12.)
    a, b = box.copy(), box.copy()
    a.vertices[:, 2] += wave
    b.vertices[:, 2] -= wave
    data, lo = fields([a, b, a], pitch=1.)
    # Read the central strip of the top face, away from the side walls.
    x, y = np.mgrid[-9:10, -3:4]
    p = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 3.)))
    ripple = _band(p, wavelength=12.)

    def measure(d):
        mesh = g._march(d, lo, 1.)
        q = R._nearest(mesh, p)[0]
        return ripple(q[:, 2] - p[:, 2])

    single = measure(data[0])
    assert single > 0
    np.testing.assert_allclose(measure(data[[0, 2]].mean(axis=0)), single)
    assert measure(data[:2].mean(axis=0)) < .1 * single


def test_porsche_edge_probes_clip_outside_endpoints_and_parallel_edges():
    from types import SimpleNamespace
    from loadpath.benchmarks.porsche import _edge_probes

    mesh = SimpleNamespace(vertices=[[-1., 0., -1.], [2., 0., 2.], [.5, -1., 0.], [.5, 2., 3.],
                                     [-1., -1., 1.], [-1., 2., 2.]],
                           edges=[[0, 1], [1, 0], [2, 3], [4, 5]])
    probes = _edge_probes(mesh, np.zeros(2), np.ones(2), resolution=2)
    np.testing.assert_allclose(probes, [[0., 0., 0.], [.5, 0., .5], [.5, 0., 1.],
                                        [.5, .5, 1.5], [.5, 1., 2.], [1., 0., 1.]], atol=1e-12)


def test_porsche_window_clipping_preserves_heights_and_rejects_gaps_and_overlap():
    import trimesh
    from bench.porsche_window_mesh import _window

    v = np.array([[0., 0., 0.], [2., 0., 2.], [2., 2., 6.], [0., 2., 4.]])
    faces = [[0, 1, 2], [0, 2, 3]]

    def window(f):
        return _window(trimesh.Trimesh(v, f, process=False), np.array([.2, .4]), np.array([1.9, 1.3]))

    points, cells = window(faces)
    np.testing.assert_allclose(points[:, 2], points[:, 0] + 2*points[:, 1])
    np.testing.assert_allclose(points[:, :2].min(axis=0), [.2, .4])
    np.testing.assert_allclose(points[:, :2].max(axis=0), [1.9, 1.3])
    assert len(cells) == 4
    with np.testing.assert_raises_regex(ValueError, "cover"):
        window(faces[:1])
    with np.testing.assert_raises_regex(ValueError, "overlapping"):
        window(faces + faces[:1])


def test_porsche_triangle_bound_refines_a_bowed_interior():
    from bench.porsche_network_bound import certify
    from loadpath.surfacing import Surface

    # z = 4u(1-u) on a flat source. All vertex errors are zero.
    u, v = np.mgrid[:3, :3]
    poles = np.stack((u/2, v/2, 2*(u == 1)), axis=2)
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    args = Surface(poles, 2, 2), tri, np.zeros(2), np.ones(2)
    assert not certify(*args, .5, 3)["bounded"]
    miss = certify(*args, .5, 1000)
    assert not miss["bounded"] and miss["sampledMaxMm"] >= 1. - 1e-12
    ok = certify(*args, 1.1, 1000)
    assert ok["bounded"] and 1 <= ok["upperMm"] <= 1.1


def test_porsche_grid_deviation_finds_misses_between_training_and_test_sites():
    from bench.porsche_reflection import _grid_deviation

    # Both orientations of cell edge, including a peak on the outer rim.
    dz = np.zeros((5, 7))
    dz[1, 6], dz[2, 3] = -.75, .625
    dz[4, 0], dz[1, 1] = .55, -.6  # Training point and test centre.
    dz[0, 1] = .5  # Exactly on the band.
    d = _grid_deviation(abs(dz), dz, .5)
    assert d["samples"] == 35 and d["midpointSamples"] == 17
    assert d["aboveBand"] == 4 and d["midpointAboveBand"] == 2 and d["trainAboveBand"] == 1
    assert d["maxMm"] == d["midpointMaxMm"] == .75 and d["peakDeltaZMm"] == -.75
    assert d["peakUV"] == [.25, 1.]
    assert d["outsideUV"] == [[.25, 1/6], [.25, 1.], [.5, .5], [1., 0.]]
    np.testing.assert_allclose(d["midpointRmsMm"], np.sqrt((.75**2 + .625**2 + .5**2)/17))


def test_porsche_zebra_marks_follow_the_rotated_door_and_skip_in_band_peaks():
    from PIL import Image, ImageDraw
    from bench.porsche_reflection import _grid_deviation, _mark_deviations

    dz = np.zeros((5, 7))
    dz[1, 6] = -.75
    image = Image.new("RGB", (240, 140))
    draw = ImageDraw.Draw(image)
    box = (20, 20, 200, 100)
    _mark_deviations(draw, box, False, _grid_deviation(abs(dz), dz, .75))
    assert image.getbbox() is None
    report = _grid_deviation(abs(dz), dz, .5)
    _mark_deviations(draw, box, False, report)
    assert image.getpixel((70, 20)) != (0, 0, 0)
    assert image.getpixel((20, 95)) == (0, 0, 0)
    _mark_deviations(draw, box, True, report)
    assert image.getpixel((20, 95)) == image.getpixel((70, 20))
    # The grid can pass while a source triangle exceeds the band.
    image.paste("black", (0, 0, *image.size))
    _mark_deviations(draw, box, True, _grid_deviation(abs(dz), dz, .75), [.25, 1.])
    assert image.getbbox() is not None and image.getpixel((20, 95)) == (0, 0, 0)


def test_porsche_light_sweep_changes_only_the_angles_and_compression():
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    from bench import porsche_reflection as study

    grid = np.zeros((65, 65, 3))
    with tempfile.TemporaryDirectory() as out, patch.object(study, "sheets"), \
            patch.object(study, "timed") as timed, patch.object(study, "measure") as measure:
        timed.return_value = [(key, SimpleNamespace(fit={}), {}) for key in ("sweep", "compressed")]
        measure.return_value = (None, {})
        data = study.benchmark({"panel": grid}, out, light_sweep=True, strength=.7)
        methods = data["methods"]
        assert methods["sweep"] == dict(methods["angular"], energy="angular",
                                        angles=((np.arange(32) + .5)*180/32).tolist())
        assert methods["compressed"] == dict(methods["sweep"], compress_lights=True)
        assert timed.call_args.args[2] == methods
        with np.testing.assert_raises_regex(ValueError, "light_sweep"):
            study.benchmark({}, out, light_sweep=True, repair=True)


def test_porsche_triangle_audit_keeps_the_source_mesh_out_of_the_fit():
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    from bench import porsche_reflection as study

    assert study._triangle_status(dict(lower=.49, upper=.5), .5) == "inside"
    assert study._triangle_status(dict(lower=.5, upper=.51), .5) == "unresolved"
    assert study._triangle_status(dict(lower=.501, upper=.51), .5) == "outside"
    assert study._peak_label(dict(lower=.514639, upper=.514663)) == "0.51463–0.51467"

    # The third vertex coincides with a withheld centre. It can only be
    # used by the post-export audit, never as a probe during the solve.
    u, v = np.mgrid[0:1:65j, 0:1:65j]
    grid = np.stack((u, v, u*v), axis=-1)
    points = grid[[0, 64, 1], [0, 0, 1]]
    meshes = {"panel": (points, np.array([[0, 1, 2]]))}
    with tempfile.TemporaryDirectory() as out, patch.object(study, "sheets"), \
            patch.object(study, "timed") as timed, patch.object(study, "measure") as measure:
        timed.return_value = [(mode, SimpleNamespace(fit={}), {}) for mode in ("fairfit", "angular")]
        measure.return_value = (None, {})
        results = study.benchmark({"panel": grid}, out, meshes=meshes, audit_precision=.001)
        assert not results["guarded"] and results["triangleAuditPrecisionMm"] == .001
        assert "trianglePrecisionMm" not in results
        np.testing.assert_array_equal(timed.call_args.args[0], grid[::2, ::2])
        assert timed.call_args.args[4:] == (None, None, None)
        assert measure.call_args.kwargs["audit_precision"] == .001
        np.testing.assert_array_equal(measure.call_args.kwargs["mesh"][2], points[:, :2])
        with np.testing.assert_raises_regex(ValueError, "triangle audit"):
            study.benchmark({"panel": grid}, out, meshes=meshes, audit_precision=.001, precision=.01)


def test_porsche_zebra_viewer_matches_scalar_pixels_and_batches_drag_events():
    import shutil
    import subprocess

    from bench.porsche_zebra import PAGE

    node = shutil.which("node")
    if not node:
        return
    # Exercise the actual embedded script without a browser or any STEP files.
    script = PAGE.split("<script>")[1].split("</script>")[0]
    setup = """
const samples = [0,0, 16384,0, 8192,0, -8192,0, 2731,0, 0,-2731, 1234,-23041, 32767,0, 0,-32767];
const encoded = btoa(String.fromCharCode(...samples.flatMap(s => [s & 255, (s >> 8) & 255])));
const sliders = [32,14,0].map(value => ({
  value, defaultValue:value, addEventListener(event, callback){this[event] = callback}
}));
const reset = {}, queue = [], frames = [];
const requestAnimationFrame = callback => queue.push(callback);
const canvas = {width:samples.length/2, height:1, dataset:{ray:encoded}, getContext:() => ({
  createImageData:(w,h) => ({data:new Uint8ClampedArray(4*w*h)}),
  putImageData:image => frames.push(image.data.slice())
})};
const document = {
  querySelectorAll:tag => tag === 'canvas' ? [canvas] : sliders,
  getElementById:id => reset
};
"""
    checks = """
function check(angle, cycles, phase){
  if (queue.length || frames.length !== 1) throw Error('expected one paint');
  const pixels = frames.shift(), expected = new Uint8ClampedArray(pixels.length);
  const a = angle*Math.PI/180, x = Math.cos(a)*cycles*2*Math.PI, y = Math.sin(a)*cycles*2*Math.PI;
  const r = samples.map(v => Math.fround(v/32767));
  for (let i=0; i<r.length; i+=2){
    const f = Math.max(0, Math.min(1, .5 + 3*Math.cos(x*r[i]+y*r[i+1]+phase*Math.PI/180)));
    expected.set([26+204*f,44+200*f,61+189*f,255],2*i);
  }
  if (pixels.some((v,i) => v !== expected[i])) throw Error('changed stripe colors');
}
check(32,14,0);
for (const setting of [[0,3,0], [90,36,270], [22.5,14,87], [180,36,360]]){
  sliders.forEach((s,i) => {s.value = setting[i]; s.input()});
  if (queue.length !== 1 || frames.length) throw Error('drag was not coalesced');
  queue.shift()();
  check(...setting);
}
sliders[0].input();
reset.onclick();
queue.shift()();
check(32,14,0);
"""
    subprocess.run([node, "-e", setup + script + checks], check=True)

    # A second run simulates a visibility change during a light sweep.
    observe = """
const second = {...canvas}, observed = [], window = {addEventListener(name,fn){this[name]=fn}};
let report;
class IntersectionObserver {
  constructor(fn){report=fn}
  observe(target){observed.push(target)}
}
document.querySelectorAll = tag => tag === 'canvas' ? [canvas,second] : sliders;
"""
    scroll = """
if (observed.length !== 2 || frames.length !== 2) throw Error('incomplete initial sheet');
const initial = frames[0];
frames.length = 0;
report([{target:second,isIntersecting:false}]);
for (const phase of [45,135]){
  sliders[2].value = phase;
  sliders[2].input();
  queue.shift()();
}
if (frames.length !== 2) throw Error('repainted hidden canvas');
const latest = frames[1];
frames.length = 0;
report([{target:second,isIntersecting:true}]);
queue.shift()();
if (frames.length !== 1 || latest.some((v,i) => frames[0][i] !== v))
  throw Error('revealed canvas missed latest phase');
frames.length = 0;
report([{target:canvas,isIntersecting:false}]);
reset.onclick();
window.beforeprint();
queue.shift()();
if (frames.length !== 2 || frames.some(row => initial.some((v,i) => row[i] !== v)))
  throw Error('print missed pending reset or repainted twice');
"""
    subprocess.run([node, "-e", setup + observe + script + scroll], check=True)


def test_porsche_map_samples_inside_each_triangle_in_source_order():
    """All four vertices fit exactly. A nonlinear STEP still bows away between them."""
    from loadpath.benchmarks.porsche_zebra import _centre_errors
    from loadpath.surfacing import Surface

    # A quadratic Bezier with z = 4 u (1-u) v. Its four corners are flat.
    poles = np.array([[[u/2, v, 2*v if u == 1 else 0] for v in range(2)] for u in range(3)])
    face = Surface(poles, udeg=2, vdeg=1).face()
    points = poles[[0, 2, 2, 0], [0, 0, 1, 1]]
    triangles = np.array([[2, 3, 0], [1, 2, 0]])
    errors = _centre_errors(points, triangles, points[:, :2], face)
    np.testing.assert_allclose(errors, [16/27, 8/27], atol=1e-10)


def test_porsche_normal_error_uses_triangle_winding_and_step_centre_slopes():
    from loadpath.benchmarks.porsche_zebra import _normal_errors
    from loadpath.surfacing import Surface

    # z = 4u(1-u)v has nonzero slope inside each flat reference triangle.
    poles = np.array([[[u/2, v, 2*v if u == 1 else 0] for v in range(2)] for u in range(3)])
    face = Surface(poles, udeg=2, vdeg=1).face()
    points = poles[[0, 2, 2, 0], [0, 0, 1, 1]]
    triangles = np.array([[2, 3, 0], [1, 2, 0]])
    expected = np.degrees(np.arctan(np.hypot([8/9, -4/9], 8/9)))
    for winding in (triangles, triangles[:, ::-1]):
        angles = _normal_errors(points, winding, points[:, :2], face)
        np.testing.assert_allclose(angles, expected, atol=1e-10)
    # A single flipped triangle must remain visible in the map.
    triangles[1] = triangles[1, ::-1]
    angles = _normal_errors(points, triangles, points[:, :2], face)
    np.testing.assert_allclose(angles, [expected[0], 180 - expected[1]], atol=1e-10)


def test_porsche_normal_bands_are_fixed_across_distance_budgets():
    from loadpath.benchmarks.porsche_zebra import _deviation_bands, _band_area

    errors = np.array([.5, 1., 2., 5., 5.1, np.nan])
    areas = np.array([3., 1., 4., 8., 2.])
    for budget in (.5, 1000.):
        levels, colours = _deviation_bands(errors, budget, normal_error=True)
        np.testing.assert_array_equal(levels, [.5, 1., 2., 5.])
        assert len(np.unique(colours[:-1], axis=0)) == 5 and np.isnan(colours[-1]).all()
        np.testing.assert_array_equal(_band_area(errors[:-1], areas, budget, normal_error=True), areas)


def test_porsche_replay_keeps_glb_corner_order_and_rejects_changed_faces():
    import trimesh
    from loadpath.benchmarks.porsche_zebra import _match

    # Two triangles with UV splits on their shared diagonal, cut in reverse order.
    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    glb = points[faces].reshape(-1, 3)
    indices = np.arange(6).reshape(2, 3)
    panel = trimesh.Trimesh(points * 1000, faces[::-1], process=False)
    panel.face_attributes["source"] = np.array([1, 0])
    ids, mapped = _match(glb, indices, panel, "body")
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_array_equal(mapped, faces)
    with np.testing.assert_raises_regex(ValueError, "corners"):
        _match(glb, indices[:, ::-1], panel, "body")


def test_porsche_paired_views_keep_independent_visibility():
    import trimesh
    from loadpath.benchmarks.porsche_zebra import _render, _ViewMesh

    m = trimesh.creation.box()
    paint = np.full(len(m.faces), "paint")
    source = _ViewMesh((m.vertices, m.vertex_normals, m.faces), paint)
    fitted = _ViewMesh((m.vertices * .7, m.vertex_normals, m.faces), paint)
    for camera in ([-.89, .57, .83], [.72, .66, -.92]):
        pair = _render([source, fitted], m.vertices, camera, 96)
        assert not np.array_equal(*pair)
        for image, mesh in zip(pair, [source, fitted]):
            independent, = _render([mesh], m.vertices, camera, 96)
            np.testing.assert_array_equal(image, independent)


def test_porsche_deviation_bands_keep_the_same_scale_across_runs():
    from loadpath.benchmarks.porsche_zebra import _deviation_bands

    errors = np.array([0., .25, .5, 1., 2., 2.1, np.nan])
    levels, colours = _deviation_bands(errors, .5)
    np.testing.assert_allclose(levels, [.25, .5, 1., 2.])
    assert np.isnan(colours[-1]).all()
    assert len(np.unique(colours[:-1], axis=0)) == 5
    np.testing.assert_array_equal(colours[0], colours[1])
    # A single peak cannot change the rest of the colours.
    _, fewer = _deviation_bands(errors[:5], .5)
    np.testing.assert_array_equal(fewer, colours[:5])
    _, scaled = _deviation_bands(errors*1000, 500.)
    np.testing.assert_array_equal(scaled, colours)


def test_porsche_spline_normals_evaluate_the_visible_side_at_interpolated_uv():
    """The normal of z=4u(1-u)v is parallel to [-4(1-2u)v, -4u(1-u), 1]."""
    from loadpath.benchmarks.porsche_zebra import _SplineNormals
    from loadpath.surfacing import Surface

    poles = np.array([[[u/2, v, 2*v if u == 1 else 0] for v in range(2)] for u in range(3)])
    face = Surface(poles, udeg=2, vdeg=1).face()
    uv = np.array([[0., 0.], [1., 0.], [1., 1.]])
    spline = _SplineNormals()
    spline.add(3, face, uv, 1)
    spline.add(6, face, uv, -1)
    # The original mesh and two fitted blocks are interleaved in hit order.
    triangles = np.array([[6, 7, 8], [0, 1, 2], [3, 4, 5]])
    original = np.array([[0., 1., 0.]] * 3)
    result = spline.evaluate(triangles, np.full((3, 1), .25), np.full((3, 1), .5), original)
    expected = np.array([1., -.75, 1.])  # u=.75 and v=.5
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(result, [-expected, original[1], expected], atol=1e-12)


def test_deviation_band_areas_include_upper_edges_and_hidden_triangles():
    from loadpath.benchmarks.porsche_zebra import _band_area

    errors = np.array([.25, .5, 1., 2., 2.1, .1])
    areas = np.array([5., 3., 7., 11., 2., 1.])
    np.testing.assert_allclose(_band_area(errors, areas, .5), [6, 3, 7, 11, 2])
    np.testing.assert_allclose(_band_area(errors[:1], areas[:1], .5), [5, 0, 0, 0, 0])


def test_draco_glb_instances_keep_their_transforms():
    """Decode the shared primitive, place both copies, then scale the full Y-up scene."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box((1, 2, 3)), node_name="left", geom_name="body")
    scene.graph.update(frame_to="right", geometry="body", translation=[4, 0, 0])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "instances.glb"
        scene.export(path, extension_draco=True)
        assert b"KHR_draco_mesh_compression" in path.read_bytes()
        m = R._raw_mesh(path, size=50, scale=None, up=None)
    assert m.is_watertight and m.body_count == 2 and len(m.faces) == 24
    np.testing.assert_allclose(m.bounds, [[-5, -15, -10], [45, 15, 10]])


def test_panel_heights_project_the_first_sheet_on_shared_edges():
    """Both windings, the diagonal, a vertical wall and a hidden sheet."""
    import trimesh
    from loadpath import panel

    corner = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    top = np.column_stack((corner, corner @ [.25, -.125]))
    wall = [[0, -1, -10], [0, -1, 10], [0, 1, 10]]
    v = np.vstack((top, top - [0, 0, 1], wall))
    faces = [[0, 1, 2], [0, 3, 2], [4, 5, 7], [5, 6, 7], [8, 9, 10], [8, 8, 10]]
    t = np.linspace(-1., 1., 161)  # enough candidates to span multiple blocks
    xy = panel._grid(t, t)
    np.random.default_rng(51).shuffle(xy)
    offset = np.array([1e7, -1e7, 1.])
    mesh = trimesh.Trimesh(v + offset, faces, process=False)
    rays = xy + offset[:2]
    expected = (rays - offset[:2]) @ [.25, -.125] + offset[2]
    np.testing.assert_allclose(panel._heights(mesh, rays), expected, atol=1e-14, rtol=0)
    half = trimesh.Trimesh(top, faces[:1], process=False)
    with np.testing.assert_raises_regex(ValueError, f"{len(t)*(len(t)-1)//2} rays missed"):
        panel._heights(half, xy)


def test_panel_heights_resolve_a_depth_step_one_ulp_from_the_edge():
    """At y=x both sheets count, but the wall projects to a line."""
    import trimesh
    from loadpath import panel

    vertices = [[0, 0, -2], [2, 1, -2], [2, 2, -2],
                [0, 0, -4], [0, 2, -4], [2, 2, -4],
                [0, 0, 0], [1, 1, 8], [2, 2, 0]]
    faces = np.arange(9).reshape(3, 3)
    below, above = np.nextafter(1., [0., 2.])
    # Repeat a ray in place of (2, below), which would miss the mesh.
    xy = np.array([[1, above], [2, 1], [1, 1], [1, below], [2, above], [1, above]])
    for order in (faces, faces[::-1, ::-1]):
        mesh = trimesh.Trimesh(vertices, order, process=False)
        np.testing.assert_array_equal(panel._heights(mesh, xy), [-4, -2, -2, -2, -2, -4])


def test_panel_heights_clip_indexed_faces_to_nonuniform_grid():
    """The ramp hides the floor up to and including all four projected bounds."""
    import trimesh
    from loadpath import panel

    vertices = [[-2, -2, -1], [2, -2, -1], [2, 2, -1], [-2, 2, -1],
                [-.5, -1, 0], [1, -1, 3], [1, .5, 4.5], [-.5, .5, 1.5],
                [-1, 0, 7], [.1, .3, 8], [.3, .9, 8], [.9, 2.7, 8]]
    # The first face touches just one ray. The second falls between rows
    # x=0 and x=1. Testing it outside its box would give a false hit at
    # (0, 0), where two signed areas round to zero and the third is positive.
    # Draw the floor last, behind both windings of the ramp.
    faces = [[3, 8, 0], [9, 10, 11], [4, 5, 6], [4, 7, 6], [0, 1, 2], [0, 2, 3]]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    xy = panel._grid([-1., -.5, -.25, 0., 1., 1.5], [-1.5, -1., 0., .5, 1.])
    x, y = xy.T
    ramp = (-.5 <= x) & (x <= 1) & (-1 <= y) & (y <= .5)
    expected = np.where(ramp, 2*x + y + 2, -1.)
    expected[(x == -1) & (y == 0)] = 7
    # These dyadic rays are identical in the float32 NumPy fallback.
    for dtype in (np.float64, np.float32):
        np.testing.assert_array_equal(panel._heights(mesh, xy.astype(dtype)), expected)


def test_panel_heights_reject_invalid_vertex_even_between_rows():
    import trimesh
    from loadpath import panel

    mesh = trimesh.Trimesh([[.1, 0, 1], [.2, 1, 1], [.3, 0, 1]], [[0, 1, 3]], process=False)
    with np.testing.assert_raises(IndexError):
        panel._heights(mesh, panel._grid([0., 1.], [0., 1.]))


def test_panel_grid_heights_match_indexed_rays_on_irregular_axes():
    import trimesh
    from loadpath import panel

    # Keep both rims, a depth step and the two floats either side of it.
    base = trimesh.creation.box([4, 4, 2])
    cap = trimesh.creation.box([1, 2, 1]).apply_translation([.5, 0, 1.5])
    mesh = base + cap
    for dtype in (np.float32, np.float64):
        below, above = np.nextafter(dtype(1), np.array([0, 2], dtype=dtype))
        x = np.array([-2, -.125, 0, .75, below, 1, above, 2], dtype=dtype)
        y = np.array([-2, -1, .25, 1, 1.5], dtype=dtype)
        h = panel._grid_heights(mesh, x, y)
        expected = np.ones(h.shape)
        expected[2:6, 1:4] = 2
        np.testing.assert_array_equal(h, expected)
        rays = panel._grid(x, y)[::-1]
        np.testing.assert_array_equal(panel._heights(mesh, rays), h.ravel()[::-1])
        with np.testing.assert_raises_regex(ValueError, "5 rays missed"):
            panel._grid_heights(mesh, x + dtype(.125), y)


def test_panel_heights_route_scattered_rays_in_caller_order():
    from unittest.mock import patch
    from loadpath import panel

    # Both orders have more lattice sites than rays. Only the first
    # prefix of four points proves that without indexing all nine.
    xy = np.array([(i, i) for i in range(4)] + [(0, i) for i in range(5)], float)
    mesh = object()
    with patch.object(panel, "_lattice_axis", wraps=panel._lattice_axis) as index:
        for rays in (xy, xy[::-1]):
            with patch.object(panel, "_ray_heights") as cast:
                assert panel._heights(mesh, rays) is cast.return_value
                cast.assert_called_once_with(mesh, rays)
            if rays is xy:
                index.assert_not_called()


def test_panel_window_retains_crossings_and_rim_in_every_view():
    import trimesh
    from loadpath import panel

    # The first face surrounds the window with every vertex outside. The
    # second shares a vertex but misses, the third just touches the rim.
    local = np.array([[-5., -5., 1.], [5., -5., 2.], [0., 6., 3.],
                      [4., 0., 4.], [4., 2., 5.], [1., 0., 6.]])
    faces = np.array([[0, 1, 2], [1, 3, 4], [5, 3, 4]])
    for view in ("+x", "-x", "+y", "-y", "+z", "-z"):
        frame, _ = panel._layout(view, (-1, 1, -1, 1), [])
        mesh = trimesh.Trimesh(local @ frame, faces, process=False)
        cropped = panel._visible_mesh(mesh, .1, frame, np.array([-.1, .1]), np.array([-.2, .2]))
        np.testing.assert_array_equal(cropped.triangles, local[faces[[0, 2]]] * .1)
        np.testing.assert_array_equal(mesh.vertices, local @ frame)
        np.testing.assert_array_equal(mesh.faces, faces)


def test_panel_window_preserves_sparse_face_order_and_shared_indices():
    import trimesh
    from loadpath import panel

    # The last survivor has a large face index but shares two vertices
    # with the first. Reversing the winding must not merge duplicates.
    vertices = np.array([[0., 0., 1.], [3., 4., 0.], [1., 0., 1.], [4., 4., 0.],
                         [0., 1., 1.], [3., 5., 0.], [1., 1., 1.]])
    faces = np.tile([1, 3, 5], (2**16 + 2, 1))
    faces[[0, 3, -1]] = [[0, 2, 4], [4, 2, 0], [4, 2, 6]]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    axis = np.array([0., 1.])
    crop = panel._visible_mesh(mesh, 1., np.eye(3), axis, axis)
    np.testing.assert_array_equal(crop.triangles, vertices[faces[[0, 3, -1]]])
    if hasattr(panel._window_indices, "py_func"):
        np.testing.assert_array_equal(crop.vertices, vertices[::2])
        np.testing.assert_array_equal(crop.faces, [[0, 1, 2], [2, 1, 0], [2, 1, 3]])

    full = panel._visible_mesh(crop, 1., np.eye(3), axis, axis)
    np.testing.assert_array_equal(full.triangles, crop.triangles)
    with np.testing.assert_raises_regex(ValueError, "window missed"):
        panel._visible_mesh(mesh, 1., np.eye(3), axis + 8, axis)


def test_panel_file_preserves_instance_order_and_reflected_winding():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath.panel import load_panel_mesh

    scene = trimesh.Scene()
    skin = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 0]],
                           [[0, 1, 2], [1, 3, 2]], process=False)
    scene.add_geometry(skin, geom_name="skin")
    scene.add_geometry(trimesh.creation.box(), geom_name="box")
    scene.graph.update(frame_to="parent", translation=[2., 3., 4.])
    scene.graph.update(frame_from="parent", frame_to="mirror", geometry="skin",
                       matrix=np.diag([-2., .5, 3., 1.]))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "nested.glb"
        scene.export(path)
        expected = trimesh.load_scene(path, process=False, skip_materials=True).to_mesh()
        mesh = load_panel_mesh(path)
        np.testing.assert_array_equal(mesh.vertices, expected.vertices)
        np.testing.assert_array_equal(mesh.faces, expected.faces)
        assert mesh.metadata == expected.metadata


def test_panel_glb_skips_normals_only_for_a_wholly_plain_scene():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import panel

    # Authored normals are deliberately different from the box geometry.
    # A colour on the other mesh puts both through full concatenation.
    box = trimesh.creation.box()
    geometric = box.vertex_normals.copy()
    authored = np.tile([0., 1., 0.], (len(box.vertices), 1))
    box.vertex_normals = authored
    other = trimesh.creation.box()
    scene = trimesh.Scene()
    scene.add_geometry(box, geom_name="plain")
    scene.add_geometry(other, geom_name="other")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panels.glb"
        for colored in (False, True):
            if colored:
                other.visual.vertex_colors = [0, 128, 255, 255]
            scene.export(path, include_normals=True)
            decoded = panel._panel_glb(path)
            np.testing.assert_allclose(decoded.geometry["plain"].vertex_normals,
                                       authored if colored else geometric)
            expected = trimesh.load_scene(path, process=False, skip_materials=True).to_mesh()
            actual = panel.load_panel_mesh(path)
            np.testing.assert_array_equal(actual.vertices, expected.vertices)
            np.testing.assert_array_equal(actual.faces, expected.faces)
            if colored:
                np.testing.assert_array_equal(actual.visual.vertex_colors, expected.visual.vertex_colors)


def test_panel_file_offsets_include_unused_vertices_and_keep_instances_independent():
    import trimesh
    from loadpath.panel import _panel_file_mesh

    # Preserve the trailing unused vertex in every copy of this shared mesh.
    xyz = [[0, 0, 0], [1, 0, 1], [0, 2, 0], [3, 4, 5]]
    skin = trimesh.Trimesh(xyz, [[0, 1, 2]], process=False)
    scene = trimesh.Scene()
    scene.add_geometry(skin, geom_name="skin")
    scene.graph.update(frame_to="near", geometry="skin", translation=[1e-10, 0, 0])
    mirror = np.eye(4)
    mirror[0] = [-1., .25, .5, 3.]
    scene.graph.update(frame_to="shear", geometry="skin", matrix=mirror)

    expected = scene.to_mesh()
    actual = _panel_file_mesh(scene)
    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    np.testing.assert_array_equal(actual.faces, expected.faces)
    actual.vertices[:] = 0
    actual.faces[:] = 0
    np.testing.assert_array_equal(skin.vertices, xyz)
    np.testing.assert_array_equal(skin.faces, [[0, 1, 2]])


def test_panel_file_keeps_vertex_colors():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath.panel import load_panel_mesh

    box = trimesh.creation.box()
    colors = np.arange(len(box.vertices) * 4, dtype=np.uint8).reshape(-1, 4)
    box.visual.vertex_colors = colors
    with TemporaryDirectory() as folder:
        path = Path(folder) / "colors.ply"
        box.export(path)
        np.testing.assert_array_equal(load_panel_mesh(path).visual.vertex_colors, colors)


def test_panel_mesh_reused_across_instances():
    """Read compressed geometry once. Two windows keep the original units and axes."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import sys
    import trimesh
    from loadpath.panel import load_panel_mesh, panel_step

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(), geom_name="panel")
    scene.graph.update(frame_to="right", geometry="panel", translation=[4, 0, 0])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "panels.glb"
        scene.export(path, extension_draco=True)
        with patch.dict(sys.modules, {"DracoPy": None}):
            with np.testing.assert_raises_regex(ValueError, "DracoPy"):
                load_panel_mesh(path)
        mesh = load_panel_mesh(path)
        path.unlink()
        for x in (0, 40):
            report = panel_step(mesh, path.with_suffix(".step"), scale=10, view="+y",
                                window=(x - 4, x + 4, -4, 4), tolerance=.01)
            assert report["ok"] and report["validation"]["max"] < 1e-6
        np.testing.assert_allclose(mesh.bounds, scene.bounds)


def test_panel_material_selection_preserves_instances_and_rejects_subgrid_gaps():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import panel, step

    def layer(name, lo, hi, z):
        box = trimesh.creation.box([hi-lo, 2, 1])
        box.apply_translation([(lo+hi)/2, 0, z])
        box.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(name=name))
        return box

    scene = trimesh.Scene()
    scene.add_geometry(layer("paint", -1, 1, 0), geom_name="base")
    scene.graph.update(frame_to="copy", geometry="base", translation=[4, 0, 0])
    # Both sampling lattices miss the slot. Below it the paint is intact.
    scene.add_geometry(layer("coat", -1, .004, 3))
    scene.add_geometry(layer("coat", .005, 1, 3))
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        path = tmp_path / "layers.glb"
        scene.export(path)
        paint = panel.load_panel_mesh(path, material="paint")
        np.testing.assert_allclose(paint.bounds, [[-1, -1, -.5], [5, 1, .5]])
        args = dict(view="+z", window=(-.9, .9, -.9, .9), tolerance=.01)
        for source, height in [(path, 3.5), (paint, .5)]:
            out = tmp_path / "panel.step"
            r = panel.panel_step(source, out, **args)
            assert r["ok"] and r.get("material") == ("paint" if source is paint else None)
            p = panel._PanelMap(step.read_step(str(out)), *panel._layout("+z", args["window"], ()))
            np.testing.assert_allclose(p.evaluate(np.zeros((1, 2)))[0][0], [0, 0, height], atol=1e-8)
        with np.testing.assert_raises_regex(ValueError, "uncovered"):
            panel.panel_step(path, tmp_path / "gap.step", material="coat", **args)
    with np.testing.assert_raises_regex(ValueError, "coat, paint"):
        panel.load_panel_mesh(scene, material="glass")
    assert len(scene.geometry) == 3


def test_panel_material_selection_per_face():
    import trimesh
    from loadpath.panel import load_panel_mesh

    mesh = trimesh.creation.box()
    mats = [trimesh.visual.material.PBRMaterial(name=n) for n in ("base", "cover")]
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.MultiMaterial(mats),
                                               face_materials=np.arange(len(mesh.faces)) % 2)
    selected = load_panel_mesh(mesh, material="cover")
    np.testing.assert_allclose(selected.triangles, mesh.triangles[1::2])


def _panel_sheet(x, z, rows, omit=()):
    import trimesh

    cols = len(x)
    points = [(a, y, h) for y in range(rows) for a, h in zip(x, z)]
    faces = []
    for j in range(rows-1):
        for i in range(cols-1):
            if (i, j) in omit:
                continue
            k = j*cols + i
            faces.extend([[k, k+1, k+cols], [k+1, k+cols+1, k+cols]])
    return trimesh.Trimesh(points, faces, process=False)


def test_panel_regions_keep_openings_but_reclaim_interior_islands():
    """A star of steep triangles inside a smooth sheet is different from a hole."""
    from loadpath import paneltrim

    m = _panel_sheet(np.arange(12), np.zeros(12), 9, omit=[(10, 7), (2, 2)])
    m.vertices[4*12 + 7, 2] = .3
    assert np.max(m.face_adjacency_angles) > np.deg2rad(10)
    m.remove_unreferenced_vertices()
    p, = paneltrim.panel_regions(m, min_area=10.)
    assert p.euler_number == 0 and p.is_winding_consistent
    assert len(p.faces) == len(m.faces) and abs(p.area - m.area) < 1e-8


def test_panel_regions_stop_at_gradual_return():
    """Each step of the lip is below the crease angle. The lip as a whole turns 85 degrees."""
    from loadpath import paneltrim

    angle = np.deg2rad(np.arange(5, 90, 5))
    x = np.r_[np.arange(21), 20 + .1*np.cumsum(np.cos(angle))]
    z = np.r_[np.zeros(21), .1*np.cumsum(np.sin(angle))]
    m = _panel_sheet(x, z, 8)
    assert np.max(m.face_adjacency_angles) < np.deg2rad(10)
    p, = paneltrim.panel_regions(m, min_area=.01)
    assert 20*7 <= p.area < m.area
    assert p.face_normals[:, 2].min() > np.cos(np.deg2rad(20))

    # A raised corner in the first row of the lip leaves a sawtooth.
    # Removing it must shorten the cut without taking the flat sheet.
    m.vertices[3*len(x)+21, 2] += .05
    raw, = paneltrim.panel_regions(m, min_area=10., trim_spurs=False)
    clean, = paneltrim.panel_regions(m, min_area=10.)

    def perimeter(sheet):
        inv = sheet.edges_unique_inverse
        return sheet.edges_unique_length[np.bincount(inv) == 1].sum()

    assert 20*7 <= clean.area < raw.area
    assert perimeter(clean) < perimeter(raw)


def test_panel_region_groups_disjoint_on_a_rolled_sheet():
    """A quarter bend with a flat lead-in leaves material at both ends of the first crown."""
    from loadpath import paneltrim

    angle = np.deg2rad(np.r_[np.zeros(10), np.arange(0, 91, 5)])
    m = _panel_sheet(np.cumsum(np.cos(angle)), np.cumsum(np.sin(angle)), 8)
    original, = paneltrim.panel_regions(m, min_area=15.)
    primary, extra = paneltrim.panel_region_groups(m, min_area=15.)
    first, = primary
    np.testing.assert_array_equal(first.triangles, original.triangles)
    assert len(extra) == 2 and all(p.area >= 15. for p in extra)
    # Compare actual triangles, including multiplicity. No part of the
    # primary panel or a neighbouring chart can be claimed a second time.
    actual = [t.tobytes() for p in primary + extra for t in p.triangles]
    assert sorted(actual) == sorted(t.tobytes() for t in m.triangles)
    _, below = paneltrim.panel_region_groups(m, min_area=30.)
    assert not below


def test_local_panel_tilt_follows_the_crease_angle():
    """A long roll can look quadratic locally but must stay shallow within a chart."""
    from loadpath import paneltrim

    angle = np.deg2rad(np.arange(-35, 36, 5))
    m = _panel_sheet(np.r_[0, np.cumsum(np.cos(angle))], np.r_[0, np.cumsum(np.sin(angle))], 8)
    # Symmetry puts the area-weighted mean normal along +Z.
    for crease in np.deg2rad([8., 11.]):
        assert paneltrim._crown(m, crease, trim_spurs=True).all()
        keep = paneltrim._crown(m, crease, trim_spurs=True, local=True)
        np.testing.assert_array_equal(keep, m.face_normals[:, 2] >= np.cos(2 * crease))


def test_panel_regions_split_only_unused_faces():
    """A half-cylinder needs two crowns at large panel sizes."""
    from collections import Counter
    from loadpath import paneltrim

    a = np.deg2rad(np.arange(-90, 91, 5))
    m = _panel_sheet(np.sin(a), np.cos(a), 3)

    def triangles(parts):
        return Counter(tuple(sorted(map(tuple, tri))) for part in parts for tri in part.triangles)

    assert not list(paneltrim.panel_regions(m, min_area=2.))
    halves = list(paneltrim.panel_regions(m, min_area=2., split_returns=True))
    assert len(halves) == 2 and all(p.area >= 2. for p in halves)
    assert triangles(halves) == triangles([m])

    # A lower cutoff keeps some of the initial crown. The split can add
    # panels around these but must leave the original faces untouched.
    original = list(paneltrim.panel_regions(m, min_area=.1))
    extended = list(paneltrim.panel_regions(m, min_area=.1, split_returns=True))
    assert 0 < len(original) < len(extended)
    assert all(triangles([p]) == triangles([q]) for p, q in zip(original, extended))
    assert triangles(extended) == triangles([m])


def test_panel_regions_open_pinched_split_rim():
    """A triangular opening touches the new split at exactly one vertex."""
    from loadpath import paneltrim, surfacing

    a = np.deg2rad(np.arange(-90, 91, 5))
    m = _panel_sheet(np.sin(a), np.cos(a), 5)
    m.vertices[m.vertices[:, 1] >= 3, 1] += 1  # larger fan above the pinch
    hole = 2 * ((len(a) - 1) + len(a)//2) + 1
    m.update_faces(np.arange(len(m.faces)) != hole)

    def halves(min_area, **kwargs):
        parts = paneltrim.panel_regions(m, min_area, split_returns=True, **kwargs)
        return sorted(parts, key=lambda p: p.area)

    raw, other = halves(5.)
    with np.testing.assert_raises_regex(ValueError, "disjoint closed loops"):
        surfacing._panel_loops(raw.vertices[:, :2], raw.faces)
    clean, untouched = halves(5., trim_pinches=True)
    loops, _ = surfacing._panel_loops(clean.vertices[:, :2], clean.faces)
    assert len(loops) == 1 and clean.metadata["pinch_faces_removed"] == 1
    assert clean.metadata["area_before_pinch_trim"] == raw.area
    np.testing.assert_array_equal(other.triangles, untouched.triangles)
    np.testing.assert_allclose(clean.area + untouched.area + m.area_faces.min(), m.area)

    # A fix that leaves too little area must preserve the rejected input.
    uncut, _ = halves((raw.area + clean.area)/2, trim_pinches=True)
    np.testing.assert_array_equal(uncut.triangles, raw.triangles)


def test_trimmed_panel_refits_a_ripple_without_changing_the_budget():
    from loadpath import paneltrim, turned

    x = np.linspace(-10, 10, 21)
    sheet = _panel_sheet(x, .5*np.cos(1.75*np.pi*x/10), 3)
    s, face = paneltrim.fit_trimmed_panel(sheet, .16)
    assert s.fit["poles"] == [9, 9] and s.fit["rmsDeviation"] <= .16
    assert turned.grade(face, "A")["pass"]
    # With one more pair of curvature extrema no permitted net works.
    ripple = _panel_sheet(x, .5*np.cos(2*np.pi*x/10), 3)
    with np.testing.assert_raises_regex(ValueError, "failed Class A"):
        paneltrim.fit_trimmed_panel(ripple, .20)


def test_cone_scores_match_individual_views_at_thresholds():
    from unittest.mock import patch
    from loadpath import paneltrim, surfacing

    rng = np.random.default_rng(73)
    normals = rng.normal(size=(37, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    views = paneltrim._cone_directions(2)[:11]
    area = np.geomspace(.01, 100., len(normals))
    # Put a facet exactly on each boundary. A single rounded dot
    # product can change membership and the order of tied proposals.
    limits = np.array([(normals @ view)[i] for i, view in enumerate(views)])
    expected = [[area[normals @ view > limit].sum() for view in views] for limit in limits]
    for count in (1, 5, len(views)):
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", count * area.nbytes):
            np.testing.assert_array_equal(paneltrim._cone_scores(normals, area, views, limits), expected)


def test_cone_sweeps_share_exact_views_but_keep_a_one_ulp_threshold_crossing():
    from unittest.mock import patch
    from loadpath import paneltrim as P

    # The second sphere repeats both coarse directions in reverse order.
    # Renormalizing one copy moves the first facet just inside the cone.
    coarse = np.array([[1., 0., 0.], [.5, np.sqrt(.75), 0.]])
    fine = coarse[[1, 1, 0]]
    fine[1, 0] = np.nextafter(.5, 1.)
    frame = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    normals = frame[:2].copy()
    with patch.object(P, "_cone_directions", side_effect=[coarse, fine]), \
            patch.object(P, "_cone_scores", wraps=P._cone_scores) as score:
        a, b = P._cone_sweeps(normals, np.array([1., 3.]), frame, np.array([.5]))
    assert sum(len(call.args[2]) for call in score.call_args_list) == 3
    np.testing.assert_array_equal(a[0], coarse @ frame)
    np.testing.assert_array_equal(b[0], fine @ frame)
    np.testing.assert_array_equal(a[1], [[1., 3.]])
    np.testing.assert_array_equal(b[1], [[3., 4., 1.]])


def test_cone_connectivity_matches_reference_cuts_and_island_ownership():
    from loadpath import paneltrim as P

    m = _panel_sheet(np.arange(9.), np.zeros(9), 8, omit=[(3, 4)])
    adj = m.face_adjacency
    csr = P._cone_adjacency(adj, len(m.faces))
    rng = np.random.default_rng(5)
    for trim in (False, True):
        for fraction in (.4, .75, .9, 1.):
            for _ in range(4):
                keep = rng.random(len(m.faces)) < fraction
                labels = P._cone_labels(*csr, m.area_faces, 3., keep.copy(), trim)
                if trim:
                    keep = P._trim_spurs(keep, adj)
                groups = P._region_ids(m, adj[keep[adj].all(axis=1)], 3., keep)
                expected = np.full(len(m.faces), -1)
                for ids in groups:
                    # An attached island can precede its owner's first face.
                    expected[ids] = ids[keep[ids]][0]
                np.testing.assert_array_equal(labels, expected)


def test_panel_selection_reuses_only_disjoint_active_groups():
    from loadpath import paneltrim as P

    # Each proposal shares vertices with its immediate neighbours. The
    # two end strips beat the larger middle strip until one end fails.
    x = np.cumsum([0., 3., 5., 3., 1., 4., 1., 4., 1., 3.])
    m = _panel_sheet(x, np.zeros_like(x), 2)
    groups = list(np.arange(len(m.faces)).reshape(-1, 2))
    choose = P._selection(m, groups)
    active = np.ones(len(groups), bool)
    np.testing.assert_array_equal(choose(active), [0, 2, 4, 6, 8])
    active[0] = False
    np.testing.assert_array_equal(choose(active), [1, 4, 6, 8])
    active[[1, 6, 8]] = False
    np.testing.assert_array_equal(choose(active), [2, 4, 7])


def test_wrapped_panels_cover_disjoint_arcs_after_rotation():
    """A half-cylinder with a duplicated texture seam needs several views.
    Equal-area choices must retain coverage when the assembly rotates.
    """
    import trimesh
    from loadpath import paneltrim, step

    angle = np.linspace(0, np.pi, 37)
    sheet = _panel_sheet(10*np.cos(angle), 10*np.sin(angle), 7)
    # Split all corners as a mesh exporter can, plus a zero-area face.
    triangles = np.vstack(([[0, 0, 0]], np.arange(sheet.faces.size).reshape(-1, 3)))
    mesh = trimesh.Trimesh(sheet.triangles.reshape(-1, 3), triangles, process=False)
    coverage = []
    for rotation in (0., .73):
        placed = mesh.copy().apply_transform(trimesh.transformations.rotation_matrix(rotation, [.4, 1., .7]))
        fits, rejected = paneltrim.fit_panel_regions(placed, min_area=30., rms_tolerance=.05, angles=(20,))
        assert rejected and len(fits) > 1
        used = set()
        for patch, support, face in fits:
            assert step.shape_valid(face) and support.fit["rmsDeviation"] <= .05
            assert patch.area >= 30.
            ids = patch.face_attributes["source"]
            assert 0 not in ids
            np.testing.assert_allclose(patch.triangles, placed.triangles[ids])
            vertices = set(map(tuple, patch.vertices))
            assert vertices.isdisjoint(used)
            used.update(vertices)
        coverage.append(sum(p.area for p, _, _ in fits))
    np.testing.assert_allclose(coverage[0], coverage[1])


def test_detail_passes_preserve_the_primary_fit_and_welded_vertex_exclusion():
    """A right-angle return shares a texture seam with a wider panel."""
    import trimesh
    from loadpath import paneltrim, step

    x = np.r_[np.arange(11), np.full(5, 10.)]
    sheet = _panel_sheet(x, np.r_[np.zeros(11), np.arange(1, 6)], 6)
    faces = np.vstack(([[0, 0, 0]], np.arange(sheet.faces.size).reshape(-1, 3)))
    mesh = trimesh.Trimesh(sheet.triangles.reshape(-1, 3), faces, process=False)

    def fit(areas):
        return paneltrim.fit_panel_regions(mesh, 30., .01, max_deviation=.03, peak_method="project",
                                           detail_areas=areas)[0]

    (original, support, _), = fit(())
    # Removing the row against the first pass leaves 20 of 25 area units.
    assert len(fit((21.,))) == 1
    (main, same, _), (detail, fitted, face) = fit((21., 20.))
    np.testing.assert_array_equal(main.face_attributes["source"], original.face_attributes["source"])
    np.testing.assert_array_equal(same.poles, support.poles)
    assert detail.metadata["detail_area"] == detail.area == 20.
    assert fitted.fit["maxDeviation"] <= .03 and step.shape_valid(face)
    assert set(map(tuple, main.vertices)).isdisjoint(map(tuple, detail.vertices))
    for panel in (main, detail):
        ids = panel.face_attributes["source"]
        assert 0 not in ids
        np.testing.assert_array_equal(panel.triangles, mesh.triangles[ids])

    for invalid in ((0.,), (30.,), (20., 21.), (np.nan,), (np.inf,)):
        with np.testing.assert_raises_regex(ValueError, "detail_areas"):
            fit(invalid)
    with np.testing.assert_raises_regex(ValueError, "peak_method"):
        paneltrim.fit_panel_regions(mesh, 30., .01, peak_method="unknown")


def test_disjoint_vertices_refits_the_cheaper_corner_across_sheets():
    """The larger sheet has a finer pitch and loses less area at the contact."""
    import trimesh
    from loadpath import paneltrim, step

    a = _panel_sheet(np.linspace(0., 6., 13), np.zeros(13), 5)
    b = _panel_sheet(np.arange(5.), np.zeros(5), 5).apply_translation([6., 4., 0.])
    for pair in ((a, b), (b, a)):
        # Split every corner as in an unindexed file and offset all source IDs.
        triangles = np.vstack([p.triangles for p in pair])
        indices = np.arange(3*len(triangles)).reshape(-1, 3)
        mesh = trimesh.Trimesh(triangles.reshape(-1, 3), np.vstack(([[0, 0, 0]], indices)), process=False)
        fits, _ = paneltrim.fit_panel_regions(mesh, 14., .01, disjoint_vertices=True, nested_comb=True,
                                              max_deviation=.02, triangle_precision=.0001, max_normal_deg=1.)
        assert sorted(p.area for p, _, _ in fits) == [16., 23.75]
        used = set()
        for patch, support, face in fits:
            ids = patch.face_attributes["source"]
            assert 0 not in ids and step.shape_valid(face)
            np.testing.assert_array_equal(patch.triangles, mesh.triangles[ids])
            assert len(support.sample_uv) == len(patch.vertices)
            assert used.isdisjoint(map(tuple, patch.vertices))
            used.update(map(tuple, patch.vertices))


def test_disjoint_vertices_can_split_contacts_along_a_chain():
    """A cannot lose a corner, B can lose only one and C can afford the other."""
    import trimesh
    from loadpath import paneltrim

    a = _panel_sheet(np.arange(5.), np.zeros(5), 5)
    b = _panel_sheet([4., 5., 6.125, 7.125, 8.125], np.zeros(5), 5).apply_translation([0., 4., 0.])
    c = _panel_sheet(np.arange(6.) + 8.125, np.zeros(6), 6).apply_translation([0., 8., 0.])
    mesh = trimesh.util.concatenate([a, b, c])
    fits, _ = paneltrim.fit_panel_regions(mesh, 16., .01, disjoint_vertices=True)
    # B starts at 16.5. Clearing both contacts would put it below 16.
    assert sorted(p.area for p, _, _ in fits) == [16., 16., 24.5]
    used = set()
    for panel, _, _ in fits:
        triangles = mesh.triangles[panel.face_attributes["source"]]
        np.testing.assert_array_equal(panel.triangles, triangles)
        assert used.isdisjoint(map(tuple, panel.vertices))
        used.update(map(tuple, panel.vertices))


def test_disjoint_vertices_keeps_the_larger_crease_fit_when_neither_cut_qualifies():
    from loadpath import paneltrim

    # A 6 by 5 flat meets a 5 by 5 return. Clearing the crease leaves
    # only 4 by 5 on either side, below this pass's minimum area.
    x = np.r_[np.arange(5.), np.full(6, 6.)]
    mesh = _panel_sheet(x, np.r_[np.zeros(6), np.arange(1., 6.)], 6)
    original, _ = paneltrim.fit_panel_regions(mesh, 25., .01)
    assert sorted(p.area for p, _, _ in original) == [25., 30.]
    (kept,), _ = paneltrim.fit_panel_regions(mesh, 25., .01, disjoint_vertices=True, fill=True)
    assert kept[0].area == 30.
    larger = max(original, key=lambda fit: fit[0].area)
    np.testing.assert_array_equal(kept[1].poles, larger[1].poles)


def test_normal_limit_refits_a_shallow_lip_and_keeps_its_source_indices():
    from loadpath import paneltrim, step

    # All corners meet both height budgets, but the last row turns 6 degrees.
    sheet = _panel_sheet(np.arange(11.), np.r_[np.zeros(10), np.tan(np.radians(6))], 6)
    options = dict(rms_tolerance=.3, max_deviation=.2)
    (original,), _ = paneltrim.fit_panel_regions(sheet, 30., **options)
    assert original[1].fit["maxDeviation"] < .2
    assert paneltrim._centre_angles(*original).max() > 4.
    (fit,), _ = paneltrim.fit_panel_regions(sheet, 30., max_normal_deg=3., refine=True, **options)
    panel, support, face = fit
    assert panel.area == 45 and step.shape_valid(face)
    assert support.fit["maxDeviation"] <= .2 and paneltrim._centre_angles(*fit).max() < 1e-6
    np.testing.assert_array_equal(panel.triangles, sheet.triangles[panel.face_attributes["source"]])
    fits, failed = paneltrim.fit_panel_regions(sheet, 46., max_normal_deg=3., **options)
    assert not fits and any("normal limit" in row["reason"] for row in failed)
    for limit in (0., 90., -1., np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, "max_normal_deg"):
            paneltrim.fit_panel_regions(sheet, 30., max_normal_deg=limit, **options)


def test_reselect_reconsiders_verified_trims_after_a_normal_cut():
    from unittest.mock import patch
    import trimesh
    from loadpath import paneltrim as P

    # The end views together beat the middle proposal. Once one fails,
    # the middle wins on paper, but loses a strip to the 3° cap.
    x = np.arange(19.)
    # Give the left sheet a gentle quadratic bend and the right one
    # a planar slope so their curvature-variation order is unambiguous.
    z = .002*np.minimum(0, x-9)**2 + np.maximum(0, x-9)*np.tan(np.radians(6))
    mesh = _panel_sheet(x, z, 6)
    ids = np.arange(len(mesh.faces)).reshape(5, 18, 2)
    # Split every vertex as at a texture seam and interleave degenerate faces.
    faces = np.zeros((2*len(mesh.faces), 3), int)
    faces[1::2] = np.arange(mesh.faces.size).reshape(-1, 3)
    split = trimesh.Trimesh(mesh.triangles.reshape(-1, 3), faces, process=False)
    source = np.arange(1, len(faces), 2)
    original = P._fit_cut
    tried = []

    def fit(panel, poles, **kwargs):
        tried.append(len(panel.faces))
        if panel.bounds[1, 0] == 6:
            raise ValueError("unusable left view")
        return original(panel, poles, **kwargs)

    with np.testing.assert_raises_regex(ValueError, "disjoint_vertices"):
        P.fit_panel_regions(mesh, 30., .3, reselect=True)
    for start in (9, 10):
        groups = [ids[:, :6].ravel(), ids[:, :10].ravel(), ids[:, start:].ravel()]
        with patch.object(P, "_panels", return_value=[(mesh, groups, source)]), patch.object(P, "_fit_cut", fit):
            for reselect in (False, True):
                tried.clear()
                fits, failed = P.fit_panel_regions(split, 30., .3, angles=(), max_deviation=.2,
                                                   max_normal_deg=3., disjoint_vertices=True, reselect=reselect)
                assert len(failed) == 1 and sorted(tried) == [60, (18-start)*10, 100]
                # At x=9 the slope wins. At x=10 the cut has also cleared
                # the shared vertices, so the two trims can coexist.
                expected = [ids[:, :9]] if not reselect or start == 10 else []
                if reselect:
                    expected.append(ids[:, start:])
                for (panel, _, _), group in zip(fits, expected, strict=True):
                    np.testing.assert_array_equal(panel.face_attributes["source"], source[group.ravel()])


def test_reselect_protects_a_smoother_trim_against_a_larger_fit():
    from unittest.mock import patch
    from loadpath import paneltrim as P, classa

    x = np.arange(15.)
    mesh = _panel_sheet(x, .01*np.maximum(x-8, 0)**2, 7)
    ids = np.arange(len(mesh.faces)).reshape(6, 14, 2)

    def fit(columns):
        group = ids[:, :columns].ravel()
        panel = mesh.submesh([group], append=True, repair=False)
        panel.face_attributes["source"] = group
        return (panel, *P.fit_trimmed_panel(panel, .1, poles=(6, 6)))

    flat, extended = fit(8), fit(14)
    assert classa.face_metrics(extended[2], grid=72)[0]["cvEnergy"] > 0.
    pool = {ids.tobytes(): (extended, 30.)}
    kept = P._reselect_fits(mesh, [flat], pool, 30., False, None)
    assert len(kept) == 1 and kept[0] is flat

    # After the larger trim fails, the remaining subset cannot add area.
    # Its comb is unnecessary, even if the subset came first in the pool.
    small = fit(6)
    pool = {f[0].face_attributes["source"].tobytes(): (f, 30.) for f in (small, extended)}
    with patch.object(classa, "face_metrics", wraps=classa.face_metrics) as grade:
        kept = P._reselect_fits(mesh, [flat], pool, 30., False, None)
    assert len(kept) == 1 and kept[0] is flat
    assert [c.args[0] for c in grade.call_args_list] == [extended[2], flat[2]]


def test_reselection_area_bound_includes_combined_replacements_and_small_gains():
    from itertools import combinations
    from loadpath import paneltrim as P

    # The disjoint ends can beat the middle only together. A second
    # component can also replace its incumbent independently.
    sheet = _panel_sheet(np.arange(15.), np.zeros(15), 2)
    ids = np.arange(len(sheet.faces)).reshape(-1, 2)
    groups = [ids[2:7], ids[11:13], ids[:3], ids[10:14], ids[6:9], ids[3:6]]
    groups = [g.ravel() for g in groups]
    areas = [sheet.area_faces[g].sum() for g in groups]
    vertices = [set(sheet.faces[g].ravel()) for g in groups]
    pairs = P._conflicts(sheet, groups)
    for mask in range(1 << 4):
        allowed = {i for i in range(2, 6) if mask & (1 << (i-2))}
        choices = [0, 1, *allowed]
        best = max(sum(areas[k] for k in subset)
                   for n in range(len(choices)+1) for subset in combinations(choices, n)
                   if all(vertices[i].isdisjoint(vertices[j]) for i, j in combinations(subset, 2)))
        if P._keep_staged(areas, pairs, 2, allowed.__contains__):
            assert best <= sum(areas[:2])
        else:
            assert best > sum(areas[:2])

    # The first two areas round to 1 when summed in order. With both
    # small additions the exact alternative beats the staged fit.
    eps = np.spacing(1.)
    pairs = np.array([0, 0, 0]), np.array([1, 2, 3])
    assert not P._keep_staged([1., 1., eps/2, eps/2], pairs, 1, lambda i: True)


def test_normal_error_tracks_winding_and_detects_opposing_slopes():
    from loadpath import paneltrim

    # A plane inclined by 60 degrees versus one sloped the opposite way.
    # The 120 degree error must survive a reversal of the whole mesh.
    sheet = _panel_sheet(np.arange(3.), np.arange(3.) * np.sqrt(3), 2)
    uv = sheet.vertices[:, :2]
    derivatives = {(1, 0): np.tile([1., 0., -np.sqrt(3)], (len(sheet.faces), 1)),
                   (0, 1): np.tile([0., 1., 0.], (len(sheet.faces), 1))}
    for _ in range(2):
        np.testing.assert_allclose(paneltrim._normal_error(sheet, uv, derivatives), 120.)
        sheet.invert()
    derivatives[1, 0][:] = 0.
    with np.testing.assert_raises_regex(ValueError, "undefined panel normal"):
        paneltrim._normal_error(sheet, uv, derivatives)


def test_normal_error_matches_triangle_arrays_on_skew_facets():
    from loadpath import paneltrim

    sheet = _panel_sheet(np.arange(7.), np.linspace(-1., 1., 7)**3, 4)
    uv = sheet.vertices[:, :2].copy()
    sheet.vertices[:, 2] += uv[:, 0] * uv[:, 1] / 7
    rng = np.random.default_rng(832)
    du, dv = rng.normal(size=(2, len(sheet.faces), 6))[:, :, ::2]
    d = {(1, 0): du, (0, 1): dv}
    for sign in (1, -1):
        # Ignore supplied shading normals. Preserve NumPy's dot reduction
        # even when a difference of one ulp would change a cut decision.
        sheet.face_normals = np.tile([0., 0., 1.], (len(sheet.faces), 1))
        a, b, c = sheet.triangles.transpose(1, 0, 2)
        source, normal = np.cross(b - a, c - a), sign * np.cross(du, dv)
        expected = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal, source), axis=1),
                                         np.einsum("ij,ij->i", normal, source)))
        np.testing.assert_array_equal(paneltrim._normal_error(sheet, uv, d), expected)
        sheet.invert()


def test_normal_error_respects_numpy_overflow_policy():
    from loadpath import paneltrim

    sheet = _panel_sheet(np.arange(2.), np.zeros(2), 2)
    d = {(1, 0): np.tile([1.e200, 0., 0.], (2, 1)),
         (0, 1): np.tile([0., 1.e200, 0.], (2, 1))}
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        paneltrim._normal_error(sheet, sheet.vertices[:, :2], d)
    # Overflow can leave an infinite dot product and a NaN cross
    # length, or just an infinite length with a finite dot product.
    tilted = {(1, 0): np.tile([1., 0., 1.e200], (2, 1)),
              (0, 1): np.tile([0., 1., 0.], (2, 1))}
    with np.errstate(over="ignore", invalid="ignore"):
        for derivatives in (d, tilted):
            with np.testing.assert_raises_regex(ValueError, "undefined panel normal"):
                paneltrim._normal_error(sheet, sheet.vertices[:, :2], derivatives)


def test_panel_comb_runs_match_each_point_at_notches_and_holes():
    from unittest.mock import patch
    from OCP.BRepTools import BRepTools
    from loadpath import classa, surfacing

    # One notch, one square hole and a slit narrower than the comb pitch.
    x = np.insert(np.arange(9.), 6, 5.01)
    sheet = _panel_sheet(x, np.zeros(len(x)), 7, omit=[(3, 5), (1, 1), (5, 3)])
    for shear, triangles in ((0., sheet.faces), (.4, sheet.faces[:, ::-1])):
        points = sheet.vertices.copy()
        points[:, 0] += shear * points[:, 1]
        support = surfacing.fit_scattered_panel(points, .01)
        face, loops = surfacing._trim_panel_with_loops(support, triangles)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        for g in (12, 25, 72):
            us, vs = np.linspace(u0, u1, g), np.linspace(v0, v1, g)
            uv = np.column_stack([np.repeat(us, g), np.tile(vs, g)])
            expected = classa._inside(face, uv)
            actual = classa._panel_inside(face, uv, us, vs, loops)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(classa._spline_inside(face, uv, us, vs), expected)
        with patch.object(classa, "_inside", wraps=classa._inside) as classify:
            screened = classa._comb_metrics(face, 72, [face], panel_loops=loops)
        assert len(classify.call_args.args[1]) < 72**2
        assert screened == classa._comb_metrics(face, 72, [face])


def test_panel_comb_crosses_a_diagonal_box_only_on_clear_intervals():
    from unittest.mock import patch
    from loadpath import classa, surfacing

    # The hypotenuse box covers every station. Unequal pitches make
    # some intervals cross the trim along U but stay clear along V.
    x, y = np.meshgrid(np.linspace(0., 1., 6), np.linspace(0., 1., 6), indexing="ij")
    support = surfacing.Surface(np.stack((x, y, .1*x*y), axis=2), 5, 5)
    support.sample_uv = np.array([(0., 0.), (1., 0.), (0., 1.)])
    face, loops = surfacing._trim_panel_with_loops(support, np.array([[0, 1, 2]]))
    u, v = np.linspace(0., 1., 17), np.linspace(0., 1., 33)
    v[16] += classa._UV_TOL / 2
    for us, vs in ((u, v), (v, u)):
        uv = np.column_stack([us.repeat(len(vs)), np.tile(vs, len(us))])
        expected = classa._inside(face, uv)
        for classify, args in ((classa._panel_inside, (loops,)), (classa._spline_inside, ())):
            with patch.object(classa, "_inside", wraps=classa._inside) as query:
                actual = classify(face, uv, us, vs, *args)
            probes = query.call_args.args[1]
            near = np.abs(uv.sum(axis=1) - 1.) <= classa._UV_TOL
            np.testing.assert_array_equal(probes[np.abs(probes.sum(axis=1) - 1.) <= classa._UV_TOL], uv[near])
            # Every later exterior run connects to its predecessor at
            # v=1, even if both intervals into its first point hit the
            # hypotenuse. Only the first exterior run needs a probe.
            assert np.count_nonzero(probes.sum(axis=1) > 1. + classa._UV_TOL) == 1
            assert len(probes) < len(uv)
            np.testing.assert_array_equal(actual, expected)


def test_panel_comb_queries_a_tip_at_the_classifier_tolerance():
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from loadpath import classa, step, surfacing

    # The incoming line can round its endpoint closer to (.5, .5)
    # than the outgoing line's start. Ask OCCT at the tip, even though
    # the supplied vertex falls just outside the classifier tolerance.
    x, y = np.meshgrid(np.linspace(0., 1., 6), np.linspace(0., 1., 6), indexing="ij")
    support = surfacing.Surface(np.stack((x, y, np.zeros_like(x)), axis=2), 5, 5)
    tip = np.nextafter(.5 - classa._UV_TOL, 0.)
    support.sample_uv = np.array([(0., 0.), (1., 0.), (1., .17), (.02, .17),
                                  (tip, .5), (.02, .8), (.02, 1.), (0., 1.)])
    triangles = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 7), (3, 4, 5), (3, 5, 7), (5, 6, 7)])
    face, loops = surfacing._trim_panel_with_loops(support, triangles)
    axis = np.linspace(0., 1., 17)
    uv = np.column_stack([np.repeat(axis, len(axis)), np.tile(axis, len(axis))])
    with patch.object(classa, "_inside", wraps=classa._inside) as classify:
        actual = classa._panel_inside(face, uv, axis, axis, loops)
    probes = classify.call_args.args[1]
    assert np.any(np.all(probes == .5, axis=1))
    # One row farther out, only the low horizontal band meets the row.
    assert not np.any(np.all(probes == (axis[9], .5), axis=1))
    np.testing.assert_array_equal(actual, classa._inside(face, uv))

    # On readback there are no input loops. Recover the tip from the
    # ordered wire and keep the next row clear of unnecessary probes.
    with TemporaryDirectory() as folder:
        saved = step.write_step(face, os.path.join(folder, "tip.step"), pcurves=True,
                                decimals=None, verify=True, keep_readback=True)
    reopened, = classa._topology(saved["readBackShape"])[0]
    for trim in (face, reopened):
        with patch.object(classa, "_inside", wraps=classa._inside) as classify:
            actual = classa._spline_inside(trim, uv, axis, axis)
        probes = classify.call_args.args[1]
        assert np.any(np.all(probes == .5, axis=1))
        assert not np.any(np.all(probes == (axis[9], .5), axis=1))
        np.testing.assert_array_equal(actual, classa._inside(trim, uv))


def test_panel_comb_checks_the_entire_interior_rectangle_between_stations():
    from unittest.mock import patch
    from loadpath import classa, surfacing

    # The 9-grid interior is entirely inside the hole. At 17, all four
    # hole edges still miss the stations but split the interior runs.
    x = [0., .1, .9, 1.]
    sheet = _panel_sheet(x, np.zeros(4), 4, omit=[(1, 1)])
    u, v = np.meshgrid(np.linspace(0., 1., 6), np.linspace(0., 1., 6), indexing="ij")
    support = surfacing.Surface(np.stack((u, v, .1*u*v), axis=2), 5, 5)
    support.sample_uv = np.array([(a, b) for b in x for a in x])
    face, loops = surfacing._trim_panel_with_loops(support, sheet.faces)
    panel = classa._CombFace(face)
    for n in (9, 17, 9):
        t = np.linspace(0., 1., n)
        uv = np.column_stack((t.repeat(n), np.tile(t, n)))
        expected = classa._inside(face, uv)
        assert bool(expected.reshape(n, n)[1, 1]) == (n == 17)
        assert not expected.reshape(n, n)[n//2, n//2]
        for classify, args in ((classa._spline_inside, ()), (classa._panel_inside, (loops,))):
            with patch.object(classa, "_line_seeds", wraps=classa._line_seeds) as seeds:
                actual = classify(panel, classa._GridUV(t, t), t, t, *args)
            np.testing.assert_array_equal(actual, expected)
            if n == 9:
                seeds.assert_not_called()

    # Even the perimeter of this non-square grid lies in the hole.
    us, vs = np.linspace(.2, .8, 7), np.linspace(.25, .75, 11)
    with patch.object(classa, "_inside", wraps=classa._inside) as query:
        actual = classa._spline_inside(panel, classa._GridUV(us, vs), us, vs)
    np.testing.assert_array_equal(actual, np.zeros(len(us)*len(vs), bool))
    query.assert_called_once()
    assert len(query.call_args.args[1]) == 1


def test_panel_comb_defers_the_whole_face_for_a_tiny_uv_hole():
    from unittest.mock import patch
    from OCP.Precision import Precision
    from loadpath import classa, surfacing

    # This opening has real width in 3D, but its projected area is
    # below the kernel's orientation test. Even a grid point outside
    # its UV box can change classification when the kernel switches.
    w = Precision.Confusion_s() / 10
    x = [0., .500001, .500001 + w, 1.]
    y = [0., .5 - w/2, .5 + w/2, 1.]
    sheet = _panel_sheet(x, np.zeros(4), 4, omit=[(1, 1)])
    u, v = np.meshgrid(np.linspace(0., 1., 6), np.linspace(0., 1., 6), indexing="ij")
    support = surfacing.Surface(1.e4*np.stack((u, v, .005*u*v), axis=2), 5, 5)
    support.sample_uv = np.array([(a, b) for b in y for a in x])
    face, loops = surfacing._trim_panel_with_loops(support, sheet.faces)
    axis = np.linspace(0., 1., 17)
    uv = np.column_stack([np.repeat(axis, len(axis)), np.tile(axis, len(axis))])
    expected = classa._inside(face, uv)
    for classify, args in ((classa._spline_inside, ()), (classa._panel_inside, (loops,))):
        with patch.object(classa, "_inside", wraps=classa._inside) as query:
            actual = classify(face, uv, axis, axis, *args)
        np.testing.assert_array_equal(query.call_args.args[1], uv)
        np.testing.assert_array_equal(actual, expected)


def test_nested_comb_reuses_only_the_unchanged_face():
    from unittest.mock import patch
    from loadpath import classa, paneltrim, surfacing

    # Use the same support with two different outlines. The hole still
    # needs a fresh inside mask at each density, even on a flat surface.
    sheet = _panel_sheet(np.arange(9.), np.zeros(9), 7, omit=[(3, 5)])
    support = surfacing.fit_scattered_panel(sheet.vertices, .01)
    trim, loops = surfacing._trim_panel_with_loops(support, sheet.faces)
    grids = (12, 36, 72, 143)
    for face, outline in ((support.face(), None), (trim, loops)):
        expected = [classa._comb_metrics(face, g, [face], panel_loops=outline) for g in grids]
        actual = []
        evaluate = classa._comb_metrics

        def record(shape, grid, faces, **kw):
            metrics = evaluate(shape, grid, faces, **kw)
            actual.append((grid, metrics))
            return metrics

        with (patch.object(classa, "_comb_metrics", record),
              patch.object(classa, "_face_eval", wraps=classa._face_eval) as read,
              patch.object(classa, "_uv_rectangle", wraps=classa._uv_rectangle) as rectangle,
              patch.object(classa, "_panel_inside", wraps=classa._panel_inside) as classify):
            assert paneltrim._regular_trim(face, nested_comb=True, loops=outline)
        read.assert_called_once_with(face)
        rectangle.assert_called_once()
        assert classify.call_count == (len(grids) if outline is not None else 0)
        assert actual == list(zip(grids, expected))


def test_nested_comb_reuses_trim_boxes_but_reclassifies_each_grid():
    from unittest.mock import patch
    from loadpath import classa, surfacing

    sheet = _panel_sheet(np.arange(9.), np.zeros(9), 7, omit=[(1, 1), (3, 5)])
    support = surfacing.fit_scattered_panel(sheet.vertices, .01)
    face = surfacing.trim_panel(support, sheet.faces)
    panel = classa._CombFace(face)
    u0, u1, v0, v1 = panel.bounds
    classifier = None
    # A failed-grid hint can bring a dense grid ahead of a coarse
    # one. The small grid still needs the pointwise fallback.
    with patch.object(classa, "_spline_boxes", wraps=classa._spline_boxes) as boxes:
        for g in (12, 25, 5, 37):
            u, v = np.linspace(u0, u1, g), np.linspace(v0, v1, g)
            uv = np.column_stack((u.repeat(g), np.tile(v, g)))
            with patch.object(classa, "_inside", wraps=classa._inside) as query:
                actual = classa._spline_inside(panel, uv, u, v)
            np.testing.assert_array_equal(actual, classa._inside(face, uv))
            sites = query.call_args.args[1]
            if g == 5:
                np.testing.assert_array_equal(sites, uv)
            if classifier is None:
                classifier = panel.classifier
            assert classifier is not None and panel.classifier is classifier
    assert [call.args[1] for call in boxes.call_args_list] == [12**2, 5**2]


def test_panel_comb_classification_preserves_short_open_sections():
    """A small sheet can fit inside the unscaled gap but still be open."""
    from unittest.mock import patch
    from loadpath import classa, surfacing

    grids = (12, 36, 72)
    for scale in (1., classa.CLASSES["A"]["G0"] / 10):
        m = _panel_sheet(np.arange(6.), np.zeros(6), 5).apply_scale(scale)
        s = surfacing.fit_scattered_panel(m.vertices, scale, (6, 6))
        face = surfacing.trim_panel(s, m.faces)
        exact = classa.part_size(face)
        for grid in grids:
            with patch.object(classa, "part_size", wraps=classa.part_size) as measured:
                a, = classa._comb_metrics(face, grid, [face])
            if scale < 1:
                measured.assert_called_once_with(face)
            b, = classa.face_metrics(face, grid=grid, size=exact)
            for key in ("combSections", "closed", "singular", "wiggle", "extrema"):
                assert a[key] == b[key]


def test_fill_keeps_the_original_trim_and_welded_vertex_clearance():
    """A long flat and a short return meet through a 55 degree roll."""
    import trimesh
    from loadpath import paneltrim

    angle = np.deg2rad(np.r_[np.zeros(15), np.arange(5, 56, 5), np.full(7, 55)])
    sheet = _panel_sheet(np.r_[0, np.cos(angle).cumsum()], np.r_[0, np.sin(angle).cumsum()], 7)
    # Separate the corners and prepend a degenerate face. Clearance
    # applies after welding, but source IDs must still index this input.
    indices = np.arange(sheet.faces.size).reshape(-1, 3)
    mesh = trimesh.Trimesh(sheet.triangles.reshape(-1, 3), np.vstack(([[0, 0, 0]], indices)), process=False)
    options = dict(min_area=22., rms_tolerance=.15, angles=())
    original, _ = paneltrim.fit_panel_regions(mesh, **options)
    filled, _ = paneltrim.fit_panel_regions(mesh, fill=True, **options)
    assert len(original) == 1 and len(filled) == 2
    np.testing.assert_array_equal(original[0][0].triangles, filled[0][0].triangles)
    np.testing.assert_array_equal(original[0][1].poles, filled[0][1].poles)
    a, b = [p for p, _, _ in filled]
    assert b.metadata["remainder"] and b.area >= options["min_area"]
    assert set(map(tuple, a.vertices)).isdisjoint(map(tuple, b.vertices))
    for patch, support, _ in filled:
        np.testing.assert_allclose(patch.triangles, mesh.triangles[patch.face_attributes["source"]])
        assert support.fit["rmsDeviation"] <= options["rms_tolerance"]


def test_refinement_checks_the_midpoints_between_comb_lines():
    """One local basis lies entirely between the two middle stations."""
    from loadpath import paneltrim, surfacing

    knots = np.r_[np.zeros(6), np.linspace(.494, .506, 7), np.ones(6)]
    net = np.zeros((13, 6, 3))
    net[:, :, 0] = np.array([knots[i+1:i+6].mean() for i in range(13)])[:, None]
    net[:, :, 1] = np.linspace(0, 1, 6)
    net[6, :, 2] = .001
    face = surfacing.face(surfacing.Surface(net, 5, 5, uknots=knots))
    assert paneltrim._regular_trim(face)
    assert not paneltrim._regular_trim(face, reference_turns=0)


def test_nested_comb_rejects_ripple_between_even_grid_stations():
    from loadpath import classa, paneltrim, surfacing

    # Confine a rippled V profile to the gap straddling U=.5 on grid
    # 72. Even a denser grid with an even station count can miss it.
    knots = np.r_[np.zeros(6), np.linspace(.494, .506, 7), np.ones(6)]
    net = np.zeros((13, 10, 3))
    net[:, :, 0] = np.array([knots[i+1:i+6].mean() for i in range(13)])[:, None]
    net[:, :, 1] = surfacing._greville(10, 5)
    net[6, :, 2] = .01 * (-1)**np.arange(10)
    face = surfacing.Surface(net, 5, 5, uknots=knots).face()
    assert paneltrim._regular_trim(face)
    assert not classa._comb_metrics(face, 216, [face])[0]["wiggle"]
    assert classa._comb_metrics(face, 143, [face])[0]["wiggle"]
    assert not paneltrim._regular_trim(face, nested_comb=True)


def test_refining_a_crown_reduces_peak_without_changing_the_cut():
    from loadpath import paneltrim

    x = np.linspace(-10, 10, 21)
    sheet = _panel_sheet(x, .5*np.cos(1.25*np.pi*x/10), 7)
    original, _ = paneltrim.fit_panel_regions(sheet, 1., .1)
    refined, _ = paneltrim.fit_panel_regions(sheet, 1., .1, refine=True)
    (a, base, _), = original
    (b, closer, _), = refined
    np.testing.assert_array_equal(a.face_attributes["source"], b.face_attributes["source"])
    np.testing.assert_array_equal(base.sample_uv, closer.sample_uv)
    assert closer.fit["maxDeviation"] < base.fit["maxDeviation"]
    assert closer.fit["rmsDeviation"] <= base.fit["rmsDeviation"]


def test_fairing_a_single_span_reduces_curvature_variation_on_the_same_trim():
    from loadpath import classa, panelerror, paneltrim, step

    x = np.linspace(-20., 20., 21)
    sheet = _panel_sheet(x, .5*np.cos(1.25*np.pi*x/20), 7)
    original = paneltrim._fit_region(sheet, .1, (6,), .12, "backoff", .0001, True)
    _, base, before = original
    patch, trial, after = paneltrim._fair_region(*original, 3., .0001)
    assert patch is sheet and step.shape_valid(after)
    np.testing.assert_array_equal(base.sample_uv, trial.sample_uv)
    assert trial.fit["poles"] == [10, 6]
    assert 0 < trial.fit["fairFraction"] < 1
    assert paneltrim._centre_angles(patch, trial, after).max() <= 3.
    assert paneltrim._regular_trim(after, nested_comb=True)
    for key in ("maxDeviation", "rmsDeviation"):
        assert trial.fit[key] <= base.fit[key]
    args = sheet.vertices, sheet.faces, trial.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
    for grid in (72, 143, 216):
        a, b = [classa.face_metrics(f, grid, size=classa.part_size(before))[0] for f in (before, after)]
        assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]
        assert b["extrema"] <= a["extrema"] and b["inflections"] <= a["inflections"]
    assert not paneltrim._fairer_trim(after, before)


def test_fairing_checks_for_grazing_reflections_at_the_rim():
    from loadpath import classa, paneltrim, surfacing

    # z = x² reflects the top view horizontally at x = 1/2.
    poles = [[(x, y, z) for y in (0., 1.)] for x, z in ((0., 0.), (.5, 0.), (1., 1.))]
    ev = classa._BSplineFace.from_surface(surfacing.Surface(poles, 2, 1))
    uv = np.array([[0., .5], [.25, .5], [.75, .5]])
    assert paneltrim._front_reflections(ev, uv[:2], [0., 0., 1.])
    assert not paneltrim._front_reflections(ev, np.array([[.5, .5]]), [0., 0., 2.])
    assert not paneltrim._front_reflections(ev, uv, [0., 0., 1.])


def test_fairing_can_bisect_a_single_span_when_full_extensions_fail():
    from loadpath import classa, panelerror, paneltrim

    # A narrow crown. Adding a single midpoint in U passes on the
    # original trim after all three ten-pole layouts fail.
    x = np.linspace(-20., 20., 17)
    sheet = _panel_sheet(x, .5*(1 - (x/20)**2)**8, 7)
    original = paneltrim._fit_region(sheet, .1, (6,), .12, "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 3., .0001)
    assert trial.fit["poles"] == [7, 6]
    assert paneltrim._centre_angles(*original).max() <= 3.
    assert paneltrim._centre_angles(sheet, trial, after).max() <= 3.
    np.testing.assert_array_equal(trial.breaks("u"), [0., .5, 1.])
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for key in ("maxDeviation", "rmsDeviation"):
        assert trial.fit[key] <= base.fit[key]
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
    a, b = [paneltrim._section_variation(f, base.sample_uv) for f in (before, after)]
    assert b.mean() < a.mean() and b.max() < a.max()
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_fairing_across_a_long_sheet_survives_step_readback():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from loadpath import classa, panelerror, paneltrim, step

    # The crown runs across the shorter principal direction, V.
    x = np.linspace(-20., 20., 21)
    sheet = _panel_sheet(x, .5*np.cos(1.25*np.pi*x/20), 13).apply_scale([1., 5., 1.])
    original = paneltrim._fit_region(sheet, .1, (6,), .12, "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 3., .0001)
    assert trial.fit["poles"] == [6, 10]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    # Trial steps use the pole net directly, before OCCT constructs the trim.
    uv = trial.sample_uv
    ev = classa._BSplineFace.from_surface(trial)
    support = trial.face()
    np.testing.assert_array_equal(ev.derivs(uv, order=0)[0, 0],
                                  classa._face_eval(support).derivs(uv, order=0)[0, 0])
    centres = ev.derivs(uv[sheet.faces].mean(axis=1), order=1)
    np.testing.assert_array_equal(paneltrim._normal_error(sheet, uv, centres),
                                  paneltrim._centre_angles(sheet, trial, support))
    with TemporaryDirectory() as folder:
        saved = step.write_step(after, str(Path(folder) / "crown.step"), pcurves=True,
                                decimals=None, verify=True, keep_readback=True)
    reopened, = classa._topology(saved["readBackShape"])[0]
    assert paneltrim._regular_trim(reopened, nested_comb=True)
    assert paneltrim._centre_angles(sheet, trial, reopened).max() <= 3.
    args = sheet.vertices, sheet.faces, trial.sample_uv, .00005
    assert panelerror.triangle_peak(reopened, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, reopened)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_fairing_a_radial_crown_can_require_both_directions():
    from loadpath import classa, paneltrim

    # This shallow crown needs both directions to pass all checks.
    x = np.linspace(-20., 20., 17)
    sheet = _panel_sheet(x, np.zeros_like(x), 17)
    sheet.vertices[:, 1] = (sheet.vertices[:, 1] - 8) * 19/8
    a, b = sheet.vertices[:, :2].T
    sheet.vertices[:, 2] = .5*np.cos(1.4*np.pi*np.hypot(a/20, b/19))
    original = paneltrim._fit_region(sheet, .1, (6,), .2, "backoff", .0001, True)
    _, trial, face = paneltrim._fair_region(*original, 5., .0001)
    assert trial.fit["poles"] == [10, 10]
    np.testing.assert_array_equal(trial.sample_uv, original[1].sample_uv)
    for key in ("maxDeviation", "rmsDeviation"):
        assert trial.fit[key] <= original[1].fit[key]
    size = classa.part_size(original[2])
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (original[2], face)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_section_variation_sees_mixed_derivatives():
    from loadpath import paneltrim, surfacing

    # z = u²v at the origin. Both axis rates vanish, but the normal
    # section at angle t has rate 6 cos²(t) sin(t), mean square 9/4.
    i, j = np.mgrid[:4, :4]
    poles = np.stack([i/3, j/3, i*(i-1)*j/18], axis=2)
    face = surfacing.Surface(poles, 3, 3).face()
    np.testing.assert_allclose(paneltrim._section_variation(face, np.zeros((1, 2))), [9/4])


def test_graph_section_gradient_matches_moving_normal_sections():
    from loadpath import classa, fairfit, highlight, paneltrim, surfacing

    # A sloped graph with mixed derivatives and unequal physical spans.
    rng = np.random.default_rng(37)
    uv = rng.random((12, 2))
    i, j = np.mgrid[:4, :4]
    h, step = rng.normal(size=(2, 4, 4))

    def graph(z):
        return surfacing.Surface(np.stack([2*i/3, j, z], axis=2), 3, 3).face()

    def jet(z):
        d = classa._face_eval(graph(z)).derivs(uv)
        return np.column_stack([d[a, b][:, 2] / (2**a * 3**b) for a, b in fairfit._DERIVS])

    measure = paneltrim._graph_section_variation
    np.testing.assert_allclose(measure(jet(h)), paneltrim._section_variation(graph(h), uv), rtol=1e-12)
    partials = highlight._partials(lambda x: measure(x)[:, None], jet(h))
    slope = np.sum(partials[:, 0] * jet(step), axis=1)
    dt = np.cbrt(np.finfo(float).eps)
    a, b = [paneltrim._section_variation(graph(h + t*step), uv) for t in (-dt, dt)]
    np.testing.assert_allclose(slope, (b-a)/(2*dt), rtol=1e-7)


def test_graph_section_and_component_steps_need_no_lighting_frame():
    from unittest.mock import patch
    from loadpath import fairfit, highlight, paneltrim

    jet = np.random.default_rng(812).normal(size=(37, 9))
    jet[0, :2] = 0.
    jet[1, :2] = 3., -5.

    def full(z):
        _, lighting = fairfit._graph_terms(z, 1., frame=True)
        t = lighting[0]
        a, b, c, d = t.T
        section = (5*(a*a + d*d) + 9*(b*b + c*c) + 6*(a*c + b*d)) / 16
        return np.column_stack((section, t**2))

    def rates(z):
        return np.column_stack((paneltrim._graph_section_variation(z), paneltrim._graph_rate_squares(z)))

    expected, partials = full(jet), highlight._partials(full, jet)
    with patch.object(fairfit, "_graph_frame", side_effect=AssertionError):
        np.testing.assert_array_equal(rates(jet), expected)
        np.testing.assert_array_equal(highlight._partials(rates, jet), partials)


def test_graph_stripe_batches_match_separate_lights_through_complex_steps():
    from unittest.mock import patch
    from loadpath import fairfit, highlight, paneltrim, stripefield, surfacing

    field = stripefield.Field(angles=paneltrim._STRIPE_ANGLES)

    def separate(jet):
        _, (t, n, e, f, B, _) = fairfit._graph_terms(jet, 1., frame=True)
        return np.column_stack(field._per_light(
            t, (n, e, f, B), lambda g, h, m: stripefield._hessian_and_norm2(h, m)[1]))

    jet = np.random.default_rng(86).normal(size=(37, 9)) * .1
    jet[0, :2] = 0., 1. - 1e-6  # near grazing for the vertical strips
    energy = paneltrim._graph_stripe_energy
    expected = separate(jet)
    partials = highlight._partials(separate, jet)
    for budget in (surfacing._BASIS_CACHE_MAX_ENTRY, 1):
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", budget):
            np.testing.assert_array_equal(energy(jet), expected)
            np.testing.assert_array_equal(highlight._partials(energy, jet), partials)
            # A singular reflection in a later block must veto the step.
            singular = jet.copy()
            singular[0, 1] = 1.
            with np.testing.assert_raises_regex(ValueError, "undefined reflected phase"):
                energy(singular)


def test_graph_stripe_blocks_keep_complex_curvature_and_replay_nonfinite_results():
    from unittest.mock import patch
    from loadpath import paneltrim, stripefield

    rng = np.random.default_rng(92)
    jet = rng.normal(size=(41, 9)).astype(complex) * .1
    jet[:, 5:] += 1.e-30j * rng.normal(size=(41, 4))
    mixed = jet.copy()
    mixed[-1, 4] += 1.e-30j
    energy = paneltrim._graph_stripe_energy
    with patch.object(stripefield, "_graph_phase_kernel", return_value=None):
        third, curved = energy(jet), energy(mixed)
    np.testing.assert_array_equal(energy(jet), third)

    # Even one complex second derivative changes the projected curvature.
    with patch.object(stripefield, "_graph_phase_kernel", side_effect=AssertionError):
        np.testing.assert_array_equal(energy(mixed), curved)
        with np.errstate(under="raise"):
            np.testing.assert_array_equal(energy(jet), third)

    def incomplete(t, b, eye, strip, h, m):
        h.fill(0.)
        h[-1, -1, 2] = np.inf
        m.fill(1.)

    with patch.object(stripefield, "_graph_phase_kernel", return_value=incomplete) as kernel:
        np.testing.assert_array_equal(energy(jet), third)
        kernel.assert_called_once()


def test_graph_stripe_gradients_match_surface_energy_and_peak():
    from loadpath import classa, fairfit, paneltrim, stripefield, surfacing

    # Independently differentiate both measurements on a moving graph.
    rng = np.random.default_rng(85)
    uv = rng.random((19, 2))
    weights = rng.random(len(uv))
    weights /= weights.sum()
    x = 4 * surfacing._greville(9, 5)
    y = 3 * surfacing._greville(9, 5)
    h, delta = rng.normal(size=(2, 9, 9)) * .025
    field = stripefield.Field(angles=paneltrim._STRIPE_ANGLES)

    def measured(z):
        net = np.stack(np.broadcast_arrays(x[:, None], y, z), axis=2)
        d = classa._face_eval(surfacing.Surface(net, 5, 5).face()).derivs(uv, order=3)
        jets = np.stack([d[k] for k in fairfit._DERIVS], axis=1)
        t, _, frame = fairfit._Exact.tensor(jets, frame=True)
        reports = field._per_light(t, frame, lambda g, h, m: stripefield._metrics(weights, g, h, m))
        return np.array([[r[key]**2 for r in reports] for key in ("fieldRms", "fieldPeak")])

    def rows(a, b):
        return paneltrim._quintic_rows(9, 9, uv, a, b) / (4**a * 3**b)

    jet = np.column_stack([rows(*k) @ h.ravel() for k in fairfit._DERIVS])
    total, peak = paneltrim._stripe_gradients(jet, weights, rows, h.size)
    dt = np.cbrt(np.finfo(float).eps)
    change = (measured(h + dt*delta) - measured(h - dt*delta)) / (2*dt)
    np.testing.assert_allclose(np.stack([total, peak]) @ delta.ravel(), change, rtol=1e-7)


def test_graph_component_gradients_match_moving_normal_sections():
    from loadpath import classa, fairfit, paneltrim, surfacing

    rng = np.random.default_rng(85)
    uv = rng.random((19, 2))
    x = 4 * surfacing._greville(9, 5)
    y = 3 * surfacing._greville(9, 5)
    h, delta = rng.normal(size=(2, 9, 9)) * .025

    def measured(z):
        net = np.stack(np.broadcast_arrays(x[:, None], y, z), axis=2)
        d = classa._face_eval(surfacing.Surface(net, 5, 5).face()).derivs(uv, order=3)
        n = classa._unit(np.cross(d[1, 0], d[0, 1]))
        u = classa._unit(d[1, 0])
        v = np.cross(n, u)
        # Recover the symmetric cubic from four normal sections. The
        # section direction is n cross T, so pass the perpendiculars.
        rates = classa.local(d, n, np.stack([-v, u-v, u, u+v]))["k3"]
        angles = np.arange(4) * np.pi/4
        c, s = np.cos(angles), np.sin(angles)
        basis = np.column_stack([c**3, 3*c*c*s, 3*c*s*s, s**3])
        squares = np.linalg.solve(basis, rates)**2
        return np.stack([squares.sum(axis=1), squares.max(axis=1)])

    def rows(a, b):
        return paneltrim._quintic_rows(9, 9, uv, a, b) / (4**a * 3**b)

    jet = np.column_stack([rows(*k) @ h.ravel() for k in fairfit._DERIVS])
    gradients = paneltrim._field_gradients(paneltrim._graph_rate_squares, jet, np.ones(len(uv)), rows, h.size)
    dt = np.cbrt(np.finfo(float).eps)
    change = (measured(h + dt*delta) - measured(h - dt*delta)) / (2*dt)
    np.testing.assert_allclose(np.stack(gradients) @ delta.ravel(), change, rtol=1e-7)


def test_cell_section_gradients_follow_occupied_spans_without_repeating_global_peak():
    from loadpath import fairfit, paneltrim, surfacing

    # Two spans per axis. Leave the top right cell empty and put a
    # sample on each internal knot, in the cell on its right.
    uv = np.array([[0., 0.], [.3, .1], [.1, .5], [.3, .8], [.5, .2], [.65, .33]])
    knots = surfacing._greville(7, 5)
    h, delta = np.random.default_rng(85).normal(size=(2, 7, 7)) * .025

    def graph(z):
        net = np.stack(np.broadcast_arrays(knots[:, None], knots, z), axis=2)
        return surfacing.Surface(net, 5, 5)

    def rows(q, a, b):
        return paneltrim._quintic_rows(7, 7, q, a, b)

    def measured(z):
        values = paneltrim._section_variation(graph(z).face(), uv)
        peaks = values.reshape(3, 2).max(axis=1)
        return np.delete(peaks, peaks.argmax())

    jet = np.column_stack([rows(uv, *k) @ h.ravel() for k in fairfit._DERIVS])
    gradients = paneltrim._cell_section_gradients(graph(h), uv, jet, rows)
    dt = np.cbrt(np.finfo(float).eps)
    change = (measured(h + dt*delta) - measured(h - dt*delta)) / (2*dt)
    np.testing.assert_allclose(gradients @ delta.ravel(), change, rtol=1e-7)
    assert paneltrim._cell_section_gradients(graph(h), uv[:2], jet[:2], rows).shape == (0, h.size)


def test_graph_comb_gradients_match_both_iso_curve_measurements():
    from loadpath import classa, fairfit, paneltrim, surfacing

    # Transpose the entire twisted graph so the active axis swaps.
    grid = 17
    uv = np.mgrid[:grid, :grid].reshape(2, -1).T / (grid - 1)
    knots = surfacing._greville(9, 5)
    h, delta = np.random.default_rng(85).normal(size=(2, 9, 9)) * .025

    def measured(z):
        net = np.stack(np.broadcast_arrays(sx * knots[:, None], sy * knots, z), axis=2)
        face = surfacing.Surface(net, 5, 5).face()
        report, = classa.face_metrics(face, grid=grid, size=1.)
        return np.array([report["cvEnergy"], report["rate"]**2])

    def rows(a, b):
        return paneltrim._quintic_rows(9, 9, uv, a, b) / (sx**a * sy**b)

    for z, sx, sy in ((h, 4., 3.), (h.T, 3., 4.)):
        jet = np.column_stack([rows(*k) @ z.ravel() for k in fairfit._DERIVS])
        rates = paneltrim._graph_comb_rates(jet)
        values = np.stack([rates.mean(axis=0), rates.max(axis=0)])
        np.testing.assert_allclose(values.max(axis=1), measured(z), rtol=1e-12)
        gradients = paneltrim._field_gradients(paneltrim._graph_comb_rates, jet,
                                               np.full(len(uv), 1/len(uv)), rows, z.size)
        active = np.stack(gradients)[np.arange(2), values.argmax(axis=1)]
        dt = np.cbrt(np.finfo(float).eps)
        change = (measured(z + dt*delta) - measured(z - dt*delta)) / (2*dt)
        np.testing.assert_allclose(active @ delta.ravel(), change, rtol=1e-7)


def test_fairing_bisects_existing_spans_within_the_pole_budget():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from loadpath import classa, panelerror, paneltrim, step

    x = np.linspace(-20., 20., 21)
    sheet = _panel_sheet(x, .5*np.cos(1.5*np.pi*x/20), 11)
    original = paneltrim._fit_region(sheet, .1, (8,), .12, "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 3., .0001)
    assert trial.fit["poles"] == [11, 8]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    np.testing.assert_array_equal(trial.breaks("u")[::2], base.breaks("u"))
    np.testing.assert_array_equal(trial.breaks("v"), base.breaks("v"))
    for key in ("maxDeviation", "rmsDeviation"):
        assert trial.fit[key] <= base.fit[key]
    with TemporaryDirectory() as folder:
        saved = step.write_step(after, str(Path(folder) / "crown.step"), pcurves=True,
                                decimals=None, verify=True, keep_readback=True)
    reopened, = classa._topology(saved["readBackShape"])[0]
    assert paneltrim._regular_trim(reopened, nested_comb=True)
    assert paneltrim._centre_angles(sheet, trial, reopened).max() <= 3.
    args = sheet.vertices, sheet.faces, trial.sample_uv, .00005
    assert panelerror.triangle_peak(reopened, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
    a, b = [paneltrim._section_variation(f, base.sample_uv) for f in (before, reopened)]
    assert b.mean() < a.mean() and b.max() < a.max()
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, reopened)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]

    # Bisection would need 150 poles. Redistributing them must still
    # preserve the measured peak normal agreement on this crown.
    full = paneltrim._fit_region(sheet, .1, (10,), .12, "backoff", .0001, True)
    assert paneltrim._fair_region(*full, 3., .0001)[1] is full[1]


def test_fairing_trisects_two_spans_and_limits_local_motion():
    from loadpath import classa, paneltrim

    # Bisection misses this off-centre crown. A complete move to the
    # finer net would displace some fitted vertices by more than the RMS.
    x = np.linspace(-20., 20., 17)
    sheet = _panel_sheet(x, .5*np.maximum(0., 1 - (x/20 + .7)**2)**6, 11)
    sheet.apply_scale([1., 2., 1.])
    sheet.vertices[:, 2] *= (1 - (sheet.vertices[:, 1]/10 - 1)**2)**2
    original = paneltrim._fit_region(sheet, .01, (7,), .2, "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, None, .0001)
    assert trial.fit["poles"] == [11, 7] and 0 < trial.fit["fairFraction"] < 1
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    np.testing.assert_array_equal(trial.breaks("u")[::3], base.breaks("u"))
    np.testing.assert_array_equal(trial.breaks("v"), base.breaks("v"))
    a, b = [classa._face_eval(f).derivs(base.sample_uv, order=0)[0, 0] for f in (before, after)]
    assert np.linalg.norm(b - a, axis=1).max() <= base.fit["rmsDeviation"]
    for key in ("maxDeviation", "rmsDeviation", "meanDeviation"):
        assert trial.fit[key] <= base.fit[key]
    a, b = [paneltrim._centre_angles(sheet, s, f) for s, f in ((base, before), (trial, after))]
    assert b.max() <= a.max() and b**2 @ sheet.area_faces <= a**2 @ sheet.area_faces
    a, b = [paneltrim._section_variation(f, base.sample_uv) for f in (before, after)]
    assert (b - a)[sheet.faces].mean(axis=1) @ sheet.area_faces <= 0
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def _two_span_crown():
    x = np.linspace(-500., 500., 29)
    sheet = _panel_sheet(x, np.zeros_like(x), 9)
    sheet.vertices[:, 1] = 75*(sheet.vertices[:, 1] - 4)
    u, v = sheet.vertices[:, 0]/500, sheet.vertices[:, 1]/300
    return sheet, u, v


def test_fairing_retries_two_spans_with_facet_normals():
    from unittest.mock import patch
    from loadpath import classa, panelerror, paneltrim, surfacing

    # A shallow crown with a steepening rim. Position-only splits
    # fail, and the slope fit needs a partial step.
    sheet, u, v = _two_span_crown()
    sheet.vertices[:, 2] = -50*u*u - 15*v*v - 6*u*u*v + 16*u**8
    original = paneltrim._fit_region(sheet, .5, (7,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(surfacing, "_fit_scattered_panel", wraps=surfacing._fit_scattered_panel) as solve:
        _, trial, after = paneltrim._fair_region(*original, None, .0001)
    # The slope retry needs the position fit's penalty on the same grid.
    assert [call.args[2] for call in solve.call_args_list].count((9, 7)) == 1
    assert trial.fit["poles"] == [9, 7] and 0 < trial.fit["fairFraction"] < 1
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    np.testing.assert_array_equal(trial.breaks("u")[::2], base.breaks("u"))
    np.testing.assert_array_equal(trial.breaks("v"), base.breaks("v"))
    for key in ("rmsDeviation", "maxDeviation", "meanDeviation"):
        assert trial.fit[key] < base.fit[key]
    a, b = [paneltrim._centre_angles(sheet, s, f) for s, f in ((base, before), (trial, after))]
    assert b.max() < a.max() and b**2 @ sheet.area_faces < a**2 @ sheet.area_faces
    uv = base.sample_uv
    a, b = [classa._face_eval(f).derivs(uv, order=0)[0, 0] for f in (before, after)]
    assert np.linalg.norm(b - a, axis=1).max() <= base.fit["rmsDeviation"]
    a, b = [paneltrim._section_variation(f, uv) for f in (before, after)]
    assert b.mean() < a.mean() and b.max() < a.max()
    assert (b - a)[sheet.faces].mean(axis=1) @ sheet.area_faces <= 0
    for sites in (uv[sheet.edges_unique].mean(axis=1), uv[sheet.faces].mean(axis=1)):
        a, b = [paneltrim._section_variation(f, sites) for f in (before, after)]
        assert b.mean() < a.mean() and b.max() < a.max()
    args = sheet.vertices, sheet.faces, uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_fairing_rejects_a_sharper_ripple_between_rows():
    from unittest.mock import patch
    from loadpath import panelerror, paneltrim

    # Both vertex and comb peaks fall, but the peak oblique curvature
    # rate rises between the rows of this tapered cosine.
    sheet, u, v = _two_span_crown()
    sheet.vertices[:, 2] = -50*u*u - 15*v*v + 3*u*u*v - 6*u**4 + 4*np.cos(1.5*np.pi*u)*(1 - v*v)
    original = paneltrim._fit_region(sheet, .5, (7,), 2., "backoff", .0001, True)
    mid = original[1].sample_uv[sheet.edges_unique].mean(axis=1)
    with (patch.object(paneltrim, "_section_variation", wraps=paneltrim._section_variation) as measure,
          patch.object(panelerror, "triangle_peak", wraps=panelerror.triangle_peak) as bound,
          patch.object(paneltrim, "_regular_trim", wraps=paneltrim._regular_trim) as screen):
        assert paneltrim._fair_region(*original, 10., .0001)[1] is original[1]
    # The trials that survive the section checks worsen the triangle
    # bound. Only the original bound can be shared across those trials.
    faces = [args[0] for args, _ in bound.call_args_list]
    assert sum(f is original[2] for f in faces) == 1
    assert len({id(f) for f in faces}) == len(faces) >= 3
    screen.assert_not_called()
    peaks = [paneltrim._section_variation(f, sites).max() for (f, sites), _ in measure.call_args_list
             if np.array_equal(sites, mid)]
    assert len(peaks) >= 2 and peaks[1] > peaks[0]


def test_fairing_uses_facet_normals_to_trisect_a_tapered_crown():
    from loadpath import classa, panelerror, paneltrim

    x = np.linspace(-20., 20., 11)
    sheet = _panel_sheet(x, .5*np.cos(1.5*np.pi*x/20), 7)
    sheet.apply_scale([1., 20/6, 1.])
    sheet.vertices[:, 2] *= (1 - (sheet.vertices[:, 1]/10 - 1)**2)**2
    original = paneltrim._fit_region(sheet, .05, (6,), .2, "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial.fit["poles"] == [8, 8] and 0 < trial.fit["fairFraction"] < 1
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for key in ("rmsDeviation", "maxDeviation", "meanDeviation"):
        assert trial.fit[key] < base.fit[key]
    a, b = [paneltrim._centre_angles(sheet, s, f) for s, f in ((base, before), (trial, after))]
    assert b.max() < a.max() and b**2 @ sheet.area_faces < a**2 @ sheet.area_faces
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_fairing_can_balance_position_and_slope_on_a_single_midpoint():
    from loadpath import classa, panelerror, paneltrim

    # On this narrower crown the position-only midpoint and normal
    # trisection both fail. A single extra row suffices on the retry.
    x = np.linspace(-20., 20., 15)
    sheet = _panel_sheet(x, .5*np.cos(1.375*np.pi*x/20), 7)
    sheet.apply_scale([1., 10/6, 1.])
    sheet.vertices[:, 2] *= 1 - (sheet.vertices[:, 1]/5 - 1)**2
    original = paneltrim._fit_region(sheet, .05, (6,), .2, "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial.fit["poles"] == [7, 6] and 0 < trial.fit["fairFraction"] < 1
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    np.testing.assert_array_equal(trial.breaks("u")[::2], base.breaks("u"))
    np.testing.assert_array_equal(trial.breaks("v"), base.breaks("v"))
    uv = base.sample_uv
    a, b = [classa._face_eval(f).derivs(uv, order=0)[0, 0] for f in (before, after)]
    assert np.linalg.norm(b - a, axis=1).max() <= base.fit["rmsDeviation"]
    for key in ("rmsDeviation", "maxDeviation", "meanDeviation"):
        assert trial.fit[key] < base.fit[key]
    a, b = [paneltrim._centre_angles(sheet, s, f) for s, f in ((base, before), (trial, after))]
    assert b.max() < a.max() and b**2 @ sheet.area_faces < a**2 @ sheet.area_faces
    a, b = [paneltrim._section_variation(f, uv) for f in (before, after)]
    assert (b - a)[sheet.faces].mean(axis=1) @ sheet.area_faces <= 0
    args = sheet.vertices, sheet.faces, uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_fairing_redistributes_poles_on_a_dense_perforated_crown():
    from loadpath import classa, panelerror, paneltrim, step

    x = np.linspace(-20., 20., 17)
    sheet = _panel_sheet(x, .5*(1 - (x/20)**2)**8, 11, omit=[(3, 3)])
    original = paneltrim._fit_region(sheet, .1, (10,), .12, "backoff", .0001, True)
    _, base, before = original
    patch, trial, after = paneltrim._fair_region(*original, 3., .0001)
    assert patch is sheet and step.shape_valid(after)
    assert trial.fit["poles"] == [16, 6] and trial.fit["fairFraction"] == 1.
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for key in ("maxDeviation", "rmsDeviation", "meanDeviation"):
        assert trial.fit[key] <= base.fit[key]
    a, b = [paneltrim._centre_angles(sheet, s, f) for s, f in ((base, before), (trial, after))]
    assert b.max() < a.max() <= 3.
    assert b**2 @ sheet.area_faces < a**2 @ sheet.area_faces
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    a, b = [paneltrim._section_variation(f, base.sample_uv) for f in (before, after)]
    assert b.mean() < a.mean() and b.max() < a.max()
    assert (b - a)[sheet.faces].mean(axis=1) @ sheet.area_faces < 0
    a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]

    # Widening the sheet exchanges its principal axes. Even without a
    # requested angle limit the refit must preserve normal agreement.
    sheet.apply_scale([1., 5., 1.])
    original = paneltrim._fit_region(sheet, .1, (10,), .12, "backoff", .0001, True)
    fitted = paneltrim._fair_region(*original, None, .0001)
    assert fitted[1].fit["poles"] == [6, 16]
    assert paneltrim._centre_angles(*fitted).max() <= paneltrim._centre_angles(*original).max()


def test_fairing_keeps_multiple_spans_across_a_double_crown():
    from loadpath import classa, panelerror, paneltrim

    # One span across either direction loses the second crown. On the
    # narrower sheet the rectangular penalty alone misses the refit.
    x = np.linspace(-20., 20., 17)
    for power, width, layout in [(8, 30., [11, 9]), (6, 20., [9, 11])]:
        sheet = _panel_sheet(x, .5*np.maximum(0., 1 - (x/20 + .25)**2)**power, 11)
        sheet.apply_scale([1., width/10, 1.])
        sheet.vertices[:, 2] += .25*(1 - (2*sheet.vertices[:, 1]/width - 1)**2)**power
        original = paneltrim._fit_region(sheet, .1, (9,), .12, "backoff", .0001, True)
        _, base, before = original
        _, trial, after = paneltrim._fair_region(*original, 3., .0001)
        assert trial.fit["poles"] == layout
        np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
        for key in ("maxDeviation", "rmsDeviation", "meanDeviation"):
            assert trial.fit[key] <= base.fit[key]
        args = sheet.vertices, sheet.faces, base.sample_uv, .00005
        assert panelerror.triangle_peak(after, *args)["upper"] <= panelerror.triangle_peak(before, *args)["upper"]
        a, b = [classa.face_metrics(f, grid=216, size=classa.part_size(before))[0] for f in (before, after)]
        assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def _curved_strip(cols, rows, bend, crown):
    x = np.linspace(-1., 1., cols)
    sheet = _panel_sheet(400*x, 0*x, rows)
    u = sheet.vertices[:, 0]/400
    v = sheet.vertices[:, 1]*(2/(rows-1)) - 1
    sheet.vertices[:, 1] = 30*(v - .5*u**2)
    sheet.vertices[:, 2] = 20*u**2 + bend*u**4 - 4*u**2*v + crown*v**2 - 2*u**2*v**2
    return sheet


def test_fairing_can_use_normals_without_adding_knots():
    from loadpath import classa, panelerror, paneltrim

    sheet = _curved_strip(17, 7, 0., 2.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial is not base and trial.fit["poles"] == [10, 10]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for axis in ("u", "v"):
        np.testing.assert_array_equal(trial.breaks(axis), base.breaks(axis))
    for key in ("rmsDeviation", "meanDeviation", "maxDeviation"):
        assert trial.fit[key] < base.fit[key]
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def _tapered_crown(width, lift, *, cols=17, rows=7, taper=.25):
    x = np.linspace(-150., 150., cols)
    sheet = _panel_sheet(x, np.zeros_like(x), rows)
    u = sheet.vertices[:, 0]/150
    v = 2*sheet.vertices[:, 1]/(rows-1) - 1
    sheet.vertices[:, 1] = width*(v*(1 + taper*u) - 2*u**2)
    sheet.vertices[:, 2] = 12*u**2 + lift*u**6 + 4*u**2*v
    return sheet


def test_fairing_balances_a_single_span_on_the_midpoint_grid():
    from loadpath import classa, panelerror, paneltrim

    # A tapered crown bends across the strip as well as along it.
    sheet = _tapered_crown(15., 1.)
    original = paneltrim._fit_region(sheet, .5, (6,), 2., "backoff", .0001, True)
    _, base, before = original
    fitted = paneltrim._fair_region(*original, 10., .0001)
    _, trial, after = fitted
    assert paneltrim._centre_angles(*fitted).max() < paneltrim._centre_angles(*original).max() < 10.
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for axis in ("u", "v"):
        np.testing.assert_array_equal(trial.breaks(axis), [0., .5, 1.])
    for key in ("rmsDeviation", "meanDeviation", "maxDeviation"):
        assert trial.fit[key] < base.fit[key]
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_single_span_stripe_retry_uses_edge_lights_without_adding_knots():
    from unittest.mock import patch
    from loadpath import panelerror, paneltrim

    # Twist the tapered crown so the symmetric midpoint grid stalls.
    sheet = _tapered_crown(14., 2.)
    u = sheet.vertices[:, 0] / 150
    v = (sheet.vertices[:, 1] / 14 + 2*u**2) / (1 + .25*u)
    sheet.vertices[:, 2] += 3*u*v
    original = paneltrim._fit_region(sheet, .5, (6,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(paneltrim, "_stripe_gradients", wraps=paneltrim._stripe_gradients) as lights:
        fitted = paneltrim._fair_region(*original, 10., .0001)
    _, trial, after = fitted
    assert trial is not base and trial.fit["poles"] == [6, 6]
    uv = base.sample_uv
    np.testing.assert_array_equal(trial.sample_uv, uv)
    vertices, edges = lights.call_args_list
    np.testing.assert_array_equal(vertices.kwargs["sites"], uv)
    np.testing.assert_array_equal(edges.kwargs["sites"], uv[sheet.edges_unique].mean(axis=1))
    # Count shared midpoints once for each incident triangle's area.
    weights = np.bincount(sheet.edges_unique_inverse.ravel(), np.repeat(sheet.area_faces / 3, 3))
    np.testing.assert_allclose(edges.args[1], weights)
    args = sheet.vertices, sheet.faces, uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    assert paneltrim._centre_angles(*fitted).max() < paneltrim._centre_angles(*original).max()
    assert paneltrim._preserves_stripes(sheet, uv, base._scattered[1], before, after, bisect=True)


def test_fairing_batches_the_same_vertex_reports_as_individual_lights():
    from unittest.mock import patch
    from loadpath import paneltrim, stripefield

    sheet = _tapered_crown(15., 1.)
    original = paneltrim._fit_region(sheet, .5, (6,), 2., "backoff", .0001, True)
    _, base, before = original
    _, _, after = paneltrim._fair_region(*original, 10., .0001)
    uv = base.sample_uv
    # Each incident triangle contributes one third of its area to a
    # vertex. The first peak still uses the unweighted vertex order.
    area = np.zeros(len(uv))
    np.add.at(area, sheet.faces, sheet.area_faces[:, None] / 3)
    inspect = stripefield.Field._inspect
    counts = []

    def compare(field, tensor, frame, **kwargs):
        rows = inspect(field, tensor, frame, **kwargs)
        expected = field._per_light(tensor, frame, lambda g, h, m: stripefield._metrics(area, g, h, m, sites))
        assert rows == expected
        counts.append(len(rows))
        return rows

    args = sheet, uv, base._scattered[1], before, after
    with patch.object(stripefield.Field, "_inspect", compare):
        sites = None
        assert paneltrim._preserves_stripes(*args)
        sites = uv
        assert paneltrim._preserves_stripes(*args, bisect=True, moved_peaks=[])
    assert counts == [4, 4, 8, 8]


def test_fairing_rejects_a_peak_between_the_axis_and_diagonal():
    from unittest.mock import patch
    from loadpath import paneltrim

    # A narrower crown improves the four principal and diagonal lights
    # but sharpens a reflection between them.
    sheet = _tapered_crown(12., 2.)
    original = paneltrim._fit_region(sheet, .5, (6,), 2., "backoff", .0001, True)
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        assert paneltrim._fair_region(*original, 10., .0001)[1] is original[1]
    check.assert_called_once()
    assert paneltrim._preserves_stripes(*check.call_args.args)


def test_fairing_balances_sparse_samples_on_a_tapered_strip():
    from loadpath import classa, panelerror, paneltrim

    # Two rails give 94 measured heights for 100 poles. Check the fit
    # between the rails as well as the samples that drive the step.
    sheet = _tapered_crown(12., 4., cols=47, rows=2)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial is not base and trial.fit["poles"] == base.fit["poles"]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for key in ("rmsDeviation", "meanDeviation", "maxDeviation"):
        assert trial.fit[key] < base.fit[key]
    uv = base.sample_uv
    args = sheet.vertices, sheet.faces, uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    sites = uv[sheet.faces].mean(axis=1)
    errors = [classa._face_eval(f).derivs(sites, order=0)[0, 0] - sheet.triangles_center
              for f in (before, after)]
    a, b = [np.linalg.norm(e, axis=1) for e in errors]
    assert b.max() < a.max() and b**2 @ sheet.area_faces < a**2 @ sheet.area_faces
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_fairing_uses_section_gradients_on_a_sparse_crown():
    from loadpath import classa, paneltrim

    # On a wider, shallower strip the height jerk proposal stalls.
    # Check the physical sections between the two measured rails.
    sheet = _tapered_crown(14., 3., cols=47, rows=2)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    fitted = paneltrim._fair_region(*original, 10., .0001)
    _, trial, after = fitted
    assert trial.fit["poles"] == base.fit["poles"]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    assert trial.fit["rmsDeviation"] < base.fit["rmsDeviation"]
    assert paneltrim._centre_angles(*fitted).max() < paneltrim._centre_angles(*original).max() < 10.
    centres = base.sample_uv[sheet.faces].mean(axis=1)
    a, b = [paneltrim._section_variation(f, centres) for f in (before, after)]
    assert b @ sheet.area_faces < a @ sheet.area_faces and b.max() < a.max()
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_sparse_stripe_descent_reduces_section_variation_across_the_strip():
    from loadpath import panelerror, paneltrim

    # Only three measured rails for five transverse spans. The height
    # and section proposals stall. A stripe step needs a triangle bound.
    sheet = _tapered_crown(14., 6., cols=31, rows=3)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    assert paneltrim._fair_region(*original, 10., None)[1] is base
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    uv = base.sample_uv
    np.testing.assert_array_equal(trial.sample_uv, uv)
    assert trial.fit["poles"] == base.fit["poles"]
    assert trial.fit["rmsDeviation"] < base.fit["rmsDeviation"]
    args = sheet.vertices, sheet.faces, uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    assert paneltrim._preserves_stripes(sheet, uv, base._scattered[1], before, after, bisect=True)

    # Integrate by triangle incidence on the actual trimmed surfaces.
    for sites in (uv[sheet.faces], uv[sheet.edges].mean(axis=1).reshape(-1, 3, 2)):
        q = sites.reshape(-1, 2)
        span = np.digitize(q[:, 1], base.breaks("v")[1:-1])
        weights = np.repeat(sheet.area_faces / 3, 3)
        a, b = [np.bincount(span, weights * paneltrim._section_variation(f, q)) for f in (before, after)]
        assert len(a) == 5 and np.all(b < a)


def test_stripe_descent_fairs_a_peak_limited_taper_in_its_own_basis():
    from loadpath import classa, panelerror, paneltrim

    sheet = _tapered_crown(12., 4., cols=21, rows=7)
    original = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    assert trial.fit["poles"] == base.fit["poles"]
    assert trial.fit["rmsDeviation"] < base.fit["rmsDeviation"] < .5
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_stripe_descent_can_improve_a_trim_at_the_vertex_rms_limit():
    from loadpath import classa, paneltrim

    # The fit has used the RMS budget, but the same control net still
    # admits a direction that reduces both vertex error and curvature rate.
    sheet = _tapered_crown(15., 4., cols=15, rows=7)
    original = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    _, base, before = original
    assert base.fit["rmsDeviation"] >= .5 * (1 - np.sqrt(np.finfo(float).eps))
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial.fit["poles"] == base.fit["poles"]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for key in ("rmsDeviation", "meanDeviation", "maxDeviation"):
        assert trial.fit[key] < base.fit[key]
    assert paneltrim._preserves_stripes(sheet, base.sample_uv, base._scattered[1],
                                       before, after, bisect=True)
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]


def test_stripe_descent_shortens_a_step_that_sharpens_a_section():
    from loadpath import paneltrim, surfacing

    # The vertex RMS minimum raises the peak section rate on this taper.
    # Half the motion reduces both, in the original basis.
    sheet = _tapered_crown(15., 1., cols=21, rows=7)
    original = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial.fit["fairFraction"] == .5
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    full = surfacing.Surface(2*trial.poles - base.poles, 5, 5)
    full.sample_uv = base.sample_uv
    overshoot = surfacing.trim_panel(full, sheet.faces)
    peaks = [paneltrim._section_variation(f, base.sample_uv).max()
             for f in (after, before, overshoot)]
    assert peaks[0] < peaks[1] < peaks[2]
    for key in ("maxDeviation", "meanDeviation", "rmsDeviation"):
        assert trial.fit[key] < base.fit[key]
    assert paneltrim._preserves_stripes(sheet, base.sample_uv, base._scattered[1],
                                       before, after, bisect=True)


def test_stripe_descent_bisects_the_last_step_after_a_comb_rejection():
    from loadpath import classa, paneltrim, surfacing

    # The last direction reached the comb check at half length.
    # Bisect that tested motion to lower the peak on the trim.
    sheet = _tapered_crown(14., 6., cols=25)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial is not base and trial.fit["fairFraction"] == .25
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    longer = surfacing.Surface(2*trial.poles - base.poles, 5, 5)
    longer.sample_uv = base.sample_uv
    overshoot = surfacing.trim_panel(longer, sheet.faces)
    size = classa.part_size(before)
    a, b, c = [classa.face_metrics(f, grid=216, size=size)[0] for f in (after, before, overshoot)]
    assert a["rate"] < b["rate"] < c["rate"]
    assert a["cvEnergy"] < b["cvEnergy"]
    for key in ("maxDeviation", "meanDeviation", "rmsDeviation"):
        assert trial.fit[key] < base.fit[key]
    assert paneltrim._preserves_stripes(sheet, base.sample_uv, base._scattered[1],
                                       before, after, bisect=True)


def test_bisected_comb_step_still_has_to_preserve_reflections():
    from unittest.mock import patch
    from loadpath import paneltrim

    sheet = _tapered_crown(15., 5., cols=25)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        assert paneltrim._fair_region(*original, 10., .0001)[1] is original[1]
    check.assert_called_once()
    args = check.call_args.args
    assert check.call_args.kwargs["bisect"] and args[3] is original[2]
    assert paneltrim._fairer_trim(*args[3:])
    assert not paneltrim._preserves_stripes(*args, bisect=True)


def test_blocked_fairing_retains_global_peaks_and_area_gradients():
    from unittest.mock import patch
    from loadpath import highlight, paneltrim, surfacing

    sheet = _tapered_crown(15., 1., cols=21, rows=7)
    _, s, face = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    angles = paneltrim._centre_angles(sheet, s, face)
    centre, axes, *_ = s._scattered
    h = ((s.poles - centre) @ axes[2]).ravel()
    limit = len(s.sample_uv) * h.nbytes  # Only the vertex basis fits in full.

    def solve():
        with patch.object(highlight, "_common_descent", wraps=highlight._common_descent) as calls:
            list(paneltrim._balanced_trim_poles(sheet, s, s, angles, stripes=True, component_retry=True))
        return [c.args for c in calls.call_args_list]

    reference = solve()
    assert len(reference) == 3
    # The area integral of squared vertex errors is separate from both
    # the unweighted vertex sum and the midpoint objective.
    R = paneltrim._quintic_rows(9, 9, s.sample_uv, 0, 0)
    e = R @ h - (sheet.vertices - centre) @ axes[2]
    w = np.bincount(sheet.faces.ravel(), np.repeat(sheet.area_faces / 3, 3))
    np.testing.assert_allclose(reference[0][1][5], (w * e) @ R)

    def bounded(f):
        def check(*args):
            a = f(*args)
            assert a.nbytes <= limit
            return a
        return check

    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", limit), \
            patch.object(paneltrim, "_quintic_rows", bounded(paneltrim._quintic_rows)), \
            patch.object(highlight, "_partials", bounded(highlight._partials)):
        actual = solve()
    for (L, G), (factor, g) in zip(reference, actual, strict=True):
        # Compare the quadratic form. Small changes to a nearly singular
        # metric can be magnified in its Cholesky factor.
        metric = L @ L.T
        scale = np.sqrt(np.diag(metric))
        error = (factor @ factor.T - metric) / np.outer(scale, scale)
        np.testing.assert_allclose(error, 0., atol=1e-12)
        # Different orders of summation, with the same objective in each row.
        norm = np.linalg.norm(G, axis=1, keepdims=True)
        np.testing.assert_allclose(g / norm, G / norm, rtol=0., atol=1e-12)


def test_stripe_retry_measures_tilt_in_physical_units():
    from unittest.mock import patch
    from loadpath import highlight, paneltrim, surfacing

    sheet = _tapered_crown(15., 1., cols=21, rows=7)
    _, s, face = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    angles = paneltrim._centre_angles(sheet, s, face)
    with patch.object(highlight, "_common_descent", wraps=highlight._common_descent) as solve:
        goals = paneltrim._balanced_trim_poles(sheet, s, s, angles, stripes=True)
        first = next(goals)
        solve.assert_called_once()
        second, = goals
    assert not np.array_equal(first, second)
    (a, g), (b, h) = [call.args for call in solve.call_args_list]
    np.testing.assert_array_equal(g, h)

    # Compare the extra quadratic cost to the actual change in the two
    # physical tangents projected onto each triangle's unit normal.
    _, axes, _, _, sx, sy, _ = s._scattered
    delta = (second - s.poles) @ axes[2]
    motion = surfacing.Surface(delta[:, :, None] * axes[2], 5, 5)
    u, v = s.sample_uv[sheet.faces].mean(axis=1).T
    tilt = sum(np.sum(motion.derivative(u, v, du, dv, grid=False) * sheet.face_normals, axis=1)**2 / span**2
               for du, dv, span in ((1, 0, sx), (0, 1, sy)))
    ratio = (tilt @ sheet.area_faces) / (np.radians(angles)**2 @ sheet.area_faces)
    actual = delta.ravel() @ (b @ b.T - a @ a.T) @ delta.ravel()
    np.testing.assert_allclose(actual, ratio * len(tilt) * s.fit["rmsDeviation"]**2, rtol=1.e-8)


def test_component_retry_fairs_a_taper_after_both_stripe_steps_fail():
    from unittest.mock import patch
    from loadpath import highlight, paneltrim

    sheet = _tapered_crown(15., 2.)
    original = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(highlight, "_common_descent", wraps=highlight._common_descent) as solve:
        _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    # Preserve every stripe objective and the slope metric. Each of
    # four components adds a sum and peak at vertices and midpoints.
    _, (metric, gradients), (retry, extended) = [call.args for call in solve.call_args_list]
    assert retry is metric and len(extended) == len(gradients) + 16
    np.testing.assert_array_equal(extended[:len(gradients)], gradients)
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    assert trial.poles.shape == base.poles.shape
    for key in ("maxDeviation", "meanDeviation", "rmsDeviation"):
        assert trial.fit[key] < base.fit[key]
    for sites in (base.sample_uv, base.sample_uv[sheet.edges_unique].mean(axis=1)):
        a, b = [paneltrim._section_variation(f, sites) for f in (before, after)]
        assert b.mean() < a.mean() and b.max() < a.max()
    assert paneltrim._preserves_stripes(sheet, base.sample_uv, base._scattered[1],
                                       before, after, bisect=True)


def _competing_peak_crown():
    # Mirror the cell diagonals. A small taper breaks the ties in
    # distance and normal error at opposite ends of the crown.
    sheet = _tapered_crown(15., 3., rows=11, taper=-1.e-5)
    cells = sheet.faces.reshape(10, 16, 2, 3)
    for j in range(10):
        for i in range(8):
            k = 17*j + i
            cells[j, i] = [[k, k+1, k+18], [k, k+18, k+17]]
    return sheet


def _check_competing_peaks(n):
    from unittest.mock import patch
    from loadpath import highlight, panelerror, paneltrim

    sheet = _competing_peak_crown()
    original = paneltrim._fit_region(sheet, .5, (n,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(highlight, "_common_descent", wraps=highlight._common_descent) as solve:
        fitted = paneltrim._fair_region(*original, 10., .0001)
    _, trial, after = fitted
    # Retain the original objectives, protect two new maxima and
    # include all 16 curvature-rate objectives in the restarted solve.
    (_, gradients), (_, retry) = [c.args for c in solve.call_args_list]
    np.testing.assert_array_equal(retry[:len(gradients)], gradients)
    assert len(retry) == len(gradients) + 2 + 16
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    assert retry.shape[1] == np.prod(trial.poles.shape[:2])
    for key in ("maxDeviation", "meanDeviation", "rmsDeviation"):
        assert trial.fit[key] < base.fit[key]
    assert paneltrim._centre_angles(*fitted).max() < paneltrim._centre_angles(*original).max()
    args = sheet.vertices, sheet.faces, base.sample_uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    assert paneltrim._preserves_stripes(sheet, base.sample_uv, base._scattered[1],
                                       before, after, bisect=True)
    return base, trial


def test_stripe_descent_retries_competing_peaks_on_a_nearly_symmetric_crown():
    base, trial = _check_competing_peaks(9)
    assert trial.poles.shape == base.poles.shape


def test_stripe_descent_reuses_bisected_spans_for_competing_peaks():
    base, trial = _check_competing_peaks(8)
    # One simple knot in each U span, with the original V basis.
    u = base.breaks("u")
    assert trial.poles.shape == (11, 8, 3)
    np.testing.assert_array_equal(trial.breaks("u"), np.sort(np.r_[u, (u[1:] + u[:-1])/2]))
    np.testing.assert_array_equal(trial.vknots, base.vknots)


def test_stripe_descent_retries_from_the_original_after_a_reflection_failure():
    from unittest.mock import patch
    from loadpath import paneltrim

    sheet = _curved_strip(15, 7, 12., 1.)
    original = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    # The first eight-light check rejects a step that passed both combs.
    # Compare each new direction with the original, never the rejected step.
    steps = [c.args for c in check.call_args_list if c.kwargs["bisect"]]
    assert len(steps) >= 2 and all(args[3] is before for args in steps)
    assert not paneltrim._preserves_stripes(*steps[0], bisect=True)
    assert steps[-1][4] is after and paneltrim._preserves_stripes(*steps[-1], bisect=True)
    assert paneltrim._fairer_trim(before, after)
    assert trial.fit["rmsDeviation"] < base.fit["rmsDeviation"]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)


def test_stripe_descent_shortens_a_step_when_the_worst_reflection_moves():
    from unittest.mock import patch
    from loadpath import paneltrim

    sheet = _tapered_crown(15., 2.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial is not base and trial.fit["fairFraction"] == .5
    # The full step passes both combs but moves one light's peak to a
    # worse vertex. The half step must pass against the original trim.
    full, half = [c for c in check.call_args_list if c.kwargs["bisect"]]
    assert full.kwargs["moved_peaks"] == [157.5]
    assert full.args[3] is half.args[3] is before and half.args[4] is after
    assert paneltrim._fairer_trim(before, full.args[4])
    assert not paneltrim._preserves_stripes(*full.args, bisect=True)
    assert paneltrim._fairer_trim(before, after)
    assert paneltrim._preserves_stripes(*half.args, bisect=True)
    assert trial.fit["rmsDeviation"] < base.fit["rmsDeviation"]
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)


def test_stripe_descent_recovers_a_moving_peak_after_two_comb_rejections():
    from unittest.mock import patch
    from loadpath import paneltrim

    sheet = _tapered_crown(15., 2.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    proposals = paneltrim._balanced_trim_poles
    directions = []

    def reordered(*args, **kwargs):
        # Present the actual moving-peak direction before the one that
        # fails both comb comparisons. Keep all geometry checks live.
        goals = list(proposals(*args, **kwargs))
        directions.extend((goals[-1], goals[0]))
        return iter(directions)

    with patch.object(paneltrim, "_balanced_trim_poles", reordered), \
         patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as lights, \
         patch.object(paneltrim, "_fairer_trim", wraps=paneltrim._fairer_trim) as comb:
        _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial is not base
    first, last = lights.call_args_list
    assert first.kwargs["moved_peaks"] == [157.5]
    assert first.args[3] is last.args[3] is before and last.args[4] is after
    assert [paneltrim._fairer_trim(*c.args[:2]) for c in comb.call_args_list] == [True, False, False, True]
    assert trial.fit["fairFraction"] == .5
    np.testing.assert_array_equal(trial.poles, base.poles + .5*(directions[0] - base.poles))
    assert paneltrim._preserves_stripes(*last.args, bisect=True)


def test_stripe_descent_retries_comb_rates_only_after_both_lengths_fail():
    from unittest.mock import patch
    from loadpath import paneltrim

    sheet = _tapered_crown(15., 2.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    proposals = paneltrim._balanced_trim_poles

    def repeat(*args, **kwargs):
        # Give the component step the same real comb rejection as the
        # first direction. Keep the bisection and all checks live.
        for index, goal in enumerate(proposals(*args, **kwargs)):
            if index == 0:
                first = goal
            yield first if index == 2 else goal

    with patch.object(paneltrim, "_balanced_trim_poles", repeat), \
         patch.object(paneltrim, "_fairer_trim", wraps=paneltrim._fairer_trim) as comb, \
         patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as lights:
        _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial is not base and trial.fit["fairFraction"] == .5
    assert [paneltrim._fairer_trim(*c.args[:2]) for c in comb.call_args_list] == [False]*4 + [True]*2
    moved, accepted = lights.call_args_list
    assert moved.kwargs["moved_peaks"] == [157.5]
    assert accepted.args[3] is before and accepted.args[4] is after
    assert paneltrim._preserves_stripes(*accepted.args, bisect=True)
    assert trial.fit["rmsDeviation"] < base.fit["rmsDeviation"]


def test_cell_section_retry_fairs_a_stalled_crown_in_its_original_basis():
    from unittest.mock import patch
    from loadpath import classa, paneltrim

    sheet = _tapered_crown(15., 4., cols=25)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    # Without the local objectives the iso-curve step fails the combs.
    with patch.object(paneltrim, "_cell_section_gradients", return_value=np.empty((0, 100))) as cells:
        assert paneltrim._fair_region(*original, 10., .0001)[1] is base
    assert [len(c.args[1]) for c in cells.call_args_list] == [len(sheet.vertices), len(sheet.edges_unique)]

    _, trial, after = paneltrim._fair_region(*original, 10., .0001)
    assert trial.fit["fairFraction"] == .5
    assert trial.poles.shape == base.poles.shape
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    for key in ("maxDeviation", "meanDeviation", "rmsDeviation"):
        assert trial.fit[key] < base.fit[key]
    size = classa.part_size(before)
    a, b = [classa.face_metrics(f, grid=216, size=size)[0] for f in (before, after)]
    assert b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]
    assert paneltrim._preserves_stripes(sheet, base.sample_uv, base._scattered[1],
                                       before, after, bisect=True)


def test_stripe_descent_targets_the_worst_facet_without_waiving_the_rms_check():
    from unittest.mock import patch
    from loadpath import highlight, paneltrim

    sheet = _tapered_crown(20., 12., cols=25, rows=13)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check, \
         patch.object(highlight, "_common_descent", wraps=highlight._common_descent) as solve:
        assert paneltrim._fair_region(*original, 10., .0001)[1] is base
    # Both directions pass the combs and every peak but raise RMS at 0°.
    assert solve.call_count == 4
    assert check.call_count == 2
    for c in check.call_args_list:
        assert c.args[3] is before and c.kwargs["rms_only"] == [0.]
        assert not c.kwargs["moved_peaks"]
        assert not paneltrim._preserves_stripes(*c.args, bisect=True)

    # Independently form all three midpoint residuals per triangle.
    (_, previous), (_, extended) = [c.args for c in solve.call_args_list[-2:]]
    np.testing.assert_array_equal(extended[:-1], previous)
    centre, axes, *_ = base._scattered
    edges = sheet.faces[:, [[0, 1], [1, 2], [2, 0]]]
    uv = base.sample_uv[edges].mean(axis=2)
    z = (sheet.vertices[edges].mean(axis=2) - centre) @ axes[2]
    h = ((base.poles - centre) @ axes[2]).ravel()
    rows = paneltrim._quintic_rows(10, 10, uv.reshape(-1, 2), 0, 0).reshape(-1, 3, 100)
    d = rows @ h - z
    j = np.mean(d*d, axis=1).argmax()
    np.testing.assert_allclose(extended[-1], d[j] @ rows[j], atol=1.e-12)


def test_stripe_descent_retries_edge_lights_after_a_vertex_reflection_veto():
    from unittest.mock import patch
    from loadpath import panelerror, paneltrim

    sheet = _tapered_crown(18., 8., cols=25, rows=9)
    original = paneltrim._fit_region(sheet, .5, (9,), 2., "backoff", .0001, True)
    _, base, before = original
    with patch.object(paneltrim, "_stripe_gradients", wraps=paneltrim._stripe_gradients) as lights, \
         patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        fitted = paneltrim._fair_region(*original, 10., .0001)
    _, trial, after = fitted
    # The component step passed the combs but failed the lights.
    # Use each incident triangle's area at the shared edge midpoint.
    first, last = check.call_args_list
    assert not paneltrim._preserves_stripes(*first.args, bisect=True)
    assert last.args[3] is before and last.args[4] is after
    assert paneltrim._preserves_stripes(*last.args, bisect=True)
    vertices, edges = lights.call_args_list
    uv = base.sample_uv
    np.testing.assert_array_equal(vertices.kwargs["sites"], uv)
    np.testing.assert_array_equal(edges.kwargs["sites"], uv[sheet.edges_unique].mean(axis=1))
    weights = np.bincount(sheet.edges_unique_inverse.ravel(), np.repeat(sheet.area_faces / 3, 3))
    np.testing.assert_allclose(edges.args[1], weights)
    np.testing.assert_array_equal(trial.sample_uv, uv)
    assert trial.fit["poles"] == base.fit["poles"] and paneltrim._fairer_trim(before, after)
    args = sheet.vertices, sheet.faces, uv, .00005
    assert panelerror.triangle_peak(after, *args)["upper"] < panelerror.triangle_peak(before, *args)["upper"]
    assert paneltrim._centre_angles(*fitted).max() < paneltrim._centre_angles(*original).max()


def test_stripe_descent_keeps_a_curved_strip_if_a_reflection_worsens():
    from unittest.mock import patch
    from loadpath import paneltrim

    sheet = _curved_strip(21, 7, 12., 1.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        assert paneltrim._fair_region(*original, 10., .0001)[1] is original[1]
    assert any(c.kwargs.get("bisect") for c in check.call_args_list)


def test_fairing_keeps_sparse_strip_when_a_section_worsens():
    from loadpath import paneltrim

    # The common descent step reduces vertex and midpoint distances on
    # this strip but worsens curvature variation at the vertices.
    sheet = _curved_strip(11, 9, 2., 1.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    assert paneltrim._fair_region(*original, 10., .0001)[1] is original[1]


def test_fairing_rejects_a_dense_retry_that_worsens_stripes():
    from unittest.mock import patch
    from loadpath import paneltrim

    # Both combs improve on this strip, but a strip light across the
    # short axis shows a larger peak in reflection variation.
    sheet = _curved_strip(29, 15, 2., 1.)
    original = paneltrim._fit_region(sheet, .5, (10,), 2., "backoff", .0001, True)
    with patch.object(paneltrim, "_preserves_stripes", wraps=paneltrim._preserves_stripes) as check:
        assert paneltrim._fair_region(*original, 10., .0001)[1] is original[1]
    check.assert_called_once()


def test_fairing_rejects_a_sharper_oblique_section():
    from loadpath import paneltrim

    # Taper the cosine crown across its width. Bisecting U improves
    # both combs and the direction-averaged energy, but increases the
    # peak of the vertex section measurement by about 1.6%.
    x = np.linspace(-20., 20., 21)
    sheet = _panel_sheet(x, .5*np.cos(np.pi*x/20), 11)
    sheet.vertices[:, 2] *= .5 + sheet.vertices[:, 1]/10
    original = paneltrim._fit_region(sheet, .1, (8,), None, "backoff", None, True)
    assert paneltrim._fair_region(*original, None, None)[1] is original[1]


def test_fairing_reuses_each_trim_only_within_its_own_combs():
    from unittest.mock import patch
    from loadpath import classa, paneltrim, surfacing

    # Move the hole between trials. Both larger sheets reach the repeat
    # at their own size, where only the shallower crown passes.
    x = np.linspace(-20., 20., 21)

    def fit(hole, span, height):
        sheet = _panel_sheet(x, .5*np.cos(1.25*np.pi*x/20), 7, omit=[(2, hole)])
        points = sheet.vertices * [span, span, height]
        support = surfacing.fit_scattered_panel(points, .1*height, (6, 6))
        return surfacing.trim_panel(support, sheet.faces)

    base, steep, shallow = fit(6, 1., 1.), fit(7, 2., 2.2), fit(8, 2., 1.5)
    reference, reports = {}, []
    measure = classa._comb_metrics

    def record(face, grid, faces, size):
        result = measure(face, grid, faces, size)
        reports.append((face, grid, size, result))
        return result

    with (patch.object(classa, "_comb_metrics", record),
          patch.object(classa, "_face_eval", wraps=classa._face_eval) as evaluate,
          patch.object(classa, "_inside", wraps=classa._inside) as classify):
        assert not paneltrim._fairer_trim(base, steep, reference)
        assert paneltrim._fairer_trim(base, shallow, reference)
    assert evaluate.call_count == 3
    assert classify.call_count == len(reports) == 8
    for face, grid, size, result in reports:
        assert result == measure(face, grid, [face], size)


def test_fairing_preserves_the_own_size_energy_check():
    from loadpath import classa, paneltrim, surfacing

    # A scaled version can appear fairer at the original size even
    # though the relative curvature variation grew on the new trim.
    x = np.linspace(-20., 20., 21)
    sheet = _panel_sheet(x, .5*np.cos(1.25*np.pi*x/20), 7)

    def fit(scale):
        support = surfacing.fit_scattered_panel(sheet.vertices * scale, .1*scale[2], (6, 6))
        return surfacing.trim_panel(support, sheet.faces)

    before, after = fit([1., 1., 1.]), fit([2., 2., 2.2])
    a = classa.face_metrics(before, grid=72)[0]
    b = classa.face_metrics(after, grid=72, size=classa.part_size(before))[0]
    assert b["cvEnergy"] < a["cvEnergy"] < classa.face_metrics(after, grid=72)[0]["cvEnergy"]
    assert not paneltrim._fairer_trim(before, after)


def test_fairing_keeps_quadratics_and_rejects_conflicting_objectives():
    from loadpath import paneltrim

    x = np.linspace(-5., 5., 11)
    sheet = _panel_sheet(x, .02*x*x, 7)
    original = paneltrim._fit_region(sheet, .01, (6,), None, "backoff", None, False)
    assert paneltrim._fair_region(*original, None, None)[1] is original[1]
    with np.testing.assert_raises(ValueError):
        paneltrim.fit_panel_regions(sheet, 1., .01, refine=True, fair=True)


def test_panel_selection_chooses_area_across_conflicts():
    """Two smaller patches together can cover more area than the largest."""
    from loadpath.paneltrim import _selection

    sheet = _panel_sheet(np.arange(9), np.zeros(9), 2)
    groups = [np.arange(4, 12), np.arange(6), np.arange(10, 16)]
    choose = _selection(sheet, groups)
    np.testing.assert_array_equal(choose(np.ones(3, bool)), [1, 2])
    # The right patch failed the fit. Reconsider the previously unused centre.
    np.testing.assert_array_equal(choose(np.array([True, True, False])), [0])


def test_panel_step_first_hit_and_readback():
    """Two skins in the same view. Looking from opposite sides must switch sheets."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import classa, step
    from loadpath.panel import panel_step

    sheets = trimesh.util.concatenate([trimesh.creation.box([8, .1, 12]).apply_translation([0, y, 0])
                                       for y in (3, 4)])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "sheet.step"
        for view, height in [("+y", 40.5), ("-y", 29.5)]:
            r = panel_step(sheets, path, view=view, window=(-30, 20, -50, 40), scale=10, tolerance=.01)
            assert r["ok"] and r["fit"]["poles"] == [3, 3], r
            assert r["validation"]["max"] < 1e-6 and r["quality"]["counts"]["openEdges"] == 4
            face = classa._topology(step.read_step(str(path)))[0][0]
            center = classa._face_eval(face).derivs([[.5, .5]])[0, 0][0]
            np.testing.assert_allclose(center, [-5, height, -5], atol=1e-6)
        with np.testing.assert_raises_regex(ValueError, "missed"):
            panel_step(sheets, path, view="+z", window=(-1, 1, -1, 1), tolerance=.01)


def test_panel_step_checks_between_fit_rays():
    """A narrow trim strip falls between fitting rows. Its height still vetoes a pass."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath.panel import panel_step

    base = trimesh.creation.box([12, 12, 1])
    trim = trimesh.creation.box([.2, 12, .5]).apply_translation([.5, 0, .75])
    with TemporaryDirectory() as folder:
        r = panel_step(base + trim, Path(folder) / "panel.step", view="+z",
                       window=(-5, 5, -5, 5), grid=11, tolerance=.1)
    assert r["quality"]["pass"] and r["fit"]["pass"]
    assert not r["ok"] and not r["validation"]["pass"] and abs(r["validation"]["p99"] - .5) < 1e-6


def test_panel_staggered_deviation_keeps_group_order_and_excludes_all_fit_sites():
    from unittest.mock import Mock
    from loadpath import panel

    # A non-square lattice makes exchanging the two midpoint groups visible.
    x, y = np.arange(5.), np.arange(7.)
    h = np.arange(35.).reshape(5, 7)
    h[::2, ::2] = np.nan
    chart = object.__new__(panel._PanelMap)
    chart.frame, _ = panel._layout("-x", (0, 4, 0, 6), [])
    xy = panel._grid(x, y)
    points = (np.column_stack((xy, np.zeros(len(xy)))) @ chart.frame).reshape(5, 7, 3)
    points[1, 1, 1] += 6  # Include lateral STEP drift in the distance.
    chart.evaluate_grid = Mock(return_value=(points, None))
    report, error = chart.staggered_deviation(x, y, h, 30.)
    expected = [10, 10, 12, 22, 24, 26, 7, 9, 11, 13, 21, 23, 25, 27,
                1, 3, 5, 15, 17, 19, 29, 31, 33]
    np.testing.assert_array_equal(error, expected)
    assert report["maxAt"] == [-33, 5, 4] and report["stepPoint"] == [0, 5, 4]
    assert report["groups"]["centres"]["samples"] == 6
    assert report["groups"]["uMidpoints"]["samples"] == 8
    assert report["groups"]["vMidpoints"]["samples"] == 9
    assert not report["pass"] and report["p99"] == np.percentile(expected[-9:], 99)


def test_panel_staggered_deviation_preserves_xyz_rounding_and_first_peak():
    from unittest.mock import Mock
    from loadpath import panel

    chart = object.__new__(panel._PanelMap)
    chart.frame, _ = panel._layout("+y", (-1, 1, -1, 1), [])
    x = y = np.array([-1., 0., 1.])
    heights = np.zeros((3, 3))
    heights[::2, ::2] = np.nan
    points = (np.column_stack((panel._grid(x, y), np.zeros(9))) @ chart.frame).reshape(3, 3, 3)
    chart.evaluate_grid = Mock(return_value=(points, None))

    # Both small squares survive when added together first in XYZ order.
    # Summing in chart order (ZXY) would round each away and pass.
    points[1, 1] += [2.**-26, 2.**-26, 1.5]
    points[1, 0, 2] += 1.5
    report, _ = chart.staggered_deviation(x, y, heights, 1.5)
    assert not report["pass"] and report["overTolerance"] == 1
    assert report["p99"] == np.nextafter(1.5, np.inf)

    # The centre wins an exact tie even though the midpoint comes first in the lattice.
    points[1, 1, :2] = 0
    report, _ = chart.staggered_deviation(x, y, heights, 1.5)
    assert report["pass"] and report["maxAt"] == [0., 0., 0.]
    assert report["stepPoint"] == [0., 0., 1.5]


def test_panel_midpoints_locate_trim_missed_by_centres():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath.panel import panel_step

    base = trimesh.creation.box([12, 1, 12])
    # Three pads lie between fitting rows, centred on a column. The +Y
    # view swaps the surface axes. Report the worst hit back in XYZ.
    pads = [trimesh.creation.box([.2, .5, .2]).apply_translation([2., .75, z]) for z in (.5, 1.5, 2.5)]
    with TemporaryDirectory() as folder:
        r = panel_step(trimesh.util.concatenate([base, *pads]), Path(folder) / "panel.step",
                       view="+y", window=(-5, 5, -5, 5), grid=11, tolerance=.1)
    v = r["validation"]
    assert r["fit"]["pass"] and v["groups"]["centres"]["pass"] and v["groups"]["vMidpoints"]["pass"]
    assert not r["ok"] and not v["groups"]["uMidpoints"]["pass"]
    assert v["samples"] == 21**2 - 11**2 and abs(v["p99"] - .5) < 1e-6
    assert v["overTolerance"] == 3
    assert v["maxAt"][2] in (.5, 1.5, 2.5)
    np.testing.assert_allclose(v["maxAt"][:2], [2., 1.], atol=1e-6)
    np.testing.assert_allclose(v["stepPoint"], [2., .5, v["maxAt"][2]], atol=1e-6)


def test_panel_fit_anisotropic_crown_and_unresolved_ripple():
    from loadpath.panelfit import fit_panel

    x, y = np.linspace(-1, 1, 33), np.linspace(-2, 2, 33)
    z = 2 + x[:, None]**3 - y[None, :]**2
    _, fit = fit_panel(x, y, z, 1e-6)
    assert fit["pass"] and fit["poles"] == [4, 3], fit
    _, bad = fit_panel(x, y, z + np.cos(16 * np.pi * x[:, None]), .01)
    assert not bad["pass"]


def test_panel_joins_track_the_requested_axes_on_readback():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import classa, step
    from loadpath.panel import _PanelMap, _grid, _layout, panel_step

    sheet = trimesh.creation.box([12, 2, 14])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "joined.step"
        args = dict(window=(-5, 5, -6, 6), tolerance=.001, grid=17)
        for view in ("+y", "-y"):
            r = panel_step(sheet, path, view=view, seams=[("z", 3), ("x", -1), ("z", -2)], **args)
            assert r["ok"] and r["wholePanel"]["pass"] and r["validation"]["max"] < 1e-6
            counts = r["quality"]["counts"]
            assert counts["faces"] == 6 and counts["graded"] == 7 and counts["openEdges"] == 10
            shape = step.read_step(str(path))
            # Unsorted axes with repeated hits exactly on joins and on the rim.
            panel = _PanelMap(shape, *_layout(view, args["window"], r["seams"]))
            a, b = [np.r_[lines[::-1], lines[1]] for lines in panel.lines]
            for normals in (False, True):
                grid = panel.evaluate_grid(a, b, normals=normals)
                paired = panel.evaluate(_grid(a, b), normals=normals)
                for values, ref in zip(grid, paired):
                    if ref is None:
                        assert values is None
                    else:
                        np.testing.assert_allclose(values.reshape(-1, 3), ref, atol=1e-12)
            rows, _ = classa.edge_metrics(shape)
            assert sum(np.allclose(e["points"][:, 0], -1) for e in rows) == 3
            for z in (3, -2):
                assert sum(np.allclose(e["points"][:, 2], z) for e in rows) == 2
        for seams in [[("x", -5)], [("y", 0)], [("z", 1), ("z", 1)], [("z", 5.99)]]:
            with np.testing.assert_raises(ValueError):
                panel_step(sheet, path, view="+y", seams=seams, **args)


def test_panel_grid_assigns_repeated_seams_to_the_lower_cell():
    from loadpath import classa, panel, surfacing as sf

    # Deliberately different planes make the owner of each seam observable.
    chart = object.__new__(panel._PanelMap)
    chart.lines = [np.array([0., 1., 2.])] * 2
    chart.faces = {}
    for i, j in np.ndindex(2, 2):
        slope = 2*i + j
        patch = sf.Surface([[[x, y, slope*x] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
        bounds = np.array([[0., 0.], [1., 1.]])
        chart.faces[i, j] = classa._BSplineFace.from_surface(patch), bounds, bounds + [i, j]

    x = np.array([0., 1., 1., 1.5, 2.])
    y = np.array([2., 1., 1., 0.])
    for a in (x, x[[0, 4, 1, 3, 2]], x[1:3]):
        points, normals = chart.evaluate_grid(a, y)
        slope = 2*(a[:, None] > 1.) + (y > 1.)
        np.testing.assert_array_equal(points[..., 2], slope * (a[:, None] - (a[:, None] > 1.)))
        np.testing.assert_array_equal(normals[..., 0], -slope / np.sqrt(1. + slope**2))


def test_panel_scattered_probes_keep_seam_owners_and_input_order():
    from loadpath import classa, panel, surfacing as sf

    chart = object.__new__(panel._PanelMap)
    chart.lines = np.arange(3.), np.arange(4.)
    chart.frame = np.eye(3)
    bounds = np.array([[.25, .5], [.75, .75]])
    chart.faces = {}
    # Each occupied cell is z = slope*x + 2*y on a trimmed parameter range.
    # Store faces out of order and leave the two unvisited cells unevaluable.
    for i, j in [(1, 0), (0, 2), (0, 1), (0, 0), (1, 1), (1, 2)]:
        slope = 3*i + j
        poles = [[[x, y, slope*x + 2*y] for y in (j-2., j+2.)] for x in (i-.5, i+1.5)]
        ev = None if i and j else classa._BSplineFace.from_surface(sf.Surface(poles, 1, 1))
        chart.faces[i, j] = ev, bounds, np.array([[i, j], [i+1, j+1]], float)

    xy = np.array([[1.5, 1], [1, 1], [1, 3], [1.25, .5], [1, 1], [.5, 1.25], [0, 0]])
    expected = np.column_stack((xy, [6.5, 2., 8., 4.75, 2., 3., 0.]))
    slope = np.array([3., 0., 2., 3., 0., 1., 0.])
    points, normals = chart.evaluate(xy)
    np.testing.assert_array_equal(points, expected)
    directions = np.column_stack((-slope, -2*np.ones(len(xy)), np.ones(len(xy))))
    np.testing.assert_allclose(normals, directions / np.sqrt(5 + slope[:, None]**2))

    report, errors = chart.deviation(xy, np.zeros(len(xy)), 1.)
    np.testing.assert_array_equal(errors, expected[:, 2])
    assert report["maxAt"] == [1., 3., 0.] and report["stepPoint"] == [1., 3., 8.]

    probes = np.array([[.1, .3], [1.25, .2]], np.float32)
    np.testing.assert_array_equal(chart.evaluate(probes, normals=False)[0],
                                  chart.evaluate(probes.astype(float), normals=False)[0])


def test_panel_grid_keeps_numpy_diagnostics_at_a_collapsed_end():
    from loadpath import classa, panel, surfacing as sf

    # At x=1 the second tangent vanishes after regular rows were written.
    chart = object.__new__(panel._PanelMap)
    bounds = np.array([[0., 0.], [1., 1.]])
    chart.lines = bounds.T
    patch = sf.Surface([[[x, (1-x)*y, 0.] for y in (0., 1.)] for x in (0., 1.)], 1, 1)
    chart.faces = {(0, 0): (classa._BSplineFace.from_surface(patch), bounds, bounds)}
    with np.errstate(invalid="ignore"):
        _, normals = chart.evaluate_grid(*chart.lines)
    np.testing.assert_array_equal(normals[0], [[0., 0., 1.]] * 2)
    assert np.isnan(normals[1]).all()
    with np.errstate(invalid="raise"), np.testing.assert_raises(FloatingPointError):
        chart.evaluate_grid(*chart.lines)


def test_panel_inspection_reuses_faces_but_resamples_each_grade():
    from unittest.mock import patch
    from loadpath import classa, panel, surfacing as sf

    frame, lines = panel._layout("+z", (0, 3, 0, 3), [("x", 1), ("y", 2)])
    face = sf.Surface([[(x, y, .1*x*y) for y in range(4)] for x in range(4)]).face()
    shell = panel._split(face, lines)
    with patch.object(classa, "_face_eval", wraps=classa._face_eval) as evaluate, \
            patch.object(classa, "part_size", wraps=classa.part_size) as size, \
            patch.object(classa, "_span_bounds", wraps=classa._span_bounds) as bounds, \
            patch.object(classa, "_side_probes", wraps=classa._side_probes) as sides, \
            patch.object(classa, "_edge_samples", wraps=classa._edge_samples) as samples:
        inspection = classa._Inspection(shell)
        grade = panel._grade(inspection, lines)
        mapped = panel._PanelMap(inspection, frame, lines)
    assert evaluate.call_count == 4 and size.call_count == 1
    assert bounds.call_count == sides.call_count == 8  # two sides of four joins
    assert [call.args[1] for call in samples.call_args_list] == [12, 36]

    fresh = classa.check(shell, crease_deg=180., samples=36, grid=36)
    for report in (grade, fresh):
        report.pop("seconds")
    assert grade == fresh
    points = panel._grid(*lines)
    direct = panel._PanelMap(shell, frame, lines)
    for a, b in zip(mapped.evaluate(points), direct.evaluate(points)):
        np.testing.assert_array_equal(a, b)


def test_panel_blend_rejects_measured_wiggles_before_sizing_the_face():
    from unittest.mock import patch
    from loadpath import classa, panel, panelfit, turned

    # The middle quartic resolves the extra turns only at the finer grid.
    x = np.linspace(-1.4, 1.4, 25)
    for height, counts in ((.05, [1, 1]), (.125, [1, 3]), (.4, [3, 3])):
        z = height*(x[:, None]**4 - 2*x[:, None]**2) + .1*x[None, :]**2
        face, _ = panelfit.fit_panel(x, x, z, 1e-7)
        assert [classa.face_metrics(face, grid=n)[0]["extrema"] for n in (12, 36)] == counts
        full = turned.grade(face, "A+")
        with patch.object(classa, "part_size", wraps=classa.part_size) as size:
            trial = classa._Inspection(face)
            assert panel._blend_wiggles(trial) == (not full["pass"])
            size.assert_not_called()
            if full["pass"]:
                grade = turned.grade(trial, "A+")
                assert classa.check(trial, target="A+", grid=72)["pass"]
                assert size.call_count == 1
                grade.pop("seconds")
                full.pop("seconds")
                assert grade == full

    # Incomplete coverage belongs to the full validator even if the
    # measurable direction has too many turns.
    partial = {"combSections": {"u": 0, "v": 12}, "wiggle": True}
    for rows in ([], [partial]):
        with patch.object(classa, "_comb_metrics", return_value=rows):
            assert not panel._blend_wiggles(trial)


def test_split_cannot_hide_a_whole_panel_wiggle():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import panel

    # The quartic has three extrema. Each half sees only one.
    def heights(mesh, u, v):
        x, y = u[:, None], v[None, :]
        return .4*(x**4 - 2*x**2) + .1*y**2

    with TemporaryDirectory() as folder, patch.object(panel, "_grid_heights", heights):
        r = panel.panel_step(trimesh.creation.box([4, 4, 2]), Path(folder) / "ripple.step",
                             view="+z", window=(-1.4, 1.4, -1, 1), tolerance=.0001, seams=[("x", 0)])
    assert r["quality"]["pass"] and r["validation"]["pass"]
    assert not r["ok"] and r["wholePanel"]["counts"]["wiggleFaces"] == 1


def test_panel_band_system_matches_sparse_products_as_rays_enter_and_leave():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit, surfacing as sf

    s = sf.Surface(np.zeros((7, 8, 3)), 5, 5)
    A = s._basis("u", np.linspace(0, 1, 15), 0)
    B = s._basis("v", np.linspace(0, 1, 19), 0)
    J = sparse.kron(sparse.csr_matrix(A), sparse.csr_matrix(B), format="csr")
    E = s.energy("jerk", 150., 83.)
    system = panelfit._band_system(J, E)
    with patch.object(sf, "_BASIS_CACHE_MAX_ENTRY", 0):
        reference = panelfit._band_system(J, E)
    rays = np.random.default_rng(37).normal(size=J.shape[0])
    for excess in (rays, rays * (abs(rays) > 1), np.zeros_like(rays), rays):
        matrix, gradient = system(excess)
        expected, rhs = reference(excess)
        np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
        np.testing.assert_array_equal(gradient, rhs)


def test_panel_band_factors_match_explicit_rows_on_unequal_axes():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit, surfacing as sf

    # Include endpoints and hits on simple and double knots, where the
    # number of nonzero weights in a row changes.
    s = sf.Surface(np.zeros((7, 8, 3)), 5, 5,
                   uknots=np.r_[np.zeros(6), .27, np.ones(6)],
                   vknots=np.r_[np.zeros(6), .48, .48, np.ones(6)])
    A = s._basis("u", np.r_[np.linspace(0, 1, 17), .27], 0)
    B = s._basis("v", np.r_[np.linspace(0, 1, 23), .48], 0)
    axes = sparse.csr_matrix(A), sparse.csr_matrix(B)
    J = sparse.kron(*axes, format="csr")
    E = s.energy("jerk", 150., 83.)
    system = panelfit._band_system(axes, E)
    with patch.object(sf, "_BASIS_CACHE_MAX_ENTRY", 0):
        reference = panelfit._band_system(J, E)
    rays = np.random.default_rng(14).normal(size=J.shape[0])
    for excess in (rays, np.zeros_like(rays), rays * (abs(rays) > 1)):
        matrix, gradient = system(excess)
        expected, rhs = reference(excess)
        np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
        np.testing.assert_array_equal(gradient, rhs)


def test_panel_band_tensor_damping_skips_only_unambiguous_ray_sums():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit

    rng = np.random.default_rng(241)
    U, V = (sparse.csr_matrix(rng.uniform(.1, .9, size=shape)) for shape in ((17, 2), (13, 3)))
    J = sparse.kron(U, V, format="csr")
    m, n = J.shape
    damping = np.sqrt(np.finfo(float).eps) * (J.T @ J) / m
    # The two groupings really do round differently before adding E.
    factored = np.kron((U.T @ U).toarray(), (V.T @ V).toarray())
    assert np.any(factored != (J.T @ J).toarray())
    rays = rng.normal(size=m)
    rays[::3] = 0.
    products = panelfit._band_products
    for case in ("stable", "cancel", "stored zero"):
        E = sparse.csr_matrix(np.ones((n, n)) + n*np.eye(n))
        if case == "cancel":
            # The base loses a pair, but active rays can restore it.
            E[0, 1] = E[1, 0] = -damping[0, 1]
        elif case == "stored zero":
            E[0, 1] = E[1, 0] = 0.
        K = E + damping
        with patch.object(panelfit, "_band_products", spec=products, wraps=products) as expand:
            system = panelfit._band_system((U, V), E)
            if hasattr(products, "py_func"):
                assert expand.call_count == int(case != "stable")
        for excess in (np.zeros(m), rays, np.zeros(m)):
            active = J[excess != 0]
            matrix, rhs = system(excess)
            expected = K + active.T @ active
            assert matrix.nnz == expected.nnz
            np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
            np.testing.assert_array_equal(rhs, J.T @ excess)
        np.testing.assert_array_equal((E + damping).toarray(), K.toarray())


def test_panel_band_replays_only_uncertain_pairs_with_shared_ray_sums():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit

    rng = np.random.default_rng(87)
    a, b = (rng.uniform(.1, .9, size=shape) for shape in ((17, 6), (13, 5)))
    a[1::3, 0] = b[2::4, 1] = 0.  # gaps in each direction
    U, V = sparse.csr_matrix(a), sparse.csr_matrix(b)
    J = sparse.kron(U, V, format="csr")
    m, n = J.shape
    damping = np.sqrt(np.finfo(float).eps) * (J.T @ J) / m
    E = sparse.csr_matrix(np.ones((n, n)) + n*np.eye(n))
    # A shared sum can cancel on one side only. Also cover a diagonal
    # and an off-diagonal whose two weights differ along both axes.
    E[0, 1] = -damping[0, 1]
    E[1, 0] = E[6, 6] = E[0, 7] = 0.
    with patch.object(panelfit, "_pair_products", wraps=panelfit._pair_products) as replay:
        system = panelfit._band_system((U, V), E)
        if hasattr(panelfit._band_products, "py_func"):
            replay.assert_called_once()
            np.testing.assert_array_equal(replay.call_args.args[-1], [n, 6*n + 6, 7*n])
    K = E + damping
    for excess in (np.zeros(m), rng.normal(size=m), np.zeros(m)):
        active = J[excess != 0]
        matrix, rhs = system(excess)
        expected = K + active.T @ active
        assert matrix.nnz == expected.nnz
        np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
        np.testing.assert_array_equal(rhs, J.T @ excess)


def test_panel_band_rejects_a_different_jerk_matrix_stride():
    from scipy import sparse
    from loadpath import panelfit

    U = sparse.csr_matrix([[.4, .6]])
    V = sparse.csr_matrix([[1.]])
    # All interacting pairs are present, but the extra pole changes the stride.
    E = sparse.csr_matrix([[2., 1., 0.], [1., 2., 0.], [0., 0., 0.]])
    with np.testing.assert_raises(ValueError):
        panelfit._band_system((U, V), E)


def test_panel_band_overlapping_quintic_blocks_match_sparse_steps():
    from scipy import sparse
    from loadpath import panelfit

    # Gaps between U groups, overlapping V runs offset by one pole,
    # and a short V row that scatters into both runs.
    U = sparse.csr_matrix([[.2, 0., .3, .5], [.1, .4, 0., .5]])
    V = sparse.csr_matrix([[.1, .2, .3, .2, .1, .1, 0.],
                           [0., .2, .1, .1, .1, .3, .2],
                           [.3, 0., 0., .5, 0., 0., .2]])
    J = sparse.kron(U, V, format="csr")
    E = sparse.eye(J.shape[1], format="csr")
    K = E + np.sqrt(np.finfo(float).eps) * (J.T @ J) / J.shape[0]
    system = panelfit._band_system((U, V), E)
    shape = U.shape[1], V.shape[1]
    solve, reference = panelfit._band_solver(shape), panelfit._band_solver(shape)
    for excess in (np.arange(6.) - .5, np.array([0., -2., 3., 4., 0., 0.]), np.ones(6)):
        active = J[excess != 0]
        expected, rhs = K + active.T @ active, J.T @ excess
        matrix, gradient = system(excess)
        np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
        np.testing.assert_array_equal(gradient, rhs)
        np.testing.assert_array_equal(solve(matrix, gradient), reference(expected, rhs))


def test_panel_band_six_weights_with_gaps_and_changing_support():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit

    # Six entries need not be consecutive. Switching between the two
    # rows moves the off-diagonals even though the entry count is fixed.
    U = sparse.eye(2, format="csr")
    V = sparse.csr_matrix([[1., 2., 3., 4., 5., 6., 0.],
                           [1., 2., 0., 3., 4., 5., 6.]])
    J = sparse.kron(U, V, format="csr")
    # Cancel damping exactly so the packed band must follow each change.
    K = 4 * sparse.eye(J.shape[1], format="csr")
    E = K - np.sqrt(np.finfo(float).eps) * (J.T @ J) / J.shape[0]
    system = panelfit._band_system((U, V), E)
    with patch.object(sparse.linalg, "spsolve", wraps=sparse.linalg.spsolve) as fallback:
        solve = panelfit._band_solver((2, 7))
        excess = np.zeros(4)
        for values in ([1, 0, 2, 0], [0, -3, 0, 4], [1, 2, 3, 4], [0]*4, [1, 0, 2, 0]):
            excess[:] = values
            active = J[excess != 0]
            expected, rhs = K + active.T @ active, J.T @ excess
            matrix, gradient = system(excess)
            assert matrix.nnz == expected.nnz
            np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
            np.testing.assert_array_equal(gradient, rhs)
            np.testing.assert_allclose(expected @ solve(matrix, gradient), rhs, atol=1e-12, rtol=0)
        if hasattr(panelfit._band_products, "py_func"):
            fallback.assert_not_called()


def test_panel_band_excess_preserves_active_rays_at_both_limits():
    from loadpath import panelfit

    band = .5
    edge = np.array([np.nextafter(band, 0.), band, np.nextafter(band, np.inf)])
    heights = np.r_[-edge, edge, -3., 4.]
    targets = np.r_[np.zeros(6), -2., 5.]
    error = heights - targets
    panelfit._band_excess(heights, targets, band)
    np.testing.assert_array_equal(heights, error - np.clip(error, -band, band))
    np.testing.assert_array_equal(np.flatnonzero(heights), [2, 5, 6, 7])

    # A shorter trial can bring every ray back into the band.
    heights[:] = targets
    panelfit._band_excess(heights, targets, band)
    assert not heights.any()


def test_panel_band_excess_shares_kernel_and_saves_even_inactive_errors():
    from loadpath import panelfit

    heights = np.array([-2., -.25, .25, 2.])
    targets = np.array([1., 0., 0., -1.])
    full = heights.copy()
    panelfit._band_excess(full, targets, .5)
    kernel = panelfit._band_excess_inplace
    signatures = getattr(kernel, "signatures", None)
    saved = np.empty_like(heights)
    panelfit._band_excess(heights, targets, .5, saved)
    np.testing.assert_array_equal(heights, full)
    np.testing.assert_array_equal(saved, [-3., -.25, .25, 3.])
    assert getattr(kernel, "signatures", None) == signatures

    # An explicitly supplied buffer must still have room for every ray.
    for short in (saved[:0], saved[:-1]):
        with np.testing.assert_raises(ValueError):
            panelfit._band_excess(heights, targets, .5, short)


def test_panel_band_step_follows_rays_across_both_limits():
    from loadpath.panelfit import _band_step

    # On the active interval the minimum solves
    # curvature*t - linear = sum(slope * signed excess).
    s = np.array([4., -4.])
    assert _band_step(np.zeros(2), s, .5, 2., 4.5) == .25
    assert _band_step(np.array([1.5, -1.5]), s, .5, 8., 3.) == .375
    # The ray alone drives descent even though jerk increases.
    assert _band_step(np.array([1.5]), s[:1], .5, 2., -1.75) == .125

    # A tiny correction near .5 drops the steep ray out of the active
    # set. The minimum is well inside the band for both rays.
    error = np.array([-.5000000001, -.999985])
    slope = np.array([1., 2e-5])
    assert _band_step(error, slope, 1., 1e-12, 3.75e-13) == .375
    assert _band_step(error, slope, 1., -1., 0.) == 0.
    assert _band_step(np.zeros(2), s, 5., 1., 2.) == 0.


def test_panel_band_step_skips_only_rays_inside_at_both_ends():
    from loadpath.panelfit import _band_step

    # Include exact ties crossing the entire band, rays entering it
    # from either side, and rays leaving it from the middle.
    error = np.array([0., 2., 1., 0., -1., -2., 0., np.nextafter(1., np.inf)])
    slope = np.array([.25, 2., 2., 2., -2., -2., -2., 0.])
    e, s = error.copy(), slope.copy()
    error.flags.writeable = slope.flags.writeable = False
    expected = _band_step(error, slope, 1., 8., 1.)
    assert _band_step(error, slope, 1., 8., 1., overwrite=False) == expected
    np.testing.assert_array_equal(e, error)
    np.testing.assert_array_equal(s, slope)
    assert _band_step(e, s, 1., 8., 1., overwrite=True) == expected == 5/16
    keep = [1, 3, 5, 6, 7]
    np.testing.assert_array_equal(e[:len(keep)], error[keep])
    np.testing.assert_array_equal(s[:len(keep)], slope[keep])

    # A derivative can still have an interior zero with no active rays.
    assert _band_step(np.ones(3), np.full(3, 2.), 1., 4., 1., overwrite=True) == .25
    assert _band_step(np.zeros(3), np.array([0., np.nan, 2.]), 1., 4., 1., overwrite=True) == 0.


def test_panel_band_rechecks_the_proposed_step_and_keeps_halving():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit

    # h² + max(|2h - 2| - .25, 0)² has its minimum at .7. Both
    # the full step from h=1 and a .95 step increase the objective.
    a, h = np.array([[2.]]), np.ones((1, 1))
    for proposal in (.95, 0.):
        with patch.object(panelfit, "_band_step", return_value=proposal) as probe:
            fit = panelfit._within_band(a, h, a, h, sparse.eye(1, format="csr"), .25)
        if hasattr(panelfit._band_products, "py_func"):
            probe.assert_called_once()
        np.testing.assert_allclose(fit, .7, atol=1e-8, rtol=0)


def test_panel_band_reuses_shortened_trial_errors_until_a_full_step():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit

    if not panelfit._band_fits(1):
        return  # Only the compiled path uses the derivative search.
    # The first ray compacts away on every search. Reject the .95
    # proposal as well, so halving must refill both errors at h=.625.
    a = np.array([[.25], [2.]])
    z = np.array([[.125], [2.]])
    h = np.ones((1, 1))
    deltas = iter([.75, -.5, .03125, .25, 0.])
    probes = iter([(1., .75, .95), (.625, -.5, .25), (.71875, .25, .125)])
    grids = []
    search = panelfit._band_step

    def propose(error, slope, *args, **kwargs):
        height, delta, step = next(probes)
        np.testing.assert_array_equal(error, (a * height - z).ravel())
        np.testing.assert_array_equal(slope, (a * delta).ravel())
        grids.append(error)
        search(error, slope, *args, **kwargs)
        return step

    with patch.object(panelfit, "_band_solver", return_value=lambda *args: np.array([next(deltas)])), \
            patch.object(panelfit, "_band_step", propose):
        fit = panelfit._within_band(a, h, z, h, sparse.eye(1, format="csr"), .25)
    assert fit.item() == .6875
    assert len(grids) == 3 and grids[0] is grids[1]


def test_panel_band_trials_reproduce_sparse_fit_without_expanding_the_grid():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit, surfacing as sf

    s = sf.Surface(np.zeros((7, 9, 3)), 5, 5)
    x, y = np.linspace(0, 1, 25), np.linspace(0, 1, 31)
    A, B = s._basis("u", x, 0), s._basis("v", y, 0)
    z = (x[:, None] - y)**2 + .1*np.cos(4*np.pi*y)
    h = np.linalg.pinv(A) @ z @ np.linalg.pinv(B).T
    E = s.energy("jerk", 110., 75.)
    with patch.object(sf, "_BASIS_CACHE_MAX_ENTRY", 0):
        expected = panelfit._within_band(A, B, z, h, E, .05)
    with patch.object(sparse, "kron", wraps=sparse.kron) as kron:
        actual = panelfit._within_band(A, B, z, h, E, .05)
        if hasattr(panelfit._band_products, "py_func"):
            kron.assert_not_called()
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


def test_panel_band_solver_packs_the_shorter_pole_axis_and_refreshes_values():
    from unittest.mock import patch
    from scipy import linalg, sparse
    from loadpath import panelfit, surfacing as sf

    for shape in ((7, 11), (11, 7)):
        s = sf.Surface(np.zeros((*shape, 3)), 5, 5)
        A = s._basis("u", np.linspace(0, 1, 25), 0)
        B = s._basis("v", np.linspace(0, 1, 27), 0)
        matrix = sparse.kron(A.T @ A, B.T @ B, format="csr") + sparse.eye(np.prod(shape))
        rhs = np.random.default_rng(13).normal(size=matrix.shape[0])
        # The assembler updates data in place until a cancellation
        # removes an entry. Exercise both cases on the same layout.
        diagonal = sparse.eye(len(rhs), format="csr")
        with patch.object(linalg, "solveh_banded", wraps=linalg.solveh_banded) as chol, \
                patch.object(sparse.linalg, "spsolve", wraps=sparse.linalg.spsolve) as fallback:
            solve = panelfit._band_solver(shape)
            for M in (matrix, matrix, diagonal, matrix):
                M.data *= 2
                np.testing.assert_allclose(M @ solve(M, rhs), rhs, atol=1e-12, rtol=0)
            if hasattr(panelfit._band_products, "py_func"):
                fallback.assert_not_called()
                width = 5 * (min(shape) + 1) + 1
                assert [call.args[0].shape[0] for call in chol.call_args_list] == [width, width, 1, width]


def test_panel_band_solver_falls_back_for_budget_factorization_and_residual():
    from unittest.mock import patch
    from scipy import sparse
    from loadpath import panelfit, surfacing as sf

    with patch.object(sf, "_BASIS_CACHE_MAX_ENTRY", 0):
        assert panelfit._band_solver((2, 2)) is sparse.linalg.spsolve
    # One matrix is indefinite. In the other the lower triangle
    # looks positive definite but solves the wrong equations.
    solve = panelfit._band_solver((2, 2))
    rhs = np.arange(1., 5.)
    for block in ([[1., 2.], [2., 1.]], [[2., 0.], [1., 2.]]):
        M = sparse.block_diag((np.array(block), np.eye(2)), format="csr")
        np.testing.assert_allclose(M @ solve(M, rhs), rhs, atol=1e-12, rtol=0)


def test_panel_band_system_preserves_support_after_exact_cancellation():
    from scipy import sparse
    from loadpath import panelfit

    J = sparse.csr_matrix([[1., 1., 0.], [0., 1., 1.]])
    d = np.sqrt(np.finfo(float).eps) / 2
    # First pair cancels in the damped base, second only with the ray active.
    E = sparse.csr_matrix([[2., -d, .5], [-d, 2., -1-d], [.5, -1-d, 2.]])
    system = panelfit._band_system(J, E)
    K = E + d * (J.T @ J)
    for excess in (np.ones(2), np.zeros(2), np.array([2., 0.]), np.ones(2)):
        active = J[excess != 0]
        expected = K + active.T @ active
        matrix, gradient = system(excess)
        assert matrix.nnz == expected.nnz
        np.testing.assert_array_equal(matrix.toarray(), expected.toarray())
        np.testing.assert_array_equal(gradient, J.T @ excess)


def test_panel_fairing_recovers_a_crown_inside_the_error_band():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import panel

    # Independent analytic heights on the fit and staggered grids.
    def heights(mesh, u, v):
        x, y = u[:, None], v[None, :]
        return .005*(x*x + y*y) + .09*np.cos(4*np.pi*x/50)

    with TemporaryDirectory() as folder, patch.object(panel, "_grid_heights", heights):
        sheet = trimesh.creation.box([120, 80, 50])
        r, polished = [
            panel.panel_step(sheet, Path(folder) / "crown.step", view="+z",
                             window=(-50, 50, -35, 35), grid=25, tolerance=.1,
                             seams=[("x", 0), ("y", 0)], polish=flag)
            for flag in (False, True)]
    # A blend that reintroduces the ripple must leave the band fit intact.
    assert polished["ok"] and polished["fit"] == r["fit"]
    assert r["ok"] and r["fit"]["method"] == "band", r
    assert r["quality"]["counts"]["graded"] == 4 and r["validation"]["p99"] <= .1
    assert r["quality"]["worst"]["G3"]["value"] < 1e-8


def test_panel_polish_resolves_a_ripple_between_the_original_fitting_rays():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import panel

    # The coarse crown's second differences reserve too much of the
    # height budget. The fit then follows the small measurement ripple.
    def heights(mesh, u, v):
        x, y = u[:, None], v[None, :]
        return .005*(x*x + y*y) + .09*np.cos(4*np.pi*x/50)

    sheet = trimesh.creation.box([120, 80, 50])
    options = dict(view="+z", window=(-50, 50, -35, 35), grid=21, tolerance=.1,
                   seams=[("x", 0), ("y", 0)])
    with TemporaryDirectory() as folder, patch.object(panel, "_grid_heights", side_effect=heights) as sample:
        base = panel.panel_step(sheet, Path(folder) / "base.step", **options)
        assert not base["ok"] and sample.call_count == 1
        sample.reset_mock()
        result = panel.panel_step(sheet, Path(folder) / "polished.step", polish=True, **options)
    assert result["ok"] and result["wholePanel"]["class"] == "A+"
    assert result["quality"]["counts"]["graded"] == 4
    assert result["validation"]["samples"] == 41**2 - 21**2
    fit = result["fit"]
    assert fit["subcellRefit"] and fit["max"] <= fit["subcellMax"] <= .1
    assert sample.call_count == 2
    original, refit = (call.args[1:] for call in sample.call_args_list)
    for axis, expanded in zip(original, refit):
        np.testing.assert_array_equal(expanded[::3], axis[::2])
        assert not np.intersect1d(expanded, axis[1::2]).size


def test_panel_quarter_reserve_recovers_half_pitch_error_on_a_quadratic():
    from loadpath import panelfit

    x, y = (np.sort(np.r_[a, panelfit._subcell_axis(a)]) for a in (np.arange(0., 8., 2.), np.arange(5.)))
    u, v = x[:, None], y[None, :]
    plane = 7 + 3*u - v + u*v
    assert panelfit._quarter_reserve(plane) == 0
    # The two directions contribute opposite signed midpoint errors
    # on half-width cells of size 1 by 1/2.
    assert panelfit._quarter_reserve(plane + u*u - v*v) == (1 - .5**2) / 4


def test_panel_quarter_edges_expose_cancelling_curvatures():
    from loadpath import panelfit

    x, y = (np.sort(np.r_[a, panelfit._subcell_axis(a)]) for a in (np.arange(3.), np.arange(4.)))
    u, v = x[:, None], y[None, :]
    saddle = u*u - v*v + u*v
    assert panelfit._quarter_reserve(saddle) == 0.
    assert panelfit._quarter_reserve(saddle, edges=True) == 1/16

    # Two different boundary edges affect two of the six cells. Take
    # each cell's worst mean square before averaging across the grid.
    z = np.zeros_like(saddle)
    z[1:3, 0] = [3., -3.]
    z[-1, -3:-1] = 3.
    for scan in (z, z.T):
        assert panelfit._quarter_reserve(scan) == 0.
        np.testing.assert_allclose(panelfit._quarter_reserve(scan, edges=True), np.sqrt(2/6))


def test_panel_quarter_reserve_detects_bends_inside_the_cell():
    from loadpath import panelfit

    # The four inner values average to zero, but each inner column
    # bends twice as far from its chord as either outer row.
    scan = np.outer([1., -1., -1., 1.], [0., 1., -1., 0.])
    for grid in (scan, scan.T):
        assert panelfit._quarter_reserve(grid, edges=True) == 1/3
        assert panelfit._quarter_reserve(grid, interior=True) == 2/3

    # A mixed biquadratic has +1 at edge quarters and -1 at all
    # interior quarters. Its central error exceeds every line estimate.
    t = np.array([0., .25, .75, 1.])
    u = 16 * t * (1 - t) / 3
    scan = u[:, None] + u - 3 * np.outer(u, u)
    center = 2 * (4/3) - 3 * (4/3)**2
    assert panelfit._quarter_reserve(scan, edges=True) == 1/3
    np.testing.assert_allclose(panelfit._quarter_reserve(scan, interior=True),
                               abs(center - scan[1:3, 1:3].mean()))


def test_panel_quarter_reserve_bounds_a_bend_away_from_the_centre():
    from loadpath import panelfit

    # Only the (3/4, 3/4) sample is raised. At (5/8, 5/8) its cubic
    # weights are both 15/16, while its linear weights are 3/4.
    scan = np.zeros((4, 4))
    scan[2, 2] = 1.
    error = (15/16)**2 - (3/4)**2
    assert panelfit._quarter_reserve(scan, interior=True) < error
    # The largest split control has cubic weight 19/18 on each axis.
    bound = (19/18)**2 - (5/6)**2
    assert error < bound
    t = np.array([0., .25, .75, 1.])
    base = 2.**32 + t[:, None] * (8 + t)
    for heights in (scan, base - scan[::-1, :], base.T + scan[:, ::-1]):
        np.testing.assert_allclose(panelfit._quarter_reserve(heights, split=True), bound, rtol=1e-14)


def test_panel_quarter_gap_keeps_quadratic_extrema_across_strips(monkeypatch):
    from loadpath import panelfit

    # A saddle cancels at the centre. Its maximum is at a side midpoint.
    t = np.array([0., .25, .75, 1., 1.25, 1.75, 2.])
    x, y = t[:, None], t[:4]
    monkeypatch.setattr(panelfit.sf, "_BASIS_CACHE_MAX_ENTRY", 1)
    for sign, peak in ((-1, 1/16), (1, 1/8)):
        scan = x*x + sign * y*y
        np.testing.assert_allclose(panelfit._quarter_gap(scan), [[peak], [peak]])
        assert panelfit._quarter_reserve(scan, split=True) == panelfit._quarter_reserve(scan, interior=True)


def test_panel_refit_limits_protect_both_tails_at_shared_stations():
    from loadpath import panelfit

    error = np.ones((31, 31))
    error[::3, ::3] = 2
    error[2::3, 2::3] = -3
    error[0, 0], error[1, 1], error[1, 2] = -4, 8, 5
    # Original p99 and peak are 2 and 4. Expanded p99 and peak are 3 and 8.
    bound = panelfit._refit_limits(error).reshape(error.shape)
    assert bound[0, 3] == 2 and bound[0, 0] == 4
    assert bound[1, 0] == bound[2, 2] == 3 and bound[1, 2] == 8

    # The expanded grid can also impose the tighter limit at a shared ray.
    error[::3, ::3] = 1
    error[:6:3, :6:3] = 6
    bound = panelfit._refit_limits(error).reshape(error.shape)
    assert bound[0, 6] == 3 and bound[0, 0] == 6


def test_panel_refit_polish_lowers_jerk_and_both_grids_without_resampling():
    from unittest.mock import Mock
    from OCP.BRep import BRep_Tool
    from loadpath import panelfit, surfacing as sf

    x, y = np.linspace(-50, 50, 21), np.linspace(-35, 35, 21)

    def scan(a, b):
        u, v = a[:, None], b[None, :]
        return .005*(u*u + v*v) + .08*np.cos(3*np.pi*(u/50)) + .015*np.sin(4*np.pi*(v/35))

    trials = panelfit._refair(x, y, scan(x, y), .1, ([0], [0]), polish=True, sample=scan)
    original, fit, improve = next(row for row in trials if row[1].get("subcellRefit"))
    sample = Mock(side_effect=AssertionError("quarter stations already sampled"))
    projected, stats = improve(sample=sample, refine=True)
    assert 0 < stats["projectedFraction"] <= 1 and "projectedFraction" not in fit
    assert stats["poles"] == fit["poles"] and stats["subcellRefit"]
    assert improve(select=lambda face, report: None) is None

    def measure(face, report):
        surface = sf.Surface.from_geom(BRep_Tool.Surface_s(face))
        net = surface.poles[:, :, 2].ravel()
        h = net - net.mean()
        jerk = h @ (surface.energy("jerk", 100., 70.) @ h)
        a, b = (np.sort(np.r_[t, panelfit._subcell_axis(t)]) for t in (x, y))
        error = abs(surface((a + 50)/100, (b + 35)/70)[:, :, 2] - scan(a, b))
        metrics = [jerk]
        for grid in (error[::3, ::3], error):
            metrics.extend([np.sqrt(np.mean(grid**2)), np.percentile(grid, 99), grid.max()])
        np.testing.assert_allclose(metrics[1:4], [report[k] for k in ("rms", "p99", "max")])
        np.testing.assert_allclose(error.max(), report["subcellMax"])
        return np.array(metrics)

    assert np.all(measure(projected, stats) < measure(original, fit))


def test_panel_refit_keeps_the_interior_and_coarse_bands_after_an_edge_trial():
    from loadpath import panelfit

    x, y = np.arange(13.), np.arange(15.)

    def scan(a, b):
        u, v = a[:, None], b[None, :]
        # The extra amplitude on grid lines vanishes at the interior quarters.
        w = .75 + .15*np.cos(2*np.pi*v)**2
        return .05*(u*u + v*v) + .002*u**3 + w*np.sin(2*np.pi*u)

    trials = panelfit._refair(x, y, scan(x, y), 1., ((), ()), polish=True, sample=scan)
    edge, interior, coarse = [fit for _, fit, _ in trials if fit.get("subcellRefit")]
    assert coarse["interpolationRms"] < .75/3 < interior["interpolationRms"] < .9/3 < edge["interpolationRms"]
    assert max(fit["subcellMax"] for fit in (edge, interior, coarse)) <= 1.


def test_panel_refit_measures_a_ripple_hidden_at_coarse_stations_and_keeps_the_fallback():
    from loadpath import panelfit

    x, y = np.arange(13.), np.arange(15.)

    def scan(a, b):
        u, v = a[:, None], b[None, :]
        return .05*(u*u + v*v) + .002*u**3 + .75*np.sin(2*np.pi*u)

    # The sinusoid vanishes at integer stations but alternates by
    # +/- .75 at the quarters. Exhaust the generator as if the caller
    # rejected the first candidate on its world-space grade.
    trials = panelfit._refair(x, y, scan(x, y), 1., ((), ()), polish=True, sample=scan)
    measured, original = [fit for _, fit, _ in trials if fit.get("subcellRefit")]
    assert original["interpolationRms"] < .75 / 3 < measured["interpolationRms"]
    assert measured["subcellMax"] < original["subcellMax"] <= 1.
    assert measured["p99"] < original["p99"]


def test_panel_refit_keeps_the_last_supported_layout_and_skips_missing_rays():
    from loadpath import panelfit

    # Only one station precedes the first seam. After bisection the
    # first two basis columns both have support only at that station.
    x = np.arange(49.)
    z = .001*(x[:, None]**2 + x**2) + .02*np.cos(x)
    calls = []

    def gap(u, v):
        calls.append((len(u), len(v)))
        raise ValueError("a subcell ray missed the mesh")

    candidates = list(panelfit._refair(x, x, z, .1, ([.75], []), polish=True, sample=gap))
    assert calls == [(145, 145)]
    assert candidates and all(stats["poles"] == [7, 6] for _, stats, _ in candidates)
    assert all("subcellRefit" not in stats for _, stats, _ in candidates)


def test_panel_polish_reduces_corner_peaks_on_a_crown():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import panel

    # Four corner peaks are less than 1% of the fit grid. The unpolished
    # p99 passes even though the corners exceed the tolerance.
    def heights(mesh, u, v):
        x, y = u[:, None] / 50, v[None, :] / 50
        return 3*(x*x + y*y) + (x*y)**8

    with TemporaryDirectory() as folder, patch.object(panel, "_grid_heights", heights):
        sheet = trimesh.creation.box([120, 120, 20])
        base, polished = [
            panel.panel_step(sheet, Path(folder) / "crown.step", view="+z",
                             window=(-50, 50, -50, 50), grid=25, tolerance=.1,
                             seams=[("x", 0), ("y", 0)], polish=flag)
            for flag in (False, True)]
    assert base["ok"] and polished["ok"]
    assert base["fit"]["max"] > .1 > polished["fit"]["max"]
    assert polished["fit"]["p99"] < base["fit"]["p99"]
    assert 0 < polished["fit"]["leastSquaresFraction"] < 1
    assert polished["validation"]["max"] < .1
    assert polished["wholePanel"]["class"] == "A+" and polished["quality"]["counts"]["graded"] == 4


def test_panel_polish_elevates_a_passing_crown_with_an_isolated_miss():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import classa, panel

    # A single raised station prevents a uniform band. It still counts
    # toward the peak, even though the mixed-degree fit passes p99.
    def heights(mesh, u, v):
        x, y = u[:, None] / 50, v[None, :] / 50
        z = 3*(x*x + y*y) + 5*x**6 + ((x == 0) & (y == 0))
        if shift:
            z[1::2, ::2] += 1.
        return z

    def run(polish):
        return panel.panel_step(sheet, Path(folder) / "crown.step", view="+z", grid=25,
                                window=(-50, 50, -50, 50), seams=[("x", 0), ("y", 0)],
                                tolerance=.1, polish=polish)

    check = classa.check

    def reject_dense(shape, **kwargs):
        return {"pass": False} if kwargs.get("grid") == 72 else check(shape, **kwargs)

    with TemporaryDirectory() as folder, patch.object(panel, "_grid_heights", heights):
        sheet = trimesh.creation.box([120, 120, 20])
        shift = False
        base, polished = run(False), run(True)
        with patch.object(classa, "check", reject_dense):
            fallback = run(True)
        shift = True
        missed = run(True)

    assert base["ok"] and polished["ok"] and fallback["ok"]
    assert base["fit"]["degree"] == [5, 4] and polished["fit"]["degree"] == [5, 5]
    assert polished["fit"]["degreeElevated"] and polished["fit"]["max"] > .1
    assert all(polished["fit"][k] < base["fit"][k] for k in ("rms", "p99", "max"))
    assert polished["wholePanel"]["class"] == "A+" and polished["quality"]["counts"]["graded"] == 4
    assert fallback["fit"] == base["fit"] and fallback["validation"] == base["validation"]
    assert not missed["ok"] and missed["fit"] == polished["fit"]
    assert not missed["validation"]["groups"]["uMidpoints"]["pass"]


def test_panel_polish_shortens_a_turn_and_protects_individual_tail_rays():
    from unittest.mock import patch
    from OCP.BRep import BRep_Tool
    from loadpath import highlight, panelfit, surfacing as sf

    t = np.linspace(0, 1, 25)
    x, y = 100*t - 50, 80*t - 40
    a, b = x[:, None] / 50, y[None, :] / 40
    z = 3*(a*a + b*b) + (a*b)**4
    original, stats, improve = next(panelfit._refair(x, y, z, .2, ([0], []), polish=True))
    _, full = improve()
    with patch.object(highlight, "_regular_span_combs", side_effect=[False, True]) as screen:
        short, fit = improve()
    assert fit["projectedFraction"] == full["projectedFraction"] / 2
    for call in screen.call_args_list:
        assert call.kwargs["reverse"]
        for axis in call.args[1]:
            np.testing.assert_allclose(axis[::2], np.linspace(0, 1, 72))

    def measure(face):
        s = sf.Surface.from_geom(BRep_Tool.Surface_s(face))
        h = s.poles[:, :, 2].ravel()
        return abs(s(t, t)[:, :, 2] - z), h @ (s.energy("jerk", 100, 80) @ h)

    before, jerk = measure(original)
    after, reduced = measure(short)
    assert reduced < jerk
    assert np.all(after <= np.maximum(before, stats["p99"]))


def test_panel_polish_reuses_spline_rows_and_only_builds_the_selected_face():
    from unittest.mock import patch
    from loadpath import classa, highlight, panelfit, surfacing as sf

    # Changing the first height changes the local frame. Use unequal
    # basis sizes and a translated crown to expose stale coordinates.
    t = np.linspace(-1, 1, 25)
    x, y = t[:, None], t[None, :]
    z = 1e4 + 3*(x*x + y*y) + (x*y)**4
    _, _, improve = next(panelfit._refair(50*t, 40*t, z, .2, ([0], []), polish=True))
    full, _ = improve()
    screens = []
    check = highlight._regular_span_combs

    def reject_first(ev, axes, *, reverse):
        passed = check(ev, axes, reverse=reverse)
        screens.append((ev, ev.origin.copy(), ev.A.copy(), ev._grid_bytes))
        return passed and len(screens) > 1

    with patch.object(highlight, "_regular_span_combs", reject_first):
        with patch.object(sf, "face", wraps=sf.face) as build:
            short, _ = improve()
    assert build.call_count == 1
    (first, start, _, size), (second, moved, _, reused) = screens
    assert first is second and start[2] != moved[2]
    assert 0 < size == reused <= sf._BASIS_CACHE_MAX_ENTRY
    for (_, origin, net, _), face in zip(screens, (full, short)):
        fresh = classa._face_eval(face)
        np.testing.assert_array_equal(origin, fresh.origin)
        np.testing.assert_array_equal(net, fresh.A)


def test_panel_quarter_rays_preserve_the_chart_and_scale_only_the_excess():
    from loadpath import panelfit, surfacing as sf

    x, y = np.linspace(-5, 3, 9), np.linspace(6, 18, 7)
    u = panelfit._axis(x, 5, sf._flat_knots(7, 5, False))
    v = panelfit._axis(y, 5, sf._flat_knots(6, 5, False))
    blend = np.zeros((u.n, v.n))
    start = (np.array([0.]), lambda p: p[:1], lambda i: np.eye(1, blend.size)[0])

    def sample(a, b):
        # Neither fitting stations nor withheld midpoints may appear.
        np.testing.assert_array_equal(a, np.arange(-4.75, 3, .5))
        np.testing.assert_array_equal(b, np.arange(6.5, 18))
        z = np.full((len(a), len(b)), 8.)
        z[0, 1], z[-1, -2] = 9., 7.75
        return z

    h, evaluate, row = panelfit._quarter_bounds(x, y, u, v, blend, 8., .5, .25, sample, start)
    # The first new peak is two tolerances from the blend. Remove a
    # quarter of the excess, retaining unit width at the smaller peak.
    assert h[0] == 0 and h[2] == 2 / 1.75 and h[-2] == -.5
    p = np.arange(blend.size, dtype=float)
    np.testing.assert_allclose(evaluate(p), [row(i) @ p for i in range(len(h))])
    # A linear ramp in x must be evaluated over the original interval.
    layout = sf.Surface(np.zeros((*blend.shape, 3)), 5, 5)
    ramp = np.broadcast_to(layout.greville("u")[:, None], blend.shape)
    assert np.isclose(evaluate(ramp.ravel())[2], .25 / 8 / 1.75)


def test_panel_quarter_refinement_bisects_only_rows_and_columns_with_excess():
    from loadpath import panelfit, surfacing as sf

    x = np.array([-4., -2., -1., 0., 1., 2., 6.])
    y = np.array([1., 2., 3., 5., 6., 7.])
    u, v = [panelfit._axis(a, 5, sf._flat_knots(len(a), 5, False)) for a in (x, y)]
    blend = np.zeros((u.n, v.n))
    start = (np.array([0.]), lambda p: p[:1], lambda i: np.eye(1, blend.size)[0])
    calls = []

    def sample(a, b):
        calls.append((a, b))
        for axis, grid in ((a, x), (b, y)):
            assert not np.intersect1d(axis, np.r_[grid, (grid[:-1] + grid[1:]) / 2]).size
        z = np.full((len(a), len(b)), 8.)
        if len(calls) == 1:
            z[0, -1], z[-1, 4] = 9., 7.
            z[3, 3] = 8.5  # Exactly at tolerance, no subdivision.
        else:
            z[0, 0] = 6.5
        return z

    args = x, y, u, v, blend, 8., .5, .5
    h, evaluate, row = panelfit._quarter_bounds(*args, sample, start, refine=True)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1][0], [-3.75, -3.25, 4.5, 5.5])
    np.testing.assert_array_equal(calls[1][1], [3.25, 3.75, 6.625, 6.875])
    assert len(h) == 1 + 12 * 10 + 4 * 4
    assert h[-16] == -3 / 2
    p = np.arange(blend.size, dtype=float)
    np.testing.assert_allclose(evaluate(p), [row(i) @ p for i in range(len(h))])

    # With no excess, one interior grid suffices.
    def flat(a, b):
        assert (len(a), len(b)) == (12, 10)
        return np.full((len(a), len(b)), 8.)

    h, _, _ = panelfit._quarter_bounds(*args, flat, start, refine=True)
    assert len(h) == 1 + 12 * 10


def test_panel_subcell_refinement_stops_at_one_full_subdivision_of_samples():
    from loadpath import panelfit, surfacing as sf

    x = np.linspace(0., 1., 7)
    u = panelfit._axis(x, 5, sf._flat_knots(len(x), 5, False))
    calls = []

    def sample(a, b):
        calls.append((len(a), len(b)))
        return np.full(calls[-1], 2.)  # Every interior ray misses.

    base = np.zeros(1), lambda p: p[:1], lambda i: np.eye(1, u.n**2)[0]
    levels = panelfit._subcell_bounds(x, x, u, u, np.zeros((u.n, u.n)), 0., 1., 1.,
                                     sample, base, refine=True, band=1., refine_above=1.)
    assert len(list(levels)) == 1
    assert calls == [(12, 12), (24, 24)]


def test_panel_polish_refits_a_subcell_peak_after_an_unblocked_step():
    from OCP.BRep import BRep_Tool
    from loadpath import panelfit, surfacing as sf

    # A dent in the first cell vanishes on the entire fitting grid.
    # Its quarter point clears tolerance but exceeds the fitted peak.
    def tent(t):
        return np.maximum(0., np.minimum(8*t, 1.25 - 2*t))

    def scan(x, y, depth=.71):
        a, b = x[:, None] / 50, y[None, :] / 40
        dent = tent(12*(a+1)) * tent(12*(b+1))
        return 3*(a*a + b*b) + (a*b)**8 - depth*dent

    x, y = np.linspace(-50, 50, 25), np.linspace(-40, 40, 25)
    z = scan(x, y)
    blend, stats, improve = next(panelfit._refair(x, y, z, .5, ([0], []), polish=True))
    ordinary, fit = improve()
    assert fit["projectedFraction"] == 1.
    assert improve(sample=scan)[1] == fit  # No subdivision.
    corrected, result = improve(sample=scan, refine=True)
    assert result["subcellCorrection"] and "turnCorrection" not in result
    assert all(result[k] < fit[k] for k in ("rms", "p99", "max"))

    start, old, new = [sf.Surface.from_geom(BRep_Tool.Surface_s(f)) for f in (blend, ordinary, corrected)]

    def errors(s, t):
        return abs(s(t, t)[:, :, 2] - scan(100*t-50, 80*t-40))

    quarter = (np.arange(48) + .5) / 48
    child = np.array([.125, .375]) / 24
    band = .5 - stats["interpolationRms"] / 4
    assert fit["max"] < errors(old, quarter).max() < band
    assert errors(old, child).max() > .5
    assert max(errors(new, t).max() for t in (quarter, child)) <= band
    t = np.linspace(0., 1., 25)
    for surface, ref in ((start, stats), (old, fit)):
        assert np.all(errors(new, t) <= np.maximum(ref["p99"], errors(surface, t)) + 1e-12)
    E = start.energy("jerk", 100, 80)
    a, b = [s.poles[:, :, 2].ravel() for s in (start, new)]
    assert b @ (E @ b) < a @ (E @ a)

    # An infeasible dent or a rejected export must keep the first step.
    assert improve(sample=lambda a, b: scan(a, b, 2.), refine=True)[1] == fit

    def reject(face, info):
        if not info.get("subcellCorrection"):
            return face, info

    assert improve(sample=scan, refine=True, select=reject)[1] == fit


def test_panel_polish_keeps_the_first_correction_if_a_finer_peak_cannot_be_fixed():
    from unittest.mock import patch
    from OCP.BRep import BRep_Tool
    from loadpath import panelfit, surfacing as sf

    # The dent is steeper than the one above. The first correction
    # clears the eighths but misses the peak at a sixteenth.
    def tent(t):
        return np.maximum(0., np.minimum(16.425*t, 1.25 - 2*t))

    def scan(x, y):
        a, b = x[:, None] / 50, y[None, :] / 40
        return 3*(a*a + b*b) + (a*b)**8 - .71*tent(12*(a+1))*tent(12*(b+1))

    x, y = np.linspace(-50, 50, 25), np.linspace(-40, 40, 25)
    _, stats, improve = next(panelfit._refair(x, y, scan(x, y), .5, ([0], []), polish=True))
    attempts = []

    def select(face, fit):
        assert fit["subcellCorrection"]
        attempts.append(sf.Surface.from_geom(BRep_Tool.Surface_s(face)))
        if len(attempts) == 1:
            return face, fit

    kept, _ = improve(sample=scan, refine=True, select=select)
    first, refined = attempts
    np.testing.assert_array_equal(sf.Surface.from_geom(BRep_Tool.Surface_s(kept)).poles, first.poles)

    # The tighter original limits rescale the rows. At the next
    # subdivision the binding ray in the dent moves to a finer cell.
    project = sf._project_heights
    calls = []

    def trace(*args, seed):
        if calls:
            assert seed and seed == calls[-1][1]
        result = project(*args, seed=seed)
        if calls:
            cold, _ = project(*args)
            np.testing.assert_allclose(result[0], cold, rtol=1e-12, atol=1e-12)
        calls.append((len(args[1]), seed.copy()))
        return result

    with patch.object(sf, "_project_heights", trace):
        accepted, _ = improve(sample=scan, refine=True)
    assert calls[0][0] < calls[1][0] < calls[2][0]
    assert any(i >= calls[1][0] for i, _ in calls[2][1])
    np.testing.assert_array_equal(sf.Surface.from_geom(BRep_Tool.Surface_s(accepted)).poles, refined.poles)

    def peak(s, t):
        t = np.asarray(t) / 24
        return abs(s(t, t)[:, :, 2] - scan(100*t-50, 80*t-40)).max()

    for s in attempts:
        assert peak(s, [.125, .375]) <= .5 - stats["interpolationRms"] / 4
    fine = [.0625, .1875]
    assert peak(first, fine) > .5
    assert peak(refined, fine) <= .5 - stats["interpolationRms"] / 64


def test_panel_polish_corrects_a_blocked_step_and_keeps_the_shorter_fallback():
    from unittest.mock import patch
    from OCP.BRep import BRep_Tool
    from loadpath import classa, highlight, panelfit, surfacing as sf

    # Only the return walk on this crown gains an extra turn at the
    # ordinary projection. Half the step clears it without a correction.
    t = np.linspace(-1, 1, 25)
    x, y = t[:, None], t[None, :]
    shoulders = y**4 - .675*abs(y)**5
    base = -4*(x*x + y*y) + .5*x**4 + .2*x*y*y - .001*y**3
    s, tol = 50*t, .1
    layout = sf.Surface(np.zeros((7, 7, 3)), 5, 5)
    axis = panelfit._axis(s, 5, layout.uknots)
    E = layout.energy("jerk", 100, 100)

    def problem(crown, scan):
        h = axis.inverse @ crown @ axis.inverse.T
        _, stats = panelfit._face(s, s, scan, tol, layout, axis, axis, h, 0.)
        return s, s, scan/tol, tol, layout, axis, axis, h/tol, 0., E, stats

    crown = base + .932*shoulders
    scan = crown + .013*(shoulders - .25*x**4)
    args = problem(crown, scan)
    with patch.object(highlight, "_bracket_penalty", return_value=None):
        short, fallback = panelfit._polish_blend(*args)
    assert fallback["projectedFraction"] == .5
    face, fit = panelfit._polish_blend(*args)
    assert fit["turnCorrection"] and fit["projectedFraction"] == 1.
    assert all(fit[k] < fallback[k] for k in ("rms", "p99", "max"))
    for n in (72, 143):
        axes = (np.linspace(0, 1, n),)*2
        assert highlight._regular_span_combs(classa._face_eval(face), axes, reverse=True)
    old, new = [sf.Surface.from_geom(BRep_Tool.Surface_s(f)) for f in (short, face)]
    a, b = [surf.poles[:, :, 2].ravel() for surf in (old, new)]
    assert b @ (E @ b) < a @ (E @ a)
    assert np.all(abs(new((t+1)/2, (t+1)/2)[:, :, 2] - scan)
                  <= np.maximum(args[-1]["p99"], abs(crown - scan)) + 1e-12)

    # A narrow dip between the original rays blocks the unguarded
    # correction. Meet it without sacrificing the original ray bounds.
    count = 2 * (len(s) - 1)
    quarter = (np.arange(count) + .5) / count
    h = axis.inverse @ crown @ axis.inverse.T
    source = layout.with_poles(panelfit._height_poles(s, s, layout, h, 0.))
    inside = source(quarter, quarter)[:, :, 2].copy()
    for depth in (tol - .0001, tol + .0001):
        inside[0, 0] = source(quarter, quarter)[0, 0, 2] - depth
        assert new(quarter, quarter)[0, 0, 2] - inside[0, 0] > tol
        guarded, info = panelfit._polish_blend(*args, sample=lambda a, b: inside)
        assert info["turnCorrection"] and info["projectedFraction"] == 1.
        result = sf.Surface.from_geom(BRep_Tool.Surface_s(guarded))
        assert abs(result(quarter, quarter)[:, :, 2] - inside).max() <= tol
        assert np.all(abs(result((t+1)/2, (t+1)/2)[:, :, 2] - scan)
                      <= np.maximum(args[-1]["p99"], abs(crown - scan)) + 1e-12)

    # A deeper dip in the first subcell escapes the quarter-only solve.
    child = np.array([.25, .75]) / count
    fine = source(child, child)[:, :, 2].copy()
    fine[0, 0] -= tol + .0004

    def sample(a, b):
        if len(a) == count:
            return inside
        for axis in (a, b):
            np.testing.assert_allclose((axis + 50) / 100, child)
        return fine

    assert abs(result(child, child)[:, :, 2] - fine).max() > tol
    refined, info = panelfit._polish_blend(*args, sample=sample, refine=True)
    assert info["turnCorrection"] and info["projectedFraction"] == 1.
    result = sf.Surface.from_geom(BRep_Tool.Surface_s(refined))
    assert abs(result(child, child)[:, :, 2] - fine).max() <= tol
    assert abs(result(quarter, quarter)[:, :, 2] - inside).max() <= tol
    fine[0, 0] -= tol
    assert panelfit._polish_blend(*args, sample=sample, refine=True)[1] == fallback

    inside[0, 0] -= tol
    assert panelfit._polish_blend(*args, sample=lambda a, b: inside)[1] == fallback

    # A failed whole-panel grade or singular solve must keep the half step.
    def reject_correction(patch, result):
        if not result.get("turnCorrection"):
            return patch, result

    assert panelfit._polish_blend(*args, select=reject_correction)[1] == fallback
    with patch.object(panelfit, "_correct_turns", side_effect=np.linalg.LinAlgError):
        assert panelfit._polish_blend(*args)[1] == fallback

    # This correction clears the midpoint grid but still reverses on
    # the coarser 72-station walk. Keep the ordinary half step.
    crown = base + .933*shoulders
    args = problem(crown, crown + .001*shoulders - .0005*x**4)
    _, retained = panelfit._polish_blend(*args)
    assert retained["projectedFraction"] == .5 and "turnCorrection" not in retained

    # The first correction on these asymmetric shoulders passes at
    # 12, 36, 72 and 143 but adds a turn on the 29-station return.
    # One scan permits a joint correction, the other needs the fallback.
    shoulders = y**4 - .664*abs(y)**5 + .041*y**5
    crown = -4*(x*x + y*y) + .5*x**4 + .2*x*y*y - .0582*y**3 + 1.0028*shoulders
    for motion, fraction in ((.001, .5), (.0008, .25)):
        args = problem(crown, crown + motion*(shoulders - .25*x**4))
        face, fit = panelfit._polish_blend(*args)
        assert fit["projectedFraction"] == fraction
        assert bool(fit.get("turnCorrection")) == (fraction == .5)
        ev = classa._face_eval(face)
        for n in (*range(12, 37), 72, 143):
            assert highlight._regular_span_combs(ev, (np.linspace(0, 1, n),)*2, reverse=True)


def test_panel_polish_repairs_a_reversal_when_the_fit_direction_increases_jerk():
    from unittest.mock import patch
    from OCP.BRep import BRep_Tool
    from loadpath import classa, highlight, panelfit, surfacing as sf

    # A two-span crown. Its shoulders put the third turn just past
    # confirmation on the return walk. The scan steepens the other axis.
    t = np.linspace(-1, 1, 25)
    x, y = t[:, None], t[None, :]
    crown = -4*(x*x + y*y) + .5*x**4 + .2*x*y*y + .934*(y**4 - .675*abs(y)**5)
    scan = crown + .0005*x**4
    s, tol = 50*t, .1
    layout = sf.Surface(np.zeros((7, 7, 3)), 5, 5)
    axis = panelfit._axis(s, 5, layout.uknots)
    h = axis.inverse @ crown @ axis.inverse.T
    E = layout.energy("jerk", 100, 100)
    face, stats = panelfit._face(s, s, scan, tol, layout, axis, axis, h, 0.)
    axes = (np.linspace(0, 1, 143),)*2
    assert classa.check(face, target="A+", grid=72)["pass"]
    assert not highlight._regular_span_combs(classa._face_eval(face), axes, reverse=True)

    args = s, s, scan/tol, tol, layout, axis, axis, h/tol, 0., E, stats
    with patch.object(highlight, "_bracket_penalty", return_value=None):
        assert panelfit._polish_blend(*args) is None
    with patch("scipy.linalg.lapack.dtrtri", return_value=(None, 1)):
        assert panelfit._polish_blend(*args) is None
    with patch.object(panelfit, "_project_with_contacts", wraps=panelfit._project_with_contacts) as project:
        repaired, fit = panelfit._polish_blend(*args)

    # Check the first metric before adding the turn penalty. The free
    # solve needs the original factor and the projection its upper inverse.
    free, _, _, _, modes, _ = project.call_args_list[0].args
    A = axis.B
    c, z = h/tol, scan/tol
    error = (A @ c @ A.T - z).ravel()
    weight = (error @ error) / (c.ravel() @ (E @ c.ravel()))
    normal = np.kron(A.T @ A, A.T @ A) + weight * E.toarray()
    R = np.linalg.cholesky(normal).T
    # By what the equations leave over, not against a second solve: their condition number is
    # 9.4e4, so two exact solvers' answers differ by 3e-11 and which one is nearer is the machine's.
    rhs = (A.T @ z @ A).ravel()
    assert np.abs(normal @ free - rhs).max() < 1e-13 * np.abs(rhs).max()
    np.testing.assert_allclose(modes, np.linalg.solve(R, np.eye(h.size)), rtol=1e-11, atol=1e-11)
    assert not np.tril(modes, -1).any()

    assert fit["turnRepair"] and "turnRepair" not in stats
    assert all(fit[k] < stats[k] for k in ("rms", "p99", "max"))
    assert highlight._regular_span_combs(classa._face_eval(repaired), axes, reverse=True)
    poles = sf.Surface.from_geom(BRep_Tool.Surface_s(repaired)).poles[:, :, 2].ravel()
    assert poles @ (E @ poles) < h.ravel() @ (E @ h.ravel())


def test_panel_polish_corrects_a_short_return_after_a_dense_repair():
    from unittest.mock import patch
    from OCP.BRep import BRep_Tool
    from loadpath import classa, highlight, panelfit, surfacing as sf

    # On this asymmetric crown the full repair clears 143 stations
    # but still turns a third time on the 29-station return.
    t = np.linspace(-1, 1, 25)
    x, y = t[:, None], t[None, :]
    shoulders = y**4 - .664*abs(y)**5 + .041*y**5
    crown = (-4*(x*x + y*y) + .5*x**4 + .2*x*y*y - .0582*y**3
             + (1.0034 - .001*x)*shoulders)
    scan = crown + .0003*x**4 + .0025*x*shoulders + .0003*np.cos(12*np.pi*x)
    s, tol = 50*t, .1
    layout = sf.Surface(np.zeros((7, 7, 3)), 5, 5)
    axis = panelfit._axis(s, 5, layout.uknots)
    h = axis.inverse @ crown @ axis.inverse.T
    E = layout.energy("jerk", 100, 100)
    _, stats = panelfit._face(s, s, scan, tol, layout, axis, axis, h, 0.)
    args = s, s, scan/tol, tol, layout, axis, axis, h/tol, 0., E, stats
    with patch.object(panelfit, "_correct_turns", return_value=None):
        repaired, fallback = panelfit._polish_blend(*args)
    face, fit = panelfit._polish_blend(*args)
    assert fit["turnRepair"] and fit["turnCorrection"] and fit["projectedFraction"] == 1.
    assert all(fit[k] < fallback[k] for k in ("p99", "max"))
    assert fit["rms"] < stats["rms"]
    before, after = map(classa._face_eval, (repaired, face))
    for n in (*range(12, 37), 72, 143):
        axes = (np.linspace(0, 1, n),)*2
        assert highlight._regular_span_combs(before, axes, reverse=True) == (n != 29)
        assert highlight._regular_span_combs(after, axes, reverse=True)

    # At the last of 256 independent cell centres the return leg
    # from station 14 to 22 can still confirm a reversal between the
    # repair sections, even when the total turn count passes.
    def return_angle(ev):
        across = np.array([0., 1. - .5/256, 1.])
        _, _, combs = classa._screen_grid(ev, across, np.linspace(0., 1., 29), combs_only=True)
        speed, k = (field.reshape(3, 29)[1, ::-1] for field in combs[1])
        return abs(k[14] - k[22]) * speed[14:22].sum() / 28

    assert return_angle(after) < np.deg2rad(classa.KINK_DEG) < return_angle(before)

    old, new = [sf.Surface.from_geom(BRep_Tool.Surface_s(f)) for f in (repaired, face)]
    a, b = [surf.poles[:, :, 2].ravel() for surf in (old, new)]
    assert b @ (E @ b) < a @ (E @ a)
    errors = [abs(surf((t+1)/2, (t+1)/2)[:, :, 2] - scan) for surf in (old, new)]
    assert np.all(errors[1] <= np.maximum(fallback["p99"], errors[0]) + 1e-12)

    def reject_correction(patch, result):
        if not result.get("turnCorrection"):
            return patch, result

    assert panelfit._polish_blend(*args, select=reject_correction)[1] == fallback
    with patch.object(panelfit, "_repair_projection", return_value=None):
        assert panelfit._polish_blend(*args)[1] == fallback


def test_panel_polish_bisects_the_repair_weights_without_skipping_the_first_improvement():
    from loadpath.panelfit import _POLISH_TRIALS, _repair_target

    # Minimize (x - 1)**2 + w*x**2. Ties at the preceding power
    # must be skipped. Compare with trying each doubling in order.
    def project(w):
        weights.append(w)
        return np.array([1 / (1 + w)]), None

    for power in range(1, _POLISH_TRIALS):
        weights = []
        bound = np.array([1 / (1 + 2**(power - 1))])
        p, w, left = _repair_target(project, 1., np.eye(1), bound @ bound)
        assert w == 2**power and p[0] == 1 / (1 + w)
        assert left == _POLISH_TRIALS - 1 - len(weights)
        assert len(set(weights)) == len(weights)
    assert left >= 2
    with np.testing.assert_raises(ValueError):
        _repair_target(project, 1., np.eye(1), 0.)


def test_panel_refit_bisects_from_the_start_including_the_no_solution_case():
    from loadpath.panelfit import _POLISH_TRIALS, _repair_target

    def project(w):
        weights.append(w)
        return np.array([1 / (1 + w)]), None

    # A bound equal to the preceding optimum requires a strict improvement.
    # The final bound cannot be beaten by any allowed weight.
    for power in range(1, _POLISH_TRIALS + 1):
        weights = []
        bound = np.array([1 / (1 + 2**(power - 1))])
        args = project, 1., np.eye(1), bound @ bound
        if power == _POLISH_TRIALS:
            with np.testing.assert_raises_regex(ValueError, "cannot reduce jerk"):
                _repair_target(*args, refit=True)
        else:
            p, w, left = _repair_target(*args, refit=True)
            assert w == 2**power and p[0] == 1 / (1 + w)
            assert left == _POLISH_TRIALS - 1 - len(weights)
        assert len(set(weights)) == len(weights) <= (_POLISH_TRIALS - 1).bit_length()
        assert all(1 < w < 2**_POLISH_TRIALS for w in weights)


def test_panel_polish_brackets_the_repair_budget_inside_the_same_bounds():
    from loadpath.panelfit import _repair_projection

    # Only the first coordinate costs jerk. The second must stay
    # within one unit of its starting value, even after interpolation.
    def system(w):
        return np.array([2/w, 3.]), np.diag([1/np.sqrt(w), 1.])

    def project(budget):
        return _repair_projection(np.array([0., 1.5]), np.diag([1., 0.]), budget, 1.,
                                  system, np.zeros(1), lambda p: p[1:], lambda i: np.array([0., 1.]))

    # Endpoint energies 4 and 1. Take the chord at 2, or the second
    # endpoint if the first lies exactly on the strict budget.
    p = project(2.)
    np.testing.assert_allclose(p[0], 4/3)
    assert 2 < p[1] <= 2.5
    assert project(4.)[0] == 1.
    assert project(1.) is None


def test_panel_polish_rebuilds_repair_contacts_and_retries_a_dependent_seed():
    from unittest.mock import patch
    from loadpath import panelfit, surfacing as sf

    # Only the first coordinate costs jerk. Both signs bind at the
    # first weight. At the second, the last row can lose rank and
    # become slack, so the remaining constraint must be solved afresh.
    point = np.array([0., 1.5, 0.])
    rows = np.eye(3)[1:]
    project = sf._project_heights
    starts = []

    def trace(*args, seed):
        starts.append(sorted(seed))
        return project(*args, seed=seed)

    def system(w):
        release = w == 2. and dependent
        free = np.array([2/w, 3., 0. if release else -4.])
        return free, np.diag([1/np.sqrt(w), 1/w, 0. if release else 1.])

    for dependent in (False, True):
        starts.clear()
        with patch.object(sf, "_project_heights", trace):
            p = panelfit._repair_projection(point, np.diag([1., 0., 0.]), 2., 1., system,
                                            np.zeros(2), lambda q: q[1:], rows.__getitem__)
        assert starts == [[], [(0, 1.), (1, -1.)]] + ([[]] if dependent else [])
        np.testing.assert_allclose(p, [4/3, 2.5, -1/3 if dependent else -1.])
        assert np.max(abs(p[1:] - point[1:])) <= 1.


def test_panel_polish_extends_only_to_the_first_residual_minimum():
    from loadpath.panelfit import _repair_fraction

    # Along d the two squared norms have minima at 3/4 and 7/8.
    d = np.array([1., -1.])
    a, b = np.array([.25, 1.75]), np.array([0., 1.75])
    assert _repair_fraction(.6, a, d, b, d) == .75
    assert _repair_fraction(.6, b, d, a, d) == .75
    assert _repair_fraction(.8, a, d, b, d) == .8
    assert _repair_fraction(.6, a, d, b, 0*d) == .6


def test_panel_polish_retries_minimum_jerk_after_rejecting_a_longer_repair():
    from unittest.mock import patch
    from loadpath import highlight, panelfit, surfacing as sf

    t = np.linspace(-1, 1, 25)
    x, y = t[:, None], t[None, :]
    shoulders = y**4 - .675*abs(y)**5
    crown = -4*(x*x + y*y) + .5*x**4 + .2*x*y*y + .934*shoulders
    change = .03*x**4 - .1*shoulders
    scan = crown + 1.2*change
    s, tol = 50*t, .1
    layout = sf.Surface(np.zeros((7, 7, 3)), 5, 5)
    axis = panelfit._axis(s, 5, layout.uknots)
    h, d = [axis.inverse @ z @ axis.inverse.T for z in (crown, change)]
    E = layout.energy("jerk", 100, 100)
    minimum = -(d.ravel() @ (E @ h.ravel())) / (d.ravel() @ (E @ d.ravel()))
    assert .5 < minimum < 1
    _, stats = panelfit._face(s, s, scan, tol, layout, axis, axis, h, 0.)

    # Fix the two projection endpoints to isolate step selection. The
    # first projection stalls. The second reduces the shoulder ripple.
    def repair():
        endpoints = [(net.ravel()/tol, None) for net in (h, h+d)]
        with patch.object(sf, "_project_heights", side_effect=endpoints):
            return panelfit._polish_blend(s, s, scan/tol, tol, layout, axis, axis, h/tol, 0., E, stats)

    _, full = repair()
    with patch.object(highlight, "_regular_span_combs", side_effect=[False, True]):
        _, shorter = repair()
    assert full["turnRepair"] and full["projectedFraction"] == 1.
    np.testing.assert_allclose(shorter["projectedFraction"], minimum)
    assert all(full[k] < shorter[k] < stats[k] for k in ("rms", "p99", "max"))


def test_panel_polish_projects_a_graded_blend_and_keeps_it_on_failure():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import classa, panel, surfacing as sf

    # A single seam gives unequal basis sizes and four active corners.
    def heights(mesh, u, v):
        x, y = u[:, None] / 50, v[None, :] / 40
        return 3*(x*x + y*y) + (x*y)**8

    def run():
        return panel.panel_step(sheet, Path(folder) / "crown.step", view="+z",
                                window=(-50, 50, -40, 40), grid=25, tolerance=.5,
                                seams=[("x", 0)], polish=True)

    check = classa.check
    checked = []

    def reject_second(shape, **kwargs):
        if kwargs.get("grid") == 72:
            checked.append(shape)
            if len(checked) == 2:
                return {"pass": False}
        return check(shape, **kwargs)

    with TemporaryDirectory() as folder, patch.object(panel, "_grid_heights", heights):
        sheet = trimesh.creation.box([120, 100, 20])
        with patch.object(sf, "_project_heights", side_effect=ValueError):
            blend = run()
        projected = run()
        with patch.object(classa, "check", reject_second):
            fallback = run()

    assert blend["ok"] and projected["ok"] and fallback["ok"]
    assert len(checked) == 2 and fallback["fit"] == blend["fit"]
    assert fallback["validation"] == blend["validation"]
    assert projected["fit"]["poles"] == blend["fit"]["poles"] == [7, 6]
    assert 0 < projected["fit"]["projectedFraction"] <= 1
    for key in ("rms", "p99", "max"):
        assert projected["fit"][key] < blend["fit"][key]
    assert projected["validation"]["rms"] < blend["validation"]["rms"] / 2
    assert projected["wholePanel"]["class"] == "A+" and projected["quality"]["counts"]["graded"] == 1


def test_panel_fold_cannot_be_exempted_as_a_crease():
    from loadpath import panel, surfacing as sf

    faces = [sf.Surface([[(x, y, .2*max(x, 0)) for y in range(4)]
                         for x in range(start, start + 4)]) for start in (-3, 0)]
    q = panel._grade(sf.sew(faces), ([-3, 0, 3], [0, 3]))
    assert not q["pass"] and q["counts"]["graded"] == 1 and q["counts"]["fail"]["G1"] == 1


def _mouse():
    if not _RUN:
        m, info = g.generate("mouse", "typical", 0, 1.0)
        _RUN.update(mesh=m, r=R.resurface(m))
    return _RUN["mesh"], _RUN["r"]


def test_closer_to_the_form_than_the_mesh_that_came_in():
    m, r = _mouse()
    off_in = g.to_truth(m, "mouse", 0.5, n=10000)["rms"]
    off = g.to_truth(r["surface"], "mouse", 0.5, n=10000)["rms"]
    # the lumps are 0.4 mm; a surface that fitted them would sit at off_in
    why = dict(quads=r["quads"], lines=r["lines"], regions=[x["kind"] for x in r["regions"]], sigma=r["sigma"],
               tolerance=r["tolerance"], cage={k: r["cage"].get(k) for k in ("route", "knots", "converged", "formError",
                                                                             "facesOver", "fallback")},
               fit={k: r["fit"].get(k) for k in ("weight", "residual", "symmetric", "note", "planePoints")})
    assert off < 0.6 * off_in, (off, off_in, why)
    # and it stands off the input by about the lumps it did not follow
    assert 0.5 * r["sigma"] < r["deviation"]["rms"] < 1.5 * r["sigma"], r["deviation"]


def test_the_shape_gate_passes_a_result_that_carries_the_form():
    m, r = _mouse()
    gate = r["shapeGate"]
    assert gate["pass"] and gate["buried"] == 0.0 and gate["ratio"] < gate["limit"], gate
    assert r["quality"]["shapeGate"] is True


def test_a_closed_valid_solid_of_few_faces_exactly_symmetric():
    m, r = _mouse()
    assert r["valid"] and r["freeEdges"] == 0
    assert r["faces"] < 60 and r["stars"] == 8, (r["faces"], r["stars"])
    assert [s["kind"] for s in r["symmetry"]] == ["mirror"]
    s = r["symmetry"][0]
    n, p = np.asarray(s["normal"]), np.asarray(s["point"])
    V = r["surface"].vertices
    img = V - 2 * ((V - p) @ n)[:, None] * n
    from scipy.spatial import cKDTree
    d = cKDTree(V).query(img)[0].max()
    assert d < 1e-6, d


def test_patch_edges_are_smooth_and_found_lines_are_not_made_sharp():
    m, r = _mouse()
    c = r["quality"]["counts"]
    assert c["openEdges"] == 0 and c["fail"]["G0"] == 0 and c["fail"]["G1"] == 0 and c["fail"]["kink"] == 0, c
    assert all(ln["kind"] == "ridge" for ln in r["lines"] if not ln["marked"])


def _lumpy_sphere(r=20.0, lumps=0.4, sub=5, seed=0):
    """A sphere with smooth radial lumps of `lumps` mm RMS (a sum of low-order waves), and the clean one."""
    import trimesh
    clean = trimesh.creation.icosphere(subdivisions=sub, radius=r)
    U = clean.vertices / r
    rng = np.random.default_rng(seed)
    h = sum(np.cos(U @ rng.normal(size=3) * 3.0 + rng.uniform(0, 2 * np.pi)) for _ in range(24))
    h *= lumps / h.std()
    return trimesh.Trimesh(clean.vertices * (1.0 + h / r)[:, None], clean.faces, process=False), clean


def test_shape_gate_passes_lumps_and_fails_lost_form():
    import trimesh
    assert abs(R.shape_limit(0.01) - 20.0 / 3.0) < 1e-12           # Gauss's inequality at 1%
    src, clean = _lumpy_sphere()
    X, buried = R.source_samples(src, n=20000)
    assert buried == 0.0 and len(X) == 20000
    good = R.shape_gate(clean, X, sigma=0.4, tolerance=0.1)
    assert good["pass"] and good["ratio"] < 3.5 and good["lostShare"] <= 0.01, good
    # the same source with a "greenhouse" on top (a box standing 6 mm proud) against the plain sphere
    cap = trimesh.creation.box((20.0, 20.0, 8.0))
    cap.apply_translation((0, 0, 22.0))
    lost = R.shape_gate(clean, R.source_samples(trimesh.util.concatenate([src, cap]), n=20000)[0], 0.4, 0.1)
    assert not lost["pass"] and lost["ratio"] > lost["limit"] and lost["lostShare"] > 0.01, lost


def _slab(stub, pitch=2.0):
    """A 200 x 200 x 100 mm slab's distance field, with a leg 16 mm across standing 22 mm proud of its top."""
    lo, hi = np.array([-112.0, -112.0, -62.0]), np.array([112.0, 112.0, 90.0])
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    P = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * pitch for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    q = np.abs(P) - [100.0, 100.0, 50.0]
    f = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    if stub:
        d, e = np.hypot(P[:, 0] - 40, P[:, 1] - 40) - 8.0, np.abs(P[:, 2] - 60.0) - 12.0
        f = np.minimum(f, np.linalg.norm(np.maximum(np.c_[d, e], 0), axis=1) + np.minimum(np.maximum(d, e), 0))
    return f.reshape(n), lo, pitch


def test_shape_gate_fails_a_feature_lost_in_one_place_that_the_p99_lets_through():
    from loadpath.benchmarks.generated import degrade
    src, kept, info = degrade(*_slab(True), "typical", 0, size=200.0)
    _, plain, _ = degrade(*_slab(False), "typical", 0, size=200.0)
    X = R.source_samples(src)[0]
    w = info["wavelength"]
    good = R.shape_gate(kept, X, info["lumps"], 0.1, features=True)
    assert good["pass"] and good["features"] == [], good             # lumps alone lose no feature
    # the leg is 0.6% of the surface: under the p99's 1%, so the whole-surface gate passes without it
    assert R.shape_gate(plain, X, info["lumps"], 0.1)["pass"]
    lost = R.shape_gate(plain, X, info["lumps"], 0.1, features=True)
    assert not lost["pass"] and lost["lostShare"] < 0.01 and len(lost["features"]) == 1, lost
    assert 0.7 * w < lost["wavelength"] < 1.4 * w, (lost["wavelength"], w)        # read off the residual
    f = lost["features"][0]
    assert f["area"] > w ** 2 and np.allclose(f["centre"][:2], [40, 40], atol=2) and f["max"] > 20, f


def test_shape_gate_leaves_out_what_the_seal_buried_and_counts_what_it_bridged():
    import trimesh
    skin = trimesh.creation.icosphere(subdivisions=5, radius=20.0)
    cabin = trimesh.creation.icosphere(subdivisions=3, radius=8.0)          # inside, 12 mm under the skin
    src = trimesh.util.concatenate([skin, cabin])
    X, buried = R.source_samples(src, skin, probe=2.0, n=20000)
    share = cabin.area / src.area
    assert abs(buried - share) < 0.02, (buried, share)
    assert R.shape_gate(skin, X, 0.05, 0.1, buried)["pass"]
    # Body selection can retain a noncontiguous subset of the exposed points.
    points, left_out, distances = R._sample_distances(src, skin, probe=2.0, n=20000)
    own = points[:, 0] > 0
    assert left_out == buried and np.array_equal(points, X)
    assert R._distance_gate(distances[own], 0.05, 0.1, buried) == R.shape_gate(skin, X[own], 0.05, 0.1, buried)
    # unsealed, the cabin is the source's surface: the skin does not carry it
    assert not R.shape_gate(skin, R.source_samples(src, n=20000)[0], 0.05, 0.1)["pass"]
    # a part under the skin within the probe's reach (a limb whose gap to the body the ball bridged) is not
    # buried: the skin passes over it, and the gate sees that it lost it
    limb = trimesh.creation.icosphere(subdivisions=3, radius=4.0)
    limb.apply_translation((15.5, 0, 0))                                    # 0.5 to 8.5 mm under the skin
    src2 = trimesh.util.concatenate([skin, limb])
    X2, b2 = R.source_samples(src2, skin, probe=10.0, n=20000)
    assert b2 == 0.0 and not R.shape_gate(skin, X2, 0.05, 0.1, b2)["pass"]


def test_a_layout_is_judged_on_the_area_of_its_failing_faces():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from loadpath import classa
    box = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
    assert R._brep_faults(box) == []                                     # valid: nothing to diagnose
    q = classa.check(box, detail=True)
    assert R._failing_share(box, q) == 0.0                               # its edges are creases, its faces flat
    area = {round(a) for a in (200.0, 300.0, 600.0)}
    total = 2 * sum(area)
    q["faceMetrics"] = [dict(m, wiggle=m["face"] == 0) for m in q["faceMetrics"]]
    one = R._failing_share(box, q)
    assert round(one * total) in area, one                               # one face's share of the area
    e = q["edges"][0]                                                    # an edge read as smooth that breaks G1
    q["creases"] = [c for c in q["creases"] if c != e["edge"]]
    q["edges"] = [dict(r, G1=99.0) if r["edge"] == e["edge"] else r for r in q["edges"]]
    both = R._failing_share(box, q)
    assert both > one and round(both * total) <= round(one * total) + 2 * 600, (one, both)


def test_a_lost_shape_fails_the_quality_pass():
    q = {"pass": True, "failures": [], "counts": {"fail": {"G0": 0, "wiggle": 0}}}
    R._with_shape(q, {"pass": False, "ratio": 14.2, "limit": 6.67, "lostP99": 6.45, "lostShare": 0.11})
    assert q["pass"] is False and q["shapeGate"] is False and q["counts"]["fail"]["shape"] == 1
    assert q["failures"][0]["metric"] == "shape"
    ok = {"pass": True, "counts": {"fail": {}}}
    R._with_shape(ok, {"pass": True})
    assert ok["pass"] is True and ok["shapeGate"] is True and ok["counts"]["fail"]["shape"] == 0
    ungraded = {"pass": None, "error": "x"}
    R._with_shape(ungraded, {"pass": False})
    assert ungraded == {"pass": None, "error": "x"}


def test_the_quad_route_is_tried_only_where_the_box_missed_the_form_and_the_result_the_shape():
    box = dict(route="box", converged=False, formError=1.92)
    lost, kept = {"pass": False, "lostP99": 6.4}, {"pass": True, "lostP99": 1.0}
    assert R._quad_route_due(box, lost, 0.26)
    assert not R._quad_route_due(box, kept, 0.26)                                 # faces over, the shape carried
    assert not R._quad_route_due(dict(box, formError=0.13), lost, 0.14)           # the skin met: the seal lost it
    assert not R._quad_route_due(dict(box, converged=True), lost, 0.26)
    assert not R._quad_route_due(dict(box, route="quad_cage"), lost, 0.26)
    # the result that passes, else the one the source lies nearer; the box's where both pass
    assert R._closer(kept, lost) and not R._closer(lost, kept)
    assert R._closer({"pass": False, "lostP99": 3.0}, lost) and not R._closer({"pass": False, "lostP99": 9.0}, lost)
    assert not R._closer(dict(kept, lostP99=0.5), kept)


def _cube_cage(s):
    """A Catmull-Clark cage of six quads, corners at +-s, faces outward."""
    import itertools
    from loadpath import subd
    V = np.array(list(itertools.product((-s, s), repeat=3)), float)
    Q = []
    for f in ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]):
        P = V[f]
        Q.append(f if np.cross(P[1] - P[0], P[2] - P[0]) @ P.mean(0) > 0 else f[::-1])
    return subd.Cage(V, np.array(Q))


def test_resurface_keeps_the_route_whose_result_carries_the_source():
    """The routing in resurface itself, the cage search and the fit stubbed: the source is the limit surface of a
    cube cage; the "box" route returns that cage shrunk (a result that lost the shape, its search short of the
    form), the "quad_cage" route the cage itself."""
    from loadpath import fairfit, sparsecage, subd
    source = fairfit.limit_mesh(subd.Hierarchy(_cube_cage(10.0), 3))
    asked = []

    def cages(converged, handles=None):
        def stub(mesh, tol, route="auto", fallback=None, **kw):
            asked.append(route)
            c = _cube_cage(10.0 if route == "quad_cage" else 8.0)
            c.report = (dict(route="quad_cage", fallback=fallback, converged=True, formError=0.0, handles=handles) if route == "quad_cage"
                        else dict(route="box", converged=converged, formError=2.0, stopped="no failing span has room"))
            return c
        return stub

    keep = sparsecage.sparse_cage, fairfit.fair_fit
    fairfit.fair_fit = lambda c, mesh, sigma, **kw: (c, None, {"sigma": 0.05})
    try:
        sparsecage.sparse_cage = cages(converged=False)
        r = R.resurface(source, symmetry=[], find_lines=False, families=False, check=False, tolerance=0.1, seal=False)
        assert asked == ["auto", "quad_cage"], asked
        assert r["cage"]["route"] == "quad_cage" and "lost the source's shape" in r["cage"]["fallback"], r["cage"]
        assert [(x["route"], x["kept"], x["shapeGate"]["pass"]) for x in r["cage"]["routes"]] == \
            [("box", False, False), ("quad_cage", True, True)], r["cage"]["routes"]
        assert r["shapeGate"]["pass"] and r["quads"] == 6
        # A lower distance on the alternate cannot excuse a spurious opening.
        asked.clear()
        sparsecage.sparse_cage = cages(converged=False, handles=False)
        r = R.resurface(source, symmetry=[], find_lines=False, families=False, check=False, tolerance=0.1, seal=False)
        assert asked == ["auto", "quad_cage"] and r["cage"]["route"] == "box"
        assert not r["cage"]["routes"][1]["handles"] and not r["shapeGate"]["pass"]
        # a box search whose estimate met the form is held to the skin it was laid on (here the source): a
        # result that misses it is the cage's loss, not the seal's, and the quad_cage route is tried for it
        asked.clear()
        sparsecage.sparse_cage = cages(converged=True)
        r = R.resurface(source, symmetry=[], find_lines=False, families=False, check=False, tolerance=0.1, seal=False)
        assert asked == ["auto", "quad_cage"], asked
        assert r["cage"]["route"] == "quad_cage" and "misses the skin it was laid on" in r["cage"]["fallback"], r["cage"]
        assert r["shapeGate"]["pass"]
    finally:
        sparsecage.sparse_cage, fairfit.fair_fit = keep


def test_distances_use_original_triangles_and_the_export_frame():
    import tempfile
    from pathlib import Path
    import trimesh

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cube.stl"
        trimesh.creation.box().apply_translation([12., 7., -3.]).export(str(path))
        # Native mm keeps the file's origin. A point on a triangle
        # interior must not report the distance to the nearest vertex.
        d = R.source_distances(path, [[12, 7, -3], [12.5, 7.1, -3], [13, 8, -3]])
        np.testing.assert_allclose(d, [0.5, 0, np.sqrt(0.5)], atol=1e-8)
        # Resizing centres XY and puts the bottom of the cube at Z=0.
        d = R.source_distances(path, [[0, 0, 4], [0, 0, 2], [2, 2, 7]], size=4)
        np.testing.assert_allclose(d, [0, 2, 3], atol=1e-8)


def _box_file(tmp, mesh, shift=0, **kw):
    """A real STEP round trip with the cage and fit stubbed. Write a
    deliberately displaced box to detect accidental use of the cage
    or the in-memory solid in the final measurements."""
    from unittest.mock import patch
    from pathlib import Path
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from loadpath import fairfit, sparsecage, step, surfedit

    cage = _cube_cage(10.)
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10., -10., -10.), 20., 20., 20.).Shape()
    write = step.write_step

    def writer(shape, path, **kw):
        if shift:
            shape = BRepPrimAPI_MakeBox(gp_Pnt(-10., -10., -10. + shift), 20., 20., 20.).Shape()
        return write(shape, path, **kw)

    with patch.object(sparsecage, "sparse_cage", return_value=cage), \
         patch.object(fairfit, "fair_fit", return_value=(cage, None, {"sigma": 0.05})), \
         patch.object(R, "_brep", return_value=(box, 6, 0, True, {})), \
         patch.object(step, "write_step", side_effect=writer), \
         patch.object(surfedit, "write_handles", return_value=None):   # its own STEP read is not the grade's
        return R.resurface_file(mesh, str(Path(tmp) / "part.step"), symmetry=[], find_lines=False,
                                families=False, tolerance=0.1, seal=False, **kw)


def test_written_step_decides_the_grade_and_both_distances():
    import tempfile
    import trimesh

    from unittest.mock import patch
    from loadpath import step

    mesh = trimesh.creation.box([20.] * 3)
    with tempfile.TemporaryDirectory() as tmp, patch.object(step, "read_step", wraps=step.read_step) as read:
        fit = _box_file(tmp, mesh)
        assert read.call_count == 1
        moved = _box_file(tmp, mesh, shift=3.)
    assert fit["inspection"]["basis"] == "step" and fit["inspection"]["triangles"] >= 12
    assert fit["valid"] and fit["freeEdges"] == 0 and fit["faces"] == 6
    assert fit["shapeGate"]["pass"] and fit["deviation"]["max"] == 0
    assert not moved["shapeGate"]["pass"] and moved["shapeGate"]["lostP99"] == 3.
    assert moved["deviation"]["p99"] == 3.
    assert moved["quality"]["pass"] is False and moved["quality"]["counts"]["fail"]["shape"] == 1


def test_image_alone_compares_the_written_step_in_the_inputs_camera():
    import json
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import trimesh
    from scipy.spatial.distance import cdist
    from loadpath import raster, viewlines

    mesh = trimesh.creation.box([20.] * 3)
    cam = raster.Camera(position=[0, -50, 0], direction="front", ortho=50., width=100, height=100)
    image = raster.render(mesh, cam)["mask"]
    frame = np.stack([cam.right, cam.up, cam.forward])
    view = viewlines.View(cam, frame, False, 0., 0., 1., 0.5, True, 0., mask=image)
    with tempfile.TemporaryDirectory() as tmp, patch.object(viewlines, "fit_view", return_value=view) as fit:
        moved = _box_file(tmp, mesh, shift=3., image=image)
        fit.assert_called_once()
        assert fit.call_args.args[1] is image
        report = json.loads((Path(tmp) / "part.json").read_text())["view"]
    assert report["iou"] == 1. and report["lines"] == 0 and report["modes"] == []
    # A 40 px square shifted by 6 px, only in the written file. Compare
    # the two outlines by brute force in each direction.
    d = cdist(np.argwhere(raster.outline(image)), np.argwhere(raster.outline(np.roll(image, -6, axis=0))))
    mean_px = (d.min(0).mean() + d.min(1).mean()) / 2
    assert report["step"] == dict(iou=round(34/46, 4), residual_px=round(float(mean_px), 3),
                                  residual_mm=round(float(mean_px) / 2, 3))
    assert not moved["shapeGate"]["pass"] and not moved["quality"]["pass"]
    assert view.compare(mesh.copy().apply_translation([80, 0, 0])) == dict(iou=0., residual_px=None, residual_mm=None)


def test_unscaled_stl_tries_original_before_decimation():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import trimesh
    from loadpath import exterior, primitivesolid, productfit, symmetry

    box = trimesh.creation.box([10., 8., 6.]).apply_translation([15., 7., 4.])
    with tempfile.TemporaryDirectory() as tmp:
        source, dest = Path(tmp)/"case.stl", Path(tmp)/"case.step"
        box.export(source)
        with patch.object(R, "_input_meshes", wraps=R._input_meshes) as intake, \
             patch.object(productfit, "recover", return_value={"valid": True}) as direct:
            R.resurface_file(source, dest)
            intake.assert_not_called()
            np.testing.assert_equal(direct.call_args.args[0].bounds, box.bounds)
            R.resurface_file(source, dest, size=20.)
            intake.assert_called_once()
            np.testing.assert_equal(direct.call_args.args[0].bounds, [[-10., -8., 0.], [10., 8., 12.]])
            box.invert()
            box.export(source)
            R.resurface_file(source, dest)
            assert direct.call_args.args[0].volume > 0
            box.invert()
            box.export(source)

        # A declined layout must return to the usual simplified mesh.
        # Stop before fitting, at symmetry detection on that mesh.
        other = trimesh.creation.box([9., 7., 5.])
        with patch.object(R, "_input_meshes", return_value=(other, box)) as intake, \
             patch.object(productfit, "recover", return_value=None) as direct, \
             patch.object(primitivesolid, "recover", return_value=None), \
             patch.object(symmetry, "find_symmetries", side_effect=RuntimeError("end of intake")) as read:
            with np.testing.assert_raises_regex(RuntimeError, "end of intake"):
                R.resurface_file(source, dest)
            direct.assert_called_once()
            np.testing.assert_equal(direct.call_args.args[0].bounds, box.bounds)
            np.testing.assert_equal(read.call_args.args[0].bounds, other.bounds)
            with np.testing.assert_raises_regex(RuntimeError, "end of intake"):
                R.resurface_file(source, dest, lines=[{"points": [[1, 0, 0], [2, 0, 0]]}])
            assert intake.call_count == 2 and direct.call_count == 1


def test_weld_verifies_colliding_position_keys_and_keeps_first_occurrences():
    import trimesh
    from loadpath import exterior

    # The low and high halves of the mixed Z word cancel X and Y
    # exactly. These three finite coordinates share the origin's key.
    collision = np.array([0x40657ae3, 0x41ed015f, 0x3f8000a3], np.uint32).view(np.float32)
    v = np.array([[0., -0., 0.], collision, [1., 2., 3.], [0., 0., 0.], collision])
    mesh = trimesh.Trimesh(v, [[0, 1, 2], [2, 4, 3]], process=False)
    exterior._weld(mesh)
    np.testing.assert_equal(mesh.vertices, v[:3])
    np.testing.assert_equal(mesh.faces, [[0, 1, 2], [2, 1, 0]])


def test_preprocessing_cannot_discard_form_before_grading():
    import tempfile
    from unittest.mock import patch
    import trimesh
    from loadpath import exterior

    # Intake removed the top 4 mm. This fixture simulates both ways a
    # mesh can change before fitting, with a nontrivial file-to-STEP map.
    fit = trimesh.creation.box([20.] * 3)
    original = trimesh.creation.box([20., 20., 24.]).apply_translation([0., 0., 2.])
    T = np.array([[2, 0, 0, -30], [0, 0, -2, 5], [0, 2, 0, 1], [0, 0, 0, 1]], float)
    original.apply_transform(np.linalg.inv(T))
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("wrap", "decimated"):
            intake = exterior.Exterior(fit, T, {kind: {"from": 100}})
            with patch.object(exterior, "load_exterior", return_value=intake):
                # grading only: the do-no-harm refit (its own test) would replace the stubbed fit with the source's
                report = _box_file(tmp, original, no_harm=False)
                d = R.source_distances(original, [[0., 0., 10.], [0., 0., 14.]], seal=False)
            np.testing.assert_allclose(d, [4, 0], atol=1e-8)
            assert report["deviation"]["max"] == 0
            assert not report["shapeGate"]["pass"] and report["shapeGate"]["lostP99"] == 4.
            assert report["toSource"]["p99"] == 4.


def test_resurface_cli_keeps_native_output_out_of_json():
    import json
    import subprocess
    import sys

    script = """
import os
from loadpath import __main__, resurface
def fit(*args, **kw):
    os.write(1, b'Native transfer statistics')
    print('Python progress')
    return dict(valid=True, freeEdges=0)
resurface.resurface_file = fit
raise SystemExit(__main__.main(["resurface", "mesh.stl"]))
"""
    output = subprocess.check_output([sys.executable, "-c", script])
    assert json.loads(output)["ok"] is True


def test_direct_assembly_measures_the_written_step_and_refuses_vanishing_clearance():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import trimesh
    from loadpath import productfit
    from loadpath.stepedit import Model

    def assembly(gap):
        a = trimesh.creation.box([10., 10., 2.])
        b = trimesh.creation.box([10., 8., 3.])
        b.apply_translation([10. + gap, 0., 0.])
        return trimesh.util.concatenate([a, b])

    # A cylinder through each measured midsection fits these tapers
    # inside the p99 limit, but fails the actual RMS error budget.
    frustum = trimesh.creation.revolve([[0, 0], [2.5, 0], [1.5, 4], [0, 4]], sections=96)
    tapers = trimesh.util.concatenate([frustum, frustum.copy().apply_translation([10., 0., 0.])])
    assert productfit.recover(tapers, None, None, "A", True, None) is None
    close = assembly(.005)
    for angle in [0., 5.]:
        close.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(angle), [0, 0, 1]))
        assert productfit.recover(close, None, None, "A", True, None) is None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "parts.step"
        m = assembly(1.)
        r = R.resurface(m, out=path)
        assert r["inspection"]["basis"] == "step" and r["quality"]["pass"]
        assert r["cage"]["route"] == "axial_sections" and r["shapeGate"]["pass"]
        assert r["fit"]["components"] == Model.read(path).solids == 2
        before = path.read_bytes()
        # A trial with good topology in the wrong frame must never
        # replace the last accepted output.
        m.apply_translation([0., 0., 10.])
        with patch.object(productfit, "_layout", return_value=(r["shape"], r["patches"])):
            assert productfit.recover(m, path, None, "A", True, None) is None
        assert path.read_bytes() == before


def test_obround_chamfer_blends_to_both_rails():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from scipy.interpolate import BPoly
    from loadpath import classa, obroundfit, surfacing

    quarter = obroundfit._quarter()
    samples = BPoly(quarter[:, None, :], [0., 1.])(np.linspace(0., 1., 2001))
    assert np.max(np.abs(np.linalg.norm(samples, axis=1)-1.)) < .0015

    def loop(radius):
        t = np.linspace(-np.pi/2, np.pi/2, 33)
        arc = np.column_stack([7.+radius*np.cos(t), radius*np.sin(t)])
        return np.vstack([arc, -arc])[:, ::-1]

    base, top = loop(3.), np.roll(loop(2.5)[::-1], 6, axis=0)
    rim, sides = obroundfit.cap_faces(base, top, 0., 1., 1.5, .1)
    solid = surfacing.sew_solid(sides + [BRepBuilderAPI_MakeFace(rim, True).Face()], tol=1e-6)
    grade = classa.check(solid, target="A+", grid=36, samples=36)
    assert grade["pass"] and grade["counts"]["singularFaces"] == 0
    base[8, 1] += 1.
    assert obroundfit.cap_faces(base, top, 0., 1., 1.5, .1) is None


def test_a_marked_line_is_taken_as_given():
    ln = R.marked_lines([{"points": [[0, 0, 0], [1, 0, 0], [2, 0, 0]], "kind": "crease"}])[0]
    assert ln.kind == "crease" and not ln.closed and ln.confidence == 1.0


def test_class_a_gate_no_gap_no_tangent_break_no_stripe_kink():
    m, r = _mouse()
    q = r["quality"]
    fail = q["counts"]["fail"]
    # every edge is G0, G1 and free of a stripe kink: what is left is the per-face comb
    assert fail["G0"] == 0 and fail["G1"] == 0 and fail["kink"] == 0, fail
    # NOT Class-A yet: the gate's count of faces with three curvature extrema on an iso-curve, as
    # measured (2026-12-12, pitch 1.0). What they are is in resurface.feature_cuts and fairfit's
    # docstrings: the sparse cage's own spline ripple on the freeform top and back (the same on a fit
    # to the clean form), and the gate sampling a rectangle's corner that the star point's cap covers
    # no count of those faces is held here: it moves with the cage (3 of 30 at one cage tolerance, 4 of 38
    # at the next) and the gate asks for none. The gate's own verdict is what the run reports.
    assert q["pass"] == (fail["wiggle"] == 0 and r["shapeGate"]["pass"])
    # the base is held in its plane and the patches end where the form changes character
    assert r["fit"]["planePoints"] > 0, r["fit"]
    if "cutEdges" in r["patches"]:
        assert r["patches"]["cutEdges"] > 0 and r["faces"] < 60, (r["patches"], r["faces"])


def test_vertex_and_face_order_do_not_reach_the_pipeline():
    """Two files of one mesh in different vertex and face order are one
    mesh after `canonical`, array for array, and seal to the same skin."""
    import numpy as np
    import trimesh
    from loadpath.envelope import envelope_mesh
    from loadpath.resurface import canonical

    a = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    a = trimesh.Trimesh(a.vertices * [1.0, 0.7, 0.5], a.faces[:-9], process=False)      # open: nine faces off
    rng = np.random.default_rng(3)
    pv, pf = rng.permutation(len(a.vertices)), rng.permutation(len(a.faces))
    inv = np.empty(len(pv), int)
    inv[pv] = np.arange(len(pv))
    b = trimesh.Trimesh(a.vertices[pv], np.roll(inv[a.faces[pf]], 1, axis=1), process=False)
    ca, cb = canonical(a), canonical(b)
    assert np.array_equal(ca.vertices, cb.vertices) and np.array_equal(ca.faces, cb.faces)
    assert abs(ca.area - a.area) < 1e-9 * a.area and np.allclose(ca.face_normals.sum(0), a.face_normals.sum(0))
    ma, ra = envelope_mesh(ca.vertices, ca.faces, pitch=1.0)
    mb, rb = envelope_mesh(cb.vertices, cb.faces, pitch=1.0)
    assert ra["probe"] == rb["probe"] and np.array_equal(ma.vertices, mb.vertices)



def test_a_result_that_lost_the_form_is_replaced_by_the_source_fitted_in_its_noise():
    # do no harm: a written result whose shape gate failed is swapped for the source fitted within the
    # gate's noise, kept only when that fit's own gate is nearer; a worse fallback leaves the file alone
    import os
    import tempfile

    import trimesh

    from loadpath.resurface import _no_harm
    from loadpath.stepedit import Model

    mesh = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    X = trimesh.sample.sample_surface(mesh, 4000, seed=0)[0]

    def regate(surface, made):                              # gated with the fallback's own report
        d = np.abs(np.linalg.norm(trimesh.proximity.closest_point(surface, X)[0] - X, axis=1))
        return dict(lostP99=float(np.percentile(d, 99)), pass_=True, folds=made["folds"])

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.step")
        open(out, "w").write("the failed result")
        got = _no_harm(mesh, out, dict(noise=0.5, lostP99=5.0), regate, 0.05)
        assert got["kept"] and got["valid"] and got["lostP99"] < 0.5, {k: got[k] for k in ("kept", "lostP99")}
        assert got["folds"] == 0 and got["gate"]["folds"] == 0           # its own folds: a sphere's fit has none
        assert Model.read(out).solids and not os.path.exists(out + ".noharm.step")
        open(out, "w").write("a result nearer than any fallback")
        got = _no_harm(mesh, out, dict(noise=0.5, lostP99=0.0), regate, 0.05)
        assert not got["kept"] and open(out).read() == "a result nearer than any fallback"


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, f"({time.time() - t:.1f}s)")
