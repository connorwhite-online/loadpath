"""Sealing per part (envelope.seal): closed parts are united with no ball, so thin arms, petals and a
handle survive; open sheets still take the smallest ball; a hollow part that opens through one mouth is
filled behind it (rooms and doors); a seal that loses the shape stops resurface."""
import numpy as np
import trimesh

from loadpath import resurface as R
from loadpath.benchmarks.generated import _march
from loadpath.envelope import envelope_mesh, parts, room_walls, seal, seal_mesh


def _ell(radii, centre, rot=None):
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    m.apply_scale(radii)
    if rot is not None:
        m.apply_transform(rot)
    m.apply_translation(centre)
    return m


def _limb(a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = trimesh.creation.capsule(height=float(np.linalg.norm(b - a)), radius=r, count=[12, 16])
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], (b - a) / np.linalg.norm(b - a)))
    m.apply_translation(0.5 * (a + b))
    return m


ARM = np.array([30.0, 0.0, 42.0])               # the elbow: 14 mm of air between it and the body
HEAD = np.array([0.0, 0.0, 74.0])


def figure():
    """A generated figure as a generator hands it over: closed shells that overlap, 100 mm tall. A body
    and a head, two arms 5 mm thick with the hands on the hips (each a loop: genus 1), two legs, five
    petals 3 mm thick fanned over the head. Returns (mesh, points on the petals' tips)."""
    P = [_ell([16, 11, 27], [0, 0, 38]), _ell([13, 12, 13], HEAD)]
    for s in (-1, 1):
        P.append(_limb([s * 13, 0, 56], ARM * [s, 1, 1], 2.5))
        P.append(_limb(ARM * [s, 1, 1], [s * 10, 0, 26], 2.5))
        P.append(_limb([s * 7, 0, 16], [s * 8, 0, 0], 4.5))
    tips = []
    for a in np.radians([-70.0, -35.0, 0.0, 35.0, 70.0]):
        d = np.array([np.sin(a), 0, np.cos(a)])
        P.append(_ell([4.0, 1.5, 7.0], HEAD + 17.5 * d, rot=trimesh.transformations.rotation_matrix(a, [0, 1, 0])))
        tips.append(HEAD + 24.5 * d)
    return trimesh.util.concatenate(P), np.array(tips)


def mug():
    """A closed cylinder and a closed ring through its wall: the handle's hole is 34 mm across, 19 of it outside the wall."""
    body = trimesh.creation.cylinder(radius=30, height=80, sections=48)
    h = trimesh.creation.torus(major_radius=22, minor_radius=5, major_sections=32, minor_sections=12)
    h.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    h.apply_translation([32, 0, 0])
    return trimesh.util.concatenate([body, h])


POD, WALL, MOUTH, MOUTH_X, ELBOW = np.array([600.0, 500.0, 300.0]), 2.0, 95.0, 280.0, (60.0, 440.0)
BOSSES = [(-150.0, -30.0), (-150.0, 30.0)]
THICK, SIDE, BORE = 20.0, 6.0, 20.0      # the -x wall, the +y wall, the bore (radius) through the -x wall


def pod():
    """A hollow generated part as Make3D hands it over: a box (600 x 500 x 300 mm) and an L pipe that rises
    from its top, turns and opens through a 190 mm mouth, as one wall. The wall is 2 mm, except 20 mm on -x,
    with a bore 40 mm across through it into the hollow, and 6 mm on +y (its inner face deeper than the
    gate's limit, within the small ball's reach). The pipe's other end opens into the box. The wall's
    faces end unjoined at the mouth. Two bosses 30 mm across and tall stand on the top, 30 mm apart."""
    x, z = ELBOW

    def solid(r, lo, hi, end, bosses, root):
        box = trimesh.creation.box(np.subtract(hi, lo))
        box.apply_translation(np.add(lo, hi) / 2)
        P = [box, trimesh.creation.cylinder(radius=r, segment=[[x, 0, root], [x, 0, z]], sections=48),
             trimesh.creation.icosphere(3, r).apply_translation([x, 0, z]),
             trimesh.creation.cylinder(radius=r, segment=[[x, 0, z], [end, 0, z]], sections=48)]
        for bx, by in BOSSES if bosses else []:
            P.append(trimesh.creation.cylinder(radius=15.0, segment=[[bx, by, POD[2] - 1], [bx, by, POD[2] + 30]], sections=32))
        return trimesh.boolean.union(P, engine="manifold")

    outer = solid(MOUTH + WALL, [-POD[0] / 2, -POD[1] / 2, 0], POD * [0.5, 0.5, 1], MOUTH_X, True, POD[2] - WALL / 2)
    inner = solid(MOUTH, [-POD[0] / 2 + THICK, -POD[1] / 2 + WALL, WALL], [POD[0] / 2 - WALL, POD[1] / 2 - SIDE, POD[2] - WALL],
                  MOUTH_X + 10, False, POD[2] - 2 * WALL - 5)
    bore = trimesh.creation.cylinder(radius=BORE, segment=[[-POD[0] / 2 - 10, 0, 150], [-POD[0] / 2 + THICK + 10, 0, 150]],
                                     sections=32)
    m = trimesh.boolean.difference([outer, inner, bore], engine="manifold")
    m.update_faces(~((m.face_normals[:, 0] > 0.99) & (np.abs(m.triangles_center[:, 0] - MOUTH_X) < 1e-6)))   # the mouth open
    m.remove_unreferenced_vertices()
    return m


def _field(F, lo, pitch, X):
    from scipy import ndimage
    return ndimage.map_coordinates(F, ((np.atleast_2d(X) - lo) / pitch).T, order=1, mode="nearest")


def _off(skin, X):
    return trimesh.proximity.closest_point(skin, np.atleast_2d(X))[1]


def test_parts_tells_closed_shells_from_open_sheets():
    s = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
    inv = s.copy()
    inv.invert()
    inv.apply_translation([20, 0, 0])
    sheet = trimesh.Trimesh(s.vertices + [40, 0, 0], s.faces[:-3], process=False)
    m = trimesh.util.concatenate([s, inv, sheet])
    lab, closed, vol = parts(m.vertices, m.faces)
    assert closed.tolist() == [True, True, False]
    assert vol[0] > 0 > vol[1] and abs(vol[0] + vol[1]) < 1e-9
    assert np.bincount(lab).tolist() == [len(s.faces), len(s.faces), len(s.faces) - 3]


def test_a_figure_of_closed_shells_keeps_its_arms_and_petals():
    m, tips = figure()
    pitch = 0.75
    F, lo, _, rep = seal(m.vertices, m.faces, pitch=pitch, limit=R.shape_limit() * 0.1)
    assert rep["kept"] and rep["closedParts"] == rep["parts"] == 13
    assert rep["probe"] <= 1.5 * pitch                       # no ball, or the grid's smallest
    assert rep["genus"] == 2                                 # the two arm loops, and nothing else
    assert rep["lostP99"] <= R.shape_limit() * 0.1
    air = np.array([[s * 21.0, 0.0, 41.0] for s in (-1, 1)])            # between each arm and the body
    assert (_field(F, lo, pitch, air) > 2.0).all()                      # air, mm clear of the skin
    assert (np.abs(_field(F, lo, pitch, tips)) < 0.5 * pitch).all()     # every petal's tip is on the skin
    # the source's own surface is the skin, to the grid: its samples outside the other parts
    X = trimesh.sample.sample_surface(m, 4000, seed=0)[0]
    f = _field(F, lo, pitch, X)
    on = f > -pitch
    assert on.mean() > 0.8 and np.sqrt((f[on] ** 2).mean()) < 0.25 * pitch
    # one skin of genus 0 (the old rule) cannot hold the arms: at this pitch they are left out of it
    old, orep = envelope_mesh(m.vertices, m.faces, pitch=1.5)
    assert orep["closed"]
    X2 = trimesh.sample.sample_surface(m, 4000, seed=0)[0]
    assert np.percentile(_off(old, X2), 99) > 10.0 * rep["lostP99"]


def test_coarse_union_preserves_the_full_mask_without_measuring_distances():
    from loadpath.envelope import _Grid, _samples, _union

    m = mug()
    pitch = 3.0
    points = _samples(m.vertices, m.faces, pitch / 3)
    grid = _Grid(points, pitch, points.min(0) - 0.37 * pitch, 3)
    full, field = _union(m.vertices, m.faces, grid)
    coarse, skipped = _union(m.vertices, m.faces, grid, field=False)
    assert field is not None and skipped is None
    assert full.any() and np.array_equal(coarse, full)


def test_a_mug_keeps_its_handle():
    m = mug()
    pitch = 1.0
    s, rep = seal_mesh(m.vertices, m.faces, pitch=pitch, limit=R.shape_limit() * 0.1)
    assert rep["probe"] == 0.0 and rep["kept"] and rep["genus"] == 1
    assert s.is_watertight and s.euler_number == 0
    assert _off(s, [[39.5, 0.0, 0.0]])[0] > 8.5              # the middle of the handle's hole (19 mm of it outside the wall) is air
    assert abs(s.volume - (np.pi * 30 ** 2 * 80 + 0.5 * 2 * np.pi ** 2 * 22 * 5 ** 2)) / s.volume < 0.03   # roughly half the ring is outside


def test_the_seal_does_not_depend_on_vertex_or_face_order():
    m = mug()
    rng = np.random.default_rng(3)
    pv, pf = rng.permutation(len(m.vertices)), rng.permutation(len(m.faces))
    inv = np.empty(len(pv), int)
    inv[pv] = np.arange(len(pv))
    other = trimesh.Trimesh(m.vertices[pv], inv[m.faces[pf]], process=False)
    a, b = R.canonical(m), R.canonical(other)
    Fa, la, _, ra = seal(a.vertices, a.faces, pitch=2.0, limit=R.shape_limit() * 0.1)
    Fb, lb, _, rb = seal(b.vertices, b.faces, pitch=2.0, limit=R.shape_limit() * 0.1)
    assert np.array_equal(Fa, Fb) and np.array_equal(la, lb) and ra == rb


def test_closed_trim_smaller_than_a_voxel_leaves_the_sheet_probe_available():
    shell = trimesh.creation.icosphere(subdivisions=2, radius=8.)
    shell.update_faces(np.arange(1, len(shell.faces)))
    trim = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
    src = trimesh.util.concatenate([shell, trim])
    with np.testing.assert_raises_regex(ValueError, "none enclose a grid node"):
        seal(src.vertices, src.faces, pitch=1., probe=0.)
    body, report = seal_mesh(src.vertices, src.faces, pitch=1.)
    assert report["probe"] > 0 and body.is_watertight and body.euler_number == 2


def test_coarse_loss_does_not_mean_no_ball_encloses_the_sheet():
    from unittest.mock import patch
    from loadpath import envelope

    shell = trimesh.creation.icosphere(subdivisions=2, radius=8.0)
    sheet = trimesh.Trimesh(shell.vertices, shell.faces[1:], process=False)
    tab = trimesh.Trimesh([[20, -4, 0], [20, 4, 0], [20, 0, 8]], [[0, 1, 2]], process=False)
    m = trimesh.util.concatenate([sheet, tab])
    # The loose tab is always lost, but either ball encloses the shell.
    with patch.object(envelope, "COARSE_ABOVE", 0), patch.object(envelope, "LADDER", (1.5, 3.0)):
        with patch.object(envelope, "_samples", wraps=envelope._samples) as sample:
            skin, rep = seal_mesh(m.vertices, m.faces, pitch=1.0, limit=0.1)
    assert sample.call_count == 1  # coarse scan and the exact fallback share one source
    assert skin.is_watertight and not rep["kept"] and rep["lostP99"] > rep["limit"]


def test_open_sheet_reuses_the_same_ball_for_exact_projection():
    from unittest.mock import patch
    from loadpath import envelope

    shell = trimesh.creation.icosphere(subdivisions=2, radius=8.0)
    v, f = shell.vertices, shell.faces[1:]
    expected, origin, _, _ = envelope.outer_envelope(v, f, pitch=1., probe=3.)
    with patch.object(envelope, "_ball", wraps=envelope._ball) as roll:
        field, lo, _, rep = seal(v, f, pitch=1., probe=3.)
    assert roll.call_count == 1 and rep["closedParts"] == 0
    assert np.array_equal(lo, origin) and np.array_equal(field, expected)


def test_open_sheets_still_take_the_smallest_ball_that_closes_them():
    sph = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    c = sph.triangles_center
    f = sph.faces[~((c[:, 2] > 0) & (np.hypot(c[:, 0], c[:, 1]) < 6.0))]
    s, rep = seal_mesh(sph.vertices, f, pitch=1.0, limit=R.shape_limit() * 0.1)
    old = envelope_mesh(sph.vertices, f, pitch=1.0)[1]
    assert rep["closedParts"] == 0 and rep["kept"] and rep["genus"] == 0
    assert rep["probe"] == old["probe"]
    assert s.is_watertight and s.euler_number == 2


def test_a_seal_that_fills_a_handle_is_not_kept_and_resurface_refuses_it_before_fitting():
    """A cup open at the top (a sheet: its mouth is 56 mm across, so only a ball tens of mm across closes
    it) with a closed ring for a handle whose hole is 34 mm across: a ball that closes the cup fills the handle."""
    cup = trimesh.creation.cylinder(radius=28, height=80, sections=48)
    cup = trimesh.Trimesh(cup.vertices, cup.faces[cup.triangles_center[:, 2] < 39.9], process=False)
    h = trimesh.creation.torus(major_radius=22, minor_radius=5, major_sections=32, minor_sections=12)
    h.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    h.apply_translation([30, 0, 0])
    m = trimesh.util.concatenate([cup, h])
    limit = R.shape_limit() * 0.1
    s, rep = seal_mesh(m.vertices, m.faces, pitch=2.0, limit=limit)
    assert not rep["kept"] and rep["lostP99"] > 10.0 * limit and rep["probe"] >= 16.0
    assert all(not c["kept"] for c in rep["tried"]) and len(rep["tried"]) > 3     # every probe was judged, none keeps the source
    said = []
    try:
        R.resurface(m, symmetry=[], seal_pitch=2.0, progress=said.append)
        raise AssertionError("the seal was fitted")
    except R.SealLost as e:
        assert e.report["gate"]["pass"] is False and e.report["probe"] >= 16.0
        assert "mm" in str(e) and "seal=True" in str(e)
    assert not any(x.startswith(("lines", "cage", "fit")) for x in said)   # nothing was fitted


def test_a_hollow_pod_is_filled_behind_its_mouth_and_keeps_its_bosses():
    # at the generated pod's own limit (its noise: 3.95 mm)
    m, pitch, limit = pod(), 5.0, R.shape_limit() * 0.5925
    F, lo, _, rep = seal(m.vertices, m.faces, pitch=pitch, limit=limit)
    assert not any(c["kept"] for c in rep["tried"] if not c.get("rooms"))      # every ball on the ladder loses it
    assert rep["kept"] and rep["rooms"] == 1 and rep["genus"] == 0 and rep["lostP99"] <= limit
    x, z = ELBOW
    inside = [[0, 0, 150], [x, 0, z], [MOUTH_X - 60, 0, z], [-POD[0] / 2 + THICK / 2, 0, 150]]   # box, pipe, mouth, bore
    assert (_field(F, lo, pitch, inside) < 0).all()
    bx, _ = BOSSES[0]
    assert _field(F, lo, pitch, [bx, 0, POD[2] + 15])[0] > 0                 # the gap between the bosses not webbed
    assert abs(_field(F, lo, pitch, [bx, 30, POD[2] + 30])[0]) < limit        # a boss's top carried
    # the room's walls are buried, however thin the wall; their outer faces are measured
    u, v = np.meshgrid(np.linspace(-200, 200, 9), np.linspace(50, 250, 5))
    side = lambda y: np.c_[u.ravel(), np.full(u.size, y), v.ravel()]
    top = lambda zz: np.c_[(u.ravel() - 400) / 2.2, (v.ravel() - 150) * 2, np.full(u.size, zz)]   # clear of the pipe
    src = trimesh.Trimesh(m.vertices, m.faces, process=False)
    assert room_walls(src, side(POD[1] / 2 - SIDE), rep["walls"]).all()
    assert room_walls(src, top(POD[2] - WALL), rep["walls"]).all()
    assert not room_walls(src, side(POD[1] / 2), rep["walls"]).any()
    assert not room_walls(src, top(POD[2]), rep["walls"]).any()
    # and resurface's gate, off the marched skin, keeps it too
    X, buried, d = R._sample_distances(R.canonical(m), _march(F, lo, pitch), rep["reach"], walls=rep["walls"])
    assert 0.4 < buried < 0.6 and np.quantile(d, 0.99) <= limit


def test_a_hollow_pod_on_a_coarse_grid_names_its_room_skin():
    # 8 mm is too coarse for the 6 mm wall and the 2 mm lip: nothing keeps the pod, and the candidate that
    # loses least is the small ball's skin with the room filled, not a ball on the ladder
    m, pitch, limit = pod(), 8.0, R.shape_limit() * 0.5925
    rep = seal(m.vertices, m.faces, pitch=pitch, limit=limit)[3]
    assert not rep["kept"] and rep["rooms"] == 1 and rep["genus"] == 0
    balls = [c["lostP99"] for c in rep["tried"] if not c.get("rooms")]
    assert balls and rep["lostP99"] < min(balls)
    assert sum(1 for c in rep["tried"] if c.get("rooms")) > 1                 # every room candidate is listed


def test_what_the_skin_leaves_outside_counts_however_far():
    skin = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
    fin = trimesh.creation.box(extents=(0.4, 6.0, 12.0))
    fin.apply_translation([0, 0, 27.0])                     # a fin standing 1 to 13 mm off the skin
    inner = trimesh.creation.icosphere(subdivisions=3, radius=8.0)
    src = trimesh.util.concatenate([skin, fin, inner])
    X, buried = R.source_samples(src, skin, probe=1.0, n=20000)
    assert abs(buried - inner.area / src.area) < 0.02       # the part deep inside is left out, the fin is not
    assert not R.shape_gate(skin, X, 0.05, 0.1, buried)["pass"]


def test_axial_seats_keep_a_shaft_separate_from_its_sleeve():
    from loadpath import classa, lathefit, subd
    from loadpath.stepedit import Model

    sleeve = trimesh.creation.annulus(3., 10., height=2., sections=96)
    pin = trimesh.creation.cylinder(radius=1.5, height=4., sections=96)
    tol = subd.pick_tolerance(noise=0.)[0]
    assembly = R.canonical(trimesh.util.concatenate([pin, sleeve]))
    shape, report = lathefit.recover(assembly, tol)
    model = Model(shape)
    assert model.solids == 2 and model.open == 0 and report["seats"] == 4
    assert classa.check(shape)["pass"]
    skin, _ = subd.tessellate(shape, deflection=tol / 10)
    assert R.deviation(assembly, skin)["p99"] < tol
    assert R.deviation(skin, assembly)["p99"] < tol

    # An overlap needs a union, not two solids in one file.
    pin.apply_translation([3., 0., 0.])
    assert lathefit.recover(trimesh.util.concatenate([pin, sleeve]), tol) is None


def test_a_shoulder_keeps_its_own_step_and_the_radial_clearance():
    from loadpath import lathefit, subd
    from loadpath.stepedit import Model

    # A prismatic shoulder and a second part inside the step clearance.
    section = np.array([[0., 0.], [10., 0.], [10., 2.], [7., 2.], [7., 6.], [0., 6.]])
    profile = trimesh.creation.revolve(section, sections=96)
    ring = trimesh.creation.annulus(8., 10., height=2., sections=96)
    ring.apply_translation([0., 0., 4.])
    source = R.canonical(trimesh.util.concatenate([profile, ring]))
    tol = subd.pick_tolerance(noise=0.)[0]
    shape, report = lathefit.recover(source, tol)
    model = Model(shape)
    assert report["seats"] == 5 and model.solids == 2 and model.open == 0
    skin, _ = subd.tessellate(shape, deflection=tol / 10)
    assert R.deviation(source, skin)["p99"] < tol


def test_variable_speed_wall_reparameterises_the_same_cubic():
    from loadpath.lathefit import _panel

    p = np.array([[0., 0.], [.1, .1], [.2, .1], [2., 0.]])
    wall = _panel(p, None, 2., 3., np.eye(3))
    a = np.sqrt(np.linalg.norm(p[-1]-p[-2]) / np.linalg.norm(p[1]-p[0]))
    for t in np.linspace(0., 1., 21):
        u = a*t / (1.-t+a*t)
        at = np.array([(1.-u)**3, 3*u*(1.-u)**2, 3*u*u*(1.-u), u**3]) @ p
        assert np.allclose(wall.Value(t, 0.5).Coord(), [*at, 2.5], atol=1e-12, rtol=0)


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, round(time.time() - t, 1), "s")
