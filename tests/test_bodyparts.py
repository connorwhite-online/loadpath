"""Body and parts of one fused solid (bodyparts.py): a rack of thin rails and wheels on hubs come off a box as
parts, the box's own edges and a thick limb do not; the body's handles are filled; a nearly closed mesh is a
solid by its winding number."""
import numpy as np
import trimesh

from loadpath import bodyparts as B
from loadpath import edtjit

PITCH = 1.5


def _grid(lo, hi):
    ax = [np.arange(a, b + PITCH, PITCH) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1), np.array(lo, float)


def _field(ins):
    F = (edtjit.distance(ins) - edtjit.distance(~ins)) * PITCH
    return F - np.sign(F) * 0.5 * PITCH


def _box(X, lo, hi):
    return ((X >= lo) & (X <= hi)).all(-1)


def _cyl(X, c, r, y0, y1):
    """A cylinder about a lateral (y) axis through c = (x, z)."""
    return (np.hypot(X[..., 0] - c[0], X[..., 2] - c[1]) <= r) & (X[..., 1] >= y0) & (X[..., 1] <= y1)


WHEELS = [(x, s) for x in (-75.0, 75.0) for s in (-1.0, 1.0)]


def truck():
    """A 240 x 110 x 70 box with four wheel arches, in each a wheel (radius 18, 12 wide) on a hub (radius 5),
    and on the roof a rack: two rails and four cross bars 3 mm thick on six posts, 5 mm of air under it.
    Returns (body alone, wheels, rack, grid origin) as voxel sets."""
    X, lo = _grid([-135, -70, -25], [135, 70, 85])
    body = _box(X, [-120, -55, 0], [120, 55, 70])
    wheels, rack = [], np.zeros(body.shape, bool)
    for x, s in WHEELS:
        body &= ~_cyl(X, (x, 6.0), 23.0, *sorted([s * 37.0, s * 56.0]))         # the arch
        w = _cyl(X, (x, 6.0), 18.0, *sorted([s * 42.0, s * 54.0])) | _cyl(X, (x, 6.0), 5.0, *sorted([s * 35.0, s * 43.0]))
        wheels.append(w & ~body)
    for y in (-30.0, 30.0):
        rack |= _box(X, [-60, y - 1.5, 75], [60, y + 1.5, 78])
        for x in (-55.0, 0.0, 55.0):
            rack |= _box(X, [x - 1.5, y - 1.5, 70], [x + 1.5, y + 1.5, 76])
    for x in (-40.0, -15.0, 15.0, 40.0):
        rack |= _box(X, [x - 1.5, -30, 75], [x + 1.5, 30, 78])
    return body, wheels, rack & ~body, lo


def test_rack_and_wheels_come_off_a_box():
    body, wheels, rack, lo = truck()
    whole = body | rack
    for w in wheels:
        whole = whole | w
    Fb, labels, parts = B.split(_field(whole), lo, PITCH)
    big = sorted(parts, key=lambda p: -p["volume"])
    rev = [p for p in parts if p["kind"] == "revolution"]
    assert len(rev) == 4 and all(abs(abs(p["axis"][1]) - 1.0) < 0.02 for p in rev)      # four wheels, axes lateral
    for p, (x, s) in zip(sorted(rev, key=lambda p: (p["centre"][0], p["centre"][1])), WHEELS):
        assert abs(p["centre"][0] - x) < PITCH and abs(p["centre"][2] - 6.0) < PITCH
        assert abs(p["volume"] - np.pi * 18.0 ** 2 * 12.0) < 0.15 * np.pi * 18.0 ** 2 * 12.0
    assert sum(p["kind"] == "part" for p in big[:5]) == 1                            # and the rack, one piece
    # the rack (but for the feet of its posts, shorter than the ball that found it) and the wheels are
    # labelled, and the body is the box with its arches: no node of it lost further than the largest ball
    # from where a part stood
    took = labels > 0
    assert (took[rack].mean() > 0.9) and all(took[w].mean() > 0.95 for w in wheels)
    got = Fb < 0
    wrong = got != body
    reach = max(p["radius"] for p in parts) / PITCH + 2.0
    assert not (wrong & (edtjit.distance(took) > reach)).any()
    assert wrong.sum() < 0.01 * body.sum()
    assert (got & rack).sum() < 0.1 * rack.sum() and not any((got & w).sum() > 0.02 * w.sum() for w in wheels)
    # which part a point belongs to
    X = np.array([[0.0, 30.0, 76.5], [75.0, 48.0, -8.0], [0.0, 0.0, 70.0]])
    a = B.assign(X, labels, lo, PITCH)
    assert parts[a[0]]["kind"] == "part" and parts[a[1]]["kind"] == "revolution" and a[2] == -1


def test_edges_and_a_thick_limb_are_body():
    X, lo = _grid([-70, -50, -10], [70, 50, 70])
    box = _box(X, [-50, -30, 0], [50, 30, 40])
    for ins in (box, box | _box(X, [20, -30, 0], [50, 30, 60])):            # a box; an L: a limb 30 thick on a body 40 thick
        Fb, labels, parts = B.split(_field(ins), lo, PITCH)
        assert parts == [] and not labels.any() and ((Fb < 0) == ins).all()


def test_handles_are_filled_by_the_smallest_ball():
    X, lo = _grid([-70, -50, -10], [70, 50, 50])
    box = _box(X, [-50, -30, 0], [50, 30, 40])
    eye = box & ~_box(X, [-60, -2, 30], [60, 2, 34])                        # a slot 4 mm high right through it
    F, r, euler = B.close_handles(_field(box), PITCH)
    assert r == 0.0 and euler == 2
    F, r, euler = B.close_handles(_field(eye), PITCH)
    assert euler == 2 and 2.0 <= r <= 4.5                                    # half the slot, to the ladder's rung
    assert ((F < 0) != box).sum() < 0.2 * (box & ~eye).sum()               # the ball does not enter the slot: it is solid again


def test_a_nearly_closed_mesh_is_a_solid_by_winding():
    m = trimesh.creation.box(extents=[60, 40, 30])
    m = m.subdivide().subdivide().subdivide()
    m.update_faces(np.arange(len(m.faces)) != 7)                             # one triangle gone: not watertight
    w = trimesh.creation.cylinder(radius=10, height=50, sections=48)        # a part run through it, its ends inside and out
    w.apply_translation([0, 0, 10])
    src = trimesh.util.concatenate([m, w])
    assert not src.is_watertight
    F, lo, pitch, rep = B.solid(src.vertices, src.faces, pitch=1.0)
    assert rep["ambiguous"] < 0.01 and rep["lostP99"] < 0.5 * pitch
    vol = (F < 0).sum() * pitch ** 3
    true = 60 * 40 * 30 + np.pi * 100 * 20
    assert abs(vol - true) < 0.03 * true


def test_body_of_a_mesh_reports_its_parts():
    from loadpath.benchmarks.generated import _march

    body, wheels, rack, lo = truck()
    whole = body | rack
    for w in wheels:
        whole = whole | w
    src = _march(_field(whole), lo, PITCH)
    b = B.body(src.vertices, src.faces, pitch=PITCH, limit=1.0)
    rep = b["report"]
    assert rep["solid"] == "winding" and rep["kept"] and rep["genus"] == 0
    assert b["mesh"].is_watertight and b["mesh"].euler_number == 2
    assert sum(p["kind"] == "revolution" for p in b["parts"]) == 4
    assert 0.1 < rep["partsArea"] < 0.25 and abs(sum(p["area"] for p in b["parts"]) - rep["partsArea"]) < 1e-9
    # the body's surface is the box's: its top face is flat where the rack stood over it
    assert b["mesh"].vertices[:, 2].max() < 70.0 + 2.0 * PITCH


def _rolled_cover():
    # Sample a quarter-cubic plan and a quartic section, independent of
    # the solver's angular basis and chord-length parameterisation.
    rings = []
    half = np.array([60., 30.])
    r = 22.
    s = np.linspace(0., 1., 61)
    corner = np.column_stack(((1-s)**3, s**3))
    for t in np.linspace(0., 17., 49):
        q = half-t - (r-t) * corner[:, ::-1]
        loop = []
        for x, y in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
            quarter = q[::x*y] * [x, y]
            loop.extend(quarter)
            end = quarter[-1] * ([-1, 1] if x*y > 0 else [1, -1])
            m = round(np.linalg.norm(end-quarter[-1]))
            loop.extend(np.linspace(quarter[-1], end, 2*m+1)[1:-1])
        rings.append(np.column_stack((loop, np.full(len(loop), 6.*(1-t/17.)**4))))
    n, last = len(rings[0]), len(rings)*len(rings[0])
    V = np.vstack([*rings, [0., 0., 6.], [0., 0., 0.]])
    run = np.arange(n)
    prev = np.roll(run, -1)
    a = np.arange(last-n)
    b = a - a%n + prev[a%n]
    F = np.vstack([np.column_stack([a, b+n, b]), np.column_stack([a, a+n, b+n]),
                   np.column_stack([run, prev, np.full(n, last)]),
                   np.column_stack([prev+last-n, run+last-n, np.full(n, last+1)])])
    return trimesh.Trimesh(V, F, process=False)


def test_rolled_cover_keeps_the_centre_and_grades_the_written_edges():
    import tempfile
    from pathlib import Path
    from loadpath import classa, resurface, shellfit, step, subd

    mesh = _rolled_cover()
    shape, info = shellfit.recover(mesh, .1)
    assert info["tabs"] == info["pocketFloors"] == 0
    with tempfile.TemporaryDirectory() as tmp:
        saved = step.write_step(shape, str(Path(tmp)/"cover.step"), verify=True, decimals=None, keep_readback=True)
    assert saved["readBackValid"]
    back = saved["readBackShape"]
    grade = classa.check(back, target="A+", grid=36, samples=36)
    assert grade["pass"] and grade["counts"]["openEdges"] == grade["counts"]["singularFaces"] == 0
    skin = subd.tessellate(back, deflection=.01)[0]
    assert resurface.shape_gate(skin, resurface.source_samples(mesh)[0], 0., .1)["pass"]
    assert shellfit.recover(trimesh.creation.box([120., 60., 6.]), .1) is None


def test_rolled_cover_uses_the_measured_deck_in_all_six_directions():
    from loadpath import classa, resurface, shellfit, subd

    source = _rolled_cover()
    for axis in range(3):
        for sign in (-1, 1):
            mesh = source.copy()
            # Cycle the axes and flip two signs together to keep winding.
            vertices = np.roll(np.asarray(mesh.vertices) * [sign, 1., sign], axis+1, axis=1)
            mesh.vertices = vertices + [11., -7., 31.]
            shape, report = shellfit.recover(resurface.canonical(mesh), .1)
            assert report == dict(layout="rolled-cover", tabs=0, pocketFloors=0)
            grade = classa.check(shape, target="A+")
            assert grade["pass"] and grade["counts"]["openEdges"] == 0
            skin, _ = subd.tessellate(shape, deflection=.01)
            np.testing.assert_allclose(skin.bounds, mesh.bounds, atol=.01, rtol=0.)
            # A reversed front and back can have exactly the same bounds.
            assert resurface.deviation(mesh, skin, n=2000)["p99"] < .1

    # A broad planar surface that is oblique to all three axes cannot
    # establish one of these signed frames.
    source.apply_transform(trimesh.transformations.rotation_matrix(.23, [.1, .3, .4]))
    assert shellfit.recover(source, .1) is None


def test_pocket_relief_eases_into_a_straight_rail():
    from loadpath.shellfit import _blend, _bernstein
    from loadpath.surfacing import chord_params

    theta = np.linspace(0., np.pi/9, 5)
    arc = np.column_stack((5*np.sin(theta), 5*(1-np.cos(theta)), np.zeros_like(theta)))
    c = _blend(arc, np.array([1., 0., 0.]), np.array([0., 1., 0.]), .1)
    assert np.max(np.abs(c[:4, 1])) == 0.
    assert np.all(np.diff(c[:, 0]) > 0)
    s = chord_params(arc)
    s = (3*s + np.sqrt(s)) / 4
    assert np.max(np.linalg.norm(_bernstein(len(c)-1, s) @ c - arc, axis=1)) <= .1


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, round(time.time() - t, 1), "s")
