# ci-group: study
"""The plate behind a seat comes out whole (seatband.py), a torn one is read as torn (seatread.py), and a hole that stays solid is said."""
import numpy as np
import pytest

from loadpath.mate import mated_faces
from loadpath.reconstruct import _meshed
from loadpath.seatband import _bridged, _even, complete, wrap
from loadpath.seatread import rims, seats
from loadpath.shapes import Box, Cylinder, manifold_from_trimesh, trimesh_from_manifold
from loadpath.spec import study_from_dict
from loadpath.verify import _union, filled_clearances, filled_warnings

STEP, MEMBER = 0.6, 4.0


def _study(**insert):
    """A body sits on a 10 to 20 mm ring, over a bore and a screw boss."""
    cyl = {"type": "cylinder", "p0": [15, 0, -4], "p1": [15, 0, 0]}
    return study_from_dict({
        "name": "seat", "material": "pa12", "minMember": MEMBER,
        "designSpace": {"type": "box", "min": [-26, -26, -24], "max": [26, 26, 0]},
        "preserve": [{"id": "boss", "shape": {**cyl, "r": 2.5}}],
        "keepOut": [{"id": "bore", "shape": {"type": "cylinder", "p0": [0, 0, -30], "p1": [0, 0, 5], "r": 10}},
                    {"id": "insert", "shape": {**cyl, "r": 1.2}, **insert}],
        "supports": [{"shape": {"type": "box", "min": [-26, -26, -24.1], "max": [26, 26, -23.9]}}],
        "loadCases": [{"name": "push", "loads": [{"shape": {"type": "tube", "center": [0, 0, 0], "axis": "z", "rInner": 10,
                                                            "r": 20, "length": 0.1}, "force": [0, 0, -50], "mate": "+z"}]}],
        "goal": {"volumeFraction": 0.2}, "resolution": {"pitch": 2 * STEP}})


def _grown(torn=True, rib=True):
    """(field, points, origin): a ring of plate with a wandering edge and a dimpled back, and a rib standing on it."""
    ax = [np.arange(a, b, STEP) for a, b in ((-27, 27), (-27, 27), (-26, 3))]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    x, y, z = P.T
    r, t = np.hypot(x, y), np.arctan2(y, x)
    wob = np.sin(9 * t) if torn else 0.0
    d = np.max([10.6 + 1.0 * wob - r, r - 19.0 - 1.0 * wob, z, -6.0 + 0.9 * wob * np.cos(r) - z], axis=0)
    if rib:
        d = np.minimum(d, np.max([np.abs(y) - 3.0, -x + 11.0, x - 24.0, z, -24.0 - z], axis=0))
    return np.clip(0.5 - d / (4 * STEP), 0, 1).reshape([len(a) for a in ax]), P, np.array([a[0] for a in ax])


def _part(study, fine, origin):
    m = manifold_from_trimesh(_meshed(fine, origin, STEP, 0.5, MEMBER)) ^ _union(study.design_space)
    return trimesh_from_manifold(m - _union([k.shape for k in study.keep_out]))


@pytest.fixture(scope="module")
def made():
    s = _study(cutsPreserve=True)
    fine, P, origin = _grown()
    out, rows = complete(fine, P, origin, STEP, 0.5, mated_faces(s), [k.shape for k in s.keep_out],
                         [r.shape for r in s.preserve], MEMBER, pitch=2 * STEP)
    return s, _part(s, fine, origin), _part(s, out, origin), rows, fine, out


def test_a_torn_dimpled_plate_comes_out_whole(made):
    pytest.importorskip("embreex")
    s, before, after, rows, *_ = made
    (was,), (now,) = seats(s, before), seats(s, after)
    assert not was["ok"] and {w.split(":")[0] for w in was["why"]} == {"ragged edge", "dimples"}
    assert now["ok"], now
    assert len(rows) == 1 and abs(rows[0]["depth"] - 6.0) < 0.5
    assert abs(now["back"] - was["back"]) < 0.5        # as thick as the search made it


def test_a_rib_on_the_back_is_left_standing(made):
    *_, fine, out = made
    k = [int(round((c - o) / STEP)) for c, o in zip((15, 0, -16), (-27, -27, -26))]
    at = tuple(slice(i - 2, i + 3) for i in k)
    assert np.allclose(out[at], fine[at]) and out[tuple(k)] > 0.5


def test_a_face_held_at_spots_is_not_covered():
    s = _study(cutsPreserve=True)
    fine, P, origin = _grown(torn=False, rib=False)
    x, y, _ = P.T
    spots = (np.abs(np.abs(np.arctan2(y, x)) - np.pi / 2) < 0.35).reshape(fine.shape)
    out, _ = complete(fine * spots, P, origin, STEP, 0.5, mated_faces(s), [k.shape for k in s.keep_out],
                      [r.shape for r in s.preserve], MEMBER, pitch=2 * STEP)
    bare = np.flatnonzero((np.abs(y) < 3) & (np.hypot(x, y) > 11) & (np.hypot(x, y) < 19))
    assert out.ravel()[bare].max() < 0.5


def test_a_hole_that_stays_solid_is_said():
    (row,) = filled_clearances(_study(bore=False))
    assert row["keepOut"] == "insert" and row["by"] == "boss" and row["share"] > 0.99
    assert "cutsPreserve" in filled_warnings([row])[0]
    assert filled_clearances(_study(bore=False, cutsPreserve=True)) == [] == filled_clearances(_study())


def _plate(covered):
    """A 3 mm disc mounted on z = 0 and a body that hangs off it, over its back as far as x < `covered` and past its rim on that side."""
    s = study_from_dict({
        "name": "plate", "material": "pa12", "minMember": MEMBER,
        "designSpace": {"type": "box", "min": [-26, -26, -24], "max": [26, 26, 0]},
        "preserve": [{"id": "disc", "shape": {"type": "cylinder", "p0": [0, 0, -3], "p1": [0, 0, 0], "r": 14}}],
        "supports": [{"region": "disc"}],
        "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [-26, -26, -24.1], "max": [26, 26, -23.9]},
                                                  "force": [0, 0, -50]}]}],
        "goal": {"volumeFraction": 0.2}, "resolution": {"pitch": 2 * STEP}})
    _, P, origin = _grown()
    x, y, z = P.T
    d = np.max([np.hypot(x, y) - 16.0, x - covered, z, -9.0 - z], axis=0)
    shape = [len(np.arange(a, b, STEP)) for a, b in ((-27, 27), (-27, 27), (-26, 3))]
    return s, np.clip(0.5 - d / (4 * STEP), 0, 1).reshape(shape), P, origin


def _disc(s, fine, origin):
    # padded as reconstruct does: the wrap runs on past the mounting plane to the grid's end
    m = manifold_from_trimesh(_meshed(np.pad(fine, 1), origin - STEP, STEP, 0.5, MEMBER)) ^ _union(s.design_space)
    return trimesh_from_manifold(m + _union([r.shape for r in s.preserve]))


def test_a_mounting_plate_the_body_carries_is_wrapped_to_its_rim():
    pytest.importorskip("embreex")
    s, fine, P, origin = _plate(6.0)
    out, rows = wrap(fine, P, origin, STEP, 0.5, [r.shape for r in s.preserve], s.design_space, (), MEMBER, pitch=2 * STEP)
    (was,), (now,) = rims(s, _disc(s, fine, origin)), rims(s, _disc(s, out, origin))
    assert not was["ok"] and "bare rim" in was["why"][0]
    assert len(rows) == 1 and now["ok"] and now["bareShare"] == 0


def test_a_plate_mostly_bare_stays_as_drawn():
    s, fine, P, origin = _plate(-6.0)
    out, rows = wrap(fine, P, origin, STEP, 0.5, [r.shape for r in s.preserve], s.design_space, (), MEMBER, pitch=2 * STEP)
    assert rows == [] and out is fine


@pytest.mark.parametrize("member, filled", [(4.0, True), (1.6, False)])
def test_a_shallow_hollow_where_a_run_on_leaves_the_edge_is_filled_and_a_deep_one_is_a_shape(member, filled):
    # a 20 mm disc and a slab that runs 2 mm past it on one side: the straight line over the corner is 1.8 mm off the disc
    w = np.arange(-30.0, 30.0, 0.5)
    x, y = np.meshgrid(w, w, indexing="ij")
    edge = np.hypot(x, y) - 20.0
    box = np.maximum(np.abs(x + 12.5) - 12.5, np.abs(y) - 22.0)
    body = np.minimum(edge, box)
    line, near = _bridged(edge < 0, body < 0, edge, body, edge - body, member, 0.5)
    i, j = np.searchsorted(w, 1.0), np.searchsorted(w, 20.5)
    assert body[i, j] > 0
    assert (line[i, j] < 0 and near[i, j] > 0.9) == filled
    if filled:      # and nothing past the line, nor on the disc's far side
        assert line[i, np.searchsorted(w, 23.0)] > 0
    assert near[np.searchsorted(w, 20.0), np.searchsorted(w, 0.0)] == 0


def test_a_rings_outer_wall_is_one_even_curve_where_the_body_runs_on_to_one_side():
    # a 10 to 20 mm ring, and a body that reaches 23 mm one way and stops at the ring's edge the other, with a step between
    w = np.arange(-35.0, 35.0, 0.5)
    x, y = np.meshgrid(w, w, indexing="ij")
    flat = np.stack([x, y, np.zeros_like(x)], -1)
    r = np.hypot(x, y)
    edge, slab = np.maximum(r - 20.0, 10.0 - r), np.where(x < 0, r - 23.0, r - 20.0)
    bore = Cylinder(np.array([0.0, 0, -9]), np.array([0.0, 0, 9]), 10.0)
    wall, own = _even(edge, slab < 0, np.zeros_like(slab, bool), (), flat, np.array([0.0, 0, 1]), [bore], MEMBER, 0.5)
    t = np.linspace(0, 2 * np.pi, 181)[:-1]
    R = np.array([np.interp(0, -_ray(wall, w, a)[::-1], np.arange(12.0, 30.0, 0.1)[::-1]) for a in t])
    assert R.min() > 19.8 and R.max() < 24.0 and own[np.searchsorted(w, 20.0), 70] > 0.99
    # 3 mm of run-on is spread over the turn: nowhere steeper than a third of what the step was over its 10 degrees
    assert np.abs(np.roll(R, -5) - R).max() < 1.0


def _ray(m, w, a):
    from scipy.ndimage import map_coordinates

    s = np.arange(12.0, 30.0, 0.1)
    return map_coordinates(m, [(s * np.cos(a) - w[0]) / 0.5, (s * np.sin(a) - w[0]) / 0.5], order=1)


def test_a_strand_between_two_feet_becomes_a_member():
    # a handlebar mount's feet on the light it carries: 2.2 mm wide and 1.7 mm deep between them, members of 3 (4.7 by its grid)
    ax = [np.arange(a, b, STEP) for a, b in ((-25, 25), (-14, 14), (-20, 3))]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    x, y, z = P.T
    legs = np.hypot(np.abs(x) - 12.0, y + z) - 7.0                # they lean: no plate behind the face
    strand = np.max([np.abs(x) - 12.0, np.abs(y) - 1.1, -1.7 - z], axis=0)

    def field(d):
        return np.clip(0.5 - np.maximum(d, z) / (4 * STEP), 0, 1).reshape([len(a) for a in ax])

    face = [(Box([-22, -12, -0.05], [22, 12, 0.05]), np.zeros(3), np.array([0.0, 0.0, 1.0]))]
    origin = np.array([a[0] for a in ax])
    tied, _ = complete(field(np.minimum(legs, strand)), P, origin, STEP, 0.5, face, member=MEMBER, pitch=2 * STEP)
    across = (tied >= 0.5)[len(ax[0]) // 2]
    i, j = np.argwhere(across).T
    assert (len(np.unique(i)) + 1) * STEP >= MEMBER - STEP and ax[2][j.min()] <= -MEMBER + STEP and ax[2][j.max()] <= STEP
    # two feet with nothing between them are left as the search made them
    apart = field(legs)
    assert np.array_equal(complete(apart, P, origin, STEP, 0.5, face, member=MEMBER, pitch=2 * STEP)[0], apart)

    # held there by tape, the two are one pad: convex, as deep as a cell at least
    from loadpath.mate import MatedFace
    taped = MatedFace(face[0])
    taped.joint = 0.01
    one = complete(apart, P, origin, STEP, 0.5, [taped], member=MEMBER, pitch=2 * STEP)[0] >= 0.5
    top = one[:, :, np.searchsorted(ax[2], -STEP)]
    assert top[len(ax[0]) // 2].sum() * STEP > 2 * MEMBER and not (one & (ax[2] > STEP)).any()
    assert one[len(ax[0]) // 2].any(0).sum() * STEP >= MEMBER - STEP
    # but not where they stand so far apart that it would be mostly new plate
    far = field(np.hypot(np.abs(x) - 17.0, y + z) - 4.0)
    a, b = (complete(far, P, origin, STEP, 0.5, f, member=MEMBER, pitch=2 * STEP)[0] for f in ([taped], face))
    assert np.array_equal(a, b)
