# ci-group: study
"""
Loads that come through a stiff body (loads[].mate, loadpath/mate.py): the
part meets the body where the design wants to, not over the whole face.
"""
import dataclasses

import numpy as np
import pytest
import trimesh

from loadpath.domain import boundary_conditions, build_domain
from loadpath.fem import HexMesh
from loadpath.mate import Mated, body_springs, contact_report, contacts, joint_holds, pushes_only
from loadpath.onepiece import split_supports
from loadpath.reconstruct import reconstruct
from loadpath.simp import SimpOptions, optimize
from loadpath.spec import study_from_dict

FACE = {"type": "box", "center": [0, 0, 0], "size": [60, 36, 0.1]}


def _study(mate="-z", **load):
    """A post clamped at its top, carrying a body on a 60 x 36 mm face under it."""
    ld = {"shape": FACE, "force": [0, -20, -60], **load}
    if mate is not None:
        ld["mate"] = mate
    return study_from_dict({
        "name": "hung-body", "material": "pa12", "minMember": 3.0,
        "designSpace": {"type": "box", "min": [-30, -18, 0], "max": [30, 18, 30]},
        "keepOut": [{"id": "body", "bore": False, "shape": {"type": "box", "min": [-30, -18, -40], "max": [30, 18, 0]}}],
        "supports": [{"shape": {"type": "box", "min": [-8, -8, 29.9], "max": [8, 8, 30.1]}}],
        "loadCases": [{"name": "hang", "loads": [ld]}],
        "goal": {"volumeFraction": 0.15}, "resolution": {"pitch": 3.0},
    })


def _wrench(f, xyz, at):
    return f.sum(axis=0), np.cross(xyz - at, f).sum(axis=0)


def _mated(pts, force, moment=(0, 0, 0), one_way=False, way=(0, 0, -1)):
    return Mated(np.array(force, float), np.array(moment, float), np.zeros(3),
                 np.array(way, float), one_way=one_way)


def test_a_contact_beside_the_load_is_named():
    x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21))
    pts = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()]
    sits, share = _mated(pts, [0, 0, -1.0], one_way=True), np.ones(len(pts)) / len(pts)
    assert not sits.tips(pts, share) and not sits.tips(pts + [0.9, 0, 0], share)
    assert sits.tips(pts + [1.1, 0, 0], share)


@pytest.mark.parametrize("one_way", [False, True])
def test_the_whole_wrench_reaches_a_contact_off_centre(one_way):
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-2, 20, 60), rng.uniform(-3, 9, 60), rng.uniform(-0.2, 0.2, 60)]
    share, force, moment = rng.random(60), [3.0, -20.0, -60.0], [10.0, 20.0, -7.0]
    got_f, got_m = _wrench(_mated(pts, force, moment, one_way).forces(pts, share)[0], pts, np.zeros(3))
    assert np.allclose(got_f, force) and np.allclose(got_m, moment)


def test_a_resting_body_presses_like_a_rigid_footing():
    """Load a tenth of the length from the edge of a strip: the pressure is a triangle over three times that, its
    peak 2 F / (3 a b) (Meyerhof's no-tension footing)."""
    x = np.linspace(-0.5, 0.5, 2001)
    pts = np.c_[x, np.tile([-0.1, 0.0, 0.1], 667), 0 * x]
    share = np.full(len(x), 1.0 / len(x))
    f = _mated(pts, [0, 0, -1.0], [0, 0.4, 0], True).forces(pts, share)[0]          # the push 0.4 off centre
    p = -f[:, 2] / share
    assert p.min() >= 0 and np.isclose(p.max(), 2 / (3 * 0.1), rtol=0.01)
    assert np.isclose((np.abs(p) > 1e-9).mean(), 0.3, atol=0.01)


@pytest.mark.parametrize("load, sits", [({}, True), ({"moment": [2500, 0, 0]}, False), ({"force": [5, 0, 0]}, False),
                                        ({"direction": "any"}, False)])
def test_a_body_that_would_tip_off_the_face_is_held(load, sits):
    st = _study(**load)
    assert pushes_only(st, st.load_cases[0].loads[0]) is sits


def _face(d):
    return np.abs(d.mesh.elem_centers()[:, 2] - 1.5) < 1.0


def test_the_face_is_room_not_a_plate():
    """Spread over a face, the load pins it solid from edge to edge; through a body it pins none of it."""
    plate, room = build_domain(_study(None)), build_domain(_study())
    assert plate.preserve[_face(plate)].mean() > 0.9
    assert room.preserve[_face(room)].mean() < 0.05
    f = room.loads[0].reshape(-1, 3)
    net, turn = _wrench(f, room.mesh.node_xyz, np.zeros(3))
    assert np.allclose(net, [0, -20, -60]) and np.allclose(turn, 0, atol=1e-6)


@pytest.mark.parametrize("tilt", [0.0, 0.3])
def test_the_body_shifts_and_tips_freely_and_does_not_bend(tilt):
    """Its springs hold no rigid motion square to the face, and a bow of the face costs a thin plate's energy
    (D / 2 * curvature^2 * area)."""
    n = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
    ijk = np.array([[i, j, k] for i in range(24) for j in range(12) for k in range(12)])
    mesh = HexMesh(ijk, 1.0, np.zeros(3))
    xyz = mesh.node_xyz
    nodes = np.flatnonzero(np.abs((xyz - [0, 0, 1.0]) @ n) < 0.5 - 1e-9)
    k = body_springs(mesh, [(nodes, n), (nodes, n)])
    x = xyz[:, 0] * np.cos(tilt) + xyz[:, 2] * np.sin(tilt)
    y = xyz[:, 1]
    cost = lambda h: float((h[:, None] * n).ravel() @ (k @ (h[:, None] * n).ravel())) / 2  # noqa: E731
    plate = 50 * 2.0 ** 3 / 12
    area = 12 * np.ptp(x[nodes])
    bow = cost(1e-3 * x ** 2 / 2)
    assert cost(1.0 + 0.3 * y) < 1e-9 * bow * 1e6
    if tilt == 0:
        assert cost(1.0 + 0.2 * x + 0.3 * y) < 1e-9 * bow * 1e6
        assert np.isclose(bow, plate / 2 * 1e-6 * area, rtol=0.15)
    one = np.repeat([[1.0, 2.0, 3.0]], len(xyz), 0).ravel()
    assert np.abs(k @ one).max() < 1e-9


def _design(d, **opts):
    return optimize(d, 0.39, SimpOptions(volume_fraction=0.15, filter_radius=6.0, max_iterations=40, **opts)).xphys


def test_the_design_meets_the_body_only_where_it_carries(monkeypatch):
    d = build_domain(_study())
    x = _design(d)
    c = d.mesh.elem_centers()
    met = x[_face(d)] > 0.5
    corner = (np.abs(c[_face(d), 0]) > 24) & (np.abs(c[_face(d), 1]) > 12)
    assert 0.1 < met.mean() < 0.6
    assert met[corner].mean() < 0.1
    # the body is rigid in effect: ten times stiffer moves next to nothing
    monkeypatch.setattr("loadpath.mate.PLATE", 500.0)
    moved = ((_design(build_domain(_study())) > 0.5) ^ (x > 0.5)).sum()
    assert moved < 0.05 * (x > 0.5).sum()


@pytest.mark.parametrize("z", [0.0, 1.3])
def test_the_contact_ends_flat_on_the_body(z):
    """On the grid's cells and between them: a foot wider than the face reaches it flat, and rolls off past its edge
    (it stopped up to a cell short of a body the optimizer kept clear of)."""
    st = _study(shape={"type": "box", "center": [0, 0, z], "size": [24, 18, 0.1]})
    st.keep_out[0].shape.hi[2] = z
    d = build_domain(st)
    c = d.mesh.elem_centers()
    mesh, _ = reconstruct(st, d, ((np.abs(c[:, 0]) < 18) & (np.abs(c[:, 1]) < 14)).astype(float))
    x, y = np.meshgrid(np.arange(-16.0, 16.1, 1.0), np.arange(-8.0, 8.1, 2.0))
    low = np.full(x.size, np.inf)
    at, ray, _ = mesh.ray.intersects_location(np.c_[x.ravel(), y.ravel(), 0 * x.ravel() - 20],
                                              np.tile([0, 0, 1.0], (x.size, 1)))
    np.minimum.at(low, ray, at[:, 2] - z)
    face, off = np.abs(x.ravel()) < 11.0, np.abs(x.ravel()) > 14.5
    assert np.abs(low[face]).max() < 0.02
    assert low.min() > -0.02 and low[off].min() > 0.3


def _foot(x0, x1, gap=0.0):
    m = trimesh.creation.box(extents=[x1 - x0, 20, 10])
    return m.apply_translation([(x0 + x1) / 2, 0, 5 + gap])


def test_the_joint_is_held_to_its_own_strength():
    """A 60 N pull through the middle of a 30 x 20 mm foot is F / A; with the foot a sixth of its length off the
    load's line, its far edge takes twice that (F / A (1 + 6 e / b)); a foot short of the face holds nothing."""
    st = _study(force=[0, 0, -60], mateStrength=0.48)
    row = contacts(st, _foot(-15, 15), 48.0)[0]
    assert np.isclose(row["area"], 600, rtol=0.01) and np.isclose(row["pull"], 0.1, rtol=0.02)
    assert np.isclose(row["safetyFactor"], 4.8, rtol=0.02)
    assert np.isclose(contacts(st, _foot(-10, 20), 48.0)[0]["pull"], 0.2, rtol=0.05)
    assert contacts(st, _foot(-15, 15, gap=0.5), 48.0)[0]["safetyFactor"] == 0
    assert not contact_report(st, _foot(-15, 15), 48.0, 2.0)[1] and contact_report(st, _foot(-15, 15), 48.0, 5.0)[1]


def test_a_body_across_two_pieces_does_not_make_them_one():
    """Two posts, each held at its own top, meet one body: two pieces of part, and the handled state joins them."""
    st = _study()
    box = type(st.supports[0].shape)
    st.supports[0].shape = box(np.array([-30, -6, 29.9]), np.array([-21, 6, 30.1]))
    st.supports.append(dataclasses.replace(st.supports[0], shape=box(np.array([21, -6, 29.9]), np.array([30, 6, 30.1]))))
    d = build_domain(st)
    c = d.mesh.elem_centers()
    posts = np.abs(c[:, 0]) > 20
    assert split_supports(d, posts) == 2
    assert split_supports(d, posts | (c[:, 2] < 4)) == 1
    assert split_supports(d, _design(d, one_piece=3.0)) == 1


def test_the_checks_put_the_moment_on_what_was_built():
    """The delivered contact is one foot off to a side: the force still acts at the body's own place."""
    st = _study()
    ijk = np.array([[i, j, k] for i in range(5) for j in range(5) for k in range(10)])
    foot = HexMesh(ijk, 3.0, np.array([10.0, 0.0, 0.0]))
    st.supports[0].shape = type(st.supports[0].shape)(np.array([10, 0, 29.9]), np.array([25, 15, 30.1]))
    f = boundary_conditions(st, foot).loads[0].reshape(-1, 3)
    net, turn = _wrench(f, foot.node_xyz, np.zeros(3))
    assert np.allclose(net, [0, -20, -60]) and np.allclose(turn, 0, atol=1e-6)


@pytest.mark.parametrize("bad", [[0, 0, 0], "down", [1, 2]])
def test_a_direction_that_is_none_is_refused(bad):
    with pytest.raises(ValueError, match="mate is the way"):
        _study(bad)


def _dict(**over):
    d = {"name": "padded", "material": "pa12",
         "designSpace": {"type": "box", "min": [-30, -18, 0], "max": [30, 18, 30]},
         "preserve": [{"id": "pad", "shape": {"type": "box", "min": [-20, -12, 0], "max": [20, 12, 6]}}],
         "keepOut": [{"id": "body", "shape": {"type": "box", "min": [-30, -18, -40], "max": [30, 18, 0]}}],
         "supports": [{"shape": {"type": "box", "min": [-8, -8, 29.9], "max": [8, 8, 30.1]}}],
         "loadCases": [{"name": "hang", "loads": [{"region": "pad", "force": [0, 0, -60], "mate": "-z"}]}],
         "resolution": {"pitch": 3.0}}
    return {**d, **over}


def test_a_drawn_pad_under_a_body_becomes_room():
    """The pad the study preserved is design space, the load is on its face toward the body."""
    s = study_from_dict(_dict())
    assert not [r for r in s.preserve if r.id == "pad"]
    ld = s.load_cases[0].loads[0]
    lo, hi = ld.shape.bounds()
    assert np.allclose(lo[:2], [-20, -12], atol=0.1) and np.allclose(hi[:2], [20, 12], atol=0.1)
    assert abs(lo[2]) < 0.05 and hi[2] < 0.2
    d = build_domain(s)
    assert not d.preserve.any()


def test_a_body_left_in_the_design_space_is_named():
    s = study_from_dict(_dict(keepOut=[], designSpace={"type": "box", "min": [-30, -18, -40], "max": [30, 18, 30]}))
    with pytest.raises(ValueError, match="Keep that body out"):
        build_domain(s)


def test_a_loaded_drawn_pad_gets_no_collar():
    """A load on a pad that is drawn is on the pad: the design cells beside it stay the design's."""
    d = _dict()
    del d["loadCases"][0]["loads"][0]["mate"]
    dom = build_domain(study_from_dict(d))
    c = dom.mesh.elem_centers()
    beside = (np.abs(c[:, 0]) > 21) | (np.abs(c[:, 1]) > 13) | (c[:, 2] > 7)
    assert dom.preserve[~beside].all() and not dom.preserve[beside].any()


def test_an_optimizer_that_holds_loads_still_refuses_a_body():
    with pytest.raises(ValueError, match="mate does not work with multiMaterial"):
        study_from_dict(_dict(material=["tpu", "pla"], multiMaterial={"materials": ["tpu", "pla"]}))


@pytest.mark.parametrize("load", [{}, {"mateStrength": 0.48}, {"force": [0, 0, 60], "moment": [900, -300, 0]},
                                  {"force": [0, -20, -60], "moment": [2500, 0, 0]}])
def test_the_limit_on_a_joint_is_read_as_the_check_reads_it_and_steers_the_right_way(load):
    st = _study(**load)
    joint, = build_domain(st).mate_joints
    # the last layer of cells under the face, solid over a strip of it: what `contacts` reads on that strip
    assert len(joint.cells) == 20 * 12 and joint.area == pytest.approx(9.0)
    strip = joint.pts[:, 0] < 12
    uses = joint.use(np.where(strip, 1.0, 0.0))[0].reshape(2, -1)[:, strip]
    foot = trimesh.creation.box(bounds=[[-30, -18, 0], [12, 18, 10]])
    row, = contacts(st, foot, st.material.strength)
    assert uses.max() * row["safetyFactor"] == pytest.approx(1.0, rel=0.12)       # (cell middles against the edge)
    # and the slope, on a grey design
    rng = np.random.default_rng(0)
    rho, way = rng.uniform(0.3, 1.0, len(joint.cells)), rng.normal(size=len(joint.cells))

    def g(r):
        return float(np.sum(joint.use(r)[0] ** 3))

    slope = joint.use(rho, lambda u: 3 * u ** 2)[1] @ way
    assert (g(rho + 1e-5 * way) - g(rho - 1e-5 * way)) / 2e-5 == pytest.approx(slope, rel=1e-4)


def test_the_least_mass_part_keeps_the_contact_its_joint_needs():
    """Minimum mass under a stress limit alone meets the body on fingertips: no stress is read at a contact."""
    from loadpath.constrained import Limits, optimize_constrained

    st = _study(mateStrength=0.48)
    d = build_domain(st)
    met = []
    for joint in (None, 0.5):
        o = SimpOptions(volume_fraction=0.3, filter_radius=6.0, max_iterations=45)
        x = optimize_constrained(d, 0.39, o, Limits(st.material.strength / 3, None, st.material.E, joint=joint)).xphys
        met.append((x[d.mate_joints[0].cells] > 0.5).sum())
        used = d.mate_joints[0].use(x[d.mate_joints[0].cells])[0].max()
        assert (used < 0.6) == (joint is not None)
    assert met[1] > 3 * met[0]


def test_a_strut_beside_the_body_is_not_cut_with_the_contacts_edge():
    """A plate over the body and a post beside it, 8 mm off, that runs on down past the face: the contact's rounded
    edge is not the post's (a robot arm lost the struts that pass its motor)."""
    st = study_from_dict(_dict(
        designSpace=[{"type": "box", "min": [-30, -18, 0], "max": [60, 18, 30]},
                     {"type": "box", "min": [21, -18, -40], "max": [60, 18, 30]}],
        keepOut=[{"id": "body", "shape": {"type": "box", "min": [-30, -18, -40], "max": [21, 18, 0]}}]))
    dom = build_domain(st)
    c = dom.mesh.elem_centers()
    x = ((c[:, 2] > 0) & (c[:, 2] < 12) | (c[:, 0] > 28) & (c[:, 0] < 40) & (np.abs(c[:, 1]) < 6)).astype(float)
    mesh, _ = reconstruct(st, dom, x)
    for z in (-9.0, -21.0, -33.0):
        got = mesh.section([0, 0, 1], [0, 0, z])
        assert got is not None and got.to_2D()[0].area > 0.7 * 144, z


def test_a_resting_body_fails_on_a_contact_it_would_tip_off():
    """Pressed down beside all the contact there is, a body that only rests tips; taped there, the tape takes the pull."""
    for strength, holds in ((None, False), (5.0, True)):
        st = _study(force=[0, 0, 60], **({} if strength is None else {"mateStrength": strength}))
        assert joint_holds(st) == (strength is not None)
        (row,), warn = contact_report(st, _foot(4, 20), 48.0, 2.0)
        assert (row["safetyFactor"] > 2) == holds and bool(warn) != holds
        assert contact_report(st, _foot(-15, 15), 48.0, 2.0)[0][0]["safetyFactor"] > 2


def test_smoothing_leaves_the_mated_face_flat():
    """The surface's fairing rounds what it is let loose on: a face a body sits on keeps its edge and its plane."""
    from loadpath.fairform import fair_iso
    from loadpath.mate import HeldFace
    from loadpath.shapes import shape_from_spec

    mesh = trimesh.creation.box(extents=(16, 10, 6)).subdivide_to_size(0.9)
    mesh.merge_vertices()
    region = shape_from_spec({"type": "box", "min": [-8, -5, 1], "max": [8, 5, 3]})
    top = mesh.vertices[:, 2] > 3 - 1e-6
    for held, stays in (((), False), ((HeldFace((region, np.array([0.0, 0, 3]), np.array([0.0, 0, 1])), 2.0),), True)):
        m = mesh.copy()
        fair_iso(m, 1.0, held)
        assert (np.abs(m.vertices - mesh.vertices)[top].max() < 1e-3) == stays
    assert np.abs(m.vertices - mesh.vertices)[~top].max() > 0.05      # the rest is still smoothed


def test_the_body_does_not_hold_a_column_up():
    """In the buckling check the body keeps the face it presses together, and the column still sways and tips under
    it: fixed at the foot and free at the top, Euler's load, as with the force put on the face by hand."""
    from loadpath.verify import _buckling_on, _wall_samples

    got = []
    for mate in (None, "+z"):
        ld = {"shape": {"type": "box", "min": [-4, -4, 79.9], "max": [4, 4, 80.1]}, "force": [0, 0, -100]}
        study = study_from_dict({
            "name": "column", "material": "pa12", "designSpace": {"type": "box", "min": [-4, -4, 0], "max": [4, 4, 80]},
            "keepOut": [{"id": "body", "shape": {"type": "box", "min": [-9, -9, 80], "max": [9, 9, 90]}}],
            "supports": [{"shape": {"type": "box", "min": [-4, -4, -0.1], "max": [4, 4, 0.1]}}],
            "loadCases": [{"name": "press", "loads": [{**ld, **({"mate": mate} if mate else {})}]}],
            "goal": {"safetyFactor": 2.0}, "resolution": {"pitch": 2.0}})
        part = trimesh.creation.box(bounds=[[-4, -4, 0], [4, 4, 80]])
        got.append(_buckling_on(study, part, 2.0, None, [None], _wall_samples(part))["cases"][0]["gridFactor"])
    euler = np.pi ** 2 * study.material.E * 8 ** 4 / 12 / (4 * 80 ** 2) / 100
    assert np.allclose(got, euler, rtol=0.03), (got, euler)
