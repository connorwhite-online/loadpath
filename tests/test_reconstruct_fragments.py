"""reconstruct() and the material it drops: a subtract-shaped preserve
(a duct rim round an opening) must not sever what the optimizer ran up
through its opening, a fragment meshing cuts loose from the field's own
body is reported loudly, and each outcome's field is saved to re-mesh.

Run: python -m pytest -q tests/test_reconstruct_fragments.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from loadpath.domain import build_domain
from loadpath.reconstruct import reconstruct
from loadpath.spec import study_from_dict


def _fan_plate(rim_shape, keep_out=None):
    # A fan plate's deck with a duct rim round an opening (preserved, and
    # loaded), and ribs the optimizer runs up from the deck through the
    # opening. The design space is two boxes: the plate, and the space
    # over the opening standing on it.
    def box(lo, hi):
        return {"type": "box", "min": lo, "max": hi}
    spec = {
        "name": "fan-plate",
        "designSpace": [box([-18, -18, 10], [18, 18, 30]), box([-24, -24, 0], [24, 24, 10])],
        "preserve": [{"id": "rim", "shape": rim_shape}],
        "supports": [{"shape": box([-25, -25, -1], [25, 25, 0.01])}],
        "loadCases": [{"name": "a", "loads": [{"region": "rim", "force": [0, 0, -100]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.3}, "resolution": {"pitch": 2.0}, "minMember": 2.5}
    if keep_out:
        spec["keepOut"] = [{"shape": keep_out}]
    s = study_from_dict(spec)
    s.spec = spec
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    x = np.zeros(len(c))
    x[c[:, 2] < 5] = 1                                                       # deck
    x[(np.abs(c[:, 0]) < 2.5) & (np.abs(c[:, 1]) < 14) & (c[:, 2] < 26)] = 1  # spine
    x[(np.abs(c[:, 1]) < 2.5) & (np.abs(c[:, 0]) < 14) & (c[:, 2] < 26)] = 1  # cross rib
    x[(np.maximum(np.abs(c[:, 0]), np.abs(c[:, 1])) > 18) & (c[:, 2] < 10)] = 1   # rim and its wall
    return s, d, x


def test_reconstruct_keeps_ribs_through_a_subtract_rims_opening():
    # The fan plate (MJF PA12): its duct rim, a box minus its opening
    # (cutter 1 mm taller than the rim), was a flush face, and its sdf
    # max(a, -b) read every point of the opening at the rim's top as on
    # the rim; seating on the flush faces then shifted the field there by
    # the height of an interior design-space face, and cut the ribs the
    # optimizer ran up through the opening (12 bodies, 113-137 cm^3
    # dropped). The same rim as four bars meshed whole: so must this.
    def box(lo, hi):
        return {"type": "box", "min": lo, "max": hi}
    rim = {"type": "subtract", "shapes": [box([-24, -24, 5], [24, 24, 10]), box([-18, -18, 0], [18, 18, 11])]}
    bars = {"type": "union", "shapes": [box([-24, -24, 5], [24, -18, 10]), box([-24, 18, 5], [24, 24, 10]),
                                        box([-24, -18, 5], [-18, 18, 10]), box([18, -18, 5], [24, 18, 10])]}
    s, d, x = _fan_plate(rim)
    mesh, info = reconstruct(s, d, x)
    ref, _ = reconstruct(*_fan_plate(bars))
    assert info["bodies"] == 1 and info["droppedFragmentVolume"] == 0.0, info
    zs = np.arange(0.5, 25, 0.5)
    for xy in [(0, 8), (8, 0), (0, -8), (0, 0)]:
        inside = mesh.contains(np.column_stack([np.full_like(zs, xy[0]), np.full_like(zs, xy[1]), zs]))
        assert inside.all(), (xy, "".join("#" if m else "." for m in inside))
    assert abs(mesh.volume - ref.volume) < 0.01 * ref.volume, (mesh.volume, ref.volume)


def test_reconstruct_reports_fragments_the_field_had_joined(monkeypatch):
    # Material meshing cuts loose from a body the optimized field had
    # joined to the part is a reconstruction artifact: it is dropped (the
    # part is one body) but reported, with where it was, and the outcome
    # warns. Here a stand-in meshing bug saws the ribs off above the rim.
    import manifold3d as m3d
    import loadpath.reconstruct as R
    from loadpath.study import fragment_warnings
    def box(lo, hi):
        return {"type": "box", "min": lo, "max": hi}
    rim = {"type": "union", "shapes": [box([-24, -24, 5], [24, -18, 10]), box([-24, 18, 5], [24, 24, 10]),
                                       box([-24, -18, 5], [-18, 18, 10]), box([18, -18, 5], [24, 18, 10])]}
    real = R._isosurface

    def sawn(*a, **k):
        m = real(*a, **k)
        cut = R.manifold_from_trimesh(m) - m3d.Manifold.cube([40.0, 40.0, 2.0]).translate([-20.0, -20.0, 14.0])
        return R.trimesh_from_manifold(cut)
    monkeypatch.setattr(R, "_isosurface", sawn)
    s, d, x = _fan_plate(rim)
    mesh, info = reconstruct(s, d, x)
    assert info["bodies"] == 1 and info["droppedFragmentVolume"] > 500, info
    top = info["droppedFragments"][0]
    assert top["connectedInField"] and top["bboxMin"][2] > 15.9 and top["bboxMax"][2] > 24, top
    assert info["severedFragmentVolume"] > 500, info
    w = fragment_warnings(info, mesh)
    assert w and "optimized field had joined" in w[0] and "z 16" in w[0], w
    assert fragment_warnings({"droppedFragmentVolume": 0.0}, mesh) == []


def test_saved_field_round_trips_and_remeshes():
    import json
    import os
    import subprocess
    import tempfile
    from loadpath.study import load_field, save_field
    s, d, x = _fan_plate({"type": "box", "min": [-24, -24, 5], "max": [24, -18, 10]})
    with tempfile.TemporaryDirectory() as t:
        path = save_field(os.path.join(t, "o.field.npz"), x, d.pitch, d.n_elem)
        assert path and save_field(os.path.join(t, "p.field.npz"), x[:-1], d.pitch, d.n_elem) is None
        x2, pitch = load_field(path)
        assert pitch == d.pitch and np.allclose(x2, x)
        with open(os.path.join(t, "study.json"), "w") as fh:
            json.dump(s.spec, fh)
        r = subprocess.run([sys.executable, "-m", "loadpath", "remesh", os.path.join(t, "study.json"), path,
                            "--out", os.path.join(t, "re"), "--no-verify"], capture_output=True, text=True,
                           cwd=str(Path(__file__).resolve().parents[1]))
        assert r.returncode == 0, r.stderr[-2000:]
        rep = json.loads(open(os.path.join(t, "re", "report.json")).read())
        assert rep["ok"] and os.path.exists(rep["stl"]) and rep["reconstruction"]["bodies"] == 1, rep


def test_feather_edges_at_a_bore_are_cut_to_what_prints():
    """Designed material the print cannot form is cut along the 0.8 mm
    ball's sweep, so the part ends in a round, as it will print: a 0.4 mm
    fin between two keep-outs goes. A bore leaving a block's top at a slant
    (11 degrees) once read as a feather reaching 2.7 mm past the sweep, but
    that was the thin-wall reading's own search box cutting the block
    (processcheck._unformed, fixed 2026-11-24): read over the whole grid the
    edge only rounds, and nothing there is cut."""
    import trimesh

    import loadpath.reconstruct as rc
    from loadpath.processcheck import check_process
    from loadpath.shapes import manifold_from_trimesh

    fin_spec = {"name": "fin", "designSpace": {"type": "box", "min": [-20, -15, 0], "max": [20, 15, 12]},
                "keepOut": [{"id": "slot", "shape": {"type": "box", "min": [-21, 0.4, 4], "max": [21, 16, 13]}},
                            {"id": "gap", "shape": {"type": "box", "min": [-21, -5, 4], "max": [21, 0, 13]}}],
                "supports": [{"shape": {"type": "box", "min": [-21, -16, -1], "max": [21, 16, 0.01]}}],
                "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [-21, -16, 11],
                                                                 "max": [21, 16, 13]}, "force": [0, 0, -100]}]}],
                "material": "pa12", "process": {"type": "mjf"}, "goal": {"volumeFraction": 0.5},
                "resolution": {"pitch": 1.0}}
    fs = study_from_dict(fin_spec)

    def box(lo, hi):
        b = trimesh.creation.box(extents=np.subtract(hi, lo))
        b.apply_translation(np.add(lo, hi) / 2)
        return b
    part = manifold_from_trimesh(trimesh.boolean.union([box((-20, -15, 0), (20, -5, 12)),
                                                        box((-20, -5, 0), (20, 15, 4)),
                                                        box((-20, 0, 4), (20, 0.4, 12))]))
    cut, dropped = rc._drop_unformed(part, fs, list(fs.keep_out), 0.8)
    assert dropped and 80.0 < part.volume() - cut.volume() < 128.0, (dropped, part.volume() - cut.volume())

    spec = {"name": "groove", "designSpace": {"type": "box", "min": [-20, -15, 0], "max": [20, 15, 12]},
            "keepOut": [{"id": "bore", "shape": {"type": "cylinder", "p0": [-25, 0, 10], "p1": [25, 0, 14],
                                                 "r": 3}}],
            "supports": [{"shape": {"type": "box", "min": [-21, -16, -1], "max": [21, 16, 0.01]}}],
            "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [-21, -16, 11],
                                                             "max": [21, 16, 13]}, "force": [0, 0, -100]}]}],
            "material": "pa12", "process": {"type": "mjf", "buildDirection": "+z"},
            "goal": {"volumeFraction": 0.9}, "resolution": {"pitch": 1.0}, "minMember": 2.0}
    s = study_from_dict(spec)
    d = build_domain(s)
    # with the room for a member (below) and the rounded keep-out rim
    # (reconstruct.SOFT_CUT) not yet taken out
    room, soft = rc._member_room, rc.SOFT_CUT
    rc._member_room = lambda *a, **k: None
    rc.SOFT_CUT = False
    try:
        mesh, info = reconstruct(s, d, np.ones(d.mesh.n_elem))
    finally:
        rc._member_room, rc.SOFT_CUT = room, soft
    assert not info.get("unformedDropped"), info
    w = check_process(mesh, "mjf", build="+z", material="pa12")["walls"]
    assert w["ok"] is True and not w["unformed"], w
    assert mesh.volume > 13500, mesh.volume
    # As delivered: beside the bore there is no room for a 2 mm member where
    # the edge was, so the material ends in that member's round before any
    # feather forms, and nothing is left to cut (13459 mm^3, crease 0.2 mm).
    mesh, info = reconstruct(s, d, np.ones(d.mesh.n_elem))
    assert not info.get("unformedDropped"), info
    w = check_process(mesh, "mjf", build="+z", material="pa12")["walls"]
    assert w["ok"] is True and not w["unformed"], w
    assert mesh.volume > 13400, mesh.volume
    # and the cut runs out into the surface: ending at a wall it left 41.6 mm
    # of crease along the bore (38 of the wrist yoke's 50 mm, for 40 allowed)
    from loadpath.verify import _creases
    assert _creases(s, mesh)["creaseLength"] < 10.0


def test_pinch_balls_never_stand_in_a_bore():
    """Two blocks kissing along an edge that runs through a bore: the
    fallback balls (free of the envelope) still close the contact outside
    the bore and put nothing inside it, where a pin or a driver goes."""
    import manifold3d as m3d

    from loadpath.reconstruct import _fill_pinches, _outside

    a = m3d.Manifold.cube((10, 10, 10))
    b = m3d.Manifold.cube((10, 10, 10)).translate((10, 10, 0))   # shares the edge x=y=10
    bore = m3d.Manifold.cylinder(4, 2, 2, 32).translate((10, 10, 3))   # round the edge, z 3..7
    part = (a + b) - bore
    out, n = _fill_pinches(part, rounds=4, clip=_outside(part, bore))
    assert n > 0
    assert (out ^ bore).volume() < 1e-9, (out ^ bore).volume()
    unclipped, _ = _fill_pinches(part, rounds=4)
    assert (unclipped ^ bore).volume() > 1e-4   # what the bound keeps out


def test_fill_pinches_keeps_only_what_helps():
    """Two blocks that touch along an edge read as one non-manifold edge
    once an STL reader welds them: a neck joins them. Where no neck may go
    (the clip leaves no room at the contact), the contact is opened by a
    cut instead, and a part with no such contact comes back as it was."""
    import manifold3d as m3d

    from loadpath.reconstruct import _fill_pinches, _stl_pinches

    a = m3d.Manifold.cube((4.0, 4.0, 0.1))
    b = m3d.Manifold.cube((4.0, 4.0, 0.1)).translate((4.0, 4.0, 0.0))      # shares the edge x = y = 4, 0.1 mm long
    part = a + b
    assert len(_stl_pinches(part)[1]) > 0 and abs(_stl_pinches(part)[2] - 0.1) < 1e-6
    joined, n = _fill_pinches(part)
    assert n >= 1 and not len(_stl_pinches(joined)[1])
    assert len(joined.decompose()) == 1 and abs(joined.volume() - part.volume()) < 0.5
    # no room for a neck: the clip stops short of the contact
    clip = m3d.Manifold.cube((3.0, 3.0, 0.1))
    opened, n = _fill_pinches(part, clip=clip)
    assert n >= 1 and not len(_stl_pinches(opened)[1])
    assert opened.volume() < part.volume() and part.volume() - opened.volume() < 0.5
    same, n = _fill_pinches(a)
    assert n == 0 and abs(same.volume() - a.volume()) < 1e-9


def test_drawn_bodies_the_field_joins_across_a_hairline_are_welded():
    # A drawn cradle standing 0.05 mm off a wall: less than the grid can
    # see. Their cells share faces, so the optimizer carried the load
    # through that joint with no material of its own (a speaker's driver
    # cradle at its grille); the delivered part must have it too, not a
    # loose cradle with the load on it. A body the field holds apart stays.
    import manifold3d as m3d

    from loadpath.reconstruct import _weld_field_joints

    class Field:
        def __init__(self, labels):
            self.labels = labels

        def of(self, man):
            return self.labels[round(man.volume())]

    wall = m3d.Manifold.cube((24, 24, 4), True)
    cradle = m3d.Manifold.cube((10, 10, 6), True).translate((0, 0, 5.05))
    apart = m3d.Manifold.cube((4, 4, 4), True).translate((0, 0, 5.05 + 3.0 + 0.05 + 2.0))
    part = wall + cradle + apart
    kept = sorted(part.decompose(), key=lambda b: -b.volume())
    assert len(kept) == 3
    clip = m3d.Manifold.cube((24, 24, 40), True)
    field = Field({round(wall.volume()): {1}, round(cradle.volume()): {1}, round(apart.volume()): {2}})
    out, left, welded = _weld_field_joints(part, kept, field, 2.0, clip)
    assert welded > 0
    assert len(left) == 2, [b.volume() for b in left]
    bodies = sorted(out.decompose(), key=lambda b: -b.volume())
    assert len(bodies) == 2
    # the weld spans the gap, with at most a small fillet round the joint
    # (the facing surfaces within half a cell of each other)
    w = bodies[0] - wall - cradle
    assert 10 * 10 * 0.05 * 0.95 <= w.volume() <= 2 * 10 * 10 * 0.05
    from loadpath.reconstruct import trimesh_from_manifold

    lo, hi = trimesh_from_manifold(w).bounds
    assert lo[2] >= 2.0 - 1e-6 and hi[2] <= 2.05 + 1.0 + 1e-6
    assert max(abs(lo[0]), abs(hi[0]), abs(lo[1]), abs(hi[1])) <= 5.0 + 1.0 + 1e-6


def test_gap_weld_leaves_bodies_a_cell_apart_alone():
    import manifold3d as m3d

    from loadpath.reconstruct import _gap_weld, trimesh_from_manifold

    a = m3d.Manifold.cube((10, 10, 4), True)
    b = m3d.Manifold.cube((10, 10, 4), True).translate((0, 0, 7.0))
    assert _gap_weld(trimesh_from_manifold(a), trimesh_from_manifold(b), 1.0, 2.0) is None
    b = m3d.Manifold.cube((10, 10, 4), True).translate((0, 0, 4.1))
    w = _gap_weld(trimesh_from_manifold(a), trimesh_from_manifold(b), 1.0, 2.0)
    assert w is not None and len((a + b + w).decompose()) == 1


def test_a_body_on_the_skin_cells_is_joined_and_welded_across_most_of_a_cell():
    # The smart button's cell cradle stood 0.72 mm (pitch 1) over the skin
    # round its back opening: its cells shared faces with the skin cells,
    # which carry the skin's stiffness whatever their density, so the
    # design carried the cell through them. The field bodies count the
    # skin cells, and the weld spans the gap the two stand at, not more.
    import types

    import manifold3d as m3d

    from loadpath.reconstruct import WELD_GAP, _FieldBodies, _gap_weld, trimesh_from_manifold

    dims = (6, 6, 6)
    ijk = np.argwhere(np.ones(dims, bool))
    x = np.zeros(len(ijk))
    x[(ijk[:, 2] >= 3)] = 1.0                       # a body from z 3 up
    on_skin = ijk[:, 2] == 2                        # the skin cells under it, thin
    dom = types.SimpleNamespace(dims=dims, origin=(0.0, 0.0, 0.0), pitch=1.0,
                                mesh=types.SimpleNamespace(elem_ijk=ijk),
                                skin=types.SimpleNamespace(elem=np.nonzero(on_skin)[0],
                                                           phi=np.full(on_skin.sum(), 0.3)))
    dom.full_grid = lambda v: _full(dims, ijk, v)
    assert _FieldBodies(dom, x, 0.5).labels.max() == 1
    dom.skin = None
    x[on_skin] = 0.0
    x[ijk[:, 2] <= 1] = 1.0
    assert _FieldBodies(dom, x, 0.5).labels.max() == 2

    a = m3d.Manifold.cube((10, 10, 2), True)
    b = m3d.Manifold.cube((10, 10, 2), True).translate((0, 0, 2.72))
    w = _gap_weld(trimesh_from_manifold(a), trimesh_from_manifold(b), WELD_GAP * 1.0, 1.0)
    assert w is not None and len((a + b + w).decompose()) == 1
    extra = (w - a - b).volume()
    assert 10 * 10 * 0.72 * 0.95 <= extra <= 10 * 10 * 0.72 * 1.3, extra


def _full(dims, ijk, v):
    g = np.zeros(dims)
    g[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = v
    return g


def test_walls_a_rounding_step_apart_close_in_the_saved_part():
    """A kept ring cut from a tilted part and saved lies within a float32
    step of the bore it was cut from. Joined to the part and drilled, it left
    films that opened the delivered STL (the SO-ARM101 wrist: 1,022 edges on
    other than two faces, and the solid block failed its own check)."""
    import io

    import manifold3d as m3d
    import trimesh

    from loadpath.reconstruct import _join_slivers, _stl_bad_edges
    from loadpath.shapes import manifold_from_trimesh, trimesh_from_manifold

    def saved(m):
        stl = trimesh.exchange.stl.export_stl(trimesh_from_manifold(m))
        return manifold_from_trimesh(trimesh.load(io.BytesIO(stl), file_type="stl"))

    def placed(m):
        return m.translate((20.6, 20.6, 20.6)).rotate((20, 30, 0))

    def rod(r, z0, z1, n):
        return placed(m3d.Manifold.cylinder(z1 - z0, r, r, n).translate((10, 10, z0)))

    def bad(m):
        t = trimesh_from_manifold(m)
        return len(_stl_bad_edges(t.vertices, t.faces)[0])

    part = placed(m3d.Manifold.cube((20, 20, 10))) - rod(1.6, -1, 11, 96)
    ring = saved(rod(2.75, -1, 2, 96) ^ part)
    whole = saved(part) + ring - (rod(1.6, -1, 11, 180) - ring)
    assert bad(whole) > 100
    joined = _join_slivers(whole)
    assert bad(joined) == 0
    assert abs(joined.volume() - whole.volume()) < 1e-3 and joined.genus() == 1
    # bodies that truly touch along an edge are not slivers: left to the pinch balls
    kiss = m3d.Manifold.cube((5, 5, 5)) + m3d.Manifold.cube((5, 5, 5)).translate((5, 5, 0))
    assert abs(_join_slivers(kiss).volume() - 250) < 1e-9


def test_zero_thickness_specks_are_dropped_in_one_pass():
    """A shell cut by openings thinner than twice its skin left thousands of zero-volume slivers; decomposing
    them into bodies took 12 GB. They go in one pass over the mesh, a real body (and an enclosed cavity) stays."""
    import manifold3d as m3d

    from loadpath.reconstruct import _drop_specks

    body = m3d.Manifold.cube((10, 10, 10)) - m3d.Manifold.cube((4, 4, 4)).translate((3, 3, 3))   # with a sealed cavity
    m = body.to_mesh()
    V, F = np.array(m.vert_properties[:, :3], np.float32), np.array(m.tri_verts, np.uint32)
    sliver = np.array([[20, 0, 0], [21, 0, 0], [20, 1, 0], [20, 0, 1e-9]], np.float32)   # a tetrahedron 1e-9 mm thick
    T = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], np.uint32) + len(V)
    both = m3d.Manifold(m3d.Mesh(vert_properties=np.vstack([V, sliver]), tri_verts=np.vstack([F, T])))
    out, dropped = _drop_specks(both, cell=25.0, held=lambda c: True, min_tris=0)
    assert out.num_tri() == len(F) and abs(out.volume() - body.volume()) < 1e-6
    assert dropped < 1e-6


if __name__ == "__main__":
    test_zero_thickness_specks_are_dropped_in_one_pass()
    print("ok")

def test_a_body_standing_apart_is_joined_by_a_bar_of_the_minimum_member():
    # a preserved ring the optimizer left 6 mm from the part (so101-rotation-pitch-stall): one bar of the
    # minimum member across, inside the envelope, and never through a keep-out
    import manifold3d as m3d

    from loadpath.reconstruct import _bridge_loose

    a = m3d.Manifold.cube((10, 10, 10))
    b = m3d.Manifold.cube((4, 4, 4)).translate((16, 3, 3))
    part = a + b
    kept = [a, b]
    clip = m3d.Manifold.cube((30, 10, 10))
    joined, bodies, vol = _bridge_loose(part, kept, 2.0, clip)
    assert len(bodies) == 1 and 0 < vol < 30
    # a keep-out across the whole way: no bar, the body stays loose and is counted
    wall = m3d.Manifold.cube((2, 30, 30)).translate((11, -10, -10))
    joined, bodies, vol = _bridge_loose(part, kept, 2.0, clip - wall)
    assert len(bodies) == 2 and vol == 0.0


def test_a_single_pinch_trial_is_judged_in_a_box_round_its_ball():
    """Where the necks together do not help (here a clip that leaves no room for one), each contact is tried
    alone and judged on the pinch length in a box round the ball, not on the whole mesh (a 2M-triangle skin
    took 36 s a trial): the pinch length must still fall, as with the whole-mesh judgement (50 trials kept, 2.565 mm of 20 left)."""
    import manifold3d as m3d

    from loadpath.reconstruct import _fill_pinches, _stl_pinches

    a = m3d.Manifold.cube((10, 10, 10))
    b = m3d.Manifold.cube((10, 10, 10)).translate((10, 10, 0))           # edge contact along z at (10, 10)
    c = m3d.Manifold.cube((10, 10, 10)).translate((100, 0, 0))
    d = m3d.Manifold.cube((10, 10, 10)).translate((110, 10, 0))          # a second contact, 100 mm away
    part = a + b + c + d
    assert _stl_pinches(part)[2] > 0
    nowhere = m3d.Manifold.cube((1, 1, 1)).translate((500, 500, 500))    # a clip no neck fits in
    out, n = _fill_pinches(part, clip=nowhere)
    assert _stl_pinches(out)[2] < _stl_pinches(part)[2] and n >= 2     # the whole-mesh judgement gave the same 50 / 2.565 mm


def test_putting_the_cut_skin_back_does_not_union_a_second_copy_of_it():
    """Where a way in cuts the skin out of the part, only the skin it cut goes back (`sk ^ ko`): the same material as
    a union with the whole skin, without breaking the part's own copy of the skin (a rounding step off the second one)
    into slivers: 845k triangles became 1.96M on the Dream Recorder's 429k-triangle skin."""
    import manifold3d as m3d

    skin = m3d.Manifold.sphere(20.0, 400) - m3d.Manifold.sphere(18.0, 400)
    ko = m3d.Manifold.cube((10, 10, 10), True).translate((18.0, 0.0, 0.0))
    own = skin.translate((3e-5, 2e-5, 1e-5))
    part = (own + m3d.Manifold.cube((6, 6, 6), True)) - ko
    whole = part + skin
    cut = part + (skin ^ ko)
    assert abs(whole.volume() - cut.volume()) < 1e-4 * whole.volume()
    assert cut.num_tri() < whole.num_tri()


def test_mounts_beside_which_nothing_grew_come_out_as_drawn():
    """Members held to their least thickness, corners closed and faces wrapped: each coated a pod's drawn bars and posts though every
    free cell round them was empty, and the coat's edge wandered over them (#288). Where something did grow, nothing changes."""
    import manifold3d as m3d

    from loadpath import reconstruct as R
    from loadpath.domain import build_domain
    from loadpath.spec import study_from_dict
    box = {"type": "box", "min": [0, 0, 0], "max": [30, 20, 10]}
    bars = [{"id": f"bar-{i}", "shape": {"type": "box", "min": [x, 5, 0.5], "max": [x + 1.0, 14, 4.6]}} for i, x in enumerate((6.3, 9.1, 21.6))]
    st = study_from_dict({"name": "tray", "designSpace": box, "skin": 1.0, "preserve": bars, "material": "tpu88a", "process": "sls",
                          "minMember": 1.0, "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [30, 20, 0.5]}}],
                          "loadCases": [{"name": "push", "loads": [{"region": "bar-0", "force": [0, 0, -2]}]}], "goal": {"volumeFraction": 0.3}})
    dom = build_domain(st, 1.0)
    empty = np.where(dom.preserve, 1.0, 0.0)
    drawn = m3d.Manifold.batch_boolean([R.manifold_from_trimesh(r.shape.mesh) if hasattr(r.shape, "mesh") else r.shape.to_manifold()
                                        for r in st.preserve], m3d.OpType.Add)
    from loadpath.shapes import manifold_from_trimesh

    def coat(x):
        """mm3 of the part over 1.5 mm off the floor (past the fillet at a bar's foot) that is not drawn"""
        m = manifold_from_trimesh(R.reconstruct(st, dom, x)[0]) - drawn
        return m.trim_by_plane((0, 0, 1), 2.8).trim_by_plane((0, 0, -1), -8.5).volume()
    bare = coat(empty)
    c = dom.mesh.elem_centers()
    grown = coat(np.where((abs(c[:, 0] - 8.2) < 1.5) & (abs(c[:, 1] - 9.5) < 4) & (c[:, 2] < 5), 1.0, empty))
    assert bare < 2.0 and grown > 15.0, (bare, grown)
