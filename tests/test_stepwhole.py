# ci-group: step
"""
The STEP file holds the whole delivered part (step.py): what reconstruct
repaired after its last cut (a bar joining two pieces), every member a plan
with a box envelope has, and facets where a build fails, never a file that is
short of a member and called valid. Seconds each; needs loadpath[step].
Run: `python3 -m pytest tests/test_stepwhole.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("OCP")
import manifold3d as m3d  # noqa: E402

from loadpath import step  # noqa: E402
from loadpath.reconstruct import _attach_plan, _Repairs, reconstruct  # noqa: E402
from loadpath.shapes import trimesh_from_manifold  # noqa: E402
from loadpath.sharp import exact_manifold  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402

LINK = {
    "name": "link", "material": "pla", "minMember": 3,
    "designSpace": [{"type": "box", "min": [-8, -8, -4], "max": [48, 8, 4]}],
    "preserve": [{"id": "a", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 8, "r": 6}},
                 {"id": "b", "shape": {"type": "cylinder", "center": [40, 0, 0], "axis": "z", "length": 8, "r": 6}}],
    "keepOut": [{"id": "pin", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 12, "r": 2.5}},
                {"id": "eye", "shape": {"type": "cylinder", "center": [40, 0, 0], "axis": "z", "length": 12, "r": 2.5}}],
    "supports": [{"region": "a"}],
    "loadCases": [{"id": "pull", "loads": [{"region": "b", "force": [100, 0, 0]}]}],
}


def _link():
    """Two bosses with a stub of organic material on each and a gap between
    them, then the bar that joins the stubs: (study, organic, planned, part)."""
    study = study_from_dict(LINK)

    def box(lo, hi):
        return m3d.Manifold.cube([h - q for q, h in zip(lo, hi)]).translate(lo)
    organic = box([0, -5, -6], [15, 5, 6]) + box([25, -5, -6], [40, 5, 6])
    bosses = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
    pins = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.keep_out], m3d.OpType.Add)
    env = exact_manifold(study.design_space[0]) + bosses
    planned = ((organic ^ env) + bosses) - pins
    return study, organic, planned, planned + box([14, -2, -2], [26, 2, 2])


def _export(mesh, study, tmp_path):
    rep = step.export_step(mesh, str(tmp_path / "part.step"), study=study)
    assert rep["valid"] and rep["solids"] == 1 and "droppedFragments" not in rep, rep
    sharp = mesh.metadata.get("unbroken", mesh)          # a file keeps the edges the mesh has broken
    assert rep["volume"] == pytest.approx(sharp.volume, rel=1e-3)
    return rep


def test_the_bar_that_joins_two_pieces_is_in_the_file(tmp_path):
    study, organic, planned, part = _link()
    mesh = trimesh_from_manifold(part)
    repairs = _Repairs()
    repairs.note(planned, part)
    _attach_plan(mesh, study, organic, repairs)
    rep = _export(mesh, study, tmp_path)
    assert rep["faces"]["cylinder"] == 4, rep["faces"]
    assert not [n for n in rep.get("decimated", []) if "warning" in n], rep


def test_a_solid_short_of_a_member_is_written_as_the_parts_facets(tmp_path):
    study, organic, _, part = _link()
    mesh = trimesh_from_manifold(part)
    _attach_plan(mesh, study, organic)                          # the bar is left out of the plan
    rep = _export(mesh, study, tmp_path)
    assert any("more or less than the part" in n.get("warning", "") for n in rep["decimated"]), rep


def test_points_nearer_than_opencascades_confusion_still_make_facets(monkeypatch):
    """The stretched belt tensioner: a boolean left two vertices 4e-9 mm
    apart, and OpenCascade refuses an edge under 1e-7 (StdFail_NotDone)."""
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [4e-9, 0, 10]], float)
    F = np.array([[0, 2, 1], [0, 1, 4], [0, 4, 3], [1, 2, 4], [2, 3, 4], [0, 3, 2]])
    want = m3d.Manifold(m3d.Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64)))
    assert want.status() == m3d.Error.NoError and want.num_tri() == 6

    def fails(*a, **k):
        raise RuntimeError("no result")
    monkeypatch.setattr(step, "_bool1", fails)
    box = step._faceted(trimesh_from_manifold(m3d.Manifold.cube([1, 1, 1])))
    notes = []
    solid = step._referee("union", [box], [box], want, notes)
    assert step._volume(solid) == pytest.approx(want.volume(), rel=1e-5) and notes


def test_a_field_joined_by_a_bar_exports_in_one_piece(tmp_path):
    from loadpath.domain import build_domain

    study = study_from_dict(LINK)
    d = build_domain(study, pitch=1.0)
    c = d.mesh.elem_centers()
    x = np.maximum((np.abs(c[:, 1]) < 3) & ((c[:, 0] < 18) | (c[:, 0] > 22)), d.preserve).astype(float)
    mesh, info = reconstruct(study, d, x)
    print(info)
    _export(mesh, study, tmp_path)


def test_coarser_facets_keep_a_void_and_two_places_that_meet():
    import trimesh

    hollow = m3d.Manifold.sphere(10, 96) - m3d.Manifold.sphere(3, 48)
    out = step._keep_topology(trimesh_from_manifold(hollow), 2000)
    assert out.volume == pytest.approx(hollow.volume(), rel=0.02) and out.body_count == 2
    # two cones tip to tip: one point, two fans of faces, each with its own corner after
    cone = m3d.Manifold.cylinder(5, 3, 0, 24)
    tips = trimesh_from_manifold(cone + cone.rotate((180, 0, 0)).translate((0, 0, 10)))
    joined = trimesh.Trimesh(tips.vertices, tips.faces)
    assert joined.euler_number == 3
    parted = step._own_corners(joined)
    assert parted.euler_number == 4 and parted.is_watertight and parted.volume == pytest.approx(joined.volume)


def test_a_void_inside_the_part_is_in_the_file():
    box = m3d.Manifold.cube([20, 20, 20])
    part = box - m3d.Manifold.cube([3, 3, 3]).translate([8, 8, 8]) + m3d.Manifold.cube([.01, .01, .01]).translate([30, 0, 0])
    solid = step._finished_solid(part, [], [], [])
    assert step._volume(solid) == pytest.approx(8000 - 27, abs=0.01)


def test_a_screw_hole_drawn_less_a_pads_mesh_is_an_exact_bore(tmp_path):
    """Imported CAD draws a hole and its counterbore as one cut, less the
    mesh of the pad it goes through. That is no exact shape whole, so its
    walls reach the file as facets unless the drawn cylinders are looked
    for; each wall is one face, not the sectors it is built from."""
    import copy

    import trimesh
    trimesh.creation.box([3, 3, 1], trimesh.transformations.translation_matrix([5, 5, 0])).export(tmp_path / "pad.stl")
    raw = copy.deepcopy(LINK)
    raw["keepOut"][0]["shape"] = {"type": "subtract", "shapes": [
        {"type": "union", "shapes": [{"type": "cylinder", "p0": [0, 0, -5], "p1": [0, 0, 1], "r": 2},
                                     {"type": "cylinder", "p0": [0, 0, 1], "p1": [0, 0, 5], "r": 3.5}]},
        {"type": "mesh", "path": str(tmp_path / "pad.stl")}]}
    study = study_from_dict(raw)
    organic = m3d.Manifold.cube([40, 10, 12]).translate([0, -5, -6])
    bosses = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)

    def wall(z0, z1, r):
        return m3d.Manifold.cylinder(z1 - z0, r, r, 96).translate([0, 0, z0])
    holes = wall(-5, 1, 2) + wall(1, 5, 3.5) + exact_manifold(study.keep_out[1].shape)
    part = ((organic ^ (exact_manifold(study.design_space[0]) + bosses)) + bosses) - holes
    mesh = trimesh_from_manifold(part)
    _attach_plan(mesh, study, organic)
    _export(mesh, study, tmp_path)
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    reader = STEPControl_Reader()
    reader.ReadFile(str(tmp_path / "part.step"))
    reader.TransferRoots()
    faces, radii = TopExp_Explorer(reader.OneShape(), TopAbs_FACE), []
    while faces.More():
        q = BRepAdaptor_Surface(TopoDS.Face(faces.Current()))
        if q.GetType() == GeomAbs_Cylinder:
            radii.append(round(q.Cylinder().Radius(), 3))
        faces.Next()
    assert radii.count(2.0) == 1 and radii.count(3.5) == 1, sorted(radii)


@pytest.mark.parametrize("size, kinds", [([9, 4], {"cylinder": 6, "plane": 10}), ([4, 4], {"cylinder": 5, "plane": 8})])
def test_a_ports_round_ends_are_cylinders_and_its_flats_planes(tmp_path, size, kinds):
    """A slot through a plate, turned in its plane: no face of it is a facet, nor called one (its two flats were)."""
    study = study_from_dict({**LINK, "preserve": LINK["preserve"] + [{"id": "plate", "shape": {
        "type": "box", "min": [0, -8, -4], "max": [40, 8, 4]}}], "keepOut": LINK["keepOut"] + [
            {"id": "port", "shape": {"type": "slot", "center": [20, 0, 0], "axis": "z", "long": [2, 1, 0], "size": size, "length": 12}}]})
    pres = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
    part = pres - m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.keep_out], m3d.OpType.Add)
    mesh = trimesh_from_manifold(part)
    _attach_plan(mesh, study, exact_manifold(study.preserve[2].shape))
    assert _export(mesh, study, tmp_path)["faces"] == kinds               # the plate's, the two bosses' and the two pins' among them

def test_flats_cut_by_an_imported_body_are_planes_and_a_step_under_the_sewing_is_no_step():
    """A bracket cut round a motor's mesh: its flats are read from that mesh (a tessellated round is none), and one drawn
    0.01 mm off the plate's own face joins it (the motor mount's smooth STEP was left open along such a step)."""
    import types

    import trimesh

    from loadpath import brep
    from loadpath.shapes import MeshShape

    body = trimesh.creation.box(bounds=[[0, -20, 2.01], [20, 20, 12]])
    rod = trimesh.creation.cylinder(radius=5, height=8, sections=64)
    study = types.SimpleNamespace(preserve=[], keep_out=[types.SimpleNamespace(shape=MeshShape(body)), types.SimpleNamespace(shape=MeshShape(rod))])
    flats = brep.drawn_planes(study)
    assert len(flats) == 6 + 2
    # a plate with its top at z = 2, and 0.01 mm higher under the body
    m = m3d.Manifold.cube([40, 30, 2]).translate([-20, -15, 0]) + m3d.Manifold.cube([20, 30, 1]).translate([0, -15, 1.01])
    part = trimesh_from_manifold(m)
    own = [brep.Surf("plane", p=np.array([0, 0, z]), n=np.array([0, 0, 1.0]), box=None, disk=None) for z in (2.0, 0.0)]
    out, surfs, flat = brep.one_flat(part, [*own, *flats])
    top = out.vertices[out.vertices[:, 2] > 1.5]
    assert (top[:, 2] == 2.0).all() and len(flat) == 1
    # flats as close that don't meet are left where they were drawn
    a = m3d.Manifold.cube([5, 5, 2]) + m3d.Manifold.cube([5, 5, 2.01]).translate([10, 0, 0])
    far = trimesh_from_manifold(a)
    assert brep.one_flat(far, [*own, *flats])[0] is far


def test_a_needle_of_the_patch_layout_is_not_cut_at_its_own_corner():
    """The long side of a needle, cut beside its third corner, put two corners of the layout on one point (the arm link's
    smooth STEP was no solid there): the side goes to the other diagonal, or the needle to the region across the seam."""
    from loadpath import brep

    CV = np.array([[0, 0, 0], [10, 0, 0], [5, .2, 0], [5, -6, 0], [5, 6, 0]], float)
    F = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4], [0, 2, 4]])
    cut = {(0, 1): (np.array([5, 0, 0.]), 10.0, 0, 1)}
    G, lab, gone = brep.needles(CV, F, np.zeros(4, int), cut, 0)
    area = np.cross(CV[G[:, 1]] - CV[G[:, 0]], CV[G[:, 2]] - CV[G[:, 0]])[:, 2] / 2
    assert gone == {(0, 1)} and sorted(map(tuple, np.sort(G[:2], axis=1))) == [(0, 2, 3), (1, 2, 3)]
    assert (area > 5).all() and area.sum() == pytest.approx(60)
    # a seam through the corner itself: nothing left of the needle's own region
    G, lab, gone = brep.needles(CV, F, np.array([6, 5, 6, 6]), {(0, 1): (CV[2], 10.0, 0, 1)}, 5)
    assert lab.tolist() == [5, 5, 6, 6] and (G == F).all() and gone == {(0, 1)}
    # a fair triangle is cut as before
    assert brep.needles(CV, F, np.zeros(4, int), {(2, 4): (np.array([5, 3, 0.]), 6.0, 2, 3)}, 0)[2] == set()


def test_a_short_side_is_cut_with_the_long_ones_beside_it():
    """Cut across its short side alone, a triangle halves its sharpest angle every round; the patches on the needles left
    turned 40 degrees off the arm link's surface."""
    from loadpath import brep

    CV = np.array([[0, 0, 0], [1, 0, 0], [0.5, 4, 0], [5, 4, 0]], float)
    F = np.array([[0, 1, 2], [2, 1, 3]])
    faces = lambda e: [t for t in range(2) if set(e) <= set(F[t])]
    assert brep.longest(CV, F[1]) == (1, 3)
    # (0, 1)'s triangle is longest along (1, 2) or (0, 2), and the one across (1, 2) along (1, 3)
    CV[2, 0] = 0.0
    assert brep.cut_long([(0, 1)], CV, F, faces, lambda t, e: True) == {(0, 1), (1, 2), (1, 3)}
    assert brep.cut_long([(0, 1)], CV, F, faces, lambda t, e: False) == {(0, 1)}


def test_a_needle_or_a_folded_triangle_of_the_layout_goes_to_the_other_diagonal():
    from loadpath import brep

    flat = trimesh_from_manifold(m3d.Manifold.cube([20, 20, 2], True))
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 4, 2], [2, 4, 1], [1, 4, 3], [3, 4, 0]])
    lab = np.array([0, 0, 1, 1, 1, 1])
    for c, d in (([0, -2, 1], [0, 2, 1]),            # two needles on a long side
                 ([0, -6, 1], [0, -2, 1])):         # the second turned over: its corner is past the side
        CV = np.array([[-8, 0, 1], [8, 0, 1], c, d, [0, 0, -1]], float)
        G = brep.round_out(flat, CV, F, lab, 0)
        n = np.cross(CV[G[:2, 1]] - CV[G[:2, 0]], CV[G[:2, 2]] - CV[G[:2, 0]])[:, 2]
        assert all({2, 3} <= set(t) for t in G[:2].tolist()) and (n > 0).all() and (G[2:] == F[2:]).all()


def test_the_report_says_how_far_patches_lean_and_where():
    from loadpath import brep

    flat = trimesh_from_manifold(m3d.Manifold.cube([20, 20, 2], True))
    u = np.linspace(-2, 2, 6)
    C = np.stack([*np.meshgrid(u, u, indexing="ij"), np.ones((6, 6))], axis=2)
    tipped = C + [5, 0, 0]
    tipped[..., 2] += np.tan(np.radians(20)) * (tipped[..., 0] - 5)
    got = brep.tilt(flat, np.stack([C, C[::-1]]))     # the poles' order does not matter
    assert got["max"] == got["over10mm2"] == 0 and got["mm2"] == pytest.approx(32)
    got = brep.tilt(flat, np.stack([C, C[::-1], tipped]))
    assert got["max"] == pytest.approx(20, abs=0.1) and got["at"] == [5, 0, 1]
    assert got["over10mm2"] == pytest.approx(16 / np.cos(np.radians(20)), rel=0.01)


def test_a_patch_over_a_tight_round_is_cut_until_it_keeps_its_neighbours_normals():
    """A rib on a pad, every edge a 0.8 mm round: patches laid across the rounds lay within 0.07 mm of the surface and
    still turned 30 degrees and more off their neighbours at a side, which reads as a scratch."""
    from loadpath import brep

    def box(p, b, r=0.8):
        q = [abs(x) - y + r for x, y in zip(p, b)]
        return sum(max(x, 0) ** 2 for x in q) ** 0.5 + min(max(q), 0) - r

    def body(x, y, z):
        a, c = box((x, y, z), (9, 6, 1.5)), box((x, y, z), (1.5, 6, 3))
        h = min(max(0.5 + 0.5 * (a - c), 0), 1)
        return -(a * (1 - h) + c * h - h * (1 - h))

    mesh = trimesh_from_manifold(m3d.Manifold.level_set(body, [-10, -7, -4, 10, 7, 4], 0.4))
    solid, rep = brep.smooth_brep(mesh, None, patches=60)
    assert step._volume(solid) == pytest.approx(mesh.volume, rel=2e-3)
    assert rep["offNormal"][2] < 2 * brep.KINK, rep
    # read as a reflection would: no further off the mesh's normals than its own facets are off the round they were cut
    # from, half the turn from one to the next (a 0.4 mm mesh on a 0.8 mm round: over 10 degrees)
    facet = np.degrees(np.percentile(mesh.face_adjacency_angles, 99)) / 2
    assert rep["tilt"]["p99"] < facet and rep["tilt"]["mm2"] == pytest.approx(mesh.area, rel=0.02), (facet, rep["tilt"])
    # what it says of its distance is read off the patches themselves, all of them
    assert len(step._on_patches(solid, 2000)) >= 2000 and np.abs(mesh.nearest.on_surface(step._on_patches(solid, 300))[1]).max() < 0.1
    # a part that asks for more patches than facets would do (a lattice) is written as facets
    notes = []
    assert step._smooth_shape(mesh, None, 60, notes, most=20) is None and "more than the 20 facets" in notes[0]["warning"]
