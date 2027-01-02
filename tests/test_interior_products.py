# ci-group: fitting
"""The meshes of loadpath/evals/interiors: closed, one body, and none of the maker's interior in the outside."""
import numpy as np
import pytest
import trimesh

pytest.importorskip("manifold3d")

from loadpath.evals import interiors as I


def test_a_board_is_one_body_with_its_floating_chip_joined_and_the_hollow_can_filled():
    pcb = I.box([0, 0, 0], [20, 10, 1])
    chip = I.box([2, 2, 1.1], [6, 6, 2.1])                              # drawn a solder joint above the board
    can = I.box([10, 2, 1], [16, 8, 4]).difference(I.box([11, 3, 2], [15, 7, 3]))
    b = I.board_body([pcb, chip, can], [0, 0, 1])
    assert b.is_watertight and len(b.split()) == 1
    assert b.volume == pytest.approx(200 + 4 * 4 * 1.1 + 6 * 6 * 3, rel=0.02)


def test_specks_and_twin_corners_do_not_survive_into_the_file():
    a, c = I.box([0, 0, 0], [1, 1, 1]), I.box([1, 1, 1], [2, 2, 2])     # two cubes that meet in one corner
    t = I.sound(I._manifold(trimesh.util.concatenate([a, c])))
    assert t.is_watertight and t.volume == pytest.approx(2.0, abs=0.02)


def test_the_outside_is_solid_and_a_hollow_one_is_refused():
    pytest.importorskip("scipy")
    lo, hi = np.zeros(3), np.array([20.0, 16.0, 10.0])
    shell = I.box(lo, hi).difference(I.box(lo + 1, hi - 1)).difference(I.box([5, 4, 8], [15, 12, 11]))
    plug = I.box([5, 4, 8.9], [15, 12, 10])
    assert I.outer([shell], [plug], pitch=0.5).volume == pytest.approx(3200, rel=0.03)
    with pytest.raises(ValueError, match="hollow"):
        I.outer([shell], [], pitch=0.5)


def test_the_outside_keeps_the_makers_own_edges():
    """Traced on a grid, a watch's strap groove had teeth along an edge the maker drew clean."""
    lo, hi = np.zeros(3), np.array([20.0, 16.0, 10.0])
    bar = trimesh.creation.cylinder(1.5, 40, sections=64, transform=trimesh.transformations.rotation_matrix(0.5 * np.pi, [0, 1, 0]) @
                                    trimesh.transformations.rotation_matrix(0.1, [0, 1, 0])).apply_translation([10, 0, 5])
    want = I.box(lo, hi).difference(bar)
    got = I.outer([want.difference(I.box(lo + 2.5, hi - 2.5))], [])
    assert got.volume == pytest.approx(want.volume, rel=1e-3)
    assert got.difference(want).volume < 0.1 and want.difference(got).volume < 0.1


def test_a_cutaway_parts_the_cut_face_from_the_rest():
    from loadpath.evals.interiors.cutaway import half
    tray = I.box([0, 0, 0], [20, 16, 10]).difference(I.box([2, 2, 2], [18, 14, 11]))
    face, rest = half(tray, 1, 8.0, 1.0)
    assert face.area == pytest.approx(20 * 10 - 16 * 8) and rest.bounds[0][1] == pytest.approx(8.0)


def test_a_hole_boxed_in_the_brief_but_rounded_by_the_maker_is_told(tmp_path):
    from shapely.geometry import LineString
    slab = I.box([-15, -10, 0], [15, 10, 2])
    slot = trimesh.creation.extrude_polygon(LineString([(-6, 0), (6, 0)]).buffer(2), 6)
    slot.apply_translation([0, 0, -2])
    maker = slab.difference(slot)
    boxed = I.box([-8, -2, -2], [8, 2, 4])
    traced = I.mouth(maker, "z", 1.0, (-9, -3), (9, 3), -2.0, 4.0)

    def off(hole):
        brief = {"exterior": "exterior.stl", "openings": [{"id": "slot", "shape": "slot.stl"}]}
        out = str(tmp_path / str(len(list(tmp_path.iterdir()))))
        I.write("slab", out, build=lambda: (brief, {"exterior": slab, "slot": hole}, {"slab": maker}, {"parts": [{"shape": "slab.stl"}]}))
        return I.outside_kept(out)["slot"]
    assert off(boxed)["opened"] > I.HOLE_OFF                    # four corners, 0.86 mm^2 each, on both faces
    assert max(off(traced).values()) < 0.2
    # a light's hole the maker stops half a millimetre under the face, drawn right through
    film = I.box([-15, -10, 0], [15, 10, 2]).difference(I.box([-2, -2, -1], [2, 2, 1.5]))
    brief = {"exterior": "exterior.stl", "openings": [{"id": "light", "shape": "light.stl"}]}
    for top, wrong in ((3.0, True), (1.5, False)):
        out = str(tmp_path / f"film{top}")
        I.write("slab", out, build=lambda: (brief, {"exterior": slab, "light": I.box([-2, -2, -1], [2, 2, top])}, {"slab": film}, {"parts": [{"shape": "slab.stl"}]}))
        assert (I.outside_kept(out)["light"]["opened"] > I.HOLE_OFF) == wrong


def test_an_as_built_plug_comes_out_of_the_opening_its_socket_is_lined_up_with(tmp_path):
    import json
    cube = I.box([0, 0, 0], [20, 20, 10])
    brief = {"exterior": "exterior.stl", "loads": {"connector": {"component": "usbc"}},
             "openings": [{"id": "window", "shape": "window.stl", "inward": "-z"}, {"id": "port", "shape": "port.stl", "inward": "+x"}],
             "components": [{"id": "usbc", "shape": "usbc.stl", "alignTo": {"opening": "port", "face": "-x"}}]}
    meshes = {"exterior": cube, "window": I.box([5, 5, 8], [9, 9, 11]), "port": I.box([-1, 5, 4], [2, 9, 6]), "usbc": I.box([2, 5, 4], [6, 9, 6])}
    got = json.load(open(I.write("cube", str(tmp_path), as_built=True, build=lambda: (brief, meshes, {"cube": cube}, {"components": [], "parts": []}))))
    assert got["loads"]["connector"]["out"] == "-x" and "alignTo" not in got["components"][0]
