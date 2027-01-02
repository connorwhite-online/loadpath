# ci-group: study
"""Sharp outside edges broken by a smooth round (edgebreak.py), and verify not calling the corners missing."""
import numpy as np
import pytest
import trimesh

from loadpath.edgebreak import break_edges, turned_caps
from loadpath.shapes import manifold_from_trimesh
from loadpath.verify import _preserve_missing

SIZE = 0.4


@pytest.fixture(scope="module")
def ring():
    return trimesh.creation.annulus(8, 20, 6, sections=200)


def test_a_rings_four_rims_are_broken_and_nothing_else(ring):
    out, info = break_edges(ring, SIZE)
    assert out.is_watertight and info["edges"] == 4
    # the section between the corner and the quintic over unit legs: 0.1713 of their square
    u = np.linspace(0, 1, 2001)
    a = (1 - u) ** 5 + 3.5 * u * (1 - u) ** 4 + 3.5 * u ** 2 * (1 - u) ** 3
    section = np.trapezoid(a[::-1], a)
    assert info["removed"] == pytest.approx(abs(section) * SIZE ** 2 * 2 * np.pi * (8 + 20) * 2, rel=0.03)
    depth = trimesh.proximity.signed_distance(ring, out.vertices)
    assert depth.max() < 0.5 * SIZE
    convex = out.face_adjacency_convex & (out.area_faces[out.face_adjacency].min(1) > 1e-3)      # (needles where facets meet facets)
    assert np.degrees(out.face_adjacency_angles[convex]).max() < 35


def test_a_broken_corner_is_not_missing_but_a_deeper_bite_is(ring):
    pytest.importorskip("embreex")
    drawn = manifold_from_trimesh(ring)
    out, _ = break_edges(ring, SIZE)
    assert _preserve_missing(drawn, manifold_from_trimesh(out), out) > 1.0
    assert _preserve_missing(drawn, manifold_from_trimesh(out), out, broken=SIZE) < 0.01
    bite = trimesh.creation.box((3, 3, 3), trimesh.transformations.translation_matrix([20, 0, 3]))
    bitten = trimesh.boolean.difference([out, bite], engine="manifold")
    assert _preserve_missing(drawn, manifold_from_trimesh(bitten), bitten, broken=SIZE) > 1.0


def test_an_edge_that_meets_a_wall_fades_out_and_leaves_the_wall_whole():
    at = trimesh.transformations.translation_matrix
    step = trimesh.boolean.union([trimesh.creation.box((20, 10, 4)), trimesh.creation.box((6, 14, 12), at([10, 0, 4]))], engine="manifold")
    out, info = break_edges(step, SIZE)
    solid = manifold_from_trimesh(out)
    gone = manifold_from_trimesh(step) - solid
    wall = manifold_from_trimesh(trimesh.creation.box((1, 16, 6), at([7, 0, 6])))      # its upright corners, x 7
    low = manifold_from_trimesh(trimesh.creation.box((0.2, 12, 0.6), at([7.1, 0, 2.0])))    # just inside the wall, at the edges' height
    assert info["edges"] > 8 and (gone ^ wall).volume() > 0
    assert (gone ^ low).volume() < 0.05 * SIZE ** 2 * 0.2
    mid = manifold_from_trimesh(trimesh.creation.box((2, 12, 2), at([0, 0, 2])))
    assert (gone ^ mid).volume() > 0.3 * SIZE ** 2 * 2         # two edges, 2 mm of each, whole


def test_a_sliver_is_turned_into_its_neighbour():
    # a cube with a point a nanometre inside one edge of its top: a cap facing anywhere
    v, f = trimesh.creation.box((2, 2, 2)).subdivide().vertices.copy(), trimesh.creation.box((2, 2, 2)).subdivide().faces
    box = trimesh.Trimesh(v, f, process=False)
    a, b = box.edges_unique[np.argmax(box.edges_unique_length)]
    i, j = np.flatnonzero((f == a).any(1) & (f == b).any(1))
    c = f[i].sum() - a - b
    v = np.vstack([v, 0.5 * (v[a] + v[b]) + 1e-6 * (v[c] - 0.5 * (v[a] + v[b]))])
    k = len(v) - 1
    split = [np.where(f[i] == a, k, f[i]), np.where(f[i] == b, k, f[i])]
    cap = f[i].copy()
    cap[cap == c] = k
    m = trimesh.Trimesh(v, np.vstack([np.delete(f, i, 0), split, [cap]]), process=False)
    assert m.is_watertight and m.area_faces.min() < 1e-5
    out = trimesh.Trimesh(v, turned_caps(v, m.faces), process=False)
    assert out.is_watertight and out.area_faces.min() > 0.05 and out.volume == pytest.approx(8.0, abs=1e-5)


def test_a_smooth_step_is_made_of_the_part_with_its_edges_sharp(tmp_path):
    pytest.importorskip("OCP")
    from loadpath.step import export_step

    whole = trimesh.creation.icosphere(subdivisions=3, radius=8.0).slice_plane([0, 0, 0], [0, 0, 1], cap=True)
    cut, _ = break_edges(whole, SIZE)
    cut.metadata["unbroken"] = whole
    r = export_step(cut, str(tmp_path / "dome.step"), surface="smooth")
    assert r["valid"] and r["meshVolume"] == pytest.approx(whole.volume, rel=1e-4) and cut.volume < whole.volume - 0.5


def test_an_edge_that_turns_a_corner_is_two_edges():
    from loadpath.edgebreak import _corners

    side = np.linspace([0.0, 0, 0], [10.0, 0, 0], 21)[:-1]
    square = np.vstack([side, side[:, [1, 0, 2]] + [10, 0, 0], [10, 10, 0] - side, [0, 10, 0] - side[:, [1, 0, 2]]])
    cut = _corners([*range(80), 0], square, 0.5)
    assert sorted(tuple(sorted((c[0], c[-1]))) for c in cut) == [(0, 20), (0, 60), (20, 40), (40, 60)]
    assert sum(len(c) - 1 for c in cut) == 80
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    assert len(_corners([*range(60), 0], np.stack([np.cos(a), np.sin(a), 0 * a], 1), 0.5)) == 1     # an M2 screw's hole is one


def test_by_default_only_edges_with_a_grown_side_are_broken():
    from types import SimpleNamespace

    from loadpath.edgebreak import asked

    block = trimesh.creation.box([20.0, 12.0, 8.0])
    # the top came out of the optimizer, one end carries a load
    def side(P):
        return np.where(P[:, 0] > 9.999, -1, np.where(P[:, 2] > 3.999, 1, 0))
    o, i = break_edges(block, SIZE, side)
    assert i["edges"] == 3 and i["length"] == pytest.approx(20 + 20 + 12, abs=0.5)
    assert o.is_watertight and o.bounds == pytest.approx(block.bounds)
    fdm = SimpleNamespace(min_feature=1.0)
    assert asked(SimpleNamespace(raw={}, process=fdm)) == (0.5, True)
    assert asked(SimpleNamespace(raw={"mesh": {"edgeBreak": 0}}, process=fdm)) == (0.0, False)
    assert asked(SimpleNamespace(raw={"mesh": {"edgeBreak": 0.3}}, process=None)) == (0.3, False)
    assert asked(SimpleNamespace(raw={}, process=None))[0] == 0
    assert asked(SimpleNamespace(raw={}, process=fdm, access="casting"))[0] == 0      # a round at the parting line is an undercut
