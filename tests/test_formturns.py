# ci-group: study
"""Turns read off the form (formturns.py): a wedge, whose slope is known, and forms square to their axes, which give none."""
import numpy as np
import pytest

m3d = pytest.importorskip("manifold3d")

from loadpath import formturns, placement
from loadpath.motion import rotation
from loadpath.shapes import MeshShape, trimesh_from_manifold

SLOPE = np.degrees(np.arctan2(30.0, 60.0))


def _wedge():
    # right angle at the origin, 60 long and 30 tall, 24 wide; its slope looks along (30, 0, 60)
    tri = m3d.CrossSection([[(0, 0), (60, 0), (0, 30)]])
    return m3d.Manifold.extrude(tri, 24.0).rotate((90, 0, 0)).translate((0, 12.0, 0))


def _slab(size):
    return m3d.Manifold.cube(tuple(size), True)


def _cavity(man, h=1.0):
    m = trimesh_from_manifold(man)
    lo, hi = m.bounds
    p = np.stack(np.meshgrid(*[np.arange(a, b, h) + 0.5 * h for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    return p[MeshShape(m).sdf(p) < -1.0]


def _turns(form, part, **kw):
    v = np.asarray(trimesh_from_manifold(part).vertices)
    return formturns.turns(trimesh_from_manifold(form), _cavity(form), v, [trimesh_from_manifold(part)], 0.5, placement._R24)


def test_a_wedge_gives_the_turn_along_its_slope():
    found, along = _turns(_wedge(), _slab((40, 15, 4)))
    n = np.array([30.0, 0, 60.0]) / np.hypot(30, 60)
    # the slab's three sides each way on the slope, and none twice; then the way its room runs, which is no face's
    assert len(found) == 6 and all(max(abs(n @ R)) > 1 - 1e-9 and max(abs(R[1])) > 1 - 1e-9 for R in found)
    assert along and all(max(abs(n @ R)) < 1 - 1e-4 for R in along)


def test_a_form_square_to_its_axes_gives_none():
    assert _turns(_slab((60, 40, 20)), _slab((40, 15, 4))) == ([], [])
    # nor does a round one: its facets are narrower than any side of the part
    assert _turns(m3d.Manifold.cylinder(14.0, 26.0, 26.0, 96, True), _slab((30, 20, 6))) == ([], [])


def test_a_part_goes_in_along_the_slope_and_says_so():
    # 45 long and 5 thick: the room is 43.2 along the floor at that height and 47.0 along the slope
    ext = MeshShape(trimesh_from_manifold(_wedge()))
    slab = {"id": "cell", "shape": MeshShape(trimesh_from_manifold(_slab((45, 20, 5)))), "mass": 0.01, "rotate": "any"}
    r = placement.place(ext, [slab], skin=1.0, margin=0.3, pitch=1.2)
    assert not r["blocked"], r["blocked"]
    c = r["best"]["components"]["cell"]
    assert c["roomToSkin"] >= 0.3 - 1e-3
    assert c["askew"] == {"degrees": pytest.approx(SLOPE, abs=0.05), "about": "y"}      # what holds it has to know
    assert abs(np.linalg.det(np.asarray(c["matrix"])[:3, :3]) - 1.0) < 1e-8
    # drawn to stay as it is, it is refused as before
    assert "cell" in placement.place(ext, [{**slab, "rotate": "none"}], skin=1.0, margin=0.3, pitch=1.2)["blocked"]


def test_turning_about_one_axis_stays_about_it():
    got = formturns.about([0, 1.0, 0], formturns.flats(trimesh_from_manifold(_wedge()), 0.1),
                          np.asarray(trimesh_from_manifold(_slab((40, 15, 4))).vertices), [], 0.5,
                          placement.rotations("y"))
    assert got and all(np.allclose(R[1], [0, 1, 0]) for R in got)
    assert min(abs(np.degrees(np.arctan2(R[0, 2], R[0, 0])) - SLOPE) for R in got) < 1e-6


def test_a_socket_is_square_to_its_own_opening():
    """A port's flat walls set the turn about its axis; a round window leaves it to the form."""
    slot = trimesh_from_manifold(_slab((4, 10, 4)).rotate((20, 0, 0)))
    (_, d), = formturns.walls(slot, np.array([1.0, 0, 0]), 0.5)
    assert abs(d @ rotation([1, 0, 0], 20) @ [0, 0, 1]) == pytest.approx(1.0)
    eye = trimesh_from_manifold(m3d.Manifold.cylinder(4, 5, 5, 48, True).rotate((0, 90, 0)))
    assert formturns.walls(eye, np.array([1.0, 0, 0]), 0.5) == []


def test_a_part_that_lacks_a_small_turn_gets_it():
    """A slab 3 degrees off its slot, whose play takes it only within 0.5."""
    half = np.array([20.0, 10.0, 3.0])
    p = np.stack(np.meshgrid(*[np.linspace(-a, a, 13) for a in half], indexing="ij"), -1).reshape(-1, 3)
    room = lambda q: (half + 0.5 - np.abs(q)).min(axis=1)
    R0 = rotation([0, 1, 0], 3.0)
    assert room(p @ R0.T).min() < 0
    R, t, w = formturns.fit(room, p @ R0.T, R0, np.array([0.2, 0, 0.3]), 0.4, 2.0)
    assert w >= 0.4 and np.allclose(R @ R.T, np.eye(3)) and room(p @ R.T + t).min() == pytest.approx(w)
