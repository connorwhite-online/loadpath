"""vertexblend: G2 blends along a solid's edges and over the corners where they meet.

Run: python3 tests/test_vertexblend.py
"""
# ci-group: step
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from loadpath import booleans as B
from loadpath import classa
from loadpath import vertexblend as V
from loadpath.evals.surfaces.blends import _middle
from loadpath.softedge import edge_list


def box(lo=(0, 0, 0), hi=(40, 30, 20)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, lo)), gp_Pnt(*map(float, hi))).Shape()


def cylinder(at, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*map(float, at)), gp_Dir(0, 0, 1)), float(r), float(h)).Shape()


def above(z):
    return lambda e: abs(_middle(e)[2] - z) < 1e-6


def rounded(body, edges="all", radius=2.0):
    out, rep = V.round_edges(body, edges, radius)
    assert rep["ok"], rep
    assert B.is_valid(out) and len(B.solids(out)) == 1
    return out, rep


def smooth(out):
    """Every edge the blend made passes classa's own limits, with nothing set aside as a crease."""
    rep = classa.check(out)
    assert rep["class"] in ("A", "A+"), rep["counts"]
    assert rep["counts"]["creases"] == 0
    return rep


def volume(body):
    """OpenCascade's integral over the surfaces themselves (`booleans.volume` reads a tessellation)."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(body, g, 1e-9, False, False)
    return g.Mass()


def lost_area(radius):
    """Area between a square corner and the section, from phi(u1) + phi(u2) = 1 alone."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    a = V._shape(90.0).a
    phi = lambda u: (1 + a) * u**3 - a * u**4
    return radius**2 * quad(lambda x: 1 - brentq(lambda u: phi(u) - (1 - phi(1 - x)), 0, 1, xtol=1e-14), 0, 1, epsabs=1e-10)[0]


def test_one_edge_removes_the_section_times_its_length():
    out, rep = rounded(box(), lambda e: above(20)(e) and _middle(e)[1] < 1e-6, 2.0)
    assert rep["edges"] == 1 and rep["corners"] == 0
    assert 40 * 30 * 20 - volume(out) == pytest.approx(40 * lost_area(2.0), rel=1e-6)


def test_a_whole_box_is_class_a_corners_included():
    out, rep = rounded(box())
    assert (rep["edges"], rep["corners"]) == (12, 8)
    smooth(out)


def test_corners_where_an_edge_turns_the_other_way():
    out, rep = rounded(B.cut(box(), box((10, 10, 10), (30, 20, 25)))[0])         # rim corners: two convex, one concave
    assert rep["corners"] == 16
    smooth(out)


def test_curved_edges_close_on_themselves():
    out, rep = rounded(B.fuse(box((0, 0, 0), (40, 30, 5)), cylinder((20, 15, 4), 6, 14))[0], "concave", 2.0)
    assert rep["edges"] == 1
    drilled, _ = B.cut(BRepPrimAPI_MakeSphere(20.0).Shape(), cylinder((0, 0, -50), 6, 100))
    smooth(rounded(drilled, "all", 1.5)[0])


def test_a_top_face_alone_is_mitred():
    out, rep = rounded(box(), above(20), 2.0)
    assert rep["edges"] == 4
    assert volume(out) > 40 * 30 * 20 - 140 * lost_area(2.0)           # the four sections overlap at the mitres


@pytest.mark.parametrize("name, corners", [("spire", 7), ("gable", 12), ("hips", 15)])
def test_corners_of_many_faces_are_class_a(name, corners):
    """Six faces turning one way; two ridges in line with valleys between; an eave over an inside corner."""
    from loadpath.evals.surfaces.blends import _part
    body, [(edges, r)] = _part(name)
    out, rep = rounded(body, edges, r)
    assert rep["corners"] == corners
    smooth(out)


def test_a_many_faced_corner_is_the_three_faced_one_when_it_has_three():
    """The smooth least of three distances is the corner's own equation."""
    shape, r = V._shape(90.0), 2.0
    d = r * (1 - shape.corner(np.array([0.1, 0.3, 0.5]), np.array([0.4, 0.2, 0.5])))
    field = V._Field({}, {}, (1, [0, 1, 2]), r, shape)
    g, n = field.read({k: (d[:, k], np.tile(np.eye(3)[k], (3, 1))) for k in range(3)})
    assert np.abs(g).max() < 1e-13 and np.allclose(n.sum(1), 1)


def test_an_edge_left_sharp_at_a_many_faced_corner_is_refused():
    from loadpath.evals.surfaces.blends import _part
    body = _part("spire")[0]
    out, rep = V.round_edges(body, above(0), 1.0)                       # the base alone: three faces at each corner
    assert rep["ok"], rep
    ribs = [e for e in edge_list(body) if _middle(e)[2] > 1]
    out, rep = V.round_edges(body, ribs[:1], 1.0)
    assert not rep["ok"] and "every edge" in rep["failed"]


def test_a_level_ring_grows_its_setback_and_loses_the_ripple():
    from loadpath.evals.surfaces.blends import _part
    body, [(edges, r)] = _part("crossing")
    even, rep = V.round_edges(body, edges, r, level=True)
    assert rep["ok"], rep
    smooth(even)
    assert B.volume(even) < B.volume(rounded(body, edges, r)[0])         # never less than the setback asked for


def test_two_setbacks_in_two_calls():
    upright = rounded(box(), above(10), 5.0)[0]
    out = rounded(upright, "all", 2.0)[0]
    smooth(out)


@pytest.mark.parametrize("radius", [11.0, 0.0])
def test_a_radius_that_does_not_fit_gives_the_body_back(radius):
    body = box()
    out, rep = V.round_edges(body, "all", radius)
    assert out is body and not rep["ok"] and rep["failed"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
