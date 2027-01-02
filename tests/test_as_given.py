# ci-group: resurface
"""surfaceread.as_given: a round the designer drew from arc to flat is told and fails nothing; everything loadpath makes still fails."""
import numpy as np
import pytest

pytest.importorskip("OCP")

from loadpath.surfaceread import _step, as_given


def _block(size, r):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    from loadpath.halfcad import _all
    h = np.asarray(size, float) / 2
    box = BRepPrimAPI_MakeBox(gp_Pnt(*-h), gp_Pnt(*h)).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    for e in _all(box, "edge"):
        mk.Add(float(r), e)
    return _all(mk.Shape(), "solid")[0]


def _facets(shape):
    from loadpath.surfacing import mesh
    m = mesh(shape, 0.02, 0.15)
    m.merge_vertices()
    return m


def _written(shape, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_RetDone
    return str(path)


def _kinks(shape, given):
    """(the designer's, ours): the places where the shape's stripes break."""
    from loadpath.classa import check
    bad = [f for f in check(shape, faces=False, limit=1000)["failures"] if f["metric"] == "kink"]
    own = as_given(shape, bad, given)
    return [f["point"] for f in bad if f["edge"] in own], [f["point"] for f in bad if f["edge"] not in own]


def test_the_designers_rounds_are_told_and_the_inner_walls_still_fail():
    from loadpath.halfcad import _bool
    out = _block((40, 24, 16), 3.0)
    shell = _bool("cut", out, [_block((37.6, 21.6, 13.6), 1.8)])
    own, ours = _kinks(shell, _facets(out))
    # (12 rounds, each with two long edges and two ends)
    assert len(own) == 48 and len(ours) == 48
    assert all((np.abs(p) > np.array([18.9, 10.9, 6.9])).any() for p in own)
    assert all((np.abs(p) < np.array([18.9, 10.9, 6.9])).all() for p in ours)


def test_a_round_the_form_has_not_got_is_ours():
    part = _block((40, 24, 16), 3.0)
    for r in (2.4, 3.6):
        own, ours = _kinks(part, _facets(_block((40, 24, 16), r)))
        assert not own and len(ours) == 48


def test_a_tangent_break_fails_though_the_designer_drew_it(tmp_path):
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_NurbsConvert,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Pnt, gp_Vec
    a = np.radians(3.0)                                                 # the arc begins 3 degrees off the flat it meets
    P = lambda x, z: gp_Pnt(float(x), 0.0, float(z))
    arc = lambda t: P(3 * np.sin(t) - 3 * np.sin(a), 3 * np.cos(t) - 3 * np.cos(a))
    e, mk = arc(np.pi / 2), BRepBuilderAPI_MakeWire()
    for q in ((P(-15, 0), arc(a)), (GC_MakeArcOfCircle(arc(a), arc(0.8), e).Value(),), (e, P(e.X(), -12)), (P(e.X(), -12), P(-15, -12)),
              (P(-15, -12), P(-15, 0))):
        mk.Add(BRepBuilderAPI_MakeEdge(*q).Edge())
    s = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(mk.Wire(), True).Face(), gp_Vec(0, 20, 0)).Shape()
    s = BRepBuilderAPI_NurbsConvert(s).Shape()                          # (a file of planes and cylinders alone has nothing to grade)
    out, _ = _step(_written(s, tmp_path / "break.step"), _facets(s))
    g1 = [f for f in out if f["what"] == "G1"]
    assert len(g1) == 1 and "asGiven" not in g1[0]
    assert [bool(f.get("asGiven")) for f in out if f["what"] == "kink"] == [True]           # its other end is tangent, and drawn


def test_the_gate_counts_them_and_does_not_fail(tmp_path):
    from loadpath.evals.bodies import table
    gate = {"verdict": "pass", "fails": [], "unmeasured": []}
    row = {"product": "box", "finished": True, "first": None, "detail": {"outlines": []}, "fit": None, "safety": {},
           "gates": {k: dict(gate, passed=1, judged=1) for k in ("ragged", "joints", "surface", "drawn", "inside", "strength", "wiring")}}
    row["gates"]["surface"]["asGiven"] = {"whole": [{"where": "STEP edge 1", "at": [0, 0, 0], "why": "67 stripes"}]}
    assert "box: surface: 1 edges where the exterior, as it was given" in table([row])
