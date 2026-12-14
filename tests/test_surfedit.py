"""surfedit.py: editing a resurfaced part by its handles, on a 3 x 3 patch
of faces cut exactly (Geom segments) from one smooth bicubic bump, so the
seams start G2-exact and any residual after an edit is the edit's own."""
import hashlib
import itertools
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace   # noqa: E402

from loadpath import step as st                          # noqa: E402
from loadpath import surfacing as S                      # noqa: E402
from loadpath import surfedit as SE                      # noqa: E402


def _fixture(folder, n=3, poles=14):
    g = np.linspace(0, 1, poles)
    X, Y = np.meshgrid(g * 120, g * 120, indexing="ij")
    Z = 14 * np.exp(-(((X - 60) / 45) ** 2 + ((Y - 60) / 35) ** 2)) + 0.02 * X
    s = S.Surface(np.stack([X, Y, Z], -1), 3, 3)
    cuts = np.linspace(0, 1, n + 1)
    faces = []
    for i in range(n):
        for j in range(n):
            geom = s._build()
            geom.Segment(cuts[i], cuts[i + 1], cuts[j], cuts[j + 1])
            faces.append(BRepBuilderAPI_MakeFace(geom, 1e-6).Face())
    path = os.path.join(folder, "part.step")
    st.write_step(S.sew(faces, 1e-6), path, decimals=None)
    SE.write_handles(path)
    return path


def _hashes(model):
    return {i: hashlib.sha1(np.round(model.surface(i).poles, 9).tobytes()).hexdigest()
            for i in range(model.n)}


def test_handles_sidecar():
    with tempfile.TemporaryDirectory() as d:
        h = json.load(open(SE.handles_path(_fixture(d))))
        assert len(h["faces"]) == 9 and h["lines"]
        assert all(len(f["net"]) == 3 for f in h["faces"])


def test_crown_offset_refits_one_face():
    with tempfile.TemporaryDirectory() as d:
        path = _fixture(d)
        r = SE.edit_surface(d, [{"handle": "C:F004", "offset": 0.5}], os.path.join(d, "out"))
        assert r["ok"] and r["g2Held"] and not r["fullRefit"]
        assert r["facesRefit"] == ["F004"] and r["facesIdentical"] == 8
        before, after = SE._Model(st.read_step(path)), SE._Model(st.read_step(r["step"]))
        hb, ha = _hashes(before), _hashes(after)
        assert sum(hb[i] == ha[i] for i in range(9)) == 8
        assert r["g2"]["seam"]["after"]["G0"] < r["g2"]["limits"]["G0"]
        assert r["g2"]["seam"]["after"]["G1"] < r["g2"]["limits"]["G1"]


def test_section_radius_is_met():
    with tempfile.TemporaryDirectory() as d:
        _fixture(d)
        r = SE.edit_surface(d, [{"handle": "S:F004:u:0.5", "radius": 120.0}], os.path.join(d, "out"))
        assert r["ok"]
        rad = r["handlesChanged"][0]["radius"]
        assert abs(rad["got"] - 120.0) < 0.05 and rad["was"] < 100


def test_line_move_holds_g2_or_says_full_refit():
    with tempfile.TemporaryDirectory() as d:
        _fixture(d)
        r = SE.edit_surface(d, [{"handle": "L000", "move": [0, 0, 0.3]}], os.path.join(d, "out"))
        assert r["ok"] and r["g2Held"]
        assert r["fullRefit"] or r["facesIdentical"] > 0
        assert r["classa"]["after"]["fail"]["G0"] == 0 and r["classa"]["after"]["fail"]["kink"] == 0


def test_field_jets_are_exact():
    """The weight field's gradient and Hessian (what a face follows at a seam) are the derivatives of its value."""
    t = np.linspace(0, 50, 40)
    C = np.stack([t, 5 * np.sin(t / 10), np.zeros_like(t)], 1)
    sd = SE._soft_distance(C, C, 10.0)
    off = float(np.median(sd))
    f = SE._Field(C, 10.0, off, float(sd.max()) - off + 30.0, float(sd.max()) - off)
    x = np.array([[10, 20, 5], [25, 12, 9], [30, 30, -7.0]])
    w, g, H = f.jets(x)
    assert np.allclose(w, f.value(x))
    e = 1e-4
    for k in range(3):
        step = e * np.eye(3)
        gn = np.array([(f.value(x + step[j]) - f.value(x - step[j]))[k] / (2 * e) for j in range(3)])
        assert np.abs(g[k] - gn).max() < 1e-8
        Hn = np.array([(f.jets(x + step[j])[1] - f.jets(x - step[j])[1])[k] / (2 * e) for j in range(3)])
        assert np.abs(H[k] - Hn).max() < 1e-8


def _l_fixture(folder, cut=0.6):
    """One bicubic bump cut into an L-shaped face (its domain the rectangle less a corner square, edges along
    interior iso-lines) and the corner square: a resurface's corner patch."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepLib import BRepLib
    from OCP.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
    from OCP.gp import gp_Dir2d, gp_Pnt2d
    g = np.linspace(0, 1, 14)
    X, Y = np.meshgrid(g * 120, g * 120, indexing="ij")
    s = S.Surface(np.stack([X, Y, 14 * np.exp(-(((X - 60) / 45) ** 2 + ((Y - 60) / 35) ** 2))], -1), 3, 3)
    geom = s._build()
    pts = [(0, 0), (1, 0), (1, cut), (cut, cut), (cut, 1), (0, 1), (0, 0)]
    wire = BRepBuilderAPI_MakeWire()
    for a, b in itertools.pairwise(pts):
        d = np.array(b, float) - np.array(a, float)
        n = float(np.linalg.norm(d))
        line = Geom2d_Line(gp_Pnt2d(*a), gp_Dir2d(*(d / n)))
        wire.Add(BRepBuilderAPI_MakeEdge(Geom2d_TrimmedCurve(line, 0.0, n), geom).Edge())
    face = BRepBuilderAPI_MakeFace(geom, wire.Wire()).Face()
    BRepLib.BuildCurves3d_s(face)
    corner = s._build()
    corner.Segment(cut, 1.0, cut, 1.0)
    path = os.path.join(folder, "part.step")
    st.write_step(S.sew([face, BRepBuilderAPI_MakeFace(corner, 1e-6).Face()], 1e-6), path, decimals=None)
    return path


def test_edges_of_an_l_shaped_face_are_not_its_sides():
    """A corner patch cut out of a face leaves edges on interior iso-lines: they are read from the edge's curve on
    the face, and belong to no side of the parameter rectangle."""
    from loadpath.step import read_step
    with tempfile.TemporaryDirectory() as d:
        m = SE._Model(read_step(_l_fixture(d)))
        sides = sorted(str(e["side"]) for i in range(m.n) for e in m.edge_info(i))
        assert sides == ["None", "None", "u0", "v0"]                 # the L's two edges to the corner; the corner's own sides
        for i in range(m.n):
            s = m.surface(i)
            for e in m.edge_info(i):
                uv = SE._edge_uv(e, 9)
                assert np.abs(s(uv[:, 0], uv[:, 1], grid=False) - SE._edge_points(e["edge"], 9)).max() < 1e-6


def test_big_line_move_is_applied_whole():
    """6 mm on a 120 mm part is applied whole (the fit follows the field's derivatives, so the seams keep G2 at any
    move that does not fold the surface), in a few seconds."""
    with tempfile.TemporaryDirectory() as d:
        _fixture(d)
        r = SE.edit_surface(d, [{"handle": "L000", "move": [0, 0, 6.0]}], os.path.join(d, "out"))
        assert r["ok"] and r["g2Held"] and not r["partial"]
        assert r["handlesChanged"][0]["move"] == [0.0, 0.0, 6.0]
        assert r["classa"]["after"]["fail"]["G0"] == 0 and r["classa"]["after"]["fail"]["kink"] == 0


def test_span_needed_follows_the_hall_meyer_bound():
    """`_W4` is the smoothstep polynomial's own max fourth derivative, and the span a cubic needs grows with the
    square of the field's width and falls with the root of the move (a cubic's second derivative misses by at
    most 3/8 h^2 max|f4|)."""
    from numpy.polynomial import Polynomial as P
    w = P([0, 0, 0, 0, 0, 126, -420, 540, -315, 70])
    x = np.linspace(0, 1, 200001)
    assert abs(float(np.abs(w.deriv(4)(x)).max()) - SE._W4) < 1e-3
    assert np.allclose(w(x), SE._smooth(x))
    sc = {"curv": 1.4e-5}
    h = SE._span_needed(50.0, 5.0, sc)
    assert abs(SE._span_needed(100.0, 5.0, sc) / h - 4.0) < 1e-9
    assert abs(SE._span_needed(50.0, 20.0, sc) / h - 0.5) < 1e-9
    assert abs(h - 50.0 ** 2 * np.sqrt(8 * 1.4e-5 / (3 * 5.0 * SE._W4))) < 1e-12


def test_collar_skips_rings_no_span_can_follow_and_nearly_whole_ones():
    """A ring whose field is narrower than the refinement can follow is not fitted, and a ring that is nearly the
    whole part is taken as the whole part: only rings that can hold are fitted."""
    from loadpath import classa
    from loadpath.step import read_step
    with tempfile.TemporaryDirectory() as d:
        path = _fixture(d)
        shape = read_step(path)
        model = SE._Model(shape)
        ids = SE._face_ids(model, json.load(open(SE.handles_path(path))))
        _, E, poly, _ = SE._resolve(model, ids, None, "L000")
        th = dict(classa.thresholds("A", classa.part_size(shape)), size=classa.part_size(shape))
        seen, orig = [], SE._phi

        def spy(*a, **k):
            seen.append(k["rings"])
            return orig(*a, **k)
        SE._phi = spy
        try:
            SE._collar(model, {}, E, poly, np.array([0, 0, 6.0]), th, th["G0"], "L000")
        finally:
            SE._phi = orig
        sc = SE._scales(th)
        spl = {i for i in range(model.n) if model.spline[i]}
        assert seen
        for r in seen:
            reg = SE._grow(model, E, r)
            ext = SE._extent(model, {}, E, poly, r)
            assert reg >= spl or (len(reg) < SE.NEAR * len(spl)
                                  and SE._span_needed(ext[6] - ext[7], 6.0, sc) >= SE.EDGE_STEP / 2.0)


def test_a_face_at_the_pole_cap_returns_its_best_fit():
    """A face that would need more poles than MAX_POLES to follow the field returns what it can follow (the seams
    are graded afterwards), not None: whether the collar holds is the grader's decision."""
    from loadpath.step import read_step
    with tempfile.TemporaryDirectory() as d:
        model = SE._Model(read_step(_fixture(d)))
        s = model.surface(4)
        old, SE.MAX_POLES = SE.MAX_POLES, 10
        try:
            got = SE._fit_displacement(s, lambda x: np.stack([0 * x[:, 0], 0 * x[:, 0],
                                                              np.exp(-((x[:, 0] - 60) / 2.0) ** 2)], 1), [], 1e-6, span=1.0)
        finally:
            SE.MAX_POLES = old
        assert got is not None and got[1] > 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("all surfedit tests passed")
