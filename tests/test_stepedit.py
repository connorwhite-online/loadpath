"""Surface edits on STEP files (stepedit.py, `loadpath surface-edit`,
`loadpath_edit_surface`): the numbering is classa's, the edit is surfaceedit's,
the file comes back sewn and graded. Two bicubic patches with a 2 degree kink
are the file; every case reads the result back from disk.

Run: `python3 tests/test_stepedit.py` (about 20 s).
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import classa                      # noqa: E402
from loadpath import stepedit as X               # noqa: E402
from loadpath import surfacing as S              # noqa: E402

TMP = tempfile.mkdtemp(prefix="stepedit-")


def _plane(x0, x1, tilt_deg=0.0, n=4, ripple=0.0):
    P = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            x = x0 + (x1 - x0) * i / (n - 1)
            P[i, j] = (x, 10.0 * j / (n - 1), math.tan(math.radians(tilt_deg)) * max(x, 0.0))
    if ripple:
        for i in range(2, n - 2):
            for j in range(1, n - 1):
                P[i, j, 2] += ripple * (-1) ** (i + j)
    return S.Surface(P)


def _file(name, *surfaces):
    path = os.path.join(TMP, name)
    with X._quiet():
        S.write_step(S.sew([s.face() if isinstance(s, S.Surface) else s for s in surfaces], 1e-3), path)
    return path


def _cli(*argv):
    from loadpath.__main__ import main
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(list(argv))
    return code, json.loads(buf.getvalue())


def _kink_file():
    """face order is the file's: find which face is the tilted one."""
    return _file("kink.step", _plane(-10, 0), _plane(0, 10, 2.0))


def _poles(path, i):
    s, why = X.to_surface(X.Model.read(path).faces[i])
    assert s is not None, why
    return s.poles


def test_a_surface_check_failure_feeds_straight_into_match_and_the_gate_passes():
    src = _kink_file()
    code, rep = _cli("surface-check", src)
    assert code == 1 and not rep["pass"]
    fail = next(f for f in rep["failures"] if f["metric"] == "G1")
    assert abs(fail["value"] - 2.0) < 1e-6
    a, b = fail["faces"]
    out = os.path.join(TMP, "kink-fixed.step")
    code, r = _cli("surface-edit", "match", src, "--face", str(b), "--edge", str(fail["edge"]), "--continuity", "G1",
                   "--out", out)
    assert code == 0 and r["ok"], r
    assert r["side"] == "u0" and r["to"]["face"] == a and r["edit"]["after"]["G1"] < 1e-6
    # the file as written: other face bit-identical, shell valid and closed as it was, the gate passes
    assert np.array_equal(_poles(out, a), _poles(src, a)) and not np.array_equal(_poles(out, b), _poles(src, b))
    assert r["file"]["valid"] and r["file"]["openEdges"] == r["file"]["openEdgesBefore"] and r["file"]["faceOrderKept"]
    rows, _ = classa.edge_metrics(X.Model.read(out).shape)
    assert len(rows) == 1 and rows[0]["G1"] < 1e-6 and rows[0]["G0"] < 1e-8
    assert r["gate"]["before"]["pass"] is False and r["gate"]["after"]["pass"] is True
    t = r["gate"]["touched"][0]
    assert t["before"]["G1"] > 1.9 and t["after"]["G1"] < 1e-6
    assert os.path.exists(src) and os.path.getsize(src) > 0 and r["source"] == os.path.abspath(src)
    code, again = _cli("surface-check", out)
    assert code == 0 and again["pass"]


def test_the_input_is_never_overwritten_without_asking():
    src = _kink_file()
    code, r = _cli("surface-edit", "match", src, "--face", "1", "--side", "u0", "--out", src)
    assert code == 2 and "overwrite" in r["error"]
    code, r = _cli("surface-edit", "match", src, "--face", "1", "--side", "u0")          # default name beside it
    assert code == 0 and r["out"] == os.path.splitext(os.path.abspath(src))[0] + "-edit.step" and os.path.exists(r["out"])


def _rippled(n=24):
    x = 60 * S._greville(n, 3)
    X, Y = np.meshgrid(x, x, indexing="ij")
    win = np.exp(-(((X - 30) / 12) ** 2 + ((Y - 30) / 12) ** 2))
    ripple = 0.04 * win * np.sin(2 * np.pi * X / 15) * np.cos(2 * np.pi * Y / 20)
    flat = S.Surface(np.stack([X - 60, Y, 0.01 * (X - 60)], -1))
    return flat, S.Surface(np.stack([X, Y, 0.01 * X + ripple], -1))


def test_fair_with_a_bound_takes_the_ripple_out_and_keeps_the_neighbour_edge():
    flat, rip = _rippled()
    src = _file("ripple.step", flat, rip)
    m = X.Model.read(src)
    i = next(k for k, f in enumerate(m.faces) if X.to_surface(f)[0].poles[:, :, 0].mean() > 0)
    out = os.path.join(TMP, "ripple-fair.step")
    r = X.edit(src, "fair", out=out, face=i, max_move=0.04)
    assert r["ok"] and r["edit"]["reduction"]["rms"] > 20, r["edit"]["reduction"]
    assert r["edit"]["moved"]["max"] <= 0.04 * (1 + 1e-9) and r["edit"]["bound"]["pole_max"] <= 0.04 * (1 + 1e-9)
    assert r["hold"]["u0"] == 3 and r["file"]["valid"]                # the join to the neighbour held to G2 (3 rows)
    t = r["gate"]["touched"][0]
    assert t["after"]["G0"] < 1e-8 and t["after"]["G1"] <= t["before"]["G1"] + 1e-9     # the join with the neighbour kept
    assert np.array_equal(_poles(out, 1 - i), _poles(src, 1 - i))
    try:
        X.edit(src, "fair", out=out, face=i)
    except ValueError as exc:
        assert "max_move" in str(exc)
    else:
        raise AssertionError("fair without max_move should be refused")


def test_move_pulls_a_point_exactly_and_holds_the_edges():
    src = _file("move.step", _plane(-10, 0, n=7), _plane(0, 10, n=7))
    m = X.Model.read(src)
    i = next(k for k, f in enumerate(m.faces) if X.to_surface(f)[0].poles[:, :, 0].mean() > 0)
    out = os.path.join(TMP, "move-out.step")
    r = X.edit(src, "move", out=out, face=i, targets=[{"at": [0.5, 0.5], "to": [5.0, 5.0, 0.4]}])
    assert r["ok"] and r["edit"]["miss"] < 1e-9 and r["edit"]["moved"]["max"] >= 0.4 - 1e-9
    s = X.to_surface(X.Model.read(out).faces[i])[0]
    assert np.linalg.norm(s(np.array([0.5]), np.array([0.5]))[0, 0] - [5.0, 5.0, 0.4]) < 1e-9


def test_move_on_a_rational_quarter_cylinder_preserves_its_circular_edges_and_knots():
    """Build in OpenCascade with a non-unit domain and a repeated, off-centre knot."""
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import Array2_double, Array2_gp_Pnt

    poles, weights = Array2_gp_Pnt(1, 3, 1, 6), Array2_double(1, 3, 1, 6)
    for i, (x, y, w) in enumerate(((6, 0, 1), (6, 6, np.sqrt(.5)), (0, 6, 1)), 1):
        for j, z in enumerate((0, 1, 2, 5, 8, 10), 1):
            poles.SetValue(i, j, gp_Pnt(x, y, z))
            weights.SetValue(i, j, w)
    g = Geom_BSplineSurface(poles, weights, S._arr1([-2, 2]), S._arr1([10, 13, 20]),
                            S._arr1([3, 3], "int"), S._arr1([4, 2, 4], "int"), 2, 3)
    src = _file("cylinder.step", S.face(g))
    code, info = _cli("surface-edit", "info", src, "--list")
    assert code == 0 and info["editable"] == 1
    row = info["list"][0]
    assert row["rational"] and not row["uniform"] and row["spans"] == [1, 2]
    target = np.asarray(g.Value(0, 13).Coord()) + [0.1, 0.1, 0]
    # Read from a real pipe. Native transfer logs buffered to process exit
    # would corrupt this JSON without being seen by redirect_stdout.
    run = subprocess.run([sys.executable, "-m", "loadpath", "surface-edit", "move", src,
                          "--face", "0", "--hold", "G0", "--targets",
                          json.dumps([{"at": [0.5, 0.3], "to": target.tolist()}])],
                         text=True, capture_output=True)
    assert run.returncode == 0, (run.stdout, run.stderr)
    r = json.loads(run.stdout)
    assert r["ok"] and r["file"]["readbackMax"] < 1e-9, r
    s, why = X.to_surface(X.Model.read(r["out"]).faces[0], nurbs=True)
    assert s is not None, why
    assert np.abs(s.vknots - [0, 0, 0, 0, .3, .3, 1, 1, 1, 1]).max() < 1e-12
    assert np.abs(s.weights[1] / s.weights[0] - np.sqrt(.5)).max() < 1e-12
    assert np.linalg.norm(s(0.5, .3)[0, 0] - target) < 1e-9
    t = np.linspace(0, 1, 31)
    assert np.abs(np.linalg.norm(s(t, [0, 1])[..., :2], axis=-1) - 6).max() < 1e-9
    assert X._readback_error(s, S.face(g)) >= 0.1


def test_a_subd_cap_keeps_its_repeated_knots_and_g2_boundary_rows_through_step():
    from loadpath import subdg2
    t = subdg2.tables(2).t
    x, y = np.meshgrid(t, t, indexing="ij")
    c = np.array([0, 0, 0, 0.2, 0, -0.1])
    data = np.stack([x, y, subdg2.qval(c, x, y)], -1)
    P, _ = subdg2.cap(data, (np.zeros(3), np.eye(3)), c, 2)
    knots = np.repeat(*subdg2.knots(2))
    src = _file("cap.step", S.Surface(P, 6, 6, uknots=knots, vknots=knots))
    goal = subdg2.evaluate(P, np.array([.32]), np.array([.6]))[0] + [0, 0, .002]
    r = X.edit(src, "move", face=0, hold="G2", targets=[{"at": [.32, .6], "to": goal}])
    assert r["ok"] and r["file"]["readbackMax"] < 1e-9, r
    s, why = X.to_surface(X.Model.read(r["out"]).faces[0], nurbs=True)
    assert s is not None, why
    assert np.array_equal(s.uknots, knots) and np.array_equal(s.vknots, knots)
    assert np.linalg.norm(s(.32, .6)[0, 0] - goal) < 1e-9
    held = np.ones(P.shape[:2], bool)
    held[3:-3, 3:-3] = False
    assert np.abs(s.poles[held] - P[held]).max() < 1e-9


def test_match_a_taper_to_a_cylinder_along_a_nonuniform_rational_edge():
    def band(z, slope):
        t = np.linspace(0, 10, 4)
        profile = S.Curve(np.column_stack((6 + slope * t, np.zeros_like(t), z + t)))
        return S.revolve(profile, angle=np.pi / 2).insert_knots(u=[.22, .59])

    src = _file("taper.step", band(0, 0), band(10, .04))
    m = X.Model.read(src)
    i = next(k for k, f in enumerate(m.faces) if X.to_surface(f, nurbs=True)[0].poles[..., 2].mean() > 10)
    r = X.edit(src, "match", face=i, edge=m.edges[0][0], continuity="G2")
    assert r["ok"] and r["gate"]["after"]["pass"], r
    join = r["gate"]["touched"][0]
    assert abs(join["before"]["G1"] - np.degrees(np.arctan(.04))) < 1e-8
    assert join["after"]["G1"] < 1e-6 and join["after"]["G2"] < 1e-9
    assert X.info(r["out"], faces=True)["list"][i]["rational"]


def test_a_trimmed_face_and_a_non_uniform_one_are_refused_with_the_reason():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import Array2_gp_Pnt
    base = _plane(0, 10, 2.0)
    trimmed = BRepBuilderAPI_MakeFace(base.geom, 0.2, 0.8, 0.1, 0.9, 1e-7).Face()
    s, why = X.to_surface(trimmed)
    assert s is None and why[0].startswith("trimmed"), why
    # 5 x 4 poles, degree 3, knots 0, 0.7, 1: two spans but not evenly spaced
    P = Array2_gp_Pnt(1, 5, 1, 4)
    for i in range(5):
        for j in range(4):
            P.SetValue(i + 1, j + 1, gp_Pnt(i * 2.0, j * 3.0, 0.0))
    ku, kv = S._arr1([0.0, 0.7, 1.0]), S._arr1([0.0, 1.0])
    g = Geom_BSplineSurface(P, ku, kv, S._arr1([4, 1, 4], "int"), S._arr1([4, 4], "int"), 3, 3)
    s, why = X.to_surface(BRepBuilderAPI_MakeFace(g, 1e-7).Face())
    assert s is None and why[0].startswith("non-uniform knots in u"), why
    # and through the CLI: the face is named, the reason given, exit 2
    src = _file("trim.step", _plane(-10, 0), trimmed)
    info = X.info(src, faces=True)
    assert info["faces"] == 2 and info["editable"] == 1 and info["reasons"] == {"trimmed": 1}, info
    bad = next(r["face"] for r in info["list"] if not r["editable"])
    code, r = _cli("surface-edit", "match", src, "--face", str(bad), "--side", "u0", "--to-face", str(1 - bad))
    assert code == 2 and not r["ok"] and f"face {bad} cannot be edited: trimmed" in r["error"], r
    code, r = _cli("surface-edit", "info", src)
    assert code == 0 and r["editable"] == 1


def test_a_local_trim_between_edge_samples_cannot_be_filled_by_an_edit():
    """A four-edge face with the full UV box, but an inward excursion
    on the first edge between t = 0 and t = 1/6. It survives STEP."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Pnt2d

    g = _plane(0, 10).geom
    c, _ = S._curve2d(np.linspace([0, 0], [1, 0], 4), False)
    for t in (.02, .05, .08, .11, .14):
        c.InsertKnot(t, 1)
    c.SetPole(5, gp_Pnt2d(c.Pole(5).X(), .24))  # peak 2/3 x .24 on a 10 mm face
    edge = BRepBuilderAPI_MakeEdge(c, g).Edge()
    BRepLib.BuildCurves3d_s(edge)
    path = [(1, 0), (1, 1), (0, 1), (0, 0)]
    sides = [S._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:])]
    face = BRepBuilderAPI_MakeFace(g, S.wire_of([edge, *sides]), True).Face()
    src = _file("local-trim.step", face)
    back, = X.Model.read(src).faces
    assert X._valid(back) and len(S._edges_of(back)) == 4
    assert classa._inside(back, np.array([[.08, .1], [.08, .2]])).tolist() == [False, True]
    assert X.info(src)["reasons"] == {"trimmed": 1}
    out = os.path.join(TMP, "local-trim-out.step")
    code, r = _cli("surface-edit", "move", src, "--face", "0", "--hold", "G0",
                   "--targets", '[{"at":[0.5,0.5],"to":[5,5,0.1]}]', "--out", out)
    assert code == 2 and "trimmed" in r["error"] and not os.path.exists(out), r


def test_a_side_with_two_neighbours_and_a_wrong_edge_are_refused_plainly():
    src = _kink_file()
    m = X.Model.read(src)
    try:
        X.edit(src, "match", out=os.path.join(TMP, "x.step"), face=1, edge=999)
    except ValueError as exc:
        assert "not a shared edge of face 1" in str(exc) and str(m.edges[0][0]) in str(exc)
    else:
        raise AssertionError("an edge of another face should be refused")
    try:
        X.edit(src, "match", out=os.path.join(TMP, "x.step"), face=1, edge=m.edges[0][0], continuity="G3")
    except (ValueError, NotImplementedError) as exc:
        assert "G3" in str(exc)
    else:
        raise AssertionError("G3 should be refused")


def test_c3_repairs_a_comb_break_after_roundtrip():
    # z is zero to second order on both sides. The second patch has a
    # cubic departure. Its seam passes G2 but breaks the A+ comb.
    a, b = _plane(-10, 0), _plane(0, 10)
    P = b.poles.copy()
    P[-1, :, 2] = .05
    src = _file("comb.step", a, b.with_poles(P))
    out = os.path.join(TMP, "comb-out.step")
    first = int(_poles(src, 0)[0, 0, 0] > -5)
    code, r = _cli("surface-edit", "match-all", src, "--faces", f"{first};{1-first}",
                   "--continuity", "C3", "--class", "A+", "--out", out)
    assert code == 0 and r["file"]["valid"] and r["ok"], r
    assert r["gate"]["before"]["class"] == "A" and r["gate"]["after"]["class"] == "A+"
    join = r["gate"]["touched"][0]
    assert join["before"]["combKink"] > 1 and join["after"]["combKink"] < 1e-5
    assert join["after"]["G3"] < 1e-10
    report = classa.check_file(out, target="A+", samples=64, grid=36)
    assert report["pass"] and report["counts"]["graded"] == 1


def test_c3_preserves_a_flat_comb_far_from_the_origin():
    # A nearly flat comb magnifies rounding of the exported STEP poles.
    def tilted(i):
        x, y = np.meshgrid(100 * (i + S._greville(9, 3)), 50 * S._greville(8, 3), indexing="ij")
        return S.Surface(np.stack([x, y, 100 + .01*x + .02*y], -1))

    src = _file("translated.step", tilted(-1), tilted(0))
    first = int(_poles(src, 0)[0, 0, 0] > -50)
    result = X.edit(src, "match-all", faces=[[first], [1-first]], continuity="C3", target="A+")
    assert result["ok"] and result["gate"]["after"]["class"] == "A+", result
    assert len(result["gate"]["touched"]) == 1
    assert result["file"]["joinCheck"]["pass"]


def test_c3_cli_enforces_max_move_and_refuses_an_uncertified_edit():
    a, b = _plane(-10, 0), _plane(0, 10)
    p = b.poles.copy()
    p[-1, :, 2] = .05
    src = _file("c3-limited.step", a, b.with_poles(p))
    first = int(_poles(src, 0)[0, 0, 0] > -5)
    out = os.path.join(TMP, "limited-out.step")
    args = ["surface-edit", "match-all", src, "--faces", f"{first};{1-first}", "--out", out,
            "--continuity", "C3", "--class", "A+", "--max-move"]
    code, result = _cli(*args, "0.00001")
    assert code == 2 and "cannot certify" in result["error"] and not os.path.exists(out)
    code, result = _cli(*args, "0.001")
    assert code == 0 and result["ok"] and result["gate"]["after"]["pass"]
    assert result["edit"]["elevations"] == 2
    assert 0 < result["file"]["movementBound"] <= .001
    assert all(X.to_surface(f, nurbs=True)[0].udeg == 5 for f in X.Model.read(out).faces)


def test_c3_cli_span_halving_respects_the_round_limit_after_elevation():
    # The two cubics differ only in the third derivative at x = 0.
    # At 0.1 micron even quintic elevation needs two span halvings.
    a, b = _plane(-10, 0), _plane(0, 10)
    p = b.poles.copy()
    p[-1, :, 2] = .05
    src = _file("c3-span.step", a, b.with_poles(p))
    first = int(_poles(src, 0)[0, 0, 0] > -5)
    out = os.path.join(TMP, "c3-span-out.step")
    args = ["surface-edit", "match-all", src, "--faces", f"{first};{1-first}", "--out", out,
            "--continuity", "C3", "--class", "A+", "--max-move", "0.0001", "--c3-refine"]
    code, result = _cli(*args, "1")
    assert code == 2 and "cannot certify" in result["error"] and not os.path.exists(out)
    code, result = _cli(*args, "2")
    assert code == 0 and result["ok"] and result["file"]["joinCheck"]["pass"], result
    assert result["edit"]["elevations"] == result["edit"]["refined"] == 2
    assert 0 < result["file"]["movementBound"] <= .0001
    for face in X.Model.read(out).faces:
        s, _ = X.to_surface(face, nurbs=True)
        np.testing.assert_allclose(s.breaks("u"), np.linspace(0, 1, 5))
        np.testing.assert_allclose(s.breaks("v"), [0., 1.])


def test_c3_refine_requires_a_bounded_grid_edit():
    src = _kink_file()
    for op in ("info", "fair", "match-all"):
        code, result = _cli("surface-edit", op, src, "--c3-refine", "1")
        assert code == 2 and "refine" in result["error"]
    with np.testing.assert_raises_regex(ValueError, "c3_refine"):
        X.edit(src, "match-all", continuity="C3", faces=[[0], [1]], c3_refine=1)


def test_c3_verifies_every_reopened_join_in_a_large_grid():
    # Seventeen joins. A report cut off at twelve used to hide some.
    def panel(i, j):
        p = _plane(i * 10, (i + 1) * 10)
        return p.with_poles(p.poles + [0, 10 * j, 0])

    src = _file("network.step", *(panel(i, j) for i, j in np.ndindex(4, 3)))
    grid = np.empty((4, 3), int)
    for k, face in enumerate(X.Model.read(src).faces):
        x, y, _ = X._signature(face)
        grid[int(x // 10), int(y // 10)] = k
    result = X.edit(src, "match-all", faces=grid.tolist(), continuity="C3", c3_widths="auto")
    assert result["ok"] and result["file"]["joinCheck"]["found"] == 17
    joins = result["gate"]["touched"]
    assert len(joins) == len({tuple(sorted((r["face"], r["neighbour"]))) for r in joins}) == 17


def test_readback_verifies_specific_pairs_even_when_the_total_edge_count_matches():
    plane = _plane(0, 10)
    patches = [plane.with_poles(plane.poles + [10*i, 0, 0]) for i in range(3)]
    after = classa.check(S.sew(patches), detail=True)
    first, second = [set(e["faces"]) for e in after["edges"]]
    middle, = first & second
    left, = first - second
    right, = second - first
    assert X._check_grid_joins(after, [left, middle, right], [[0], [1], [2]])["pass"]
    assert not X._check_grid_joins(after, [middle, left, right], [[0], [1], [2]])["pass"]


def test_c3_cli_rejects_a_fold_before_writing_and_accepts_scaled_spans():
    src = _file("widths.step", _plane(-100, 0), _plane(0, 5))
    out = os.path.join(TMP, "widths-out.step")
    first = int(_poles(src, 0)[0, 0, 0] > -50)
    args = ["surface-edit", "match-all", src, "--faces", f"{first};{1-first}",
            "--continuity", "C3", "--class", "A+", "--out", out]
    code, result = _cli(*args)
    assert code == 2 and "reverses or collapses" in result["error"] and not os.path.exists(out)
    for spans in ("auto", "[[100,5],[1]]"):
        code, result = _cli(*args, "--c3-widths", spans)
        assert code == 0 and result["ok"] and result["gate"]["after"]["pass"], result
        assert result["edit"]["moved"]["max"] < 1e-10


def test_match_all_grid_and_a_turned_grid_is_refused():
    a, b = _plane(-10, 0), _plane(0, 10, 2.0)
    src = _file("grid.step", a, b)
    m = X.Model.read(src)
    fa = next(k for k, f in enumerate(m.faces) if X.to_surface(f)[0].poles[:, :, 0].mean() < 0)
    fb = 1 - fa
    out = os.path.join(TMP, "grid-out.step")
    r = X.edit(src, "match-all", out=out, faces=[[fa], [fb]], continuity="G1")
    assert r["ok"] and r["edit"]["after"]["worst"]["G1"] < 1e-6 and r["file"]["valid"]
    # the same two faces the wrong way round: u1 of the second would have to meet u0 of the first
    try:
        X.edit(src, "match-all", out=out, faces=[[fb], [fa]])
    except ValueError as exc:
        assert "match-all needs" in str(exc)
    else:
        raise AssertionError("a grid whose parametrisations are turned should be refused")


def test_the_mcp_tool_is_the_same_edit():
    from loadpath import mcp_server
    src = _kink_file()
    r = mcp_server.edit_surface("match", src, os.path.join(TMP, "mcp.step"), face=1, edge=X.Model.read(src).edges[0][0])
    assert r["ok"] and r["edit"]["after"]["G1"] < 1e-6
    assert mcp_server.edit_surface("info", src)["editable"] == 2
    try:
        import asyncio
        server = mcp_server.build_server()
    except ImportError:
        return                                                       # no mcp extra here: the function above is the tool's body
    res = asyncio.run(server.call_tool("loadpath_edit_surface", {"op": "info", "path": src, "list_faces": True}))
    got = json.loads(res.content[0].text)
    assert got["editable"] == 2 and len(got["list"]) == 2
    res = asyncio.run(server.call_tool("loadpath_edit_surface", {"op": "fair", "path": src, "face": 1}))
    assert json.loads(res.content[0].text)["ok"] is False and "max_move" in json.loads(res.content[0].text)["error"]


def test_panel_gaps_resolve_flush_overlap_and_face_orientation():
    # The second face runs backwards and has a different station spacing.
    a = _plane(-10, 0)
    b = S.Surface(_plane(3, 13).poles[::-1] * [1, 1.2, 1] + [0, -1, 4])
    src = _file("offset.step", a, b)
    code, report = _cli("surface-check", src, "--panel-gaps", "6", "1.7", "--detail")
    assert code == 0 and report["pass"] and report["counts"]["graded"] == 0
    pair, = report["panelGaps"]["pairs"]
    assert pair["faces"] == [0, 1] and pair["overlapMm"] == 0 and abs(pair["lengthMm"] - 10) < 1e-9
    assert len(pair["stations"]) == pair["samples"]
    for row in pair["stations"]:
        np.testing.assert_allclose([row[k] for k in ("gapMm", "absFlushMm", "separationMm", "normalDeg")],
                                   [3, 4, 5, 0], atol=1e-9)
    from loadpath import mcp_server
    tool = mcp_server.check_surface(src, panel_gaps=[6, 1.7])
    assert tool["panelGaps"]["pairs"][0]["gapMm"] == pair["gapMm"]
    code, rep = _cli("surface-check", src, "--panel-gaps", "4.9", "1")
    assert code == 0 and rep["panelGaps"]["pairs"] == []
    code, rep = _cli("surface-check", src, "--panel-gaps", "6", "0")
    assert code == 2 and "pitch" in rep["error"]
    b = S.Surface(_plane(-1, 9).poles + [0, 0, 1]).face()
    b.Reverse()
    src = _file("overlap.step", a, b)
    pair, = classa.check_file(src, panel_gaps=(2, 1))["panelGaps"]["pairs"]
    assert abs(pair["gapMm"]["median"] + 1) < 1e-9 and abs(pair["overlapMm"] - 10) < 1e-9
    assert "stations" not in pair


def test_panel_gaps_bisect_the_normals_in_the_section():
    angle = np.deg2rad(12)
    b = S.Surface(_plane(3, 13, 12).poles + [0, 0, 4 - 3 * np.tan(angle)])
    src = _file("angled-section.step", _plane(-10, 0), b)
    row, = classa.check_file(src, panel_gaps=(6, 1))["panelGaps"]["pairs"]
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    np.testing.assert_allclose([row[k]["median"] for k in ("gapMm", "absFlushMm", "normalDeg")],
                               [3*c + 4*s, 4*c - 3*s, 12], atol=1e-8)


def test_panel_gaps_skip_sewn_seams_stacked_and_diagonal_corners():
    code, rep = _cli("surface-check", _kink_file(), "--panel-gaps", "2", "1")
    assert code == 1 and rep["counts"]["graded"] == 1 and not rep["panelGaps"]["pairs"]
    a = _plane(0, 10)
    for offset in ([0, 0, 1], [11, 11, 0]):
        src = _file("no-facing.step", a, S.Surface(a.poles + offset))
        assert not classa.check_file(src, panel_gaps=(2, 1))["panelGaps"]["pairs"]


def test_panel_gap_round_hole_uses_trim_intersections():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Ax2, gp_Circ, gp_Pnt, gp_Dir

    def circle(radius, height):
        axis = gp_Ax2(gp_Pnt(0, 0, height), gp_Dir(0, 0, 1))
        return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(axis, radius)).Edge()).Wire()

    disk = BRepBuilderAPI_MakeFace(circle(10, 0), True).Face()
    ring = BRepBuilderAPI_MakeFace(circle(27, 4), True)
    hole = circle(13, 4)
    hole.Reverse()
    ring.Add(hole)
    src = _file("inset.step", disk, ring.Face())
    for pitch in (6, 1):
        row, = classa.check_file(src, panel_gaps=(6, pitch))["panelGaps"]["pairs"]
        assert row["samples"] == math.ceil(20 * np.pi / pitch)
        for key, value in [("gapMm", 3), ("absFlushMm", 4), ("separationMm", 5)]:
            np.testing.assert_allclose(list(row[key].values()), value, atol=1e-8)
        assert abs(row["lengthMm"] - 20 * np.pi) < 1e-8


def test_snap_a_crowned_cap_keeps_g2_both_ends_of_the_rational_shoulders():
    from OCP.Geom import Geom_Plane
    from loadpath.primitivecap import snap_planar_cap

    # Four quarter turns around a crowned top, mirrored below the equator.
    faces = []
    for sign in (1, -1):
        for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            for r, z in (([0, 3, 6, 10], [1.15, 1.15, 1.05, 1.10]), ([10, 12, 14, 14], [1.10, 1.24, 1., 0])):
                profile = S.Curve(np.array([np.multiply(r, x), np.multiply(r, y), np.multiply(z, sign)]).T)
                faces.append(S.revolve(profile, angle=np.pi/2).face())
    src, out = (os.path.join(TMP, name) for name in ("crown.step", "flat.step"))
    with X._quiet():
        S.write_step(S.sew_solid(faces), src, full_precision=True)
    m = X.Model.read(src)
    seed = next(i for i, f in enumerate(m.faces) if X._signature(f)[2] > 0 and np.linalg.norm(X._signature(f)) < 10)
    points = [[0, 0, 1], [10, 0, 1], [0, 10, 1], [-10, 0, 1]]
    # The cap fits a 0.16 mm band, but G2 would move shoulder poles further.
    with np.testing.assert_raises_regex(X.NotEditable, "rim rows"):
        snap_planar_cap(src, out, seed=seed, samples=points, tolerance=.16)
    assert not os.path.exists(out)
    r = snap_planar_cap(src, out, seed=seed, samples=points, tolerance=.5)
    back = X.Model.read(out)
    assert back.solids == 1 and not back.open and len(back.faces) == 13
    assert isinstance(X._bspline_of(back.face(r["planeFace"]))[0], Geom_Plane)
    assert len(r["removedFaces"]) == len(r["shoulders"]) == 4
    assert .16 < r["shoulderPoleMove"] <= .5 and r["readbackError"] < 1e-9
    assert all(b["after"]["cvEnergy"] < b["before"]["cvEnergy"] for b in r["shoulders"])
    touched = {s["newFace"] for s in r["shoulders"]}
    joins = [e for e in classa.edge_metrics(back.shape, samples=47)[0] if touched.intersection(e["faces"])]
    assert len(joins) == 12
    assert all(e["G0"] < 1e-9 and e["G1"] < 1e-7 and e["G2"] < 1e-9 for e in joins)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    for fn in TESTS:
        fn()
        print("PASS", fn.__name__)
    print("all stepedit tests passed")
