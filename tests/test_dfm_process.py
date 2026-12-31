# ci-group: step
"""Machining, moulding and sheet rules (dfm_process): for every rule one closed-form solid that breaks it and one
that does not. The real parts are graded in loadpath/evals/truth."""
import math

import numpy as np
import pytest

pytest.importorskip("OCP")
bd = pytest.importorskip("build123d")

from loadpath import dfm_process as dfm  # noqa: E402

UP = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def box(x, y, z, at=(0, 0, 0)):
    return bd.Pos(*at) * bd.Box(x, y, z, align=UP)


def rod(r, h, at=(0, 0, 0)):
    return bd.Pos(*at) * bd.Cylinder(r, h, align=UP)


def rules(solid, process, severity=None, **kw):
    r = dfm.check(solid, process, **kw)
    assert set(r["counts"]) <= set(r["checked"])
    return {f["rule"] for f in r["findings"] if severity in (None, f["severity"])}


def one(solid, process, rule, **kw):
    """The findings of one rule, as (severity, value)."""
    return [(f["severity"], f["value"]) for f in dfm.check(solid, process, **kw)["findings"] if f["rule"] == rule]


def test_every_figure_has_a_dated_source():
    for process, table in dfm.LIMITS.items():
        for rule, (what, hard, soft, source) in table.items():
            assert what and dfm.SOURCES[source]["accessed"], (process, rule)
            if hard is not None or soft is not None:
                assert dfm.SOURCES[source]["url"].startswith("https://"), (process, rule)


# ---- machining

def pocket(r, depth=12.0, w=40.0):
    """A block with an open pocket whose four upright corners have radius r."""
    cut = box(w, w, depth, (0, 0, 20 - depth))
    if r:
        cut = bd.fillet(cut.edges().filter_by(bd.Axis.Z), r)
    return box(60, 60, 20) - cut


def test_a_plain_milled_block_is_clean():
    r = dfm.check(pocket(6.0) - rod(4, 8, (25, 25, 12)), "machining")
    assert r["findings"] == [] and r["makeable"]
    assert len(r["setups"]) >= 1


def test_corner_radius_against_depth():
    assert one(pocket(4.0), "machining", "corner-radius") == []            # exactly a third
    got = one(pocket(2.0), "machining", "corner-radius")
    assert len(got) == 4 and {s for s, _ in got} == {"advice"} and got[0][1] == pytest.approx(6.0, rel=1e-3)
    assert {s for s, _ in one(pocket(0.15), "machining", "corner-radius")} == {"limit"}


def test_sharp_corner_only_where_no_flat_cutter_reaches():
    assert len(one(pocket(0), "machining", "sharp-corner")) == 4           # four uprights; the floor's edges are fine
    assert one(box(60, 60, 20) - box(60, 20, 8, (0, 0, 12)), "machining", "sharp-corner") == []   # open slot
    # a dovetail's edge leans over its floor
    tail = bd.extrude(bd.Plane.XZ * bd.Polygon((-6, 12), (6, 12), (10, 4), (-10, 4), align=None), 60, both=True)
    assert "sharp-corner" in rules(box(60, 60, 12) - tail, "machining")


def test_undercut():
    hidden = rod(4, 20) - box(0.1, 0.1, 0.1, (50, 0, 0))
    hollow = box(30, 30, 30) - box(10, 10, 10, (0, 0, 10))
    assert "undercut" not in rules(box(30, 30, 30) - hidden, "machining")
    r = dfm.check(hollow, "machining")
    assert not r["makeable"]
    assert sum(f["value"] for f in r["findings"] if f["rule"] == "undercut") == pytest.approx(600, rel=0.01)


def test_cavity_depth_against_width():
    slot = lambda w, h: box(120, 60, 60) - box(140, w, h, (0, 0, 60 - h))
    assert one(slot(5, 20), "machining", "cavity-depth") == []
    assert one(slot(5, 30), "machining", "cavity-depth") == [("advice", pytest.approx(6.0, rel=1e-3))]
    assert one(slot(1, 45), "machining", "cavity-depth") == [("limit", pytest.approx(45.0, rel=1e-3))]


def test_bores():
    block = box(30, 30, 50)
    assert rules(block - rod(3, 24, (0, 0, 26)), "machining") == set()
    assert one(block - rod(2.5, 50), "machining", "hole-depth") == [("advice", pytest.approx(10.0, rel=1e-3))]
    assert one(block - rod(0.6, 50), "machining", "hole-depth") == [("limit", pytest.approx(41.667, rel=1e-3))]
    thin = box(30, 30, 3)
    assert one(thin - rod(1.0, 3), "machining", "hole-diameter") == [("advice", pytest.approx(2.0))]
    assert one(thin - rod(0.4, 3), "machining", "hole-diameter") == [("limit", pytest.approx(0.8))]


def test_machined_walls_by_material():
    fin = lambda t: box(30, 30, 10) + box(30, t, 8, (0, 0, 10))
    assert one(fin(1.0), "machining", "wall-metal", material="6061-t6") == []
    assert one(fin(0.6), "machining", "wall-metal") == [("advice", pytest.approx(0.6, abs=1e-3))]
    assert one(fin(0.4), "machining", "wall-metal") == [("limit", pytest.approx(0.4, abs=1e-3))]
    assert one(fin(1.2), "machining", "wall-plastic", material="abs") == [("advice", pytest.approx(1.2, abs=1e-3))]


# ---- moulding

def tray(draft=1.5, wall=2.0, h=10.0, rib=None):
    """An open tray, both sides of its walls leaning out by `draft` (so a wall is wall * (1 + tan draft) across at
    the floor); `rib` (mm) stands one across the floor."""
    def cup(w, z, tall):
        top = w + 2 * tall * math.tan(math.radians(draft))
        return bd.loft([bd.Plane.XY.offset(z) * bd.Rectangle(w, w), bd.Plane.XY.offset(z + tall) * bd.Rectangle(top, top)])
    s = cup(40, 0, h) - cup(40 - 2 * wall, wall, h - wall)
    if rib:
        lean = 5 * math.tan(math.radians(draft))
        s += bd.extrude(bd.Plane.XZ * bd.Polygon((-rib / 2 - lean / 2, wall), (rib / 2 + lean / 2, wall),
                                                 (rib / 2 - lean / 2, wall + 5), (-rib / 2 + lean / 2, wall + 5),
                                                 align=None), 10, both=True)
    return s


def test_a_drafted_tray_is_clean_and_its_pull_is_found():
    r = dfm.check(tray(), "moulding", material="abs")
    assert r["findings"] == [] and abs(r["pull"][2]) == 1.0


def test_draft_grades_and_texture():
    z = {"pull": (0, 0, 1)}
    assert {s for s, _ in one(tray(0.0), "moulding", "draft", **z)} == {"limit"}
    got = one(tray(0.7), "moulding", "draft", **z)
    assert len(got) == 8 and all(s == "advice" and v == pytest.approx(0.7, abs=1e-3) for s, v in got)
    assert one(tray(1.5), "moulding", "draft", **z) == []
    assert {s for s, _ in one(tray(1.5), "moulding", "draft", finish="pm-t1", **z)} == {"limit"}
    assert one(tray(3.2), "moulding", "draft", finish="pm-t1", **z) == []


def test_deep_walls_want_more_draft():
    deep = one(tray(1.5, h=50), "moulding", "draft-per-depth", pull=(0, 0, 1))
    assert len(deep) == 8 and deep[0] == ("advice", pytest.approx(1.5, abs=1e-3))
    assert one(tray(2.1, h=50), "moulding", "draft-per-depth", pull=(0, 0, 1)) == []


def test_undercut_and_the_side_action_that_frees_it():
    z = {"pull": (0, 0, 1)}
    window = tray(h=20) - box(60, 6, 6, (0, 0, 8))                       # through both walls: a slide reaches it
    assert {s for s, _ in one(window, "moulding", "undercut", **z)} == {"advice"}
    sealed = box(20, 20, 20) - box(8, 8, 8, (0, 0, 6))
    assert "undercut" in rules(sealed, "moulding", "limit", **z)
    assert one(tray(), "moulding", "undercut", **z) == []


def test_resin_walls():
    assert one(tray(wall=2.0), "moulding", "wall", material="abs") == []
    assert {s for s, _ in one(tray(wall=0.8), "moulding", "wall", material="abs")} == {"advice"}
    assert max(v for _, v in one(tray(wall=5.0, h=20), "moulding", "wall", material="abs")) == pytest.approx(5.13, abs=0.01)
    assert "wall" in dfm.check(tray(), "moulding")["notChecked"]           # no resin, no figure


def test_ribs_and_bosses_against_the_wall():
    z = {"pull": (0, 0, 1)}
    assert one(tray(rib=1.0), "moulding", "rib", **z) == []
    got = one(tray(rib=2.0), "moulding", "rib", **z)
    assert got == [("advice", pytest.approx(1.0, rel=0.05))]
    plate = box(40, 40, 2)
    assert one(plate + (rod(4, 10) - rod(3, 10, (0, 0, 2))), "moulding", "rib", **z) == []        # 1 mm on 2
    assert [s for s, _ in one(plate + rod(2, 10), "moulding", "rib", **z)] == ["advice"]           # solid, 4 mm on 2


# ---- sheet

def angle(t=1.0, r=1.0, flange=15.0, width=40.0, holes=(), outline=None):
    """An L of sheet: base 30 mm along x from the bend, flange standing `flange` tall outside the bend's mould line.
    `holes`: (distance from the bend's edge, y, radius) in the base."""
    o = r + t
    poly = lambda *q: bd.Plane.XZ * bd.Polygon(*q, align=None)
    corner = box(o, width, o, (o / 2, 0, 0)) & (bd.Pos(o, 0, o) * bd.Rot(90, 0, 0) * bd.Cylinder(o, width))
    if r:
        corner -= bd.Pos(o, 0, o) * bd.Rot(90, 0, 0) * bd.Cylinder(r, width)
    p = bd.extrude(poly((o, 0), (30, 0), (30, t), (o, t)), width / 2, both=True) + corner
    p += bd.extrude(poly((0, o), (t, o), (t, flange), (0, flange)), width / 2, both=True)
    for x, y, rad in holes:
        p -= rod(rad, 3 * t, (o + x, y, -t))
    return p - outline if outline else p


def test_a_plain_bracket_is_clean():
    r = dfm.check(angle(holes=[(12, 0, 2)]), "sheet", material="5052-h32")
    assert r["findings"] == [] and r["thickness"] == 1.0
    assert [b["radius"] for b in r["bends"]] == [1.0]


def test_not_a_sheet():
    assert rules(angle() + box(10, 10, 6, (15, 0, 0)), "sheet") == {"not-sheet"}
    assert "not-sheet" not in rules(angle(), "sheet")


def test_thickness_range():
    assert one(box(80, 80, 8), "sheet", "thickness") == [("limit", pytest.approx(8.0))]
    assert one(box(80, 80, 3), "sheet", "thickness") == []


def test_bend_radii():
    assert one(angle(r=0.2), "sheet", "bend-radius") == [("limit", pytest.approx(0.2))]
    assert one(angle(r=0.5), "sheet", "bend-radius") == []
    assert "sharp-bend" in rules(angle(r=0), "sheet", "limit")
    assert "sharp-bend" not in rules(angle(r=1), "sheet")


def test_bend_cracking_follows_the_alloy_and_gauge():
    t = 25.4 / 16                                                       # a row of the table: 6061-T6 wants 1 to 2 t
    s = lambda k: angle(t=t, r=k * t, flange=25)
    f = lambda k, m: one(s(k), "sheet", "bend-cracking", material=m)
    assert [q for q, _ in f(0.5, "6061-t6")] == ["limit"]
    assert f(1.5, "6061-t6") == [("advice", pytest.approx(1.5, rel=1e-3))]
    assert f(2.0, "6061-t6") == [] and f(0.5, "5052-h32") == []
    assert "bend-cracking" in dfm.check(s(1), "sheet", material="a36")["notChecked"]


def test_one_radius_for_all_bends():
    two = lambda r: angle(width=20) + bd.Pos(60, 0, 0) * bd.Rot(0, 0, 180) * angle(r=r, width=20)
    assert one(two(2.0), "sheet", "bend-radii") == [("advice", 2.0)]
    assert one(two(1.0), "sheet", "bend-radii") == []


def test_flange_length():
    assert one(angle(flange=3.5), "sheet", "flange") == [("limit", pytest.approx(3.5, rel=1e-3))]
    assert one(angle(flange=4.0), "sheet", "flange") == []


def test_holes():
    h = lambda *q, **k: angle(holes=[q], **k)
    assert one(h(12, 0, 0.4), "sheet", "hole-diameter") == [("limit", pytest.approx(0.8, rel=0.01))]
    assert one(h(12, 0, 0.5), "sheet", "hole-diameter") == []
    assert one(h(5, 0, 2), "sheet", "hole-bend") == [("advice", pytest.approx(3.0, rel=0.01))]
    assert one(h(6, 0, 2), "sheet", "hole-bend") == []
    assert one(h(12, 16, 2), "sheet", "hole-edge") == [("advice", pytest.approx(2.0, rel=0.01))]
    assert one(h(12, 14, 2), "sheet", "hole-edge") == []
    assert one(h(12, 16, 2, t=0.8), "sheet", "hole-edge") == []           # thin sheet may go closer


def test_notches_and_tabs():
    cut = lambda w: box(6, w, 5, (28, 0, -1))
    assert one(angle(outline=cut(0.6)), "sheet", "notch") == [("advice", pytest.approx(0.6, abs=0.05))]
    assert one(angle(outline=cut(1.5)), "sheet", "notch") == []
    leave = lambda w: box(6, 40, 5, (28, 0, -1)) - box(6, w, 5, (28, 0, -1))
    assert one(angle(outline=leave(2)), "sheet", "tab") == [("advice", pytest.approx(2.0, abs=0.05))]
    assert one(angle(outline=leave(4)), "sheet", "tab") == []


def test_what_it_refuses(tmp_path):
    with pytest.raises(ValueError, match="one of machining"):
        dfm.check(box(1, 1, 1), "printing")
    with pytest.raises(ValueError, match="not a mesh"):
        dfm.check(tmp_path / "a.stl", "machining")


def test_turned_part_reads_the_same(tmp_path):
    """Nothing here may lean on the axes: the same part tilted, through a STEP file and the command line."""
    tilt = bd.Rot(20, 35, 50) * pocket(2.0)
    bd.export_step(tilt, str(tmp_path / "p.step"))
    assert one(tmp_path / "p.step", "machining", "corner-radius") == one(pocket(2.0), "machining", "corner-radius")
    assert rules(tmp_path / "p.step", "machining") == {"corner-radius"}
    assert dfm.main([str(tmp_path / "p.step"), "--process", "machining"]) == 0
    assert np.isclose(np.linalg.norm(dfm.check(tilt, "machining")["setups"][0]), 1, atol=1e-3)


# ---- real parts, when their files are in the cache (python -m loadpath.evals.truth.fetch ID)

def real(source):
    import os

    from loadpath.evals.truth import fetch
    path = fetch.path_of(next(s for s in fetch.load_manifest()["sources"] if s["id"] == source))
    if not os.path.exists(path):
        pytest.skip(f"python -m loadpath.evals.truth.fetch {source}")
    return path


@pytest.mark.parametrize("source", ["nist-ctc-01", "nist-ftc-08", "ubo-pod-aluminium-case"])
def test_real_machined_parts_can_be_reached(source):
    r = dfm.check(real(source), "machining", material="6061-t6")
    assert r["makeable"] and len(r["setups"]) <= 4 and "undercut" not in r["counts"]
    if source.startswith("ubo"):
        # its four screw bores run the whole height: 2.3 mm by 40.2
        assert [f["value"] for f in r["findings"] if f["rule"] == "hole-depth"] == [pytest.approx(17.48, abs=0.01)] * 4


def test_real_drafted_housing_and_an_undrafted_cover():
    s = dfm._Solid(real("passport-rear-housing"))
    r = dfm._moulding(s, "polycarbonate", None, "smooth")
    pull = np.array(r["pull"])
    assert abs(pull[2]) == 1.0
    slope = {f.index: math.degrees(math.asin(min(1, abs(f.N[0] @ pull)))) for f in s.faces
             if len(f.P) and f.kind == "plane"}
    three = {i for i, a in slope.items() if abs(a - 3) < 0.01}
    assert sum(s.faces[i].area for i in three) > 2000                    # mm2, more than its undrafted planes
    assert not three & {i for f in r["findings"] if f["rule"].startswith("draft") for i in f["faces"]}
    cover = dfm.check(real("ubo-pod-bottom-cover"), "moulding", material="abs")
    assert cover["counts"]["draft"]["limit"] > 100 and not cover["makeable"]


def test_real_sheet_parts_measure_the_thickness_their_maker_lists():
    from loadpath.step import read_step
    from loadpath.stepparts import solids_of
    solids = solids_of(read_step(real("sheet-metal-pc-case")))
    # the mounts and gussets of its sheet-parts-bom.csv, 1 and 3 mm steel (the perforated panels take 10 to 20 s each)
    for i, t, bends in ((5, 1.0, 2), (6, 1.0, 2), (7, 1.0, 1), (13, 3.0, 0), (14, 1.0, 1), (16, 3.0, 1), (17, 3.0, 1)):
        r = dfm.check(solids[i], "sheet")
        assert r["thickness"] == t and len(r["bends"]) == bends, i
        assert "not-sheet" not in r["counts"]
        assert r["makeable"] == (i != 13)                                 # M03: 2.5 mm holes in 3 mm plate


def test_a_point_just_inside_its_own_facet_is_not_trapped():
    """An exact point of a small fillet can lie inside the facets drawn over it (a moulded bell crank read 0.46 mm2 of
    undercut that way); one with real material over it stays trapped."""
    solid = dfm._Solid(bd.Box(10, 10, 10))
    up = np.array([0.0, 0.0, 1.0])
    flat = np.array([[1.0, 2.0, 5.0], [1.0, 2.0, 1.0]]), np.array([up, up])
    P = flat[0] - 8 * solid.tol * up
    assert solid.sees(P, flat[1], up).tolist() == [False, False]
    assert solid.sees(P, flat[1], up, flat).tolist() == [True, False]
