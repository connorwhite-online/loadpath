# ci-group: study
"""loadpath.featureshape on holes whose distance from the drawn outline is known in closed form."""
import math

import numpy as np
import pytest

m3d = pytest.importorskip("manifold3d")
pytest.importorskip("shapely")
trimesh = pytest.importorskip("trimesh")

from loadpath import featureshape as fs
from loadpath.shapes import trimesh_from_manifold as tm

R = 1.9                                                      # a USB-C port: 9.4 x 3.8 mm, ends round


def box(lo, hi):
    return m3d.Manifold.cube(tuple(np.subtract(hi, lo))).translate(tuple(lo))


def round_hole(r, n=96):
    return m3d.Manifold.cylinder(6, r, r, n).translate((0, 0, -2))


def slot(w=9.4, h=3.8, z0=-2.0, z1=4.0):
    c = m3d.Manifold.cylinder(z1 - z0, h / 2, h / 2, 96).translate((0, 0, z0))
    return m3d.Manifold.hull(c.translate((w / 2 - h / 2, 0, 0)) + c.translate((h / 2 - w / 2, 0, 0)))


OUT = box((-12, -12, 0), (12, 12, 10))
CASE = OUT - box((-10.5, -10.5, 1.5), (10.5, 10.5, 8.5))     # 1.5 mm walls; the way in is +z
PORT, SQUARE = slot(), box((-4.7, -R, -2), (4.7, R, 4))


def opened(part, drawn=PORT, exterior=OUT, acc=0.3, **more):
    parts = part if isinstance(part, dict) else {"case": part}
    return fs.openings(parts, [{"id": "usb", "shape": tm(drawn), "inward": "+z", **more}], tm(exterior) if exterior else None, acc)[0]


def test_the_limit_is_tight_enough_for_a_square_and_a_hexagon_whatever_the_process():
    assert fs.limit(0.3, R) == pytest.approx(0.06) and fs.limit(0.05, R) == fs.limit(None, R) == 0.05
    for acc in (0.05, 0.3, 1.8):                              # a mill, nylon, and TPU's published +-1.8 mm
        assert fs.limit(acc, R) < R * (math.sqrt(2) - 1) / 5
        assert all(fs.limit(acc, r) < r * (1 - math.cos(math.pi / 6)) for r in (0.5, 1.0, 1.5, 4.0, 20.0))


def test_a_hole_cut_as_drawn_passes_and_a_square_one_is_out_at_its_corners():
    good = opened(CASE - PORT)
    assert good["ok"] and good["worst"] < 0.002 and good["sections"] >= 7
    for ext in (OUT, None):                                   # with and without the outside to hold it against
        bad = opened(CASE - SQUARE, exterior=ext)
        assert not bad["ok"] and bad["kind"] == "beyond" and bad["into"] < 0.002
        assert bad["worst"] == pytest.approx(R * (math.sqrt(2) - 1), abs=0.005)
        assert np.abs(bad["at"][:2]) == pytest.approx([4.7, R], abs=0.02) and 0.25 < bad["share"] < 0.45


def test_a_round_end_where_a_square_was_drawn_is_out_too():
    r = opened(CASE - PORT, drawn=SQUARE)
    assert not r["ok"] and r["kind"] == "into" and r["worst"] == pytest.approx(R * (1 - 1 / math.sqrt(2)), abs=0.005)


@pytest.mark.parametrize("r", [1.0, 1.5])
def test_a_hexagon_is_no_bore_and_the_facets_of_a_mesh_are(r):
    six, fine = (opened(CASE - round_hole(r, n), drawn=round_hole(r)) for n in (6, 24))
    assert not six["ok"] and six["worst"] == pytest.approx(r * (1 - math.cos(math.pi / 6)), abs=0.005)
    assert fine["ok"] and fine["worst"] == pytest.approx(r * (1 - math.cos(math.pi / 24)), abs=0.003)


def test_a_rib_behind_the_wall_that_half_closes_a_port_fails():
    r = opened((CASE - PORT) + box((0, -5, 1.5), (8, 5, 5)), depth=1.0)
    assert not r["ok"] and r["kind"] == "into" and r["share"] == pytest.approx(0.5, abs=0.02) and r["depth"] > 1.2
    shallow = opened((CASE - PORT) + box((-8, -3, 1.5), (8, -R + 0.3, 5)), depth=1.0)
    assert not shallow["ok"] and shallow["worst"] == pytest.approx(0.3, abs=0.005)
    assert opened(CASE)["share"] == pytest.approx(1.0) and opened(CASE)["worst"] == pytest.approx(R, abs=0.01)


def test_a_mouth_the_designer_flared_is_as_drawn_and_a_torn_one_is_not():
    flare = m3d.Manifold.hull(slot(10.6, 5.0, -0.01, 0.0) + slot(9.4, 3.8, 0.59, 0.6))
    drawn, given = OUT - flare - slot(z1=1.0), box((-7, -4, -1), (7, 4, 0.9))         # the brief gives a box round the port
    whole = opened(CASE - flare - PORT, drawn=given, exterior=drawn, depth=1.0)
    assert whole["ok"] and whole["drawn"] and whole["worst"] < 0.002
    sharp = opened(CASE - PORT, drawn=given, exterior=drawn, depth=1.0)               # the flare not made
    assert not sharp["ok"] and sharp["kind"] == "into" and 0.4 < sharp["worst"] < 0.6
    torn = opened(CASE - PORT - box((3, -1, -1), (5.5, 1, 0.5)))
    assert not torn["ok"] and torn["worst"] == pytest.approx(math.hypot(5.5 - 2.8, 1) - R, abs=0.01) and torn["at"][2] < 0.5


def test_what_is_behind_a_good_edge_in_the_seam_or_a_button_in_the_hole_is_no_fault():
    whole = CASE - PORT
    assert opened(whole - box((-7, -4, 0.8), (7, 4, 3)))["ok"]                         # a pocket for the socket
    halves = {"base": whole ^ box((-15, 0.1, -9), (15, 15, 15)), "cover": whole ^ box((-15, -15, -9), (15, -0.1, 15))}
    assert opened(halves)["ok"]                                                        # 0.2 mm of joint across it
    assert not opened(halves | {"cover": halves["cover"].translate((0, -0.5, 0))})["ok"]
    cap = slot(9.0, 3.4, -1, 2) + slot(12, 6, 2, 3)
    r = opened({"case": whole, "cap": cap})
    assert r["ok"] and r["stands"] == ["cap"]


def test_a_milled_corner_has_its_cutters_radius():
    c = m3d.Manifold.batch_boolean([m3d.Manifold.cylinder(6, 1, 1, 128).translate((x, y, -2)) for x in (-3.7, 3.7) for y in (-0.9, 0.9)],
                                   m3d.OpType.Add).hull()                             # the square slot with corners of 1 mm
    got = [fs.read({"p": CASE - c}, SQUARE, OUT - SQUARE, [0, 0, 1], 0.05, cutter=r) for r in (0.0, 1.0)]
    assert not got[0]["ok"] and got[0]["worst"] == pytest.approx(1 - 1 / math.sqrt(2), abs=0.005) and got[1]["ok"]


def test_what_the_study_draws_in_its_opening_may_stand_there_and_nothing_else():
    lip = box((-8, -3, 1.5), (8, -1.0, 3))
    for drawn, ok in ((lip, True), (None, False)):
        r = fs.openings({"case": (CASE - PORT) + lip}, [{"id": "usb", "shape": tm(PORT), "inward": "+z", "depth": 1.0}], tm(OUT), 0.3, fittings=drawn)
        assert r[0]["ok"] is ok


def test_a_vent_that_runs_over_an_edge_passes_where_it_ends_as_drawn():
    """In by the floor and 3 mm up the side wall: what lies behind its mouth past the floor is the cavity, not a lost wall."""
    vent = box((2, -1, -2), (14, 1, 1.6)) + box((10.4, -1, -2), (14, 1, 3))
    right = CASE - vent
    assert opened(right, drawn=vent, depth=1.7)["ok"]
    blocked = opened(right + box((4, -0.3, 0), (6, 0.3, 1.5)), drawn=vent, depth=1.7)
    assert not blocked["ok"] and blocked["into"] > 0.25


def test_each_slot_of_a_row_is_read():
    row = [slot(8, 1.6).translate((0, y, 0)) for y in (-6, -2, 2, 6)]
    cut = lambda q: CASE - m3d.Manifold.batch_boolean(q, m3d.OpType.Add)              # noqa: E731
    drawn = m3d.Manifold.batch_boolean(row, m3d.OpType.Add)
    assert opened(cut(row), drawn=drawn)["ok"]
    r = opened(cut([*row[:3], box((-4, 5.2, -2), (4, 6.8, 4))]), drawn=drawn)
    assert not r["ok"] and r["bodies"] == 4 and len(r["lost"]) == 1 and r["lost"][0][1] > 5
    slat = opened(cut(row) - box((-3, -5.2, -1), (3, -2.8, 3)), drawn=drawn)           # a slat between two broken out
    assert not slat["ok"] and len(slat["lost"]) == 2


def test_a_square_opening_before_a_round_ended_socket_is_said():
    shell, body = tm(slot(8.94, 3.2, 1.0, 8.0)), tm(box((-4.47, -1.6, 1), (4.47, 1.6, 8)))
    up, d = box((-5, -2.13, -2), (5, 2.13, 4)), np.array([0, 0, 1.0])
    off = 0.53 * (math.sqrt(2) - 1) + 1.6 * (math.sqrt(2) - 1)
    assert fs.round_part(shell, up, d) == pytest.approx(off, abs=0.02)
    assert fs.round_part(body, up, d, "usb-c") == pytest.approx(off, abs=0.02)        # a box standing for the socket
    assert fs.round_part(body, up, d) is None and fs.round_part(shell, slot(10, 4.26), d) is None


def test_the_interior_report_names_the_shape_and_the_square_port():
    from loadpath.interior import _Reading
    from loadpath.interiorstandard import shape_rows
    said = {}
    for name, hole in (("round", PORT), ("square", SQUARE)):
        for drawn in ("round", "square"):
            r = _Reading({"exterior": tm(OUT), "parts": [{"id": "case", "shape": tm(CASE - hole), "process": "sls", "material": "pa12"}],
                          "components": [{"id": "usbc", "shape": tm(slot(8.94, 3.2, 0.2, 7.5)), "alignTo": {"opening": "usb"}}],
                          "openings": [{"id": "usb", "inward": "+z", "shape": tm(PORT if drawn == "round" else SQUARE)}]}, None)
            said[name, drawn] = {q["subject"]: q["verdict"] for q in shape_rows(r)}
    assert said["round", "round"] == {"usb: shape": "pass"} and said["square", "round"] == {"usb: shape": "fail"}
    # cut as drawn, and drawn square before a round-ended socket: the hole passes, the drawing does not
    assert said["square", "square"] == {"usb: shape": "pass", "usbc in usb: square opening": "fail"}


def test_a_ledge_behind_the_part_that_fills_an_opening_is_not_in_it():
    """A watch's board sits on ledges under its display, in the window both came in by: 3.4 mm of the window was called shut."""
    from loadpath.interior import _Reading
    from loadpath.interiorstandard import shape_rows
    window, glass = box((-8, -8, -1), (8, 8, 1.2)), box((-7.9, -7.9, 0), (7.9, 7.9, 0.6))

    def verdict(z, *parts):
        case = CASE - window - box((-8, -8, 1), (8, 8, 2)) + box((-8, -2, z), (-4, 2, z + 0.4))
        r = _Reading({"exterior": tm(OUT), "parts": [{"id": "case", "shape": tm(case), "process": "sls", "material": "pa12"}],
                      "components": [{"id": f"c{i}", "shape": tm(q)} for i, q in enumerate(parts)],
                      "openings": [{"id": "window", "inward": "+z", "depth": 1.5, "shape": tm(window)}]}, None)
        return shape_rows(r)[0]["verdict"]
    small = box((-4, -7.9, 0), (4, 7.9, 0.6))
    assert verdict(0.9, glass) == "pass" and verdict(0.9, small) == "fail"
    assert verdict(0.1, glass) == "fail"


def test_a_port_drawn_by_shapes_is_kept_as_one_drawn_by_a_mesh_is():
    """An exterior given as a subtract of shapes: a box round its port used to be cut through the skin as the box."""
    from loadpath.sharp import exact_manifold
    from loadpath.spec import study_from_dict
    ends = [{"type": "cylinder", "p0": [x, 0, -1], "p1": [x, 0, 1], "r": R} for x in (-2.8, 2.8)]
    study = study_from_dict({
        "name": "p", "material": "pa12", "process": "sls", "goal": {"safetyFactor": 1.5},
        "designSpace": {"type": "subtract", "shapes": [{"type": "box", "min": [-12, -12, 0], "max": [12, 12, 10]}, *ends,
                                                        {"type": "box", "min": [-2.8, -R, -1], "max": [2.8, R, 1]}]},
        "skin": {"thickness": 1.5, "openings": [{"shape": {"type": "box", "min": [-6, -3, -1], "max": [6, 3, 1.2]}, "inward": "+z",
                                                 "depth": 1.0}]},
        "supports": [{"shape": {"type": "box", "min": [-13, -13, 9.5], "max": [13, 13, 11]}}],
        "loadCases": [{"name": "push", "loads": [{"region": "skin", "force": [0, 0, -10]}]}]})
    skin = exact_manifold(next(q for q in study.preserve if q.id == "skin").shape)
    got = fs.of_study(study, skin)[0]
    assert got["ok"] and got["drawn"] and got["worst"] < 0.005


def bracket(n, wide=0.0):
    """A boss whose bore is delivered with `n` sides (None: round), its corners `wide` mm outside the one the study draws (3.2 mm and what
    fits.py adds for the process): (drawn check, what it fails on, the bore's radius)."""
    from loadpath.drawncheck import drawn_check, drawn_failures
    from loadpath.sharp import segments_for
    from loadpath.spec import study_from_dict
    study = study_from_dict({
        "name": "b", "material": "pa12", "process": "sls", "goal": {"safetyFactor": 1.5},
        "designSpace": {"type": "box", "min": [-10, -10, 0], "max": [10, 10, 10]},
        "preserve": [{"id": "boss", "shape": {"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, 5], "r": 5}}],
        "keepOut": [{"id": "screw", "shape": {"type": "cylinder", "p0": [0, 0, -1], "p1": [0, 0, 11], "r": 1.6}}],
        "supports": [{"shape": {"type": "box", "min": [-10, -10, -1], "max": [10, 10, 0.5]}}],
        "loadCases": [{"name": "push", "loads": [{"region": "boss", "force": [0, 0, -10]}]}]})
    r = study.keep_out[0].shape.r
    bore = m3d.Manifold.cylinder(12, r + wide, r + wide, n or segments_for(r)).translate((0, 0, -1))
    rep = drawn_check(study, tm(m3d.Manifold.cylinder(5, 5.5, 5.5, 256) - bore))
    return rep, drawn_failures({"drawn": rep}), r


def test_verify_says_when_a_bore_came_out_as_a_hexagon():
    rep, said, r = bracket(None)
    assert rep["ok"] and not said and rep["features"][0]["worst"] < 0.004
    out = r / math.cos(math.pi / 6) - r                                               # its flats on the bore, its corners out
    rep, said, _r = bracket(6, out)
    assert all(g["ok"] for g in rep["regions"]) and not rep["ok"]                     # under 2 % of the boss: its volume passes
    assert rep["features"][0]["worst"] == pytest.approx(out, abs=0.005) and "'screw' did not keep its shape" in said[0]


# ---- an opening is no room to grow in (#283)
def _case(openings, **more):
    """A 24 x 16 x 12 mm case open to the search, 1.5 mm skin."""
    return {"name": "case", "material": "pa12", "process": "sls", "goal": {"safetyFactor": 1.5},
            "designSpace": {"type": "box", "min": [-12, -8, 0], "max": [12, 8, 12]},
            "skin": {"thickness": 1.5, "openings": openings},
            "supports": [{"shape": {"type": "box", "min": [-13, -9, -1], "max": [13, 9, 0.3]}}],
            "loadCases": [{"name": "press", "loads": [{"region": "skin", "force": [0, 0, -30]}]}],
            "structure": "search", "resolution": {"pitch": 1.0}, **more}


_PORT = {"type": "box", "min": [-5, -9, 4], "max": [5, -7, 8]}             # through the side, 0.5 mm short of the skin's inside


def _cells(d):
    from loadpath.domain import build_domain
    from loadpath.spec import study_from_dict
    st = study_from_dict(d)
    dom = build_domain(st, 1.0)
    at = dom.origin + (dom.mesh.elem_ijk + 0.5) * dom.pitch
    return st, dom, at


def test_the_search_may_not_grow_in_an_opening_as_deep_as_it_is_drawn():
    st, dom, at = _cells(_case([{"shape": _PORT, "inward": "+y", "depth": 2.0}]))
    across = (np.abs(at[:, 0]) < 5) & (np.abs(at[:, 2] - 6) < 2)
    assert not (across & (at[:, 1] < -5)).any() and (across & (at[:, 1] > -3)).any()
    room, behind = (k for k in st.keep_out if k.opening)
    assert room.id == "skin-opening-0" and room.opening == "cut" and not room.bore and not room.cuts
    # nothing in it and no part behind it: its air gets round a wall across the whole of it from area / perimeter on
    assert behind.opening == "air" and np.ptp(behind.shape.bounds(), axis=0) == pytest.approx([10, 40 / 28, 4])
    lo = _case([{"shape": _PORT, "inward": "+y", "depth": 2.0}], designSpace={"type": "box", "min": [-5.5, -8, 3], "max": [5.5, 8, 9]})
    from loadpath.spec import study_from_dict
    assert [k.opening for k in study_from_dict(lo).keep_out] == ["cut"]                # most of its side: that side is open


def test_the_room_behind_an_opening_runs_on_to_the_part_seen_through_it():
    opening = [{"shape": _PORT, "inward": "+y", "depth": 2.0}]

    def behind(lo, hi, **more):
        part = {"id": "part", "body": True, "bore": False, "shape": {"type": "box", "min": lo, "max": hi}, **more}
        return [(k.opening, np.round(np.ptp(k.shape.bounds(), axis=0)[1], 2)) for k in _cells(_case(opening, keepOut=[part]))[0].keep_out
                if k.opening not in ("", "cut")]
    assert behind([-4, 1, 3], [4, 4, 9]) == [("part", 6.0)]                                # a lamp 6 mm behind a window
    assert behind([-4, 1, 7], [4, 4, 9]) == [("air", 1.43)]                                # in sight, mostly not
    assert behind([-4, -7, 3], [4, 4, 9]) == []                                            # a socket in its port
    assert behind([-4, 1, 3], [4, 4, 9], insertFrom="-y") == []                            # a card that goes in by it
    shell = {"type": "subtract", "shapes": [{"type": "box", "min": [-4.5, -7, 4.2], "max": [4.5, 0, 7.8]},
                                            {"type": "box", "min": [-4, -7.5, 4.7], "max": [4, -1, 7.3]}]}
    assert behind([-4, 1, 3], [4, 4, 9], shape=shell) == []                                # a receptacle, hollow where its plug goes in


def test_what_the_study_draws_in_an_opening_stays_and_a_load_on_its_rim_has_material():
    lip = {"id": "lip", "shape": {"type": "box", "min": [-5, -8, 4], "max": [5, -5, 5]}}
    rim = {"type": "box", "min": [-7, -8.5, 2], "max": [7, -6, 10]}
    st, dom, at = _cells(_case([{"shape": _PORT, "inward": "+y", "depth": 2.0}], preserve=[lip], loadCases=[
        {"name": "plug", "loads": [{"shape": rim, "force": [0, 20, 0]}]}]))
    inside = (np.abs(at[:, 0]) < 5) & (at[:, 1] < -5) & (np.abs(at[:, 2] - 6) < 2)
    assert inside.any() and (at[inside, 2] < 5).all()                                      # the lip, and nothing on it
    f = dom.loads[0].reshape(-1, 3)
    assert f[:, 1].sum() == pytest.approx(20.0)
    assert (np.abs(dom.mesh.node_xyz[np.abs(f[:, 1]) > 0][:, 0]) <= 7.5).all()


def test_what_only_comes_off_the_skin_keeps_no_wall_from_standing_behind_it():
    bead = {"type": "box", "min": [-5, -8, 4], "max": [5, 0, 8]}
    _st, _dom, at = _cells(_case([{"shape": bead, "rim": True}]))
    across = (np.abs(at[:, 0]) < 5) & (np.abs(at[:, 2] - 6) < 2)
    assert not (across & (at[:, 1] < -7)).any() and (across & (at[:, 1] > -6)).sum() > 200


def test_a_half_has_the_room_of_the_openings_on_its_side():
    whole = {"type": "box", "min": [-12, -8, 0], "max": [12, 8, 12]}
    roof = {"type": "box", "min": [-3, -3, 11], "max": [3, 3, 13]}
    d = _case([{"shape": _PORT, "inward": "+y", "depth": 2.0}, {"shape": roof, "inward": "-z", "depth": 1.0}],
              designSpace={"type": "box", "min": [-12, -8, 0], "max": [12, 8, 6]})
    d["skin"]["of"] = whole
    st, _dom, at = _cells(d)
    assert [k.id for k in st.keep_out if k.opening == "cut"] == ["skin-opening-0"]
    assert not ((np.abs(at[:, 0]) < 5) & (at[:, 1] < -5) & (at[:, 2] > 4)).any()


def test_what_stands_close_behind_an_opening_is_read():
    """Its outline is exact with a wall right across it half a millimetre behind."""
    hole, way = box((-5, -2, 0), (5, 2, 2)), (0, 0, 1)
    wall, rib = box((-9, -9, 2.5), (9, 9, 4)), box((-0.6, -9, 2.5), (0.6, 9, 4))
    r = fs.behind(wall, hole, way)
    assert not r["ok"] and r["shut"] == pytest.approx(1.0) and r["off"] == pytest.approx(0.5, abs=0.05)
    assert r["short"] == pytest.approx(40 / 28 - 0.5, abs=0.06)
    assert fs.behind(rib, hole, way)["ok"] and not fs.behind(rib.translate((0, 0, -0.5)), hole, way)["ok"]    # 1.2 mm wide: 0.46 off
    assert fs.behind(wall.translate((0, 0, 1)), hole, way)["ok"]
    st = _cells(_case([{"shape": {"type": "box", "min": [-5, -9, 4], "max": [5, -7, 8]}, "inward": "+y", "depth": 2.0}]))[0]
    from loadpath.sharp import exact_manifold as exact
    skin = exact(st.preserve[0].shape)
    good, bad = (next(r for r in fs.of_study(st, p, skin) if r["id"] == "opening-0") for p in (skin, skin + box((-9, -4.5, 2), (9, -3, 10))))
    assert good["ok"] and bad["ok"] is False and bad["kind"] == "behind" and "behind it over 100%" in fs.said(bad)
    from loadpath.drawncheck import drawn_failures
    assert drawn_failures({"drawn": {"features": [good, bad]}})[0].startswith("'opening-0' is covered from behind: open as drawn, but")


def test_a_bead_taken_off_round_a_port_is_no_hole_of_its_own():
    """Its cutter reaches past the skin into the cavity, where a wall may stand, and a rib may stand in the bead's own place."""
    from loadpath.verify import keep_out_intrusion
    from loadpath.sharp import exact_manifold as exact
    bead = {"type": "box", "min": [-7, -8, 8], "max": [7, -3, 9.5]}
    st = _cells(_case([{"shape": _PORT, "inward": "+y", "depth": 2.0}, {"shape": bead, "rim": True}]))[0]
    skin = exact(st.preserve[0].shape)
    part = skin + box((-9, -5.5, 8.5), (9, -4, 10))                                    # grown, a millimetre behind the skin
    rows = fs.of_study(st, part, skin)
    assert [(r["id"], r["ok"]) for r in rows] == [("opening-0", True)]
    room = exact(next(k.shape for k in st.keep_out if k.id == "skin-opening-1"))
    assert (part ^ room).volume() == pytest.approx(0, abs=1e-6) and room.volume() == pytest.approx(14 * 1.5 * 1.5, rel=1e-3)
    # what the ribs leave in a bead's place, and a film along a port's edge, are no intrusion; a wall across the port fails its outline
    rib, film = box((-6, -8, 8), (-5, -3, 9.5)) - skin, box((-5, -8, 4), (5, -6.5, 4.01))
    assert keep_out_intrusion(st, rib + film) == 0 and fs.of_study(st, skin + rib + film, skin)[0]["ok"]
    across = box((-5, -7, 4), (5, -6.5, 8))
    assert keep_out_intrusion(st, across) == 0 and fs.of_study(st, skin + across, skin)[0]["ok"] is False


def _port_at(w=9.4, h=3.8, ext=((-20, -8, -6), (20, 12, 18)), drawn=(), **more):
    """(what the room behind a w x h slot through the wall at y = -8 is for, where it ends, Study): the slot is cut to y = -4."""
    from loadpath.spec import study_from_dict
    hole = {"type": "slot", "center": [0, -7.5, 6], "axis": "y", "long": "x", "size": [w, h], "length": 3}
    space = {"type": "box", "min": list(ext[0]), "max": list(ext[1])} if isinstance(ext, tuple) else ext
    st = study_from_dict(_case([{"shape": hole, "inward": "+y", "depth": 2.0, **more}], designSpace=space, preserve=list(drawn)))
    k = next((k for k in st.keep_out if k.id.endswith("-behind")), None)
    return k and k.opening, k and float(k.shape.bounds()[1][1]), st


def test_a_port_with_no_socket_behind_it_keeps_its_plugs_way_in_clear():
    """A USB-C plug's tip stands 6.65 mm out of its overmould, which stops at the wall."""
    from loadpath.tasks import _ports
    for more, read in (({}, "outline"), ({"connector": "USB-C"}, "named")):
        why, end, st = _port_at(**more)
        assert why == "plug" and end == pytest.approx(-8 + 6.65, abs=0.01)
        assert (st.ports[0]["connector"], st.ports[0]["from"]) == ("usb-c", read) and not _ports(st)[0] and "2.7 mm behind" in _ports(st)[1][0]
    far = 9.4 * 3.8 - (4 - math.pi) * 1.9 ** 2, 2 * 5.6 + math.pi * 3.8                    # area, edge: what air needs
    for more in ({"connector": "none"}, {"w": 12.0}):
        why, end, st = _port_at(**more)
        assert why == "air" and st.ports == []
    assert _port_at(connector="none")[1] == pytest.approx(-4 + far[0] / far[1], abs=0.01)
    # a plug whose reach no source here gives, or one that goes in overmould and all: said, not guessed
    for more in ({"connector": "hdmi-a"}, {"connector": "usb-c", "w": 12.8, "h": 7.0}):
        why, _end, st = _port_at(**more)
        assert why == "air" and "give its socket as a keepOut" in _ports(st)[0][0]


def test_an_overmould_that_stops_on_the_wall_beside_the_port_is_said():
    """A ridge 1 mm proud, 0.5 mm over the port's edge: under the overmould, which then stands 1 mm off the port."""
    from loadpath.tasks import _ports
    ridge = {"type": "union", "shapes": [{"type": "box", "min": [-20, -8, -6], "max": [20, 12, 18]}, {"type": "box", "min": [-20, -9, 8.4], "max": [20, -7, 12]}]}
    why, end, st = _port_at(ext=ridge)
    assert why == "plug" and end == pytest.approx(-9 + 6.65, abs=0.01) and st.ports[0]["stops"] == pytest.approx(1.0, abs=0.01)
    assert "1.00 mm farther out than its edge" in _ports(st)[0][0]


def test_grown_material_in_a_plugs_way_is_an_intrusion():
    from loadpath.verify import keep_out_intrusion
    st = _port_at()[2]
    wall = box((-9, -2.35, 2), (9, 0, 10))                                                 # 1.65 mm behind the cut: air gets round, a plug does not
    assert keep_out_intrusion(st, wall) == pytest.approx((9.4 * 3.8 - (4 - math.pi) * 1.9 ** 2) * 1.0, rel=0.01)
    assert keep_out_intrusion(_port_at(connector="none")[2], wall) == 0
    from loadpath.tasks import _ports
    mount = {"id": "mount", "shape": {"type": "box", "min": [-1, -2, 2], "max": [1, 2, 10]}}                 # drawn there: it stays, and is said
    assert "'mount' is drawn in its plug's way, 4.9 mm3" in _ports(_port_at(drawn=[mount])[2])[0][0]
