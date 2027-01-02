# ci-group: seats
"""loadpath.interiorstandard on boxes whose skin, lump, channel, closure and plate deflection are known."""
import math

import numpy as np
import pytest

from test_interior import box, m, m3d, row, tm, tray

from loadpath.interior import _Reading, grade
from loadpath import interiorstandard as std

trimesh = pytest.importorskip("trimesh")


def product(shell, comps, **more):
    return {"exterior": tm(box((60, 40, 20), (0, 0, 0))),
            "parts": [{"id": "shell", "shape": tm(shell), "process": "sls", "material": "pa12"}], "components": comps, **more}


def shell(t):
    return box((60, 40, 20), (0, 0, 0)) - box((60 - 2 * t, 40 - 2 * t, 20 - 2 * t), (t, t, t))


BLOCK = {"id": "block", "shape": tm(box((10, 10, 6), (5, 5, 7))), "mass": 0.002}


def test_plastic_is_read_as_a_skin_over_the_outside():
    area = 2 * (60 * 40 + 60 * 20 + 40 * 20)
    for t, verdict in ((1.5, "pass"), (3.0, "fail")):
        r = std.spread(_Reading(product(shell(t), [BLOCK]), None))[0]
        assert r["value"] == pytest.approx((48000 - (60 - 2 * t) * (40 - 2 * t) * (20 - 2 * t)) / area, abs=1e-3)
        assert r["verdict"] == verdict


def test_a_product_is_held_to_the_wall_it_is_drawn_with():
    # the smartwatch: 1.2 mm walls, and a back that came out a solid slab
    said = lambda t: std.spread(_Reading(product(shell(t), [BLOCK], wall=1.0), None))[0]         # noqa: E731
    assert said(1.2)["verdict"] == "pass" and said(2.0)["verdict"] == "fail"
    assert said(2.0)["limit"]["max"] == pytest.approx(1 + 1.8 / 2.6, abs=1e-3)


def test_the_plain_shell_sized_for_the_same_loads_is_read_where_one_was_written():
    p = product(shell(1.5), [BLOCK])
    v = abs(p["parts"][0]["shape"].volume)
    for base, verdict in (({"ok": True, "volume": 1.1 * v}, "pass"), ({"ok": True, "volume": 0.9 * v}, "fail"),
                          ({"ok": True, "volume": (1 - 1e-7) * v}, "pass"),
                          ({"ok": False, "volume": v}, "info")):
        p["parts"][0]["baseline"] = base
        assert std.spread(_Reading(p, None))[-1]["verdict"] == verdict


def test_a_heavy_half_fails_beside_a_light_one():
    low, high = box((60, 40, 10), (0, 0, 0)), shell(1.2) - box((60, 40, 10), (0, 0, 0))
    p = product(low, [BLOCK])
    p["parts"].append({"id": "lid", "shape": tm(high), "process": "sls", "material": "pa12"})
    rows = {r["subject"]: r["verdict"] for r in std.spread(_Reading(p, None))}
    assert rows == {"all of it": "fail", "shell": "fail", "lid": "pass"}


def test_a_solid_lump_fails_and_the_same_seat_on_hollow_ribs_passes():
    hollow, solid = grade(tray()), grade(tray(solid=True))
    assert m(hollow, "lumps")["verdict"] == "pass"
    r = row(solid, "lumps", "lid")
    assert r["verdict"] == "fail" and r["ball"] == pytest.approx(13.4, abs=0.6)


def test_a_part_with_a_crumb_beside_it_fails_and_is_still_graded():
    p = product(shell(1.5), [BLOCK])
    whole = _Reading(p, None)
    p["parts"][0]["shape"] = trimesh.util.concatenate([p["parts"][0]["shape"], tm(box((1, 1, 1), (40, 20, 9)))])
    r = _Reading(p, None)
    q = std.pieces(r)["rows"][0]
    assert std.pieces(whole)["verdict"] == "pass" and q["verdict"] == "fail" and q["value"] == 2
    assert q["at"] == [40.5, 20.5, 9.5] and r.parts[0].mesh.volume == pytest.approx(whole.parts[0].mesh.volume)


def test_a_moulded_lump_is_held_to_its_wall():
    p = product(shell(2) + box((8, 8, 6), (30, 10, 1)), [BLOCK])
    p["parts"][0].update(process="moulding", material="abs")
    r = std.lumps(_Reading(p, None))["rows"][0]
    assert r["verdict"] == "fail" and r["limit"]["max"] == pytest.approx(2.5, abs=0.01)
    p["parts"][0]["shape"] = tm(shell(2))
    # where two walls meet at a square corner the ball is 2 sqrt 2 / (1 + sqrt 2) of the wall, three a little more
    assert std.lumps(_Reading(p, None))["rows"][0]["value"] == pytest.approx(2.54, abs=0.3)
    assert std.lumps(_Reading(p, None))["rows"][0]["verdict"] == "warn"


@pytest.mark.parametrize("slot, ok", [(0.0, False), (1.0, False), (4.0, True)])
def test_a_wire_needs_a_way_through_as_wide_as_itself(slot, ok):
    wall = shell(2) + box((2, 40, 20), (29, 0, 0))
    if slot:
        wall -= box((4, slot, slot), (28, 20, 8))
    far = {"id": "cell", "shape": tm(box((10, 10, 6), (42, 5, 7))), "mass": 0.004}
    p = product(wall, [BLOCK, far], wires=[{"id": "lead", "from": "cell", "to": "block", "diameter": 2.0}])
    r = std.wiring(_Reading(p, None))["rows"][0]
    assert r["verdict"] == ("pass" if ok else "fail")
    assert (r["value"] == 0) == (slot == 0)


def test_a_cell_nobody_wired_still_gets_its_leads():
    far = {"id": "lipo", "shape": tm(box((10, 10, 6), (42, 5, 7))), "mass": 0.004}
    r = std.wiring(_Reading(product(shell(2), [BLOCK, far]), None))["rows"][0]
    assert r["subject"] == "lipo leads" and "assumed" in r and r["verdict"] == "pass"


@pytest.mark.parametrize("held, verdict, why", [("snap", "pass", "lid"), ("glue", "fail", "lid"), ({"by": "snap", "stuck": True}, "fail", "breaking")])
def test_a_cell_behind_a_lid_that_stays_shut_cannot_be_changed(held, verdict, why):
    p = tray(held=held)
    p["components"][0]["kind"] = "pouch-cell"
    r = std.service(_Reading(p, None))["rows"][0]
    assert r["verdict"] == verdict and why in r["why"]


def _pushed(gap, wall=1.0, press=None):
    """A box 1 mm thick on top with a block standing `gap` under it, on the floor."""
    s = box((60, 40, 20), (0, 0, 0)) - box((56, 36, 18 - wall), (2, 2, 2))
    b = {"id": "block", "shape": tm(box((20, 20, 18 - wall - gap), (20, 10, 2))), "mass": 0.002}
    r = _Reading(product(s, [b], press=press or []), None)
    return next(x for x in std.press(r, {g: r.travel(g) for g in r.groups})["rows"] if x["subject"] == "+z face")


def test_a_push_bends_the_wall_as_a_clamped_plate_and_must_not_squeeze_a_part():
    from loadpath.materials import MATERIALS
    e, nu = MATERIALS["pa12"].E, MATERIALS["pa12"].nu
    w = 10 * 18.0 ** 2 * 12 * (1 - nu ** 2) / (16 * math.pi * e)
    r = _pushed(3.0)
    assert r["value"] == pytest.approx(w, rel=0.06) and r["verdict"] == "pass"
    assert _pushed(0.5 * w)["verdict"] == "fail"
    hard = _pushed(3.0, press=[{"face": "+z", "force": 200}])
    assert hard["value"] == pytest.approx(20 * w, rel=0.06) and hard["verdict"] == "fail"


def test_a_shared_case_may_not_fail_more_than_it_did():
    from loadpath.evals.run import interior_checks
    got = {"ok": False, "fails": {"holding": 2, "lumps": 1}}
    ok = lambda base: all(v <= lim for _, v, _, lim in interior_checks(got, base))      # noqa: E731
    assert ok({"holding": 2, "lumps": 1, "openings": 1}) and not ok({"holding": 2}) and not ok({"holding": 1, "lumps": 1})
    assert interior_checks(got, None) == [] and interior_checks({"error": "x"}, None)[0][1] is False


def test_an_enclosure_that_fails_inside_says_so_first_thing():
    from loadpath.enclosure import _headline
    out = {"parts": {"whole": {"ok": True}}, "retention": {"ok": True},
           "interior": {"ok": False, "summary": "16 of 26 readings pass"}}
    ok, said = _headline(out)
    assert not ok and "INTERIOR FAILS" in said and "16 of 26" in said
    out["interior"]["ok"] = True
    assert _headline(out)[0]
    # a half whose load met nothing drawn is delivered as the optimizer's near-solid block: never done, and it says why
    out["parts"]["base"] = {"ok": True, "notRibs": "sized: load in case 'snap-pull' touches no surface node of the part"}
    ok, said = _headline(out)
    assert not ok and "snap-pull" in said


@pytest.mark.parametrize("skin, build, verdict", [(0.5, "+z", "pass"), (0.5, "-z", "fail"), (0.3, "+z", "fail")])
def test_a_filament_skin_thinner_than_a_wall_forms_only_flat_on_the_bed(skin, build, verdict):
    from loadpath.interior import _walls
    p = product(box((60, 40, 3), (0, 0, 0)) - box((14, 14, 3), (20, 13, skin)), [BLOCK])
    p["parts"][0].update(process="fdm", material="petg", build=build)
    assert row({"measures": [_walls(_Reading(p, None))]}, "walls", "thinnest wall")["verdict"] == verdict


def test_support_under_a_shelf_no_tool_reaches_fails_and_an_open_one_passes():
    from loadpath.printcheck import check_print
    # a 20 mm deep shelf over a floor, walls all round but for a slot above; then the same with its near wall gone
    shut = box((60, 40, 20), (0, 0, 0)) - box((56, 36, 16), (2, 2, 2)) - box((16, 36, 4), (42, 2, 17))
    side = shut - box((44, 10, 16), (-2, -5, 2))
    v = [check_print(tm(q), (2, 1), hidden=True)["supportHidden"] for q in (shut, side)]
    assert v[0] > 1000 and v[1] < 1.0
    # a ledge low on the wall of an open tray: no line along an axis gets out from under it, one at a slant mostly does
    tray = box((40, 40, 20), (0, 0, 0)) - box((36, 36, 20), (2, 2, 2)) + box((8, 6, 2), (16, 1, 10))
    got = check_print(tm(tray), (2, 1), bridge_span=2.0, hidden=True)
    assert got["supportHidden"] < 0.25 * got["supportVolume"]        # (what is left is its back corner, past 45 degrees)


def test_the_support_row_takes_the_best_way_up_unless_build_says():
    from loadpath.interior import _making
    p = product(box((60, 40, 40), (0, 0, 0)) - box((56, 36, 36), (2, 2, 2)) - box((8, 8, 4), (26, 16, 37)), [BLOCK])
    p["parts"][0].update(process="fdm", material="petg")
    said = lambda: row({"measures": [_making(_Reading(p, None))]}, "making", "out of reach")["verdict"]      # noqa: E731
    assert said() == "fail"
    p["parts"][0]["shape"] = tm(box((60, 40, 20), (0, 0, 0)) - box((56, 36, 20), (2, 2, 2)))
    assert said() == "pass"


@pytest.mark.parametrize("lip, held, verdict", [(True, "snap", "pass"), (False, "snap", "fail"), (False, "screw", "pass")])
def test_halves_that_only_touch_do_not_locate_each_other(lip, held, verdict):
    low, high = shell(2) - box((60, 40, 10), (0, 0, 10)), shell(2) - box((60, 40, 10), (0, 0, 0))
    if lip:
        high += box((56, 36, 5), (2, 2, 7)) - box((53, 33, 5), (3.5, 3.5, 7)) - (box((60, 40, 3), (0, 0, 7)) - box((55.2, 35.2, 3), (2.4, 2.4, 7)))
    p = product(low, [BLOCK])
    p["parts"].append({"id": "lid", "shape": tm(high), "process": "sls", "material": "pa12", "held": held})
    r = std.seams(_Reading(p, None))["rows"][0]
    assert r["verdict"] == verdict and r["value"] == (5 if lip else 1)
    if lip:
        assert r["slides"]["+x"] == pytest.approx(0.4, abs=1e-3)


def test_a_lip_left_in_stubs_is_seen():
    """A watch's lip came in eight pieces, some 2 mm long, and no reading said so. Whole, it covers the seam in one."""
    wall = lambda z0, z1: box((60, 40, z1 - z0), (0, 0, z0)) - box((56, 36, z1 - z0), (2, 2, z0))  # noqa: E731
    ring = box((55.2, 35.2, 2.5), (2.4, 2.4, 9.5)) - box((52.8, 32.8, 2.5), (3.6, 3.6, 9.5)) + (wall(8, 10) - box((52.8, 32.8, 9), (3.6, 3.6, 5)))
    ring = ring + (box((55.2, 35.2, 1.5), (2.4, 2.4, 8.5)) - box((52.8, 32.8, 1.5), (3.6, 3.6, 8.5))) + box((60, 40, 1.5), (0, 0, 8.5)) - box((52.8, 32.8, 9), (3.6, 3.6, 5))
    low, high = shell(2) - box((60, 40, 10), (0, 0, 10)), shell(2) - box((60, 40, 10), (0, 0, 0))

    def row(cuts, lip=True, tooth=None, notch=None):
        p = product(low + (ring - cuts if cuts is not None else ring) + (tooth or m3d.Manifold()), [BLOCK])
        p["parts"].append({"id": "lid", "shape": tm(high - (notch or m3d.Manifold())), "process": "sls", "material": "pa12", "held": "snap"})
        return std.seams(_Reading({**p, **({"lip": {"height": 2.0, "width": 1.2}} if lip else {})}, None))["rows"][1]
    got = row(None)
    assert (got["verdict"], got["value"]) == ("pass", 1) and got["cover"] > 0.97
    two = box((8, 6, 9), (20, 0, 10)) + box((8, 6, 9), (30, 0, 10))
    got = row(two)
    assert (got["verdict"], got["value"]) == ("fail", 2) and min(q["length"] for q in got["pieces"]) < 2.5 and 0.8 < got["cover"] < 0.95
    assert row(two, lip=False)["verdict"] == "info"
    # a rib of the part, as wide as such a stub is long, that ends at the wall there is none
    got = row(two, tooth=box((1.2, 4, 1.2), (23.4, 2.4, 10)))
    assert got["verdict"] == "fail" and max(q["thick"] for q in got["pieces"]) > 2.5
    gap = box((10, 6, 9), (20, 0, 10))
    got = row(gap, tooth=box((1.2, 4, 1.2), (24.4, 2.4, 10)))
    assert (got["verdict"], got["value"]) == ("pass", 2) and min(q["length"] for q in got["pieces"]) < 2.5
    # caught by a hook it slides no way at all, and is read along the way it comes off all the same (a maker's watch was read sideways)
    got = row(None, tooth=box((4, 1.2, 0.8), (28, 1.4, 10.8)), notch=box((4.4, 0.9, 1.2), (27.8, 1.2, 10.6)))
    assert got["verdict"] == "pass" and got["cover"] > 0.97


def _wavy(amp, across=1.0):
    """A shell whose floor's inner face waves by +-amp mm, 14 mm from crest to crest."""
    import numpy as np
    n = 81
    x, y = np.meshgrid(np.linspace(1.5, 58.5, n), np.linspace(1.5, 38.5, n), indexing="ij")
    z = 2.0 + amp * np.sin(2 * np.pi * x / 14) * np.cos(2 * np.pi * y * across / 14)
    top = np.c_[x.ravel(), y.ravel(), z.ravel()]
    v = np.r_[top, top + [0, 0, 1] * (18.5 - top)]
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    f = np.r_[np.c_[a, c, b], np.c_[a, d, c], np.c_[a, b, c] + n * n, np.c_[a, c, d] + n * n]
    for e in (i[:, 0], i[-1], i[::-1, -1], i[0, ::-1]):
        f = np.r_[f, np.c_[e[:-1], e[1:], e[1:] + n * n], np.c_[e[:-1], e[1:] + n * n, e[:-1] + n * n]]
    void = trimesh.Trimesh(v, f, process=False)
    solid = tm(box((60, 40, 20), (0, 0, 0)))
    return trimesh.util.concatenate([solid, trimesh.Trimesh(void.vertices, void.faces[:, ::-1], process=False)])


@pytest.mark.parametrize("amp, across, verdict", [(0.0, 1, "pass"), (0.2, 1, "fail"), (0.02, 1, "pass")])
def test_a_lumpy_inner_face_fails_and_a_plain_one_passes(amp, across, verdict):
    p = {**product(shell(1.5), [BLOCK]), "parts": [{"id": "shell", "shape": _wavy(amp, across), "process": "sls", "material": "pa12"}]}
    assert std.smooth(_Reading(p, None))["rows"][0]["verdict"] == verdict


def test_an_inner_face_that_follows_a_round_outside_is_not_lumpy():
    ball = trimesh.creation.icosphere(subdivisions=5, radius=25.0)
    inside = trimesh.creation.icosphere(subdivisions=5, radius=23.5)
    wall = trimesh.util.concatenate([ball, trimesh.Trimesh(inside.vertices, inside.faces[:, ::-1], process=False)])
    p = {"exterior": ball, "parts": [{"id": "shell", "shape": wall, "process": "sls", "material": "pa12"}],
         "components": [{"id": "block", "shape": tm(box((8, 8, 8), (-4, -4, -4)))}]}
    r = std.smooth(_Reading(p, None))["rows"][0]
    assert r["verdict"] == "pass" and r["value"] < 3


@pytest.mark.parametrize("reach, z, verdict", [(12, 11.5, "fail"), (3, 11.5, "pass"), (12, 5.8, "pass")])
def test_a_shelf_fails_when_it_is_long_and_nothing_rests_on_it(reach, z, verdict):
    # BLOCK stands from z 7 to 13 beside the wall: a shelf 0.2 mm under it bears it, one off its far side does not
    s = shell(1.5) + (box((reach, 37, 1), (58.5 - reach, 1.5, z)) if z > 7 else box((14, 14, 1), (1.5, 1.5, z)))
    r = std.shelves(_Reading(product(s, [BLOCK]), None))["rows"][0]
    assert r["verdict"] == verdict
    if verdict == "fail":              # walls carry it on three sides, each for 3 mm
        assert r["value"] == pytest.approx(100 * (12 - 3) * (37 - 2 * 3) / abs(tm(s).volume), rel=0.1)


def test_a_vent_the_brief_drew_and_the_housing_closed_fails_slot_by_slot():
    slots = [box((2, 10, 4), (10 + 6 * i, 15, -1)) for i in range(5)]
    vent = {"id": "vent", "inward": "+z", "shape": tm(sum(slots[1:], slots[0]))}
    whole = product(shell(1.5) - sum(slots[1:], slots[0]), [BLOCK], openings=[vent])
    assert std.open_rows(_Reading(whole, None))[0]["verdict"] == "pass"
    r = std.open_rows(_Reading(product(shell(1.5) - sum(slots[2:], slots[1]), [BLOCK], openings=[vent]), None))[0]
    assert r["verdict"] == "fail" and "1 of 5 slots" in r["why"] and r["at"][0][0] == pytest.approx(11, abs=0.1)


def test_a_round_hole_where_a_square_one_was_drawn_is_not_the_opening():
    import numpy as np
    hole = tm(box((20, 20, 4), (20, 10, -1)))
    cyl = trimesh.creation.cylinder(radius=10, height=4, sections=96, transform=trimesh.transformations.translation_matrix((30, 20, 1)))
    from test_interior import m3d
    c = m3d.Manifold(m3d.Mesh(np.asarray(cyl.vertices, np.float32), np.asarray(cyl.faces, np.uint32)))
    r = std.open_rows(_Reading(product(shell(1.5) - c, [BLOCK], openings=[{"id": "eye", "inward": "+z", "shape": hole}]), None))[0]
    assert r["verdict"] == "fail" and 10 < r["value"] < 22          # 1 - pi / 4 = 21 %, less the edge the process may move


def test_what_makes_it_a_product_is_said_first_and_nothing_offsets_it():
    good, bad = grade(tray()), grade(tray(held=None))
    assert good["mustPass"] == {"ok": True, "measures": ["holding", "pieces", "seams", "assembly"], "fails": []}
    assert not bad["mustPass"]["ok"] and bad["mustPass"]["fails"][0]["measure"] == "assembly"
    assert bad["summary"].startswith("NOT A WORKING PRODUCT: lid does not go together or stay shut.")


def test_the_fillets_at_the_feet_of_drawn_ribs_are_not_lumps():
    # a flat 2 mm wall, 1.2 mm ribs every 8 mm, 0.5 mm fillets: it read 22 % while a patch could take in half a fillet
    import numpy as np
    sh = pytest.importorskip("shapely")
    ribs = sh.unary_union([sh.box(x - 0.6, 0, x + 0.6, 8) for x in np.arange(-24, 25, 8)])
    void = sh.box(-32, 2, 32, 30).difference(ribs).buffer(-0.5, quad_segs=12).buffer(0.5, quad_segs=12)
    part = trimesh.creation.extrude_polygon(sh.box(-34, 0, 34, 14).difference(void), 56)
    part.apply_translation([0, 0, -28])
    k = std._bends(part, trimesh.creation.box(bounds=[[-34, 0, -28], [34, 14, 28]]))[1]
    assert len(k) > 300 and 100 * ((k > std.BEND[0]) & (k < std.BEND[1])).mean() < 0.7 * std.LUMPY


def test_the_rounding_inside_a_sharp_edge_is_not_a_lump():
    """A plain square tray whose inner corners are rounded 0.6 mm read 10.5% lumpy, of the 15 allowed (#179)."""
    import numpy as np
    import manifold3d as m3d
    from loadpath.shapes import trimesh_from_manifold
    lo, hi, r = np.array([-28.8, -18.8, 1.2]), np.array([28.8, 18.8, 20.0]), 0.6
    ball = m3d.Manifold.sphere(r, 32)
    room = m3d.Manifold.batch_hull([ball.translate([x, y, z]) for x in (lo[0] + r, hi[0] - r)
                                    for y in (lo[1] + r, hi[1] - r) for z in (lo[2] + r, hi[2] - r)])
    tray = trimesh_from_manifold(m3d.Manifold.cube([60, 40, 7.6]).translate([-30, -20, 0]) - room)
    k = std._bends(tray, trimesh.creation.box(bounds=[[-30, -20, 0], [30, 20, 9]]))[1]
    assert len(k) > 300 and 100 * np.mean((k > std.BEND[0]) & (k < std.BEND[1])) < 1.0


@pytest.mark.parametrize("wave, lumpy", [(0.0, False), (0.3, True)])
def test_the_flats_of_a_meshed_round_wall_are_not_lumps(wave, lumpy):
    # a round 2 mm wall of 21 mm bore in 0.6 mm flats, each corner up to 0.03 mm out: 22 % while the flats counted
    # (a pendant's closing lip, #168); the same with 0.3 mm waves round it stays lumpy
    import numpy as np
    n, h = 112, 11
    a, z = 2 * np.pi * np.arange(n) / n, np.linspace(0, 6, h)
    q = 10.64 + np.random.default_rng(0).uniform(-0.03, 0.03, (n, h)) + wave * np.cos(6 * a)[:, None]
    v = np.c_[(q * np.cos(a)[:, None]).ravel(), (q * np.sin(a)[:, None]).ravel(), np.tile(z, n)]
    i, j = (g.ravel() for g in np.meshgrid(np.arange(n), np.arange(h - 1), indexing="ij"))
    c = lambda i, j: i % n * h + j                                               # noqa: E731
    inner = trimesh.Trimesh(v, np.r_[np.c_[c(i, j), c(i, j + 1), c(i + 1, j)],
                                     np.c_[c(i + 1, j), c(i, j + 1), c(i + 1, j + 1)]], process=False)
    side = trimesh.creation.cylinder(12.75, 6, sections=256)
    side = side.submesh([np.abs(side.face_normals[:, 2]) < 0.5], append=True)
    side.apply_translation([0, 0, 3])
    k = std._bends(trimesh.util.concatenate([side, inner]), trimesh.creation.cylinder(12.75, 30, sections=256))[1]
    share = 100 * ((k > std.BEND[0]) & (k < std.BEND[1])).mean()
    assert len(k) > 300 and (share > 2 * std.LUMPY if lumpy else share < 0.7 * std.LUMPY)


@pytest.mark.parametrize("wide, verdict", [(1.2, "fail"), (3.0, "pass")])
def test_a_thin_peg_that_a_knock_snaps_fails(wide, verdict):
    # 10 N at the tip of a 1.2 mm square peg 8 mm tall is 280 MPa from its flat side, and 3 mm square 18
    low = box((60, 40, 10), (0, 0, 0)) - box((56, 36, 8), (2, 2, 2)) + box((wide, wide, 7.8), (30, 20, 1.9))
    p = product(low, [BLOCK])
    p["parts"].append({"id": "lid", "shape": tm(box((60, 40, 2), (0, 0, 10))), "process": "sls", "material": "pa12"})
    got = {q["subject"]: q for q in std.posts(_Reading(p, None))["rows"]}
    assert got["shell"]["verdict"] == verdict and got["lid"]["verdict"] == "pass"
    t = min(std.standing(p["parts"][0]["shape"], 2, 1), key=lambda t: t["area"])
    assert t["bend"] == pytest.approx(6 * 2 ** 0.5 * 7.7 / wide ** 3, rel=0.05) and t["at"][:2] == pytest.approx([30 + wide / 2, 20 + wide / 2], abs=wide)


def test_a_case_shut_by_snaps_is_read_the_way_it_opens():
    # a Raspberry Pi case: its lip's bars, 20 x 0.8 mm and held at both ends, were read as pegs 20 mm tall, because the lid had
    # more room to go sideways (0.3 mm at the lip) than up (0.1 mm under the teeth)
    lip = box((56.4, 36.4, 5), (1.8, 1.8, 8)) - box((54.8, 34.8, 6), (2.6, 2.6, 7.5)) - box((20, 2, 2.2), (20, 1, 10))
    low = box((60, 40, 10), (0, 0, 0)) - box((56.2, 36.2, 9), (1.9, 1.9, 1.5)) + lip
    lid = box((60, 40, 6), (0, 0, 10)) - box((57, 37, 4.5), (1.5, 1.5, 9.9)) + box((3, 1.0, 1.9), (28.5, 1.4, 10.2))
    p = product(low, [BLOCK])
    p["parts"].append({"id": "lid", "shape": tm(lid), "process": "sls", "material": "pa12", "held": {"by": "snap", "gives": 1.0}})
    r = _Reading(p, None)
    from loadpath.waysin import _undercuts
    over = _undercuts(r, "lid", ["shell"])
    assert min(over, key=over.get) == "+z" and over["+z"] < 2.0
    got = {q["subject"]: q for q in std.posts(r)["rows"]}
    assert got["shell"]["verdict"] == "pass", got["shell"]


@pytest.mark.parametrize("gap, process, filled, verdict", [(0.6, "sls", False, "fail"), (1.5, "sls", False, "pass"),
                                                           (0.6, "fdm", False, "info"), (0.6, "sls", True, "pass")])
def test_two_ribs_too_close_to_clear_of_powder_fail(gap, process, filled, verdict):
    # two 1.2 mm ribs, 10 long and 5 tall (the 67 mm puck's stood 0.6 apart, #214)
    ribs = box((10, 1.2, 5), (30, 15, 1.5)) + box((10, 1.2, 5), (30, 16.2 + gap, 1.5))
    p = product(shell(1.5) + ribs, [BLOCK])
    p["parts"][0]["process"] = process
    if filled:
        p["components"].append({"id": "flex", "shape": tm(box((10, gap - 0.2, 5), (30, 16.3, 1.6)))})
    r = std.slots(_Reading(p, None))["rows"][0]
    assert r["verdict"] == verdict, r
    if verdict in ("fail", "info"):
        assert r["value"] == 1 and "0.6 mm wide" in r["why"] and r["at"][1] == pytest.approx(16.5, abs=0.1)


@pytest.mark.parametrize("gap, pairs", [(1.6, 1), (2.6, 0)])
def test_two_walls_side_by_side_where_one_would_do_are_seen(gap, pairs):
    # a puck's board and cell each had a stop 1.2 mm thick at its front, 1.6 apart: wide enough to clear, and one plate does for both
    low = box((60, 40, 10), (0, 0, 0)) - box((56, 36, 8.1), (2, 2, 2)) + box((1.2, 10, 6), (30, 15, 1.9)) + box((1.2, 10, 6), (31.2 + gap, 15, 1.9))
    got = [q for q in std.slots(_Reading(product(low, [BLOCK]), None))["rows"] if q["subject"] == "shell: pairs"]
    assert len(got) == pairs and all(q["verdict"] == "warn" and q["value"] == 1 for q in got), got


@pytest.mark.parametrize("foot, sharp", [(0.05, 1), (1.2, 0)])
def test_a_post_near_its_strength_wants_a_round_foot(foot, sharp):
    # 10 N at the tip of a 2.4 x 4 mm post 9 mm tall is 28 MPa: within what sls nylon takes, not with a square corner's peak on it
    import shapely.geometry as sg
    side = sg.Polygon([(-1.2, 0), (1.2, 0), (1.2, 9), (-1.2, 9)]).union(sg.box(-9, -1, 9, 0)).buffer(foot, quad_segs=16).buffer(-foot, quad_segs=16)
    post = trimesh.creation.extrude_polygon(side, 4.0)
    post.apply_transform([[1, 0, 0, 30], [0, 0, -1, 22], [0, 1, 0, 2], [0, 0, 0, 1]])
    from loadpath.shapes import manifold_from_trimesh
    low = box((60, 40, 14), (0, 0, 0)) - box((56, 36, 12.1), (2, 2, 2)) + manifold_from_trimesh(post)
    p = product(low, [BLOCK])
    p["parts"].append({"id": "lid", "shape": tm(box((60, 40, 2), (0, 0, 14))), "process": "sls", "material": "pa12"})
    rows = {q["subject"]: q for q in std.posts(_Reading(p, None))["rows"]}
    assert rows["shell"]["verdict"] == "pass" and ("shell: feet" in rows) == bool(sharp), rows


@pytest.mark.parametrize("gap, verdict", [(2.0, "pass"), (1.0, "fail")])
def test_the_blended_foot_of_a_wide_gap_is_no_slot(gap, verdict):
    # the 67 mm puck's ribs: 1.2 wide and 2.0 apart, their feet 0.9 to a side wide at the floor; 1.0 apart is one all the same
    import manifold3d as m3
    rib = [(0, 0), (1.2, 0), (1.2, 8), (0, 8)]
    foot = [(-0.45, 0), (1.65, 0), (1.65, 1.2), (1.2, 1.7), (0, 1.7), (-0.45, 1.2)]
    one = (m3.CrossSection([rib]) + m3.CrossSection([foot])).extrude(10).rotate((90, 0, 0))
    p = product(shell(1.5) + one.translate((30, 20, 1.4)) + one.translate((31.2 + gap, 20, 1.4)), [BLOCK])
    p["parts"][0]["process"] = "sls"
    assert std.slots(_Reading(p, None))["rows"][0]["verdict"] == verdict


@pytest.mark.parametrize("out, drop, verdict", [(4.0, 3.56, "pass"), (1.6, 1.6, "pass"), (0.7, 0.0, "fail"), (0.8, 3.0, "fail")])
def test_a_corner_under_a_sloped_rib_is_no_slot(out, drop, verdict):
    # ribs off a side wall: a hub's brace 42 degrees off level, a remote's post 45 behind the lip, both open below; straight down
    # 0.7 off the wall, and a wedge of 15 degrees, powder stays
    import manifold3d as m3
    rib = m3.CrossSection([[(0, 10), (0, 0), (out, -drop), (out, -7), (out + 3, -7), (out + 3, 10)]], m3.FillRule.NonZero).extrude(1.2 if verdict == "pass" else 10)
    p = product(shell(1.2) + (rib.rotate((90, 0, 0)).translate((1.2, 20, 11)) ^ box((60, 40, 20), (0, 0, 0))), [BLOCK])
    p["parts"][0]["process"] = "sls"
    assert std.slots(_Reading(p, None))["rows"][0]["verdict"] == verdict


def test_an_edge_round_the_corners_of_a_stepped_stop_is_no_saw():
    # the 1 mm wide stop of a pendant's board, as its edges run: down, along, up, across and out
    p = np.array([[7.12, -5.52, -1.68], [7.12, -5.52, -0.3], [8.48, -6.69, -0.3], [8.53, -6.74, 0.27], [8.16, -7.2, 0.28],
                  [8.61, -7.71, 0.81], [9.06, -7.65, 1.71], [8.86, -7.5, 1.77]])
    assert not std._runs(p)
    assert std._runs(np.array([[0.8 * x, 0.1 * x, 0.5 * (x % 2)] for x in range(8)]))


@pytest.mark.parametrize("tall, count", [(0.0, 0), (0.15, 0), (0.5, 1)])
def test_a_rib_with_a_saw_tooth_top_fails(tall, count):
    # teeth 0.8 mm long down one edge of a sloped top; below what a printed face can be out they do not count
    sh = pytest.importorskip("shapely")
    top = [(x * 0.8, 8 - 0.4 * x + (tall if x % 2 else 0.0)) for x in range(16)]
    rib = trimesh.creation.extrude_polygon(sh.Polygon([(0, 0)] + top + [(top[-1][0], 0)]), 0.6)
    got = std._teeth(rib)
    assert (len(got) >= count) if count else not got
    if count:
        assert got[0][0] >= 8 and got[0][1] > 8


@pytest.mark.parametrize("top, count", [("level", 0), ("straight", 0), ("hangs", 1)])
def test_a_rib_that_hangs_between_its_posts_fails(top, count):
    """A 40 mm rib on a 1.2 mm plate: level, down to the plate at 45 degrees either side, or hanging 3 mm like a cloth over three posts."""
    np, sh = pytest.importorskip("numpy"), pytest.importorskip("shapely")
    y = np.linspace(-20, 20, 81)
    z = {"level": np.full(81, 7.0), "straight": np.clip(21 - np.abs(y), 1.1, 7.0), "hangs": 7 - 3 * np.sin(np.pi * (y + 20) / 20) ** 2}[top]
    rib = trimesh.creation.extrude_polygon(sh.Polygon([(-20, 1), *zip(y, z), (20, 1)]), 1.2)
    rib.apply_transform([[0, 0, 1, -0.5], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    plate = trimesh.creation.box(bounds=[[-15, -25, 0], [15, 25, 1.2]])
    got = std._sags(trimesh.boolean.union([plate, rib]), trimesh.creation.box(bounds=[[-15, -25, 0], [15, 25, 30]]))
    assert bool(got) == bool(count)


def test_the_other_halfs_ledge_is_no_stub_of_the_lip():
    """A watch front's three ledges, 1 mm wide, run 1.2 mm past the seam behind the back's wall, where the back's lip was cut for them."""
    import manifold3d as m3d
    from types import SimpleNamespace as NS

    from loadpath.shapes import trimesh_from_manifold

    def box(x, y, z):
        return m3d.Manifold.cube((x[1] - x[0], y[1] - y[0], z[1] - z[0])).translate((x[0], y[0], z[0]))

    def ring(w, d, t, z):
        return box((-w, w), (-d, d), z) - box((t - w, w - t), (t - d, d - t), (z[0] - 1, z[1] + 1))
    gap = box((14, 30), (-3, 3), (0, 3))
    base = ring(20, 15, 1.5, (-8, 0)) + box((-20, 20), (-15, 15), (-8, -6.5)) + (ring(18.9, 13.9, 1.0, (-1, 1.5)) - gap)
    cover = ring(20, 15, 1.5, (0, 8)) + box((-20, 20), (-15, 15), (6.5, 8)) + box((17.2, 18.6), (-0.5, 0.5), (0, 4))
    ledge = box((17.2, 18.3), (-0.5, 0.5), (-1.2, 1)) + cover
    lip = {"height": 1.5, "width": 1.0}

    def verdict(a, b):
        got = std._along_the_seam(NS(p={"lip": lip}), NS(id="cover", mesh=trimesh_from_manifold(a)), NS(id="base", mesh=trimesh_from_manifold(b)))
        return got[0]["verdict"], got[0]["value"]
    assert verdict(ledge, base - box((17, 19), (-3, 3), (-2, 0.1))) == ("pass", 2)
    bit = box((17.9, 18.9), (-0.5, 0.5), (-2, 1.5))
    assert verdict(cover - bit, base + bit)[0] == "fail"                       # the lip's own, as short


def test_a_reading_not_taken_is_not_called_a_failure():
    from loadpath.interior import _verdict
    un, bad = {"measure": "assembly", "subject": None, "why": "not measured"}, {"measure": "pieces", "subject": "lid", "why": "two"}
    assert _verdict([]) == "" and _verdict([un]) == "NOT SHOWN TO WORK: not checked: assembly. "
    assert _verdict([bad, un]) == "NOT A WORKING PRODUCT: lid in loose pieces. Not checked: assembly. "


def test_a_blunt_crease_under_a_chamfer_is_not_a_bend():
    """A room sensor's back, 1 mm of wall under a 45 degree chamfer: the blunt inner crease read as a bend 1.5 mm either side of it."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold

    def prism(pts, y0, y1):
        q = m3d.CrossSection([pts]).extrude(y1 - y0).rotate([90, 0, 0])
        return q.translate([0, y1, 0])
    k, w, c = 1.0 * np.tan(np.pi / 8), 30.0, 8.0                        # the mitre of a 1 mm wall
    out = [(-w + c, 0), (w - c, 0), (w, c), (w, 20), (-w, 20), (-w, c)]
    bed = [(-w + c + k, 1), (w - c - k, 1), (w - 1, c + k), (w - 1, 19), (-w + 1, 19), (-w + 1, c + k)]
    blunt = []                                                          # each of the four creases cut by 0.06 mm, over 0.6
    for i, p in enumerate(bed):
        if i in (3, 4):
            blunt.append(p)
            continue
        for q in (bed[i - 1], bed[(i + 1) % 6]):
            d = np.subtract(q, p)
            blunt.append(tuple(np.add(p, 0.3 * d / np.linalg.norm(d))))
    ext = prism(out, 0, 40)
    part = ext - prism(blunt, 1, 39)
    p = {"exterior": trimesh_from_manifold(ext), "parts": [{"id": "back", "shape": trimesh_from_manifold(part), "process": "sls", "material": "pa12"}],
         "components": [{"id": "block", "shape": tm(box((8, 8, 8), (-4, 16, 5)))}]}
    r = std.smooth(_Reading(p, None))["rows"][0]
    assert r["verdict"] == "pass" and r["value"] < 3, r


@pytest.mark.parametrize("peg, verdict", [(1.2, "fail"), (3.0, "pass")])
def test_a_snap_arm_is_named_and_does_not_excuse_the_thin_peg_beside_it(monkeypatch, peg, verdict):
    # a puck's cover: the four thin pieces its warning counted were its snap arms, and a peg that thin would only have warned too
    low = box((60, 40, 10), (0, 0, 0)) - box((56, 36, 8), (2, 2, 2)) + box((peg, peg, 7.8), (30, 20, 1.9)) + box((5, 1.2, 7.8), (10, 10, 1.9))
    p = product(low, [BLOCK])
    p["parts"].append({"id": "lid", "shape": tm(box((60, 40, 2), (0, 0, 10))), "process": "sls", "material": "pa12", "held": {"by": "snap"}})
    monkeypatch.setattr(std, "snap_arms", lambda r: [np.array([12.5, 10.0, 9.5])])
    got = {q["subject"]: q for q in std.posts(_Reading(p, None))["rows"]}
    assert got["shell"]["verdict"] == verdict
    arm = got["shell: snap arms"]
    assert arm["verdict"] == "warn" and arm["why"].startswith("1 snap arm") and "N on the tip" in arm["why"]
