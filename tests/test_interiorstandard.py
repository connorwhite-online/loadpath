# ci-group: study
"""loadpath.interiorstandard on boxes whose skin, lump, channel, closure and plate deflection are known."""
import math

import pytest

from test_interior import box, m, row, tm, tray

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
    for base, verdict in (({"ok": True, "volume": 1.1 * v}, "pass"), ({"ok": True, "volume": 0.9 * v}, "warn"),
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


@pytest.mark.parametrize("held, verdict", [("snap", "pass"), ("glue", "fail")])
def test_a_cell_behind_a_glued_lid_cannot_be_changed(held, verdict):
    p = tray(held=held)
    p["components"][0]["kind"] = "pouch-cell"
    r = std.service(_Reading(p, None))["rows"][0]
    assert r["verdict"] == verdict and "lid" in r["why"]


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
