# ci-group: solvers
"""Fits, stops, ways in and turning joints on a mechanism whose every size is known: a shaft in a ball bearing in a milled
housing, a cover on two screws, and an arm pressed on the shaft that turns past a post."""
import math

import numpy as np
import pytest
import trimesh

from loadpath import mechfit

m3 = pytest.importorskip("manifold3d")


def cyl(r, z0, z1, x=0.0, y=0.0, n=128):
    return m3.Manifold.cylinder(z1 - z0, r, r, n).translate([x, y, z0])


def box(lo, hi):
    return m3.Manifold.cube([b - a for a, b in zip(lo, hi)]).translate(lo)


def mesh(k):
    r = k.to_mesh()
    return trimesh.Trimesh(np.asarray(r.vert_properties[:, :3], float), r.tri_verts)


SCREWS = ((16, 16), (-16, -16))


def mechanism(shaft_d=8.0, shoulder=5.5, cover=True, cover_hole=7.0, screw=8.0, arm_hub=6.0, post=22.0, post_at=60.0, lip=8.0, hole=7.95):
    """z up. Housing 0 to 16, bearing seat 9 to 16 with the lip under it, cover 16 to 19, arm hub down through it to the bearing."""
    housing = box([-20, -20, 0], [20, 20, 16]) - cyl(11, 9, 17) - cyl(lip, -1, 10)
    for x, y in SCREWS:
        housing = housing - cyl(1.25, 8, 17, x, y)
    t = math.radians(post_at)
    housing = housing + (box([-20, -20, 0], [20, 20, 2]) + box([-26, -2, 0], [26, 2, 2])) - cyl(lip, -1, 10)
    tall = cyl(2, 0, 26, post * math.cos(t), post * math.sin(t))
    parts = {"housing": housing + tall + _bridge(post, t), "bearing": cyl(11, 9, 16) - cyl(4, 8, 17),
             "shaft": cyl(shaft_d / 2, 4, 25) + cyl(shoulder, 4, 9), "arm": (cyl(arm_hub, 16, 25) + box([0, -4, 20], [19, 4, 25])) - cyl(hole / 2, 10, 30)}
    if cover:
        plate = box([-20, -20, 16], [20, 20, 19]) - cyl(cover_hole, 10, 20) - cyl(3, 0, 30, post * math.cos(t), post * math.sin(t))
        for n, (x, y) in enumerate(SCREWS):
            plate = plate - cyl(1.7, 10, 20, x, y)
            parts[f"screw-{n}"] = cyl(1.5, 19 - screw, 19, x, y) + cyl(2.75, 19, 22, x, y)
        parts["cover"] = plate
    kinds = {"bearing": {"kind": "bearing"}, "shaft": {"process": "milled", "tolerance": [-0.024, -0.012]}, **{f"screw-{n}": {"kind": "screw"} for n in range(2)}}
    fits = [{"inner": "bearing", "outer": "housing", "class": "slip", "play": [-0.02, 0.05]}, {"inner": "shaft", "outer": "bearing"},
            {"inner": "shaft", "outer": "arm", "play": [-0.06, -0.001]}]
    if cover:
        fits += [{"inner": f"screw-{n}", "outer": "housing", "class": "thread"} for n in range(2)]
        fits += [{"inner": f"screw-{n}", "outer": "cover"} for n in range(2)]
    return {"parts": [{"id": i, "shape": mesh(k), **kinds.get(i, {"process": "milled"}), **({"ground": True} if i == "housing" else {})}
                      for i, k in parts.items()], "fits": fits,
            "moves": [{"part": "arm", "with": ["shaft"], "about": "+z", "at": [0, 0, 0], "range": [-45, 45]}]}


def _bridge(post, t):
    return m3.Manifold.cube([post, 4, 2]).translate([0, -2, 0]).rotate([0, 0, math.degrees(t)]) - cyl(8, -1, 10)


def rows(r, verdict, **want):
    return [q for q in r["rows"] if q["verdict"] == verdict and all(q.get(k) == v for k, v in want.items())]


def test_round_faces_are_read_back_from_facets_in_any_pose():
    """A stepped shaft with a cross hole, tilted: diameters, lengths, inside or out, against the numbers it was cut to."""
    k = cyl(4, 0, 20) + cyl(6, 0, 5) - cyl(1.5, -10, 10).rotate([90, 0, 0]).translate([0, 0, 13])
    got = mechfit.cylinders(mesh(k.rotate([37, 0, 0]).rotate([0, 21, 0]).translate([5, -3, 2])))
    sizes = sorted((c.shaft, round(c.d, 1), round(sum(b - a for a, b in c.spans), 1)) for c in got)
    assert [q[:2] for q in sizes] == [(False, 3.0), (True, 8.0), (True, 12.0)]
    assert [q[2] for q in sizes][2] == pytest.approx(5.0, abs=0.05) and sizes[1][2] == pytest.approx(15.0, abs=0.1)
    assert all(abs(c.d - d) < 0.01 for c, (_, d, _) in zip(sorted(got, key=lambda c: (c.shaft, c.d)), sizes))


@pytest.mark.parametrize("cls,d,hole,shaft", [("H7/g6", 8, (0, 15), (-14, -5)), ("H7/f7", 8, (0, 15), (-28, -13)), ("H7/k6", 8, (0, 15), (1, 10)),
                                              ("H7/p6", 8, (0, 15), (15, 24)), ("H7/g6", 25, (0, 21), (-20, -7))])
def test_iso_limits_are_the_published_ones(cls, d, hole, shaft):
    """ISO 286-2, in micrometres: the formulas are within 1 of its rounded tables."""
    f = mechfit.iso_fit(cls, d)
    assert all(abs(1000 * x - y) <= 1.0 for x, y in zip((*f["hole"], *f["shaft"]), (*hole, *shaft)))


@pytest.mark.parametrize("lo,hi", [(-45, 30), (-170, 35), (20, 60)])
def test_least_gap_while_turning(lo, hi):
    """A block whose flat side stands 4 mm off its axis swings toward a 2 mm post at radius 17, 60 degrees round: R sin(rest) - 6."""
    arm, post = box([0, -4, 0], [19, 4, 5]), cyl(2, -5, 10, 17 * math.cos(math.radians(60)), 17 * math.sin(math.radians(60)), 256)
    g = mechfit.least_gap(arm, post, (0, 0, 1), (0, 0, 0), lo, hi, reach=5.0)
    want = max(0.0, 17 * math.sin(math.radians(60 - hi)) - 6)
    assert g["gap"] == pytest.approx(want, abs=0.06) and g["floor"] <= g["gap"] + 1e-9


def test_a_sound_mechanism_passes_and_every_part_is_answered():
    r = mechfit.grade(mechanism())
    assert r["fit"]["verdict"] == "pass" and not r["fit"]["needs"], rows(r, "fail") + rows(r, "unmeasured")
    at = {i: n for n, step in enumerate(r["order"]) for i in step}
    assert at["shaft"] < at["cover"] < at["screw-0"] and at["bearing"] < at["cover"]


@pytest.mark.parametrize("fault,ask,part,question", [
    ({"shaft_d": 8.05}, [], "shaft", "linesUp"),
    ({"cover": False}, ["held"], "bearing", "held"),
    ({"shoulder": 4.0}, ["held"], "shaft", "held"),
    ({"screw": 13.0}, ["seats"], "screw-0", "seats"),
    ({"screw": 3.2}, [], "screw-0", "closes"),
    ({"post": 17.0, "post_at": 60}, ["moves"], "arm", "seats"),
])
def test_a_fault_is_caught_where_it_is(fault, ask, part, question):
    r = mechfit.grade(mechanism(**fault), ask=["linesUp", *ask])
    assert r["fit"]["parts"][part][question] == "fail"


def test_what_the_arm_turns_free_of():
    """Contact with the post at R sin(rest) = 6: 47 - 20.67 degrees."""
    why = rows(mechfit.grade(mechanism(post=17.0, post_at=47), ask=["moves"]), "fail", part="arm")[0]["why"]
    assert float(why.rsplit(" to ", 1)[1]) == pytest.approx(47 - math.degrees(math.asin(6 / 17)), abs=0.15)


def test_an_order_that_leaves_a_part_no_way_in():
    p = mechanism()
    p["assembly"] = ["housing", "shaft", "cover", "screw-0", "screw-1", "bearing", "arm"]
    r = mechfit.grade(p, ask=["in"])
    assert r["fit"]["parts"]["bearing"]["in"] == "fail"


def test_what_nobody_can_promise_is_undecided():
    """The same housing from a printer whose own error nobody has measured: the bearing's seat is not a pass."""
    p = mechanism()
    next(q for q in p["parts"] if q["id"] == "housing")["process"] = "fdm"
    r = mechfit.grade(p, ask=["linesUp"])
    assert r["fit"]["parts"]["bearing"]["linesUp"] == "undecided" and any("bearing" in n for n in r["fit"]["needs"])


def test_a_declared_hold_does_not_hold_the_neighbours():
    """The bearing's housing is said to be screwed down; the bearing it touches still has nothing over it."""
    p = mechanism(cover=False)
    p["parts"].append({"id": "base", "shape": mesh(box([-20, -20, -5], [20, 20, 0])), "process": "milled", "ground": True})
    house = next(q for q in p["parts"] if q["id"] == "housing")
    house.pop("ground")
    house["held"] = "screw"
    r = mechfit.grade(p, ask=["held"])
    assert r["fit"]["parts"]["housing"]["held"] == "undecided" and r["fit"]["parts"]["bearing"]["held"] == "fail"


def test_the_products_score_reads_a_mechanism_too():
    from loadpath.interior import grade as score
    good, bad = score(mechanism()), score(mechanism(shaft_d=8.05))
    assert good["ok"] and good["fit"]["verdict"] in ("pass", "marginal") and not bad["ok"]
    assert bad["mustPass"]["fails"] and "NOT" not in good["summary"]
