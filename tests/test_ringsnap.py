# ci-group: study
"""The ring snap (ringsnap.py): its solve against a round tube's closed form, what it says no to, and its two beads as drawn."""
import json
import tempfile

import numpy as np
import pytest

from loadpath import ringsnap, shells, snapfit
from loadpath.shapes import Box, shape_from_spec

E, NU, T = 1900.0, 0.39, 0.8


def _case(r=12.7, lo=-4.0, hi=9.0, side=0.0):
    """A round case, or one with straight sides `side` mm long between two round ends."""
    if not side:
        return shape_from_spec({"type": "cylinder", "p0": [0, 0, lo], "p1": [0, 0, hi], "r": r})
    ends = [{"type": "cylinder", "p0": [s * side / 2, 0, lo], "p1": [s * side / 2, 0, hi], "r": r} for s in (-1, 1)]
    return shape_from_spec({"type": "union", "shapes": [*ends, {"type": "box", "min": [-side / 2, -r, lo], "max": [side / 2, r, hi]}]})


def _halves(ext, e=0.2):
    cut = shells._Cut.plane_axis(2, 1, 0.0)
    line = ringsnap.Line(ext, cut, T, 3.0)
    P = ringsnap.profile(0.5, 0.5 * (0.5 - e))
    pair, k, at = ringsnap._pair(line, P, T, 1.5, np.ones(line.count, bool), E, NU, shells._depths(ext, cut), ())
    assert len(at) == line.places
    return line, P, pair


def test_a_round_ring_takes_what_the_closed_form_says_and_less_from_one_side():
    line, P, pair = _halves(_case())
    assert P["undercut"] == pytest.approx(0.2)
    full = ringsnap.ride(pair, P, 0.0, line.n)
    f = pair.seat(np.full(line.places, 0.2)).sum()
    r = 12.7 - T - 0.25
    # each tube alone, by snapfit.annular, one after the other: they share the overlap
    give = sum(1.0 / snapfit.annular(2 * r, T, 2.0, E, NU, P["crest"][k], elastic=q)["deflectionForce"] for k, q in (("wall", "outer"), ("lip", "inner")))
    assert f == pytest.approx(0.2 / give, rel=0.15)
    assert full["side"] < 0.4 * full["even"], "a ring pressed in at one edge goes over a little at a time"
    hoop = 0.2 / r
    assert 0.3 * hoop < pair.strain(pair.seat(np.full(line.places, 0.2)))["outer"][0] < 1.1 * hoop
    # a pull passes beside the walls' middles and turns their mouths off each other: at a long tube's very end 1 N mm of it
    # counts as its beta in N across (Timoshenko), and less further in
    beta, arm = (3 * (1 - NU ** 2)) ** 0.25 / np.sqrt((12.7 - T / 2) * T), 0.5 * (T + P["gap"])
    one = np.ones(line.places)
    turned = (pair.seat.tips @ one).mean() / (((pair.seat.V * pair.seat.w ** 2) @ pair.seat.V.T) @ one).mean()
    assert 0.5 * beta * arm < turned < beta * arm
    out = ringsnap.ride(pair, P, 0.0, line.n, at=[0, 0, 3], opening=True)
    more = ringsnap.ride(pair, P, 0.1, line.n, at=[0, 0, 3], opening=True)
    assert 0 < min(out["even"], out["side"]) < min(more["even"], more["side"])


def test_a_stretch_without_a_bead_props_nothing_till_the_halves_meet_there():
    """A ring in two stretches goes oval. Its bare sides have the whole gap to close first; taken as touching, they held it three times too well."""
    line, P, pair = _halves(_case())
    full = ringsnap._full((2, 0.5), np.ones(line.count, bool), line.total / line.count)[:: line.count // line.places]
    for more in (-0.1, 0.1):
        r = ringsnap.ride(pair, P, more, line.n, opening=True, full=full)
        f = r["f"]["even"][0]
        assert f[full > 0.5].sum() > 0 and f[full == 0].max() == 0
    whole = ringsnap.ride(pair, P, 0.1, line.n, opening=True)
    assert r["even"] < 0.4 * whole["even"]


def test_an_oval_is_held_by_its_round_ends():
    """The straight sides bow clear of each other and carry nothing, so the ends strain more than a round seam as long: no ring formula says so."""
    side = 30.0
    line, _P, oval = _halves(_case(side=side))
    _l, _P, ring = _halves(_case(r=12.7 + side / np.pi))
    f, x = oval.seat(np.full(line.places, 0.2)), np.abs(oval.P[:, 0])
    assert f[x < side / 2 - 5].max() < 0.1 * f[x > side / 2 + 4].mean()
    g = ring.seat(np.full(len(ring.P), 0.2))
    assert oval.strain(f)["outer"][0] > 1.15 * ring.strain(g)["outer"][0]


def _sized(comps=(), ext=None, force=6.8, face=0.094, **kw):
    ext = ext or _case()
    args = dict(clearance=0.5, bias=0.1, face=face, worst=False, width=0.8, margin=0.2, passing=0.1, E=E, nu=NU, allow=0.05, across=0.027)
    return ringsnap.size(ext, shells._Cut.plane_axis(2, 1, 0.0), T, list(comps), {"goal": {"safetyFactor": 1.5}},
                         {"force": force, "basis": "given", "at": [0.0, 0.0, 4.0]}, **{**args, **kw})


def test_it_is_sized_between_the_loosest_pair_and_the_tightest():
    got = _sized()
    s = got["summary"]
    assert got["row"]["ok"] and s["letsGoAt"] >= 1.5 * 6.8 * 0.99 and s["push"] <= 50.5
    assert s["strain"] <= 0.05 and s["strainAcross"] <= 0.027
    lo, mid, hi = s["undercutMade"]
    assert hi - lo == pytest.approx(2 * np.sqrt(2) * 0.094, abs=2e-3) and lo > 0
    assert s["pullRange"][0] < s["pull"] < s["pullRange"][1]
    json.dumps(s)


def test_a_ring_that_cannot_be_says_which_thing_is_in_the_way():
    board = {"id": "board", "shape": shape_from_spec({"type": "cylinder", "p0": [0, 0, -1], "p1": [0, 0, 1], "r": 11.3})}
    assert "board" in _sized([board])["why"] and "room" in _sized([board])["why"]
    assert "to close" in _sized(face=0.35)["why"]
    assert "strains" in _sized(allow=0.006, across=0.004, push=500.0)["why"]
    assert "corner" in _sized(ext=Box([-15, -10, -4], [15, 10, 9]))["why"]


def test_the_finished_halves_are_read_again_and_agree():
    """Both halves drawn with their beads, and solved on tetrahedra: what the shells said, give or take what a shell leaves out."""
    import manifold3d as m3

    from loadpath.shapes import trimesh_from_manifold
    r, t = 5.0, 0.8
    # (small, and as stiff as it likes: a whole ring is read at 16 places, here at 8 twice as wide)
    got = _sized(ext=_case(r, -4.0, 5.0), force=3.0, face=0.05, push=1000.0, allow=0.5, across=0.5)
    R, s = got["ring"], got["summary"]
    s["ring"].update(places=s["ring"]["places"][::2], step=2 * s["ring"]["step"])
    assert len(s["ring"]["places"]) == 8
    tube = lambda a, lo, hi: m3.Manifold.cylinder(hi - lo, a, a, 192).translate((0, 0, lo))
    skin = tube(r, -4, 5) - tube(r - t, -4 + t, 5 - t)
    out = r - t - R["profile"]["gap"]
    lip = tube(out, 0, R["tall"]) + tube(r - t + 0.1, -1.5, 0)
    d = ringsnap.draw(R, lip - tube(out - R["width"], -2, 5), tube(out + 0.2, 0, R["tall"]))
    base, cover = (skin ^ tube(9, -5, 0)) + d["lip"], (skin ^ tube(9, 0, 6)) + d["ledge"]
    assert (base ^ cover).volume() < 1e-3
    read = ringsnap.check_delivered(trimesh_from_manifold(base), trimesh_from_manifold(cover), s, got["row"])
    assert read["holds"] == pytest.approx(s["letsGoAt"], rel=0.3), read
    assert read["push"] == pytest.approx(s["push"], rel=0.3), read
    print(s["letsGoAt"], s["push"], s["strain"], s["strainAcross"], json.dumps(read))


def test_the_two_beads_are_drawn_to_click():
    """apply_split on a flat round puck, where no other snap finds a place: closed the halves clear each other, lifted they catch all round, and each half is loaded by the pull."""
    study = {"name": "puck", "designSpace": {"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, 8], "r": 12}, "skin": 1.2, "material": "pa12",
             "process": {"type": "mjf"}, "minMember": 0.8,
             "supports": [{"shape": {"type": "box", "min": [-17, -17, -1], "max": [17, 17, 0.3]}}],
             "loadCases": [{"name": "press", "loads": [{"shape": {"type": "box", "min": [-4, -4, 7.5], "max": [4, 4, 8.5]}, "force": [0, 0, -20]}]}],
             "goal": {"safetyFactor": 1.5}}
    out, drop = tempfile.mkdtemp(), shells._seam_load
    shells._seam_load = lambda *a: {"force": 8.0, "at": [0.0, 0.0, 6.0], "basis": "given"}
    try:
        r = shells.apply_split(study, {"normal": "+z", "at": 4.0}, out_dir=out, base_dir=out)
    finally:
        shells._seam_load = drop
    sn = r["report"]["snaps"]
    assert sn.get("form") == "ring" and sn["ok"] and r["report"]["seam"]["ok"] and r["report"]["lint"] == {"base": [], "cover": []}, r["report"]["warnings"]
    half = {q: {p["id"]: p["shape"] for p in r["studies"][q]["preserve"]} for q in ("base", "cover")}
    lip, ledge = (shape_from_spec(half[q][k], out).to_manifold() for q, k in (("base", "lip"), ("cover", "ring-ledge")))
    assert (lip ^ ledge).volume() < 1e-3
    for bead in ledge.decompose():
        assert (lip ^ bead.translate((0, 0, 0.3))).volume() > 0.05, "the lid lifts out past this stretch of the ring"
    room = next(k for k in r["studies"]["cover"]["keepOut"] if k["id"] == "lip-room")
    assert (shape_from_spec(room["shape"], out).to_manifold() ^ ledge).volume() < 1e-3
    pulls = {q: next(c for c in r["studies"][q]["loadCases"] if c["name"] == "snap-pull")["loads"][0] for q in half}
    assert pulls["base"]["force"][2] == pytest.approx(8.0) and pulls["cover"]["force"][2] == pytest.approx(-8.0)
