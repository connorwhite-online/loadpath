# ci-group: fitting
"""All leads of a product at once (loadpath/leadset.py), in boxes whose lengths, doorways and forces are known in closed form."""
import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from loadpath import leadset
from loadpath.evals.fits import _product, box
from loadpath.interior import _Reading

X, Y, Z = 50, 34, 16                                        # the box: 1.5 mm walls, a lid with a 1.5 mm tongue; SLS, so 0.3 mm a wall


def product(wires, block=None):
    """A board and a cell 18 mm apart in a box, each in the air (only the leads are read)."""
    s = box((X, Y, Z), (0, 0, 0)) - box((X - 3, Y - 3, Z), (1.5, 1.5, 1.5))
    if block is not None:
        s += block
    t = box((X, Y, 1.5), (0, 0, Z)) + box((X - 3.8, Y - 3.8, 1.5), (1.9, 1.9, Z - 1.5)) - box((X - 6, Y - 6, 1.5), (3, 3, Z - 1.5))
    return _product("leads", [{"id": "shell", "shape": s, "process": "sls", "material": "pa12"},
                              {"id": "lid", "shape": t, "process": "sls", "material": "pa12", "held": "snap"}],
                    [{"id": "board", "shape": box((14, 24, 1.6), (3, 5, 3)), "mass": .005},
                     {"id": "cell", "shape": box((12, 24, 6), (35, 5, 2)), "mass": .01, "kind": "can-cell"}],
                    wires=wires, exterior=box((X, Y, Z + 1.5), (0, 0, 0)))


def channel(wide, high):
    """All of the room between board and cell filled but a straight channel, 15 mm long, and 3.4 mm open at each end."""
    b = box((47, 31, 12.7), (1.5, 1.5, 1.5)) - box((14.8, 24.8, 14.5), (2.6, 4.6, 2.6)) - box((12.8, 24.8, 14.5), (34.6, 4.6, 1.8))
    return b - box((20, wide, high), (16, 17 - wide / 2, 3.6))


def lead(name, y, length, end=None, **more):
    return {"id": name, "from": {"component": "board", "at": [17.0, y, 5.6], "direction": "+x", **more.pop("a", {})},
            "to": {"component": "cell", "at": [35.0, y if end is None else end, 5.0], "direction": "-x", **more.pop("b", {})},
            "cable": {"type": "wire", "awg": 26, "insulation": "pvc"}, "length": length, **more}


def read(wires, block=None):
    r = _Reading(product(wires, block), None)
    r.order = ["board", "cell", "lid"]
    return {x["subject"]: x for x in leadset.rows(r)}


def test_a_lead_that_fits_says_so_and_one_longer_than_its_channel_fails():
    # a channel 6 mm high and wide for a 1.3 mm wire that turns at 3.6: no room to turn round (it takes 2 x 3.6 + 1.3)
    x = read([lead("a", 17, 40)], channel(6, 4))["a: its length"]
    assert x["verdict"] == "fail" and 18 <= x["value"] < 22 and "at the very most" in x["why"], x
    x = read([lead("a", 17, 18.3)], channel(6, 4))["a: its length"]
    assert x["verdict"] == "pass" and x["value"] == 18.3, x
    x = read([lead("a", 17, 15)])["a: its length"]             # 18.0 mm apart: closed form, sqrt(18^2 + 0.6^2)
    assert x["verdict"] == "fail" and x["limit"]["min"] == 18.0, x


def test_no_length_no_cable_and_no_place_are_never_a_pass():
    w = lead("a", 17, 40)
    got = read([{k: v for k, v in w.items() if k != "length"}, {**w, "id": "b", "to": "nobody"}, {**w, "id": "c", "cable": None}])
    assert [x["verdict"] for x in got.values()] == ["info", "unmeasured", "info"], got


def test_a_lead_with_no_place_known_is_not_closed_on_unseen():
    b = lead("b", 24, 40)
    del b["length"]
    x = read([lead("a", 12, 19), b])
    assert x["a: its length"]["verdict"] == "pass" and x["a: its length"]["squeeze"] <= 0.1, x
    c = x["closing lid on the leads"]
    assert c["verdict"] == "unmeasured" and "comes home" in c["why"] and "b, with no place known" in c["why"], c


def test_a_lead_led_into_the_lids_lip_is_caught_where_it_is():
    x = read([lead("a", 17, 80, via=[{"at": [25, 31.5, 14.4]}])])["a: its length"]
    assert x["verdict"] == "fail" and x["at"] == [25.0, 31.5, 14.4] and "lid" in x["why"] and "shell" in x["why"], x


def test_two_leads_that_each_fit_a_doorway_and_not_both():
    # 2 mm leads and a doorway 3.1 mm square, 2.5 at its worst: two middles get sqrt(2) x 0.5 mm apart at most and want 2
    door = box((2, 31, 12.7), (25, 1.5, 1.5)) - box((4, 3.1, 3.1), (24, 15.45, 3.75))
    thick = {"cable": {"type": "round", "od": 2.0, "bendStiffness": 20.0, "gramsPerMeter": 5.0}, "minBendRadius": {"static": 3.0}}
    two = [lead("a", 16, 18.8, 18, **thick), lead("b", 18, 18.8, 16, **thick)]
    got, back = read(two, door), read(two[::-1], door)
    assert got == back and got["a: its length"]["verdict"] == got["b: its length"]["verdict"] == "pass", got
    x = got["a with b"]
    assert x["verdict"] == "fail" and 24 < x["at"][0] < 28 and "closing lid on the leads" not in got, x


def test_two_crossing_leads_lie_together_whichever_is_named_first():
    two = [lead("a", 10, 45, 20), lead("b", 20, 45, 10)]
    a, b = read(two), read(two[::-1])
    assert a == b
    assert a["the leads together"]["verdict"] == a["closing lid on the leads"]["verdict"] == "pass", a


def test_a_loop_that_springs_up_under_the_lid_is_a_warning_with_its_place():
    x = read([lead("a", 17, 90)])
    assert x["a: its length"]["verdict"] == "pass"
    c = x["closing lid on the leads"]
    # it hangs over the wall, and the lid stops with it between the two: the wire is 1.2 thick and each of them 0.3 out
    assert c["verdict"] == "warn" and 1.0 < c["value"] < 1.8 and c["at"][2] > Z - 1 and "hold a down" in c["fix"], c


def test_a_lead_let_go_past_the_grid_feels_how_far_it_is():
    f = leadset._Field(np.fromfunction(lambda i, j, k: 0.5 * i - 2.0, (20, 20, 20)), np.zeros(3), 0.5)           # a wall at x = 2
    P = np.array([[5.0, 5, 5], [14.0, 5, 5], [5.0, 5, 30.0], [5.0, -3, -4.0]])
    d, g = f.eval(P)
    num = np.stack([(f.eval(P + e)[0] - f.eval(P - e)[0]) / 2e-4 for e in 1e-4 * np.eye(3)], 1)
    assert np.allclose(g, num, atol=1e-6) and abs(d[0] - 3.0) < 1e-3 and abs(d[1] - 12.0) < 1e-3 and d[2] > 20 and d[3] > 5, (d, g)


def test_a_joint_is_judged_on_the_most_it_may_feel_and_the_least_it_must():
    def q(joint, **cab):
        raw = {"from": {"component": "x", **joint}, "to": "y", "cable": {"type": "wire", "awg": 26, "insulation": "pvc", **cab}}
        x = leadset._Lead("a", raw, [("x", "x", None, ([0, 0, 0], [1, 0, 0])), ("y", "y", None, ([9, 0, 0], [-1, 0, 0]))], 1)
        x.at, x.said = x.ports, {}
        return x

    def of(joint, f, keeps=1.0, to=(1.0, 0, 0), **cab):
        return leadset._pulls([(q(joint, **(cab or {"bendStiffness": 30.0})), 0, f * np.array(to), np.array([1.0, 0, 0]), keeps)])[0]
    pad = {"joint": "solder", "pad": 2.0}                       # 0.7 N/mm x 2 mm
    assert [of(pad, f)["verdict"] for f in (1.39, 1.41)] == ["pass", "fail"]
    assert [of(pad, f, strands=7)["verdict"] for f in (0.69, 1.39, 1.41)] == ["pass", "unmeasured", "fail"]             # a stiffness worked out, not measured
    assert of(pad, 1.41, 0.5)["verdict"] == "unmeasured" and of(pad, 2.9, 0.5)["verdict"] == "fail"
    assert of({"joint": "crimp"}, 13.2)["verdict"] == "pass" and of({"joint": "crimp"}, 13.4)["verdict"] == "fail"       # 3 lbf
    assert of({"joint": "plug", "plug": "u.fl"}, 1.01)["verdict"] == "fail"
    assert of({"joint": "plug", "plug": "picoblade-4"}, 2.3)["verdict"] == "pass"
    for no in ({}, {"joint": "solder"}, {"joint": "plug", "plug": "jst-ph-2"}):
        assert of(no, 0.1)["verdict"] == "unmeasured" and of(no, 0.1)["value"] == 0.1
    said = {"joint": "plug", "plug": "jst-ph-2", "maxPull": 5.0}      # along; across it has a limit of its own
    assert of(said, 4.9)["verdict"] == "pass" and of(said, 5.1)["verdict"] == "fail" and of(said, 5.1, to=(0, 1, 0))["verdict"] == "unmeasured"
    assert [of({**said, "maxSide": 2.0}, f, to=(0, 1, 0))["verdict"] for f in (1.9, 2.1)] == ["pass", "fail"]


def test_a_short_stiff_lead_lifts_its_pad_and_a_wider_pad_holds():
    # a clamped beam 2 mm out of line over 18 mm: 12 EI d / L^3 = 8.2 N across it for EI = 2000 N mm2, and its own length along it besides
    w = {**lead("a", 17, 18.35, 19), "cable": {"type": "round", "od": 1.2, "bendStiffness": 2000.0, "gramsPerMeter": 3.0}}
    got = [read([{**w, "from": {**w["from"], "joint": "solder", "pad": pad}}])["a: its joint at board"] for pad in (2.0, 2000.0)]
    assert [x["verdict"] for x in got] == ["fail", "pass"] and got[0]["value"] > 8.2, got


def test_a_ways_length_and_bend_are_what_the_stroll_says():
    """A place a hand can lay 30 mm of wire over 18 mm: inside the box, never tighter than it may, within 3 % of its length."""
    from loadpath import plugroom
    w = lead("a", 17, 30)
    r = _Reading(product([w]), None)
    r.order = ["board", "cell", "lid"]
    root = {i: g for g, ids in r.groups.items() for i in ids}
    q = leadset._Lead("a", w, plugroom._lead_ends(r, w, root, []), 1.3)
    T = leadset.Together(r, [q], leadset.Rooms(r, []))
    q.at = T.ends(q)
    P, L = leadset.stroll(T, q)
    assert 29.1 <= L <= 30 and (T.shut["a"].eval(P[4:-4])[0] > q.r - 0.5 * T.rooms.p).all(), L
    Q = P[np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)).searchsorted(np.arange(3, L, 3.0))]]      # every 3 mm
    a, b, c = Q[:-2], Q[1:-1], Q[2:]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    R = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1) / np.maximum(2 * area, 1e-9)
    assert R.min() > 0.75 * q.cab.rmin_static, R                # through three points off a grid


def test_what_a_brief_says_of_a_joint_reaches_the_reading():
    """A puck's pads had their widths in the brief, and its leads still came back "how wide its pad is was not said"."""
    from loadpath.interior import _wire_end
    port = {"id": "batt", "at": [1, 0, 0], "direction": "+x", "joint": "solder", "pad": 2.0, "maxPull": 3.0, "maxSide": 1.0}
    for end in (_wire_end("board.batt", {"board": {"id": "board", "ports": [port]}}, {}), _wire_end({"component": "board", **port}, {}, {})):
        assert {k: end[k] for k in ("joint", "pad", "maxPull", "maxSide")} == {"joint": "solder", "pad": 2.0, "maxPull": 3.0, "maxSide": 1.0}
