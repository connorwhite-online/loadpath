"""A grip or press target of a split product goes to the half that carries it (splittargets.py, issue 288)."""
# ci-group: enclosure

import copy
import tempfile

import numpy as np
import pytest

from loadpath.shells import apply_split

BOX = {"type": "box", "min": [-30, -20, 0], "max": [30, 20, 20]}
AT = 12.0


def _study(**more):
    """A 60 x 40 x 20 mm box, 1.5 mm skin, a seat low in it and one under its top."""
    return {"name": "box", "designSpace": BOX, "skin": 1.5, "material": "tpu88a", "process": {"type": "sls"}, "minMember": 1.0,
            "preserve": [{"id": "mount-board", "shape": {"type": "box", "min": [-20, -10, 1.5], "max": [20, 10, 4.0]}},
                         {"id": "mount-cell", "shape": {"type": "box", "min": [-10, -5, 15.0], "max": [10, 5, 18.5]}}],
            "supports": [{"shape": {"type": "box", "min": [-31, -21, -1], "max": [31, 21, 0.3]}}],
            "loadCases": [{"name": "press", "loads": [{"shape": {"type": "sphere", "center": [0, 0, 20], "r": 4}, "force": [0, 0, -10]}]}],
            "goal": {"volumeFraction": 0.3}, **more}


PINCH = {"kind": "squeeze", "name": "pinch", "direction": "-y", "force": 10, "travel": [0.2, 0.8],
         "hold": {"face": "-y"}, "press": {"face": "+y"}}
SWITCH = {"unit": "gf", "presses": [{"at": [0, 0], "min": 150, "max": 400}, {"at": [9, 0], "min": 150, "max": 400}],
          "output": {"region": "plunger", "direction": "-z", "gap": 0.4, "trigger": 160, "travel": 0.25}}
PLUNGER = {"id": "plunger", "shape": {"type": "cylinder", "p0": [0, 0, 13.0], "p1": [0, 0, 19.0], "r": 1.5}}


def _split(st, **kw):
    return apply_split(st, {"normal": "+z", "at": AT, "snaps": False, **kw}, out_dir=tempfile.mkdtemp())


def test_each_target_is_on_its_own_half():
    drop = {"kind": "drop", "name": "fall", "lands": {"face": "+z"}, "mass": {"region": "mount-cell"}, "kg": 0.006, "height": 1.2, "maxG": 2000}
    low = {**drop, "name": "board-fall", "mass": {"region": "mount-board"}, "lands": {"face": "-z"}}
    across = {**drop, "name": "board-on-its-top", "mass": {"region": "mount-board"}}
    touch = {"kind": "touch", "name": "top", "zone": {"type": "sphere", "center": [0, 0, 20], "r": 8}, "feel": "firm"}
    r = _split(_study(feel={"lossFactor": 0.1, "targets": [PINCH, drop, low, across, touch]}))
    got = {sd: {t["name"]: t for t in st["feel"]["targets"]} for sd, st in r["studies"].items()}
    assert set(got["cover"]) == {"pinch", "fall", "top"} and set(got["base"]) == {"pinch", "board-fall", "board-on-its-top"}
    assert got["cover"]["fall"] == drop and got["base"]["board-fall"] == low
    assert all(st["feel"]["lossFactor"] == 0.1 for st in r["studies"].values())
    # the pinch: one travel, the force shared as the pressed wall is (12 of 20 mm on the base)
    assert got["base"]["pinch"]["force"] == pytest.approx(6.0, abs=0.2) and got["base"]["pinch"]["travel"] == [0.2, 0.8]
    assert got["base"]["pinch"]["force"] + got["cover"]["pinch"]["force"] == pytest.approx(10.0, abs=1e-4)
    # the board is on the base and lands on the cover: the base is held where the cover bears on it, and falls the same way
    t = got["base"]["board-on-its-top"]
    assert t["lands"]["region"] == "skin" and t["lands"]["shape"]["max"][2] == AT and t["direction"] == "+z"
    row = next(q for q in r["report"]["targets"] if q["name"] == "board-on-its-top")
    assert row["heldBy"] == "its rim" and "cover" in row["assumes"]
    from loadpath.schema import lint
    assert not [x for st in r["studies"].values() for x in lint(st, "study") if x["level"] == "error"]


def test_a_wall_too_stiff_for_the_pinch_is_said_before_the_search():
    """Nothing added inside softens a wall: the box's 1.5 mm closed reads over twice the 50 N/mm a 10 N, 0.2 mm pinch allows."""
    r = _split(_study(feel={"targets": [PINCH]}))
    say = [w for w in r["report"]["warnings"] if w.startswith("pinch: the 1.5 mm wall alone")]
    assert len(say) == 1 and "it takes a wall of about" in say[0], r["report"]["warnings"]
    assert 0.6 < float(say[0].split("a wall of about ")[1].split(" mm")[0]) < 1.4
    easy = {**PINCH, "travel": [0.02, 0.8]}
    r = _split(_study(feel={"targets": [easy]}))
    assert not [w for w in r["report"]["warnings"] if "wall alone" in w]


def test_a_press_is_on_the_dome_and_comes_back_into_the_seat():
    st = _study(switch=SWITCH)
    st["preserve"].append(PLUNGER)
    st["switch"] = {**SWITCH, "output": {**SWITCH["output"], "bearsOn": {"region": "mount-board"}}}
    r = _split(st)
    base, cover = r["studies"]["base"], r["studies"]["cover"]
    assert "switch" not in base and cover["switch"]["presses"] == SWITCH["presses"]
    case = next(c for c in base["loadCases"] if c["name"] == "press-on-the-seat")
    assert case["loads"][0]["region"] == "mount-board" and case["loads"][0]["force"][2] == pytest.approx(-400 * 0.00980665, abs=1e-4)
    # the give the dome is designed for at the click is the give the seat is held to
    give = cover["switch"]["output"]["bearsOn"]["compliance"] * 160 * 0.00980665
    lim = next(c for c in base["goal"]["clearances"] if c["name"] == "switch-seat")
    assert give == pytest.approx(0.025, abs=1e-4) and lim["maxTravel"] == pytest.approx(give * 400 / 160, abs=1e-3)
    # a half nobody presses is sized by its loads
    assert base["goal"]["safetyFactor"] == 2.0 and "volumeFraction" not in base["goal"]
    assert cover["goal"] == {"volumeFraction": 0.3}


def test_a_searched_cut_goes_past_the_plunger():
    st = _study(switch=copy.deepcopy(SWITCH))
    st["switch"]["output"]["bearsOn"] = {"region": "mount-board"}
    # the middle of the box, where the cut would go, is inside it
    st["preserve"] = [st["preserve"][0], {"id": "plunger", "shape": {"type": "cylinder", "p0": [0, 0, 8.0], "p1": [0, 0, 19.0], "r": 1.5}}]
    r = apply_split(st, {"normal": "+z", "search": "flat", "snaps": False, "lip": False}, out_dir=tempfile.mkdtemp())
    assert r["report"]["cut"]["at"] <= 8.05 and "switch" in r["studies"]["cover"]
    assert any("cuts through 'plunger'" in str(c.get("why")) for c in r["report"]["candidates"])


def test_a_target_no_half_carries_is_refused_in_words():
    lost = {"kind": "drop", "name": "fall", "lands": {"face": "+z"}, "mass": {"region": "mount-motor"}, "kg": 0.006, "height": 1.2, "maxG": 2000}
    with pytest.raises(ValueError, match="no half carries the drop target 'fall'"):
        _split(_study(feel={"targets": [lost]}))
    side = {"kind": "touch", "name": "side", "direction": "-y", "zone": {"type": "sphere", "center": [0, 20, 12], "r": 5}, "feel": "firm"}
    with pytest.raises(ValueError, match="'side' is on both halves"):
        _split(_study(feel={"targets": [side]}))
    st = _study(switch=SWITCH)
    st["preserve"].append(PLUNGER)
    with pytest.raises(ValueError, match="no half holds the switch"):
        _split(copy.deepcopy(st))
    st["preserve"][-1] = {"id": "plunger", "shape": {"type": "cylinder", "p0": [0, 0, 6.0], "p1": [0, 0, 19.0], "r": 1.5}}
    with pytest.raises(ValueError, match="not on one half"):
        _split(st)




def test_a_pinch_read_on_the_closed_pair_is_the_one_piece_shells_where_the_joint_is_stiff():
    import trimesh

    from loadpath.feel import feel_readings_cut
    from loadpath.shapes import manifold_from_trimesh, shape_from_spec, trimesh_from_manifold
    from loadpath.spec import study_from_dict
    from loadpath.splittargets import read_closed
    st = _study(feel={"targets": [PINCH]})
    inner = shape_from_spec({"type": "box", "min": [-28.5, -18.5, 1.5], "max": [28.5, 18.5, 18.5]}).to_manifold()
    shell = shape_from_spec(BOX).to_manifold() - inner
    out = tempfile.mkdtemp()
    r = apply_split(st, {"normal": "+z", "at": AT, "snaps": False, "lip": False}, out_dir=out)
    halves, apart = {}, []
    for sd, (lo, hi) in {"base": (-1, AT), "cover": (AT, 21)}.items():
        m = shell ^ manifold_from_trimesh(trimesh.creation.box(bounds=[[-31, -21, lo], [31, 21, hi]]))
        halves[sd] = trimesh_from_manifold(m)
        rows, _ = feel_readings_cut(study_from_dict(r["studies"][sd], out), halves[sd], 1.5)
        apart.append(rows[0]["directions"][0]["stiffness"])
    s = study_from_dict(st, None)
    one = feel_readings_cut(s, trimesh_from_manifold(shell), 1.5)[0][0]["directions"][0]["stiffness"]
    print("one piece", one, "halves", apart)
    row = read_closed(s, halves, {"pinch": apart}, pitch=1.5)[0]
    assert row["joined"] == pytest.approx(one, rel=0.01)
    assert 0 < row["apart"] <= row["joined"] * 1.02            # two open trays give more than the box they close into
