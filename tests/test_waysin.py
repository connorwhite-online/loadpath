# ci-group: fitting
"""loadpath.waysin on boxes whose way out is a known amount wider or narrower than the part."""
import math

import numpy as np
import pytest

from loadpath.interior import _Reading
from loadpath.interiorfits import _closes
from loadpath.waysin import _need, _room, _shut_in, assembly

trimesh = pytest.importorskip("trimesh")
m3d = pytest.importorskip("manifold3d")

ACC, TOL = 0.3, 0.2                          # PA12 by SLS, a routed board


def box(size, lo):
    return m3d.Manifold.cube(size).translate(tuple(lo))


def tm(man):
    m = man.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


def well(over, sides="xy", seat=1.0, depth=0.8):
    """A 30 x 20 x 1.6 board with `seat` mm of play in a tray, under a ledge that leaves `over` mm more than the board
    (less than nothing: it overlaps) across `sides`."""
    s = seat / 2
    tray = box((40, 30, 9), (-5, -5, -2)) - box((30 + seat, 20 + seat, 20), (-s, -s, 0))
    w, d = (over / 2 if a in sides else s for a in "xy")
    tray += box((40, 30, depth), (-5, -5, 4)) - box((30 + 2 * w, 20 + 2 * d, 5), (-w, -d, 3))
    return _Reading({"parts": [{"id": "tray", "shape": tm(tray), "process": "sls", "material": "pa12"}],
                     "components": [{"id": "board", "tolerance": TOL, "shape": tm(box((30, 20, 1.6), (0, 0, 0)))}]}, None)


@pytest.mark.parametrize("over", [-0.3, -0.1, 0.1, 0.3, 0.8])
def test_the_room_on_the_way_is_the_gap_less_the_part(over):
    r = well(over)
    q = _room(r, "board", ["tray"], ["+z"])
    assert q["play"] == pytest.approx(over, abs=1e-4) and q["seat"] == pytest.approx(1.0, abs=1e-4)
    # two sizes add: the board's tolerance, the tray's accuracy, and what printing closes
    assert q["floor"] == pytest.approx(math.hypot(TOL, ACC))
    assert q["need"] == pytest.approx(TOL + ACC + _closes(r, "tray", 30.0, gap=0))


@pytest.mark.parametrize("narrow", [0.1, 0.3, 0.6, 1.0])
@pytest.mark.parametrize("sides", ["x", "xy"])
def test_a_way_narrower_than_the_worst_sizes_never_passes(narrow, sides):
    need = _need(well(1.0), "board", 0, ("tray",))[1]
    q = next(x for x in assembly(well(need - narrow, sides, seat=need + 0.3), None)["rows"] if x["subject"] == "board")
    left = need - narrow
    want = ("unmeasured", "fail") if left < -0.05 else ("fail",) if left < math.hypot(TOL, ACC) else ("warn",)
    assert q["verdict"] in want and q["part"] == "board" and q["fit"] == "in", q
    assert "tray" in q["why"] and q["room"]["play"] == pytest.approx(need - narrow, abs=1e-3)


def test_a_way_as_wide_as_the_worst_sizes_passes():
    need = _need(well(1.0), "board", 0, ("tray",))[1]
    q = assembly(well(need + 0.02, seat=need + 0.3), None)["rows"][0]
    assert (q["verdict"], q["case"]) == ("pass", "worst"), q


def test_a_tight_seat_is_the_seats_own_row():
    q = assembly(well(0.3, seat=0.3), None)["rows"][0]
    assert (q["verdict"], q["case"]) == ("pass", "worst") and "in its seat" in q["why"], q


def test_a_wider_way_is_taken_over_a_nearer_narrow_one():
    # straight up is 0.2 mm wider than the board; a slot in one side is 2 mm wider
    r = well(0.2, seat=2.0)
    side = box((40, 30, 9), (-5, -5, -2)) - box((32, 22, 20), (-1, -1, 0)) - box((20, 22, 4), (20, -1, 0)) + \
        box((40, 30, 0.8), (-5, -5, 4)) - box((30.2, 20.2, 5), (-0.1, -0.1, 3))
    r = _Reading({"parts": [{"id": "tray", "shape": tm(side), "process": "sls", "material": "pa12"}],
                  "components": [{"id": "board", "shape": tm(box((30, 20, 1.6), (0, 0, 0.5)))}]}, None)
    q = assembly(r, None)["rows"][0]
    assert q["verdict"] == "pass" and "+x" in q["why"], q


def test_shut_in_is_said_only_where_it_is_shown():
    board = box((30, 20, 1.6), (0, 0, 0))

    def r(shell):
        return _Reading({"parts": [{"id": "case", "shape": tm(shell), "process": "sls", "material": "pa12"}],
                         "components": [{"id": "board", "shape": tm(board)}]}, None)
    case = box((40, 30, 16), (-5, -5, -5)) - box((34, 24, 10), (-2, -2, -2))
    assert "ball" in _shut_in(r(case), "board", ["case"])
    # a 14 x 4 mm hole lets a 1.6 mm ball by, and a plate 20 mm wide by no way it is turned; a 24 x 4 one does, on its edge
    assert "across" in _shut_in(r(case - box((20, 14, 4), (25, 3, 0))), "board", ["case"])
    assert _shut_in(r(case - box((20, 24, 4), (25, -2, 0))), "board", ["case"]) is None
    pytest.importorskip("igl")                            # the proofs below search poses with it
    # clamped with 0.2 mm all round, the same hole at its end
    snug = box((40, 30, 12), (-5, -5, -5)) - box((30.2, 20.2, 1.8), (-0.1, -0.1, -0.1)) - box((20, 6, 1.4), (25, 5, 0.1))
    assert _shut_in(r(snug), "board", ["case"])
    # a frame 0.3 mm smaller than the board, 0.2 mm over it: whatever it does it stays under, 0.4 mm wider it does not
    for over, held in ((-0.3, True), (0.4, False)):
        frame = box((40, 30, 9), (-5, -5, -2)) - box((30.5, 20.5, 1.8), (-0.25, -0.25, 0)) - \
            box((30 + over, 20 + over, 20), (-over / 2, -over / 2, 0))
        w = r(frame)
        assert (_shut_in(w, "board", ["case"]) is not None) == held


def test_a_front_comes_off_with_the_board_between_its_ledge_and_its_display():
    """A watch's board lies on its front's ledges, under the display: only the heavier back was tried as what stays, and the
    front could not leave without the board it held."""
    back = box((40, 30, 12), (-5, -5, -14))
    front = box((40, 30, 6), (-5, -5, -2)) - box((31.4, 21.4, 20), (-0.7, -0.7, 0)) - box((26, 16, 20), (2, 2, -5))
    board, display = box((30, 20, 1.6), (0, 0, 0.3)), box((30, 20, 1.6), (0, 0, 2.3))
    r = _Reading({"parts": [{"id": i, "shape": tm(q), "process": "sls", "material": "pa12"} for i, q in (("back", back), ("front", front))],
                  "components": [{"id": "board", "tolerance": TOL, "shape": tm(board)},
                                 {"id": "display", "external": True, "held": "glue", "tolerance": TOL, "shape": tm(display)}]}, None)
    m = assembly(r, None)
    rows = {q["subject"]: q["verdict"] for q in m["rows"]}
    assert m["order"][-1] in ("back", "display") and not any(q["verdict"] == "fail" and "no way out" in q["why"] for q in m["rows"]), rows


@pytest.mark.parametrize("over, material, out", [(0.5, "tpu88a", True), (1.0, "tpu88a", False), (0.5, "pa12", False)])
def test_a_rigid_back_leaves_a_soft_rim_that_can_stretch_round_it(over, material, out):
    """A 30 x 20 mm hole, 100 mm round, and a flange `over` mm past it all round: 8 x over mm to stretch. 4% is within the 5%
    a snap of 88A is allowed, 8% is not, and a nylon rim is no rubber."""
    from loadpath.waysin import _snap_way
    sleeve = box((40, 30, 10), (-5, -5, 0)) - box((36, 26, 8), (-3, -3, 1)) - box((30, 20, 3), (0, 0, -1))
    back = box((29.6, 19.6, 1.05), (0.2, 0.2, 0)) + box((30 + 2 * over, 20 + 2 * over, 0.8), (-over, -over, 1.0))
    r = _Reading({"parts": [{"id": "sleeve", "shape": tm(sleeve), "process": "sls", "material": material}],
                  "components": [{"id": "back", "external": True, "held": "snap", "tolerance": TOL, "shape": tm(back)}]}, None)
    way = _snap_way(r, "back", ["sleeve"])
    assert bool(way) == out, way
    if out:                                    # 4 of the 5 mm that 5% of 100 is, as a round band's radius
        assert way[0]["toward"] == "-z" and way[0]["gives"] == pytest.approx(5 / (2 * math.pi), rel=0.03)
        assert way[0]["past"] == pytest.approx(4 / (2 * math.pi), rel=0.05)
