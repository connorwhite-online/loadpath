# ci-group: seats
"""One made part against another (loadpath/madeclearance.py), on gaps known by construction."""
import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from loadpath.evals import fits
from loadpath.evals.fits import made
from loadpath.fitreport import block
from loadpath.interior import _Reading
from loadpath.madeclearance import made_rows


def read(product):
    return {q["subject"]: q for q in made_rows(_Reading(product, None))}


@pytest.mark.parametrize("name", made.GOOD)
def test_a_sound_bracket_is_no_false_alarm(name):
    rows = read(made.GOOD[name]())
    assert rows and not [q for q in rows.values() if q["verdict"] in ("fail", "unmeasured")]


# a stack that screws draw shut closes with a gap, and 8% of ribs 0.05 from a boss jam: some of them go together
SOME = ("the lid's post drawn on the bracket", "a rib of the lid 0.05 from a boss")


@pytest.mark.parametrize("name", [n for n, f in made.FAULTS.items() if f.question == "seats"])
def test_each_fault_is_found_for_the_part_it_names(name):
    f = made.FAULTS[name]
    got = [q["verdict"] for q in read(f.make()).values() if f.part in (q["part"], q["with"])]
    assert ("warn" if name in SOME else "fail") in got


def test_a_wall_on_one_side_only_pinches_nothing():
    rows = read(made.housed(pocket="y", shell=made._ONE))
    assert not [q for q in rows.values() if q["verdict"] != "pass" or q.get("along") == "x" and "bracket" in q["made"]]


def test_the_gap_and_the_shared_volume_are_the_drawn_ones():
    rows = read(made.housed(grown=(made.PLAY + 0.3, 0, 0)))                # 0.15 into a rib of 14 x 6 mm on each side
    q = rows["bracket by shell"]
    assert q["verdict"] == "fail" and q["shared"] == pytest.approx(0.3 * 14 * 6, rel=0.01)
    q = read(made.housed(over=0.7))["bracket by lid"]
    assert q["verdict"] == "pass" and q["value"] == pytest.approx(0.7, abs=0.01) and q["shared"] == 0


def test_a_bracket_drawn_on_the_floor_lies_on_it_and_does_not_rub():
    q = read(made.housed())["bracket by shell"]
    assert q["verdict"] == "pass" and q["value"] == pytest.approx(0, abs=1e-3) and "lies on shell along -z" in q["why"]


def test_a_ring_of_three_adds_up_every_room_in_it():
    rows = read(made.housed(pocket="y", shell=made._ONE, lid=made.stop(0.3)))
    q = rows["bracket along x with lid and shell"]
    assert q["value"] == pytest.approx(0.3 + 0.2, abs=0.02)                # drawn on the wall, 0.3 from the lid, 0.2 in an M2.5's hole


def test_a_stack_the_screws_draw_shut_warns():
    q = read(made.housed(over=0.1))["bracket along z with lid and shell"]
    assert q["verdict"] == "warn" and q["value"] == pytest.approx(0.1, abs=0.01)


def test_a_made_part_nobody_read_against_the_others_is_undecided():
    b = block([], ["case", "lid"], ["cell"], {"cell": {}})
    assert b["parts"]["case"]["seats"] == b["parts"]["lid"]["seats"] == "undecided"
    assert block([], ["case"], ["cell"], {"cell": {}})["parts"]["case"]["seats"] == "n/a"
