"""A form made smaller for evals/shrink.py: what is left of it, and its openings, are as drawn."""
# ci-group: study
import numpy as np
import pytest

m3d = pytest.importorskip("manifold3d")

from loadpath.evals.packing import _round_box, _tm
from loadpath.evals.shrink import FLUSH, best_length, broken, take_out


def test_a_length_comes_out_beside_a_port_and_leaves_both_ends_as_drawn():
    m = _tm(_round_box((60, 40, 20), 5.0))
    port = ("port", np.array([-3.0, -5, 5]), np.array([12.0, 5, 12]))
    r = best_length(m, 0, 8.0, [port])
    assert (r["to"] <= -3.0 or r["from"] >= 12.0) and r["ledge"] < 0.01 and r["crease"] == 0, r
    small = take_out(m, 0, r["from"], r["to"])
    assert small.is_watertight and len(small.split()) == 1
    assert abs(small.volume - _tm(_round_box((52, 40, 20), 5.0)).volume) < 1.0
    # across y nothing is left beside the port but the rounding: not the form any more
    r = best_length(m, 1, 8.0, [("port", np.array([-3.0, -14, 5]), np.array([12.0, 14, 12]))])
    assert "from" not in r and ("curves" in r["why"] or "clear of" in r["why"]), r


def test_a_cone_has_no_length_to_give():
    m = _tm(m3d.Manifold.cylinder(20, 20, 10, 64))
    r = best_length(m, 2, 2.0)
    assert r["ledge"] > 0.9 > FLUSH and "from" not in r, r


def test_a_rule_is_held_against_what_the_drawn_form_had():
    was = {"a": {"need": 0.3, "toParts": 0.3, "toSkin": 0.28, "rigid": True, "socket": {"opening": "o", "off": 0.0, "recess": 5.7, "asked": 0.5}}}
    now = {"a": {**was["a"], "nearest": "b", "toSkin": 0.27, "socket": {**was["a"]["socket"], "recess": 5.72}}}
    assert broken(now, was) == []
    now["a"]["toParts"], now["a"]["socket"] = 0.1, {**now["a"]["socket"], "off": 0.18}
    assert len(broken(now, was)) == 2
