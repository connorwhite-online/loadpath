"""goal.printTolerance: the delivered part's safety factor with its walls thinned by the process accuracy."""
import numpy as np
import trimesh

from loadpath import printtolerance as pt


def test_thinned_box_loses_the_move_on_every_face():
    box = trimesh.creation.box(extents=(20.0, 12.0, 8.0))
    move = 0.4
    thin = pt.thinned_mesh(box, move)
    want = (20 - 2 * move) * (12 - 2 * move) * (8 - 2 * move)
    assert abs(thin.volume - want) / want < 0.02
    assert thin.is_watertight


def test_move_larger_than_the_part_gives_none():
    assert pt.thinned_mesh(trimesh.creation.box(extents=(1.0, 1.0, 1.0)), 0.6) is None


def test_accuracy_is_sourced_or_absent():
    class M:
        name = "pla"

    class P:
        kind = "fdm"

    class S:
        process, material = P(), M()

    acc, src = pt.accuracy(S())
    assert acc == 0.3 and "Materialize" in src
    S.process = type("P", (), {"kind": "milled"})()
    acc, why = pt.accuracy(S())
    assert acc is None and "no sourced accuracy" in why
    S.process = None
    assert pt.accuracy(S())[0] is None


def test_warning_only_below_the_goal_and_never_a_pass_flag():
    ok = {"checked": True, "meetsGoal": True}
    low = {"checked": True, "meetsGoal": False, "safetyFactor": 2.4, "goal": 2.5, "nominalSafetyFactor": 2.56,
           "totalWidthMm": 0.3, "source": "Materialize typical accuracy"}
    assert pt.warning(ok) is None and pt.warning({"checked": False, "reason": "x"}) is None
    assert "2.40" in pt.warning(low) and "deliver.passes is unchanged" in pt.warning(low)
