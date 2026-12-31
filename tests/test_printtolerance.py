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


def test_off_by_default_nowhere_it_cannot_be_read():
    """goal.printTolerance None: skipped quietly with no tetrahedral reading; false: skipped; true: says why."""
    from types import SimpleNamespace as NS

    from loadpath import study as S

    def result(want, report):
        o = NS(mesh=object(), report=report)
        st = NS(goal=NS(print_tolerance=want, safety_factor=2.5), process=None, material=NS(name="pla"))
        return NS(study=st, best=0, outcomes=[o]), o

    r, o = result(None, {"safetyFactor": 2.6})
    S._print_tolerance(r)
    assert "printTolerance" not in o.report
    r, o = result(False, {"safetyFactor": 2.6, "confirm": {"contactBand": 3.0}})
    S._print_tolerance(r)
    assert "printTolerance" not in o.report
    r, o = result(True, {"safetyFactor": 2.6})
    S._print_tolerance(r)
    assert o.report["printTolerance"]["checked"] is False and "printTolerance was not checked" in o.report["warnings"][0]


def test_a_voxel_confirm_is_no_tetrahedral_reading(monkeypatch):
    """The thinned part is read on tets: against a voxel confirm (quick mode, goal.confirm voxel) nothing is run."""
    from types import SimpleNamespace as NS

    from loadpath import study as S

    def ran(*a, **k):
        raise AssertionError("the thinned part was meshed")

    monkeypatch.setattr(pt, "thinned_mesh", ran)
    for want in (None, True):
        o = NS(mesh=object(), report={"safetyFactor": 9.9, "confirm": {"safetyFactor": 9.9, "margin": 1.5}})
        S._print_tolerance(NS(study=NS(goal=NS(print_tolerance=want, safety_factor=2.0), process=NS(kind="sls"),
                                       material=NS(name="pa12")), best=0, outcomes=[o]))
        if want is None:
            assert "printTolerance" not in o.report
        else:
            assert "no tetrahedral reading" in o.report["printTolerance"]["reason"]


def test_a_move_on_a_half_cell_distance_still_meshes():
    """0.15 mm on a 0.30 mm grid put the level on the data values: the surface came back with a negative volume."""
    box = trimesh.creation.box(extents=(20.0, 12.0, 8.0))
    thin = pt.thinned_mesh(box, 0.15, pitch=0.30)
    assert thin is not None and thin.is_watertight
    want = (20 - 0.3) * (12 - 0.3) * (8 - 0.3)
    assert abs(thin.volume - want) / want < 0.03
