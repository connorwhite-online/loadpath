"""A part well over its goal is not rounded (study._round_hotspots): a fillet cannot lower a junction's stress
by more than its concentration factor, so there is nothing to buy, and the second reconstruct and verify
cost most of an outcome's time. Run: `python3 tests/test_round_spare.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.spec import study_from_dict  # noqa: E402


def _study(sf=2.0):
    box = {"type": "box", "min": [0, 0, 0], "max": [40, 20, 10]}
    return study_from_dict({
        "designSpace": [box], "supports": [{"shape": {"type": "box", "min": [0, 0, -0.5], "max": [40, 20, 0.1]}, "push": "+z"}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [0, 0, 9.9], "max": [40, 20, 10.1]},
                                               "force": [0, 0, -100]}]}],
        "material": "petg", "process": "fdm", "goal": {"safetyFactor": sf}, "resolution": {"pitch": 2.0}})


def test_a_part_three_times_over_its_goal_is_not_rounded():
    from loadpath import study as S

    def boom(_m):
        raise AssertionError("verified again")

    mesh, rinfo = object(), {"bodies": 1}
    report = {"safetyFactor": 6.5, "cases": [{"name": "a", "safetyFactor": 6.5, "peakAt": [1, 2, 3]}]}
    out = S._round_hotspots(_study(2.0), None, None, mesh, rinfo, report, boom)
    assert out[0] is mesh and out[2] is report


if __name__ == "__main__":
    test_a_part_three_times_over_its_goal_is_not_rounded()
    print("all 1 passed")
