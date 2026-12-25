"""Every survive-change case builds a valid gold study and really changes it.

Run: `python3 tests/test_survive_changes.py`
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.evals import briefs as B  # noqa: E402
from loadpath.evals.survive.changes import ALL as PARTS, changed_brief  # noqa: E402


def test_each_change_builds_and_differs():
    for part, changes in PARTS.items():
        brief = B.load(part)
        for c in changes:
            b = changed_brief(brief, c)
            assert b["gold"] != brief["gold"], (part, c.id)
            B.gold_study(b)


if __name__ == "__main__":
    test_each_change_builds_and_differs()
    print("ok")
