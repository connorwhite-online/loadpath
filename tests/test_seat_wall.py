"""A body seated in a keep-out (supports[].push "normal") presses its whole
wall, also where a drawn boss touches it: the optimizer must see the wall
bear, or it thins the wall (the wrist servo's pocket read SF 0.19 designed
against 52 seat nodes at two screw bosses, the solid 1.35). A pin or bolt
(`fix`) still bears only on the drawn boss. Run: `python3 tests/test_seat_wall.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.spec import study_from_dict  # noqa: E402


def _box(a, b):
    return {"type": "box", "min": a, "max": b}


def _study(push):
    sup = {"region": "pocket"}
    if push:
        sup["push"] = "normal"
    else:
        sup["fix"] = [True, True, True]
    return study_from_dict({
        "designSpace": [_box([0, 0, 0], [40, 30, 12])],
        "keepOut": [{"id": "pocket", "shape": _box([10, 5, -1], [30, 25, 8])}],
        "preserve": [{"id": "boss", "shape": _box([8, 12, 3], [10.5, 18, 6])}],
        "supports": [sup],
        "loadCases": [{"name": "a", "loads": [{"shape": _box([0, 0, 0], [4, 30, 12]), "force": [0, 0, -50]}]}],
        "material": "petg", "process": "fdm", "goal": {"safetyFactor": 2}, "resolution": {"pitch": 1.0}})


def _seat_nodes(push):
    from loadpath.domain import build_domain

    st = _study(push)
    dom = build_domain(st, 1.0)
    if push:
        return sum(len(s[0]) for s in dom.seats)
    return int(dom.support_nodes.sum())


def test_a_seated_body_bears_on_its_whole_wall_not_only_beside_a_boss():
    whole = _seat_nodes(True)
    bolt = _seat_nodes(False)
    assert whole > 4 * bolt, (whole, bolt)     # the pocket's walls, not the 6 x 3 mm boss patch


if __name__ == "__main__":
    test_a_seated_body_bears_on_its_whole_wall_not_only_beside_a_boss()
    print("all 1 passed")
