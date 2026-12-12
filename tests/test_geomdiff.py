"""
Tests for geomdiff.py: two boxes with a drilled hole, the hole moved. Run:
`python3 tests/test_geomdiff.py`.
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from loadpath.geomdiff import diff_pitch, geometry_diff  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402

R, H = 4.0, 10.0


def _study(hole_x, min_member=2.0):
    return study_from_dict({
        "name": "plate",
        "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [60, 30, H]}],
        "preserve": [{"id": "boss", "shape": {"type": "cylinder", "center": [hole_x, 15, H / 2], "axis": "z",
                                              "length": H, "r": 7}}],
        "keepOut": [{"id": "pin-hole", "shape": {"type": "cylinder", "center": [hole_x, 15, H / 2], "axis": "z",
                                                 "length": H + 2, "r": R}}],
        "supports": [{"region": "pin-hole"}],
        "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [58, 0, 0], "max": [60, 30, H]},
                                                  "force": [10, 0, 0]}]}],
        "material": "pla", "goal": {"safetyFactor": 2}, "minMember": min_member,
        "resolution": {"pitch": 2.0},
    })


def _plate(hole_x):
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold

    box = m3d.Manifold.cube([60, 30, H])
    hole = m3d.Manifold.cylinder(H + 2, R, R, 64).translate([hole_x, 15, -1])
    return trimesh_from_manifold(box - hole)


def test_pitch_comes_from_the_study():
    a, b = _study(20, 4.0), _study(20, 6.0)
    mf = a.process.min_feature  # the process's own floor can be the smaller length
    assert abs(diff_pitch(a) - min(4.0, mf) / 2) < 1e-9
    assert abs(diff_pitch(a, b) - min(4.0, mf) / 2) < 1e-9


def test_moved_hole_is_named_after_its_id():
    sa, sb = _study(20), _study(36)
    d = geometry_diff(_plate(20), _plate(36), sa, sb)
    assert abs(d["pitch"] - diff_pitch(sa, sb)) < 1e-9 and not d["coarsened"], d["pitch"]
    exact = np.pi * R * R * H
    assert abs(d["volumeA"] - (60 * 30 * H - exact)) < 0.005 * d["volumeA"]
    # the hole moved by 16 mm (> 2R): the old hole fills, the new one empties, nothing else changes
    assert abs(d["added"] - exact) < 0.05 * exact and abs(d["removed"] - exact) < 0.05 * exact, d
    assert abs(d["volumeB"] - d["volumeA"]) < 0.02 * exact
    union = d["volumeA"] + d["added"]
    assert abs(d["iou"] - d["unchanged"] / union) < 1e-3
    assert len(d["addedPieces"]) == 1 and len(d["removedPieces"]) == 1, d
    a, r = d["addedPieces"][0], d["removedPieces"][0]
    assert a["region"] == "pin-hole" and r["region"] == "pin-hole", (a, r)
    assert a["distance"] < 1.0 and r["distance"] < 1.0
    assert abs(a["centroid"][0] - 20) < 0.5 and abs(r["centroid"][0] - 36) < 0.5
    assert abs(a["volume"] - exact) < 0.05 * exact


def test_overlapping_move_gives_two_crescents_and_identity_is_empty():
    sa, sb = _study(20), _study(23)
    d = geometry_diff(_plate(20), _plate(23), sa, sb)
    assert len(d["addedPieces"]) == 1 and len(d["removedPieces"]) == 1
    assert {p["region"] for p in d["addedPieces"] + d["removedPieces"]} == {"pin-hole"}
    assert d["addedPieces"][0]["centroid"][0] < d["removedPieces"][0]["centroid"][0]
    same = geometry_diff(_plate(20), _plate(20), sa, sa)
    assert same["added"] == 0 and same["removed"] == 0 and same["iou"] == 1.0, same


TESTS = [test_pitch_comes_from_the_study, test_moved_hole_is_named_after_its_id,
         test_overlapping_move_gives_two_crescents_and_identity_is_empty]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
    sys.exit(1 if bad else 0)
