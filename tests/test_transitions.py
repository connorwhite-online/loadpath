# ci-group: resurface
"""The joint between a kept pad and the grown body: drawn joints pass, torn ones and over-long bare plates do not."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

pytest.importorskip("embreex")
pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.spec import study_from_dict  # noqa: E402
from loadpath.transitions import RAGGED, TORN, transitions  # noqa: E402


def _box(lo, hi):
    return trimesh.creation.box(bounds=[lo, hi])


def _study(force=-10.0, preserve=True):
    pad = {"id": "pad", "shape": {"type": "box", "min": [0, 0, 0], "max": [30, 30, 2]}}
    return study_from_dict({
        "name": "pad", "designSpace": [{"type": "box", "min": [-10, -10, 0], "max": [40, 40, 30]}],
        "preserve": [pad] if preserve else [], "material": "pa12", "goal": {"safetyFactor": 2.0},
        "supports": [{"shape": {"type": "box", "min": [0, 0, 28], "max": [30, 30, 30]}}],
        "loadCases": [{"name": "push", "loads": [{"shape": pad["shape"], "force": [0, 0, force]} if not preserve
                                                 else {"region": "pad", "force": [0, 0, force]}]}]})


def _part(*body):
    return trimesh.boolean.union([_box([0, 0, 0], [30, 30, 2]), *body], engine="manifold")


def _pad(part, **kw):
    return transitions(_study(**kw), part)["regions"][0]


def test_drawn_joints_pass():
    for body in (_box([0, 0, 1], [30, 30, 20]),          # flush
                 _box([1, 1, 1], [29, 29, 20]),          # one land all round
                 _box([-5, 10, 0], [35, 14, 20])):       # a rib across
        r = _pad(_part(body))
        assert r["ok"] and r["raggedShare"] < 0.02, r


def test_wandering_edge_fails():
    teeth = [_box([x, d, 1], [x + 1, 15, 6]) for x, d in zip(range(30), [0.5, 1.5, 2.5, 1.0] * 8)]
    more = [_box([x, 15, 1], [x + 1, 30 - d, 6]) for x, d in zip(range(30), [0.5, 1.5, 2.5, 1.0] * 8)]
    r = _pad(_part(_box([0, 14, 1], [30, 16, 6]), *teeth, *more))
    assert not r["ok"] and r["raggedShare"] > RAGGED and "ragged" in r["why"][0], r
    assert min(r["at"][1], 30 - r["at"][1]) < 0.1


def test_a_drawn_neighbour_is_no_edge_of_the_body():
    """A drawn wing that slopes down a drawn wall, with nothing grown: the distance from the wall's edge to the wing changes, and nothing
    is ragged. What does grow over that face is read as before."""
    wall = {"type": "box", "min": [0, 0, 0], "max": [30, 4, 12]}
    wing = _box([0, 0, 0], [30, 4, 4]).apply_transform(trimesh.transformations.rotation_matrix(np.radians(-20), [0, 1, 0], [0, 0, 12])) \
        .apply_translation([0, 3, -4.5])
    wing = trimesh.boolean.intersection([wing, _box([0, 0, 0], [30, 30, 12])], engine="manifold")
    from loadpath.shapes import MeshShape
    from loadpath.spec import Region
    st = study_from_dict({
        "name": "wing", "designSpace": [{"type": "box", "min": [-10, -10, 0], "max": [40, 40, 30]}], "preserve": [{"id": "wall", "shape": wall}],
        "material": "pa12", "goal": {"safetyFactor": 2.0}, "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [30, 30, 1]}}],
        "loadCases": [{"name": "push", "loads": [{"region": "wall", "force": [0, 0, -10]}]}]})
    st.preserve.append(Region("wing", MeshShape(wing)))
    drawn = trimesh.boolean.union([_box([0, 0, 0], [30, 4, 12]), wing], engine="manifold")
    rows = transitions(st, drawn)["regions"]
    assert all(r["ok"] and r["ragged"] == 0.0 for r in rows), rows
    teeth = [_box([x, 3, 12 - d - 3], [x + 1, 4.6, 12 - d]) for x, d in zip(range(30), [0.5, 1.5, 2.5, 1.0] * 8)]
    worse = trimesh.boolean.union([_box([0, 0, 0], [30, 4, 12]), wing, *teeth], engine="manifold")
    assert transitions(st, worse)["regions"][0]["ragged"] > 15.0


def test_chips_fail():
    rng = np.random.default_rng(0)
    chips = [_box([31 + .5 * i, 5 + .5 * j, 0], [31.5 + .5 * i, 5.5 + .5 * j, 2.5 + rng.uniform(0, .5)]) for i in range(3) for j in range(20)]
    r = _pad(_part(_box([0, 0, 1], [30, 30, 20]), _box([29, 4, 0], [34, 16, 2.4]), *chips))
    assert r["tornPatch"] >= TORN and "torn" in r["why"][0], r


def test_bare_plate_is_judged_by_what_it_carries():
    part = _part(_box([0, 0, 1], [10, 30, 20]))          # 20 mm of a 2 mm plate stands bare
    light, heavy = _pad(part), _pad(part, force=-2000.0)
    assert light["ok"] and light["barePlates"][0]["reach"] == pytest.approx(20, abs=1), light
    assert light["barePlates"][0]["bareArea"] == pytest.approx(600, rel=0.05)
    assert not heavy["ok"] and heavy["why"][0].startswith("bare plate"), heavy
    p = 2000.0 / 900
    assert heavy["barePlates"][0]["carries"] == pytest.approx(2 * np.sqrt(_study().material.strength / (6 * p)), abs=0.06)


def test_a_shell_is_no_plate():
    # an enclosure's skin is the body itself: a 24 mm2 strip of a Raspberry Pi case's was read as a pad 48 mm past it
    study = _study(force=-2000.0)
    study.preserve[0].id = "skin"
    r = transitions(study, _part(_box([0, 0, 1], [10, 30, 20])))["regions"][0]
    assert r["ok"] and not r["barePlates"], r


def test_nothing_kept_passes():
    assert transitions(_study(preserve=False), _box([0, 0, 0], [30, 30, 20]))["ok"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_two_pads_of_one_region_share_its_load():
    # a board's ledges are one region: each was read as if it carried the board alone, so a 3.5 mm ledge of a dev board's case failed at 2.3
    study = _study(force=-2000.0)
    raw = [{"type": "box", "min": [0, 0, 0], "max": [30, 30, 2]}, {"type": "box", "min": [0, 60, 0], "max": [30, 90, 2]}]
    two = study_from_dict({"name": "pads", "designSpace": [{"type": "box", "min": [-10, -10, 0], "max": [40, 100, 30]}],
                           "preserve": [{"id": "pad", "shape": {"type": "union", "shapes": raw}}], "material": "pa12", "goal": {"safetyFactor": 2.0},
                           "supports": [{"shape": {"type": "box", "min": [0, 0, 28], "max": [30, 90, 30]}}],
                           "loadCases": [{"name": "push", "loads": [{"region": "pad", "force": [0, 0, -2000.0]}]}]})
    one = transitions(study, _part(_box([0, 0, 1], [10, 30, 20])))["regions"][0]["barePlates"][0]
    both = trimesh.boolean.union([_part(_box([0, 0, 1], [10, 30, 20])), _box([0, 60, 0], [30, 90, 2]), _box([0, 60, 1], [10, 90, 20]), _box([0, 0, 18], [10, 90, 20])], engine="manifold")
    r = transitions(two, both)["regions"][0]
    assert len(r["barePlates"]) == 2 and all(q["carries"] == pytest.approx(one["carries"] * np.sqrt(2), abs=0.1) for q in r["barePlates"]), r
