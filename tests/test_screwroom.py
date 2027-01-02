"""Parts make way for the screws that close a case (shells.screw_columns, enclosure._made_way; #207)."""
# ci-group: enclosure
import numpy as np
import pytest

from loadpath import shells
from loadpath.enclosure import _made_way

# a screw goes into a 42 x 30 x 15 mm pod with 6 mm edges (the band pod's) only near its corners' middles
SPLIT = {"normal": "z", "search": "flat", "screws": {"from": "-z", "size": "M1.4"}}


def _pod(tmp_path):
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    ball = m3d.Manifold.sphere(6.0, 64)
    m = m3d.Manifold.batch_hull([ball.translate((x, y, z)) for x in (-15, 15) for y in (-9, 9) for z in (-1.5, 1.5)])
    trimesh_from_manifold(m).export(tmp_path / "pod.stl")
    return {"name": "pod", "designSpace": {"type": "mesh", "path": "pod.stl"}, "skin": {"thickness": 1.0}, "material": "tpu88a",
            "process": "sls", "keepOut": []}


def _board(lo, hi):
    return [{"id": "board", "shape": {"type": "box", "min": lo, "max": hi}}]


def test_two_columns_stand_across_from_each_other_where_a_board_left_no_room(tmp_path):
    study = _pod(tmp_path)
    got = shells.screw_columns(study, SPLIT, _board([-16, -9, -5], [16, 9, -3.8]), str(tmp_path))
    assert not got["room"] and len(got["posts"]) == 2
    a, b = (np.array(q["center"]) for _i, q in got["posts"])
    assert np.linalg.norm(a[:2] - b[:2]) > 30.0                       # at two corners, not side by side
    assert all(abs(q["center"][0]) < 16.5 and abs(q["center"][1]) < 10.5 and q["r"] == pytest.approx(2.3) for _i, q in got["posts"])
    # a cut with room for the head below it and the thread above
    assert -3.0 <= got["at"] <= 2.4


def test_a_board_out_of_the_way_leaves_the_layout_alone(tmp_path):
    study = _pod(tmp_path)
    assert shells.screw_columns(study, SPLIT, _board([-9, -12, -5], [9, 12, -3.8]), str(tmp_path)) == {"room": True, "posts": []}


def test_nothing_is_said_where_no_screw_was_asked(tmp_path):
    study = _pod(tmp_path)
    for split in ({"normal": "z"}, {"normal": "z", "screws": False}, {"screws": {"from": "-z"}}):
        assert shells.screw_columns(study, split, [], str(tmp_path)) is None
    r = {"study": study, "report": {}, "mounting": {"items": []}}
    assert _made_way(r, {"split": {"normal": "z"}}, None, str(tmp_path)) is None


def test_a_face_too_shallow_for_a_screw_gets_no_columns(tmp_path):
    study = _pod(tmp_path)
    split = {**SPLIT, "at": 5.0}                                      # 2.5 mm over the cut: no thread goes in
    got = shells.screw_columns(study, split, [], str(tmp_path))
    assert got == {"room": False, "posts": []}
