"""
select.py: faces of a CAD solid by name (needs build123d, the step extra). A block with a boss and two
holes: the selectors find the right faces, names are stable, the `faces` shape is a region.
Run: `python3 tests/test_select.py` (seconds).
"""
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CAD = '''
from build123d import *
def part(extra=False):
    with BuildPart() as p:
        Box(40, 30, 10)
        with Locations((10, 0, 5)):
            Cylinder(4, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((-10, 5, 5)):
            Hole(2)
        with Locations((-10, -8, 5)):
            Hole(3)
        if extra:
            with Locations((0, 0, -5)):
                Hole(1.5)
    return p.part
'''


def _brep(tmp, extra=False):
    from loadpath.brepio import load_brep

    (Path(tmp) / "cad.py").write_text(CAD + ("\ndef part2():\n    return part(True)\n"))
    return load_brep("cad.py:part2" if extra else "cad.py:part", tmp)


def test_selectors_pick_faces_by_what_they_are():
    from loadpath import select as S

    with tempfile.TemporaryDirectory() as tmp:
        b = _brep(tmp)
        rows = {r["name"]: r for r in S.describe(b)}
        assert S.select(b, "hole r<2.5") == [rows["hole-2"]["index"]] and rows["hole-2"]["radius"] == 2.0
        assert len(S.select(b, "hole")) == 2 and len(S.select(b, "boss")) == 1
        assert S.select(b, "hole axis:z") == S.select(b, "hole")
        top = S.select(b, "plane top largest")
        assert abs(rows["top-2"]["area"] - 1108.894) < 0.01 and top == [rows["top-2"]["index"]]   # the block's top, not the boss's
        assert S.select(b, "plane +z max:z") == [rows["top"]["index"]]                            # the boss's cap
        assert S.select(b, ["boss", "name:bottom"]) == sorted([rows["boss-1"]["index"], rows["bottom"]["index"]])
        for bad in ("sphere", "hole r>10", "wobbly"):
            try:
                S.select(b, bad)
            except ValueError as e:
                assert "matches no face" in str(e) or "not understood" in str(e)
            else:
                raise AssertionError(bad)


def test_names_hold_when_the_drawing_gains_a_feature():
    from loadpath import select as S

    with tempfile.TemporaryDirectory() as tmp:
        a = _brep(tmp)
        na = S.face_names(a)
        by_pos = {tuple(round(x, 2) for x in S.face_table(a)[i]["center"]): n for i, n in na.items()}
        b = _brep(tmp, extra=True)                      # another hole: kernel indices after it shift
        nb = S.face_names(b)
        assert len(nb) == len(na) + 1
        for i, n in nb.items():
            pos = tuple(round(x, 2) for x in S.face_table(b)[i]["center"])
            if pos in by_pos and n.startswith(("left", "right", "front", "back", "boss", "top")):
                assert by_pos[pos] == n, (pos, by_pos[pos], n)
        assert sorted(n for n in nb.values() if n.startswith("hole")) == ["hole-1", "hole-2", "hole-3"]


def test_faces_shape_is_a_region():
    from loadpath.schema import lint
    from loadpath.shapes import shape_from_spec

    with tempfile.TemporaryDirectory() as tmp:
        _brep(tmp)
        spec = {"type": "faces", "path": "cad.py:part", "select": "hole r<2.5", "pad": 0.5}
        w = shape_from_spec(spec, tmp)
        on = np.array([[-8, 5, 0], [-10, 7, 4.9]])       # on the small hole's wall
        off = np.array([[-10, 5, 0], [-10, -8 + 3, 0], [0, 0, 0]])   # its axis, the big hole's wall, the middle
        assert w.contains(on).all() and not w.contains(off).any()
        rim = shape_from_spec({**spec, "select": "plane top largest", "pad": 0.3, "rim": True}, tmp)
        assert rim.contains(np.array([[20, 0, 5], [0, 15, 5]])).all() and not rim.contains(np.array([[0, 0, 5]])).any()
        study = {"name": "x", "designSpace": {"type": "box", "min": [0, 0, 0], "max": [10, 10, 10]},
                 "supports": [{"shape": spec}], "loadCases": [{"name": "a", "loads": [{"shape": spec, "force": [0, 0, -1]}]}],
                 "material": "pa12"}
        assert not [i for i in lint(study, "study") if i["level"] == "error"], lint(study, "study")
        bad = {**study, "supports": [{"shape": {**spec, "pad": 0}}]}
        assert any(i["level"] == "error" for i in lint(bad, "study"))


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn()
            print("ok  ", name)
        except Exception:
            fails += 1
            print("FAIL", name)
            traceback.print_exc()
    sys.exit(1 if fails else 0)
