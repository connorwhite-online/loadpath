"""
Stable face names (facenames.py): faces take the study's region ids, survive a rebuild that leaves them
where they were, and `faces-diff` says what moved, resized, went or is new. Small and fast; needs
loadpath[step]. Run: `python3 tests/test_facenames.py`.
"""
import copy
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import facenames as fn
from loadpath import step as S
from loadpath.spec import study_from_dict

CASE = json.loads((ROOT / "loadpath" / "evals" / "cases" / "bell-crank.json").read_text())


def _part(study, extra=0.0):
    """A bell crank as the export builds one: a web between the bosses (stand-in for the organic body),
    the preserved bosses, the pins cut; `extra` thickens the web."""
    U = lambda xs: S._bool("union", xs)
    from loadpath.shapes import Box
    web = S._exact(Box([0, -3, -2.5 - extra], [60, 3, 2.5 + extra]), 0)
    body = U([web] + [S._exact(r.shape, 0) for r in study.preserve])
    return S._bool("subtract", [body] + [S._exact(r.shape, 0) for r in study.keep_out])


def _table(case=CASE, extra=0.0):
    study = study_from_dict(case)
    return study, fn.name_faces(_part(study, extra), study)


def test_names_come_from_study_ids_not_indices():
    _, t = _table()
    names = set(t["faces"])
    assert {"keepOut/pivot-pin", "keepOut/a-pin", "keepOut/b-pin"} <= names, names
    assert {"preserve/a-boss", "preserve/a-boss:top", "preserve/a-boss:bottom"} <= names, names
    assert not any(re.search(r"\d{3}", n) for n in names)
    assert t["faces"]["keepOut/a-pin"]["radius"] == 4.075
    assert t["aliases"]["support/pivot-pin"] == ["keepOut/pivot-pin"]
    assert t["aliases"]["load/a-pin"] == ["keepOut/a-pin"]


def test_step_file_carries_the_names():
    study = study_from_dict(CASE)
    shape = _part(study)
    t = fn.name_faces(shape, study)
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "p.step")
        S.write_step(shape, path, name="p", face_names=t["byFace"])
        text = Path(path).read_text()
        assert "ADVANCED_FACE('keepOut/pivot-pin'" in text and "ADVANCED_FACE('preserve/b-boss'" in text
        back = S.read_step(path)
        assert S.shape_valid(back)
        side = Path(fn.write_sidecar(path, t))
        assert json.loads(side.read_text())["faces"]["keepOut/b-pin"]["axis"] is not None


def test_diff_moved_resized_gone_new():
    _, a = _table()
    moved = copy.deepcopy(CASE)
    moved["keepOut"][1]["shape"]["center"] = [64, 0, 0]
    moved["preserve"][1]["shape"]["center"] = [64, 0, 0]
    _study_b, b = _table(moved)
    d = fn.diff({"tolerance": a["tolerance"], "faces": a["faces"], "aliases": a["aliases"]},
                {"tolerance": b["tolerance"], "faces": b["faces"], "aliases": b["aliases"]})
    assert "keepOut/a-pin" in [m["name"] for m in d["moved"]]
    assert abs(next(m for m in d["moved"] if m["name"] == "keepOut/a-pin")["delta"] - 4.0) < 0.05
    assert "keepOut/pivot-pin" in d["same"] and "keepOut/b-pin" in d["same"]
    assert d["references"]["support/pivot-pin"] == "survives"
    bigger = copy.deepcopy(CASE)
    bigger["keepOut"][2]["shape"]["r"] = 5
    _, c = _table(bigger)
    d2 = fn.diff(a, c)
    assert "keepOut/b-pin" in [m["name"] for m in d2["resized"]]
    gone = copy.deepcopy(CASE)
    del gone["keepOut"][2], gone["supports"][1]
    _, g = _table(gone)
    d3 = fn.diff(a, g)
    assert "keepOut/b-pin" in d3["gone"] and d3["references"]["support/b-pin"] == "gone"


def test_rebuild_record_reads_two_sidecars():
    _, a = _table()
    _, b = _table(extra=0.5)
    with tempfile.TemporaryDirectory() as d:
        for sub, t in (("prev", a), ("new", b)):
            (Path(d) / sub).mkdir()
            fn.write_sidecar(str(Path(d) / sub / "best.step"), t)
        rec = fn.rebuild_record(str(Path(d) / "new"), str(Path(d) / "prev"))
        assert rec["available"] and rec["survive"]["named"] == rec["survive"]["namedTotal"]
        none = fn.rebuild_record(str(Path(d) / "new"), str(Path(d) / "missing"))
        assert none["available"] is False


PLATE = {"name": "plate", "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [60, 30, 6]}],
         "preserve": [{"id": "pad", "shape": {"type": "box", "min": [0, 0, 0], "max": [20, 30, 6]}}],
         "keepOut": [{"id": "screws", "shape": {"type": "union", "shapes": [
             {"type": "cylinder", "center": [x, 15, 3], "axis": "z", "length": 10, "r": 2} for x in (10, 50)]}}],
         "supports": [{"region": "screws"}], "material": "pla", "goal": {"safetyFactor": 2},
         "loadCases": [{"name": "push", "loads": [{"region": "pad", "force": [0, 0, -10]}]}]}


def _plate(case, flush=True):
    """The pad and a body beside it: as high as the pad (their tops are one face) or 1 mm lower (two faces)."""
    from loadpath.shapes import Box
    study = study_from_dict(case)
    x1 = case["designSpace"][0]["max"][0]
    body = S._exact(Box([0 if flush else 20, 0, 0], [x1, 30, 6 if flush else 5]), 0)
    solid = body if flush else S._bool("union", [body, S._exact(study.preserve[0].shape, 0)])
    return fn.name_faces(S._bool("subtract", [solid] + [S._exact(s, 0) for s in study.keep_out[0].shape.shapes]), study)


def test_each_hole_of_a_union_and_the_envelope_have_their_own_names():
    a = _plate(PLATE)
    assert {"keepOut/screws[0]", "keepOut/screws[1]", "envelope:top", "envelope:right"} <= set(a["faces"]), set(a["faces"])
    assert a["aliases"]["support/screws"] == a["aliases"]["keepOut/screws"] == ["keepOut/screws[0]", "keepOut/screws[1]"]
    moved = copy.deepcopy(PLATE)
    moved["keepOut"][0]["shape"]["shapes"][1]["center"][0] = 40
    d = fn.diff(a, _plate(moved))
    assert [(m["name"], m["delta"]) for m in d["moved"] if m["name"].startswith("keepOut")] == [("keepOut/screws[1]", 10.0)]
    # a 10% stretch and another material keep every name
    long = copy.deepcopy(PLATE)
    long["designSpace"][0]["max"][0], long["material"] = 66, "petg"
    d = fn.diff(a, _plate(long))
    assert d["survive"]["named"] == d["survive"]["namedTotal"] and not d["new"] and "gone" not in d["references"].values()


def test_holes_cut_out_of_a_union_are_told_apart():
    # an imported bolt pattern: four cylinders less the pads they end on (evals/changes, so-arm-base-mount-stall)
    from loadpath.explaindiff import _path_of
    case = copy.deepcopy(PLATE)
    holes = case["keepOut"][0]["shape"]
    case["keepOut"][0]["shape"] = {"type": "subtract", "shapes": [holes, {"type": "box", "min": [0, 0, -9], "max": [60, 30, -8]}]}
    names = [r["name"] for r in fn._regions(study_from_dict(case)) if r["kind"] == "keepOut"]
    assert names == ["keepOut/screws[0.0]", "keepOut/screws[0.1]"]
    assert _path_of(names[1]) == "keepOut[screws].shape.shapes[0].shapes[1]"


def test_a_flat_keeps_its_name_when_the_body_grows_flush():
    flush, apart = _plate(PLATE), _plate(PLATE, flush=False)
    assert flush["aliases"]["preserve/pad:top"] == ["envelope:top"] and "preserve/pad:top" in apart["faces"]
    d = fn.diff(apart, flush)
    assert "preserve/pad:top" not in d["gone"] and d["renamed"]["preserve/pad:top"] == ["envelope:top"]
    assert fn.diff(flush, apart)["references"]["preserve/pad:top"] == "survives"

    # a boss whose top the body grew a little past, flush: still the boss's face, told from the plate's and the other's
    case = {**PLATE, "preserve": [{"id": "boss", "shape": {"type": "union", "shapes": [
        {"type": "cylinder", "center": [x, 15, 3], "axis": "z", "length": 6, "r": 7} for x in (10, 50)]}}],
        "loadCases": [{"name": "push", "loads": [{"region": "boss", "force": [0, 0, -10]}]}]}
    from loadpath.shapes import Box
    parts = [S._exact(Box([0, 0, 0], [60, 30, 4]), 0)] + [S._exact(Box([x - 8, 7, 0], [x + 8, 23, 6]), 0) for x in (10, 50)]
    t = fn.name_faces(S._bool("union", parts), study_from_dict(case))
    assert [t["faces"][f"preserve/boss[{i}]:top"]["area"] for i in (0, 1)] == [256.0, 256.0], t["faces"].keys()
    assert t["aliases"]["envelope:top"] == ["preserve/boss[0]:top", "preserve/boss[1]:top"]


TESTS = [test_each_hole_of_a_union_and_the_envelope_have_their_own_names,
         test_holes_cut_out_of_a_union_are_told_apart, test_a_flat_keeps_its_name_when_the_body_grows_flush, test_names_come_from_study_ids_not_indices, test_step_file_carries_the_names,
         test_diff_moved_resized_gone_new, test_rebuild_record_reads_two_sidecars]

if __name__ == "__main__":
    if not S.available():
        print("skipped: OpenCascade not installed")
        sys.exit(0)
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
