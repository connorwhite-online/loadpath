"""
Tests for the study diff (studydiff.py): stable id-keyed paths, kinds and
deltas, which stages an edit reaches, and the uniform-load-scale shortcut
(checked against a hand beam: stress and deflection are linear in the load).
Under a second. Run: `python3 tests/test_studydiff.py`.
"""
import copy
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath.studydiff import STAGES, READS, diff_studies, impact, impact_of, uniform_load_scale  # noqa: E402

CASE = json.loads((ROOT / "loadpath" / "evals" / "cases" / "arm-link.json").read_text())


def edit(fn):
    d = copy.deepcopy(CASE)
    fn(d)
    return d


def by_path(changes):
    return {c.path: c for c in changes}


def test_equal_studies_have_no_changes():
    assert diff_studies(CASE, copy.deepcopy(CASE)) == []
    assert diff_studies({"a": 2}, {"a": 2.0}) == []
    assert len(diff_studies({"a": True}, {"a": 1})) == 1


def test_paths_key_items_by_id_and_name():
    new = edit(lambda d: (d["keepOut"][2]["shape"].update(r=6.0),
                          d["loadCases"][0]["loads"][0].update(force=[0, -50, 0]),
                          d["preserve"].reverse()))
    c = by_path(diff_studies(CASE, new))
    assert set(c) == {"keepOut[cable-channel].shape.r", "loadCases[payload].loads[0].force"}, set(c)
    assert c["keepOut[cable-channel].shape.r"].delta == 1.0
    f = c["loadCases[payload].loads[0].force"]
    assert (f.kind, f.old, f.new, f.delta) == ("changed", [0, -40, 0], [0, -50, 0], [0, -10, 0])


def test_added_and_removed():
    new = edit(lambda d: (d["keepOut"].pop(0), d["keepOut"].append({"id": "x", "shape": {"type": "box"}}),
                          d.pop("symmetry"), d.update(maxIterations=50)))
    c = by_path(diff_studies(CASE, new))
    assert c["keepOut[shoulder-bearing]"].kind == "removed" and c["keepOut[x]"].kind == "added"
    assert c["symmetry"].kind == "removed" and c["maxIterations"].kind == "added" and c["maxIterations"].new == 50


def test_items_without_ids_use_the_index_and_type_changes_are_changes():
    c = diff_studies({"designSpace": [{"min": [0, 0, 0]}], "m": "pa12"}, {"designSpace": [{"min": [0, 0, 1]}], "m": 3})
    d = by_path(c)
    assert d["designSpace[0].min"].delta == [0, 0, 1] and d["m"].delta is None


def test_impact_follows_what_the_code_reads():
    def stages(fn):
        return impact_of(diff_studies(CASE, edit(fn)), edit(fn))
    assert stages(lambda d: d.update(description="x")) == set()
    assert stages(lambda d: d["keepOut"][2]["shape"].update(r=6.0)) == set(STAGES)
    assert stages(lambda d: d["goal"].update(safetyFactor=4.0)) == set(STAGES[1:])
    assert stages(lambda d: d.update(slicer={"layerHeight": 0.2})) == {"slice"}
    assert stages(lambda d: d.update(buildSim={"process": "fdm"})) >= {"optimize", "buildsim"}
    assert stages(lambda d: d.update(casting={"process": "sand"})) >= {"castability"}
    assert stages(lambda d: d.update(someNewBlock=1)) == set(STAGES)        # unknown: assume the worst
    d = edit(lambda d: d.update(goal={**d["goal"], "minimize": "printTime"}, slicer={}))
    assert impact("slicer.layerHeight", d) == {"slice", "buildsim", "castability"}
    assert impact("slicer.layerHeight", CASE) == {"slice"}


def test_table_names_only_stages():
    assert all(v <= set(STAGES) for v in READS.values())


def test_uniform_load_scale():
    s = uniform_load_scale(CASE, edit(lambda d: [ld.update(force=[x * 1.5 for x in ld["force"]])
                                                 for c in d["loadCases"] for ld in c["loads"]]))
    assert s is not None and abs(s.factor - 1.5) < 1e-12 and abs(s.safety_factor - 1 / 1.5) < 1e-12
    # linear: a cantilever's tip deflection PL^3/3EI and stress PL c/I rescale by the load's factor
    E, I, L, c = 2000.0, 100.0, 140.0, 3.0
    d1, s1 = 40 * L**3 / (3 * E * I), 40 * L * c / I
    d2, s2 = 60 * L**3 / (3 * E * I), 60 * L * c / I
    assert abs(d2 / d1 - 1.5) < 1e-12 and abs(s2 / s1 - 1.5) < 1e-12


def test_not_a_uniform_scale():
    def scaled(d, k=2.0, only=None):
        for i, c in enumerate(d["loadCases"]):
            if only is None or i == only:
                for ld in c["loads"]:
                    ld["force"] = [x * k for x in ld["force"]]
    assert uniform_load_scale(CASE, CASE) is None
    assert uniform_load_scale(CASE, edit(lambda d: scaled(d, only=0))) is None           # one case only
    assert uniform_load_scale(CASE, edit(lambda d: (scaled(d), d["goal"].update(safetyFactor=2)))) is None
    assert uniform_load_scale(CASE, edit(lambda d: (scaled(d), d["loadCases"][0]["loads"][0].update(region="x")))) is None
    assert uniform_load_scale(CASE, edit(lambda d: scaled(d, k=-1.0))) is None
    assert uniform_load_scale(CASE, edit(lambda d: (scaled(d), d["loadCases"][1]["loads"][0].update(force=[0, 0, 0])))) is None
    # a weight does not scale with the loads; a hit is not a force
    both = (edit(lambda d: d.update(gravity=[0, 0, -9810])), edit(lambda d: (d.update(gravity=[0, 0, -9810]), scaled(d))))
    assert uniform_load_scale(*both) is None
    assert uniform_load_scale(CASE, edit(lambda d: (scaled(d), d["loadCases"][0].update(impact={"energy": 1})))) is None


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main():
    failures = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    if failures:
        print(f"\n{failures}/{len(TESTS)} FAILED")
        sys.exit(1)
    print(f"\nall {len(TESTS)} passed")


if __name__ == "__main__":
    main()
