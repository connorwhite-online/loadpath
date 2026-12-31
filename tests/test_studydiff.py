"""
Tests for the study diff (studydiff.py): stable id-keyed paths, kinds and
deltas, which stages an edit reaches, and the uniform-load-scale shortcut
(checked against a hand beam: stress and deflection are linear in the load).
Under a second. Run: `python3 tests/test_studydiff.py`.
"""
import copy
import json
import math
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


# --- why it changed (explaindiff.py): a cantilever bar whose answer is known by hand ---

def _bar(height, load, hole=10.0):
    """An 80 x 10 mm bar held at x = 0, pushed down at its tip, with two 2 mm pins through its middle: (study, mesh)."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold

    pin = lambda x: {"type": "cylinder", "center": [x, 0, 0], "axis": "y", "length": 20, "r": 1.0}
    study = {"name": "bar", "designSpace": [{"type": "box", "min": [0, -5, -10], "max": [80, 5, 10]}],
             "preserve": [{"id": "tip", "shape": {"type": "box", "min": [76, -5, -2], "max": [80, 5, 2]}}],
             "keepOut": [{"id": "pin", "shape": {"type": "union", "shapes": [pin(hole), pin(70)]}}],
             "supports": [{"shape": {"type": "box", "min": [-1, -5, -10], "max": [0.1, 5, 10]}}],
             "loadCases": [{"name": "push", "loads": [{"region": "tip", "force": [0, 0, -load]}]}],
             "material": "pla", "goal": {"safetyFactor": 2, "buckling": False}, "minMember": 3}
    m = m3d.Manifold.cube([80, 10, height]).translate([0, -5, -height / 2])
    for x in (hole, 70):
        m = m - m3d.Manifold.cylinder(20, 1, 1, 48, True).rotate([90, 0, 0]).translate([x, 0, 0])
    return study, trimesh_from_manifold(m)


def _beam_read(study):
    """Beam theory in the validator's place: SF = strength b h^2 / (6 F (L - x)), the worst of the solid sections."""
    from loadpath.spec import study_from_dict

    st = study_from_dict(study)

    def read(mesh):
        F, worst = abs(float(st.load_cases[0].loads[0].force[2])), 1e9
        for x in (1.0, 20.0, 40.0, 60.0):
            z = mesh.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0]).vertices[:, 2]
            worst = min(worst, st.material.strength * 10.0 * (z.max() - z.min()) ** 2 / (6.0 * F * (78.0 - x)))
        return st, {"safetyFactor": worst, "cases": [{"name": "push", "safetyFactor": worst, "deflection": 1.0}]}
    return read


def _explained(a, b, **kw):
    from loadpath.explaindiff import explain
    d = explain(a[0], b[0], a[1], b[1], read=_beam_read(b[0]), **kw)
    return d, {(f["feature"], f["status"]): f for f in d["features"]}


def test_a_load_change_is_why_the_root_grew():
    # SF at the root = 51 * 10 * h^2 / (6 * F * 77): 8 mm holds 35 N at 2, 100 N needs 13.5 mm
    d, f = _explained(_bar(8, 30), _bar(14, 100))
    root = f["near/pin[0]", "grown"]
    b = root["because"][0]
    assert root["required"] and (b["check"], b["case"], b["limit"]) == ("safetyFactor", "push", 2.0), root
    assert b["without"] < 2.0 <= b["now"] and b["inputs"] == ["loadCases[push].loads[0].force"]
    # the last 10 mm would hold at 8 mm: no check asks for them, and that is what it says
    assert f["near/tip", "grown"]["required"] is False and f["near/tip", "grown"]["because"] == []


def test_a_moved_hole_is_named_alone_with_its_check():
    d, f = _explained(_bar(14, 100), _bar(14, 100, hole=30.0))
    assert set(f) == {("keepOut/pin[0]", "moved")}, sorted(f)          # not the other hole of the same id
    h = f["keepOut/pin[0]", "moved"]
    assert h["moved"] == [20.0, 0.0, 0.0] and h["required"]
    b = h["because"][0]
    assert b["check"] == "keepOutIntrusion" and abs(b["without"] - math.pi * 10) < 0.3 and b["now"] < b["limit"]
    assert b["inputs"] == ["keepOut[pin].shape.shapes[0].center"]


def test_thinner_is_for_mass_and_nothing_changed_is_nothing():
    d, f = _explained(_bar(14, 100), _bar(8, 30))
    assert f and all(k[1] == "thinned" for k in f)
    for x in f.values():
        assert x["required"] is False and x["because"][0]["check"] == "mass"
        assert x["because"][0]["without"] > x["because"][0]["now"]
    same, _ = _explained(_bar(14, 100), _bar(14, 100))
    assert same["features"] == [] and same["inputsChanged"] == [] and same["belowResolution"] == 0


def test_shared_growth_says_so_and_a_cut_bar_names_the_case():
    from loadpath.explaindiff import _failing, _reading
    from loadpath.shapes import manifold_from_trimesh, trimesh_from_manifold
    from loadpath.spec import study_from_dict

    import manifold3d as m3d
    study, mesh = _bar(14, 100)
    st = study_from_dict(study)
    cut = manifold_from_trimesh(mesh) - m3d.Manifold.cube([2, 30, 30]).translate([40, -15, -15])
    got = _reading(_beam_read(study), cut, st, trimesh_from_manifold, 0.25)
    assert [(c["check"], c["case"], c["region"], c["value"]) for c in got] == [("onePiece", "push", "load/tip", 2)]
    assert _failing(got, [], [])[0]["now"] == 1
    # two readings that each pass alone but not together: explain() asks for the pair
    import numpy as np

    from loadpath import explaindiff
    a, b = _bar(8, 30), _bar(14, 100)

    def read(m):            # fails only when both ends are back at 8 mm
        z = lambda x: np.ptp(m.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0]).vertices[:, 2])
        sf = 1.0 if max(z(20), z(60)) < 10 else 3.0
        return st, {"safetyFactor": sf, "cases": [{"name": "push", "safetyFactor": sf}]}
    d = explaindiff.explain(a[0], b[0], a[1], b[1], read=read)
    j = {f["feature"]: f.get("jointly") for f in d["features"]}
    assert j["near/pin[0]"] and "near/pin[1]" in j["near/pin[0]"], j


def test_two_runs_of_a_study_kept_in_another_folder():
    """The base-mount case of evals/changes: OUT/study.json is a copy, its mesh files are beside the original."""
    import tempfile

    from loadpath.explaindiff import summary
    from loadpath.rebuild import INPUTS_FILE, explain_runs
    from loadpath.shapes import shape_from_spec, trimesh_from_manifold

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "studies"
        src.mkdir()
        for name, hole, height, load in (("a", 10.0, 14, 100), ("b", 30.0, 14, 100)):
            study, mesh = _bar(height, load, hole)
            trimesh_from_manifold(shape_from_spec(study["preserve"][0]["shape"]).to_manifold()).export(src / "tip.stl")
            study["preserve"][0]["shape"] = {"type": "mesh", "path": "tip.stl"}
            out = Path(d) / name
            out.mkdir()
            mesh.export(out / "best.stl")
            (out / "study.json").write_text(json.dumps(study))
            (out / INPUTS_FILE).write_text(json.dumps({"baseDir": str(src), "files": {}}))
            (out / "report.json").write_text(json.dumps({"best": 0, "outcomes": [{"stl": "best.stl", "mass": 1.0}]}))
        got = explain_runs(str(Path(d) / "a"), str(Path(d) / "b"), analyse=False)
    assert [f["feature"] for f in got["features"]] == ["keepOut/pin[0]"], got["features"]
    assert any("keepOutIntrusion" in line for line in summary(got))


def test_growth_nothing_needs_names_the_leaner_part():
    a, b = _bar(12, 30), _bar(14, 30)            # 30 N needs under 8 mm: the extra 2 mm are for nothing
    b[0]["minMember"] = a[0]["minMember"] = 1.5  # so 1 mm a side is a change the grid resolves
    d, f = _explained(a, b)
    assert f and all(x["required"] is False for x in f.values()), f
    assert abs(d["leaner"]["mass"] - d["mass"]["before"]) < 0.05 * d["mass"]["before"] and d["leaner"]["mass"] < d["mass"]["after"]


def test_checks_are_the_margins_terms():
    from loadpath.explaindiff import checks
    from loadpath.spec import study_from_dict
    from loadpath.study import _margin

    st = study_from_dict({**_bar(14, 100)[0], "goal": {"safetyFactor": 2, "maxDeflection": 0.5}})
    rep = {"safetyFactor": 3.0, "cases": [{"name": "push", "safetyFactor": 3.0, "deflection": 0.4}], "bucklingFactor": 2.2}
    got = checks(st, rep)
    assert {c["check"] for c in got} == {"safetyFactor", "maxDeflection", "buckling"}
    assert abs(min(c["margin"] for c in got) - _margin(st, rep)) < 1e-3
    # a term the list does not know still governs, under the name `margin`
    odd = checks(st, {**rep, "stock": {"margin": 0.4}})
    assert [c["margin"] for c in odd if c["check"] == "margin"] == [0.4]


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
