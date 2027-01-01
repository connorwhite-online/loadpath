"""The change benchmark's edits do what they say on a part with known answers, and an arm cannot pass itself.

Run: `python3 -m pytest tests/test_changes_harness.py`
"""
# ci-group: study
import json
import sys

import numpy as np
import pytest
import trimesh

from loadpath.evals.changes import edits, prompts, run

R, T, L = 2.5, 6.0, 60.0      # hole radius, plate thickness, plate length


def _cyl(x, y, r, z0=0.0, z1=T):
    return edits._solid({"type": "cylinder", "p0": [x, y, z0], "p1": [x, y, z1], "r": r})


@pytest.fixture
def plate(tmp_path):
    """A 60 x 20 x 6 plate held at one hole and pushed at the other, written as cadimport writes a part."""
    box = trimesh.creation.box(bounds=[[0, 0, 0], [L, 20, T]])
    cut = lambda m, x: trimesh.boolean.difference([m, _cyl(x, 10, R, -1, T + 1)], engine="manifold")  # noqa: E731
    cut(cut(box, 10), 50).export(tmp_path / "space.stl")
    study = {"name": "plate", "designSpace": [{"type": "mesh", "path": "space.stl"}], "preserve": [], "keepOut": [],
             "material": "pla", "process": "fdm", "goal": {"safetyFactor": 2.0}, "supports": [{"region": "a-hole"}],
             "loadCases": [{"name": "pull", "loads": [{"region": "b-hole", "force": [30.0, 0.0, -10.0]}]}]}
    for name, x in (("a", 10.0), ("b", 50.0)):
        cut(_cyl(x, 10, 5.0), x).export(tmp_path / f"{name}-keep.stl")
        study["preserve"].append({"id": f"{name}-keep", "shape": {"type": "mesh", "path": f"{name}-keep.stl"}})
        study["keepOut"].append({"id": f"{name}-hole", "shape": {"type": "subtract", "shapes": [
            {"type": "cylinder", "p0": [x, 10.0, -0.5], "p1": [x, 10.0, T + 0.5], "r": R},
            {"type": "mesh", "path": f"{name}-keep.stl"}]}})
    return study, str(tmp_path)


def _hole(study, i):
    return study["keepOut"][i]["shape"]["shapes"][0]


def test_move_hole_moves_the_loaded_hole_by_its_diameter_and_closes_the_old_one(plate):
    study, d = plate
    before = json.dumps(study)
    new, text = edits.apply("move-hole", study, d)
    assert json.dumps(study) == before                      # the baseline study is not touched
    old, now = np.array(_hole(study, 1)["p0"]), np.array(_hole(new, 1)["p0"])
    assert np.linalg.norm(now - old) == pytest.approx(2 * R) and _hole(new, 0) == _hole(study, 0)
    part, was = edits.space_mesh(new, d), edits.space_mesh(study, d)
    assert part.is_watertight and part.body_count == 1
    # the hole's volume is only moved, and the old axis is solid while the new one is air
    assert part.volume == pytest.approx(was.volume, rel=2e-3)
    mid = np.array([0, 0, T / 2])
    assert part.contains([old * [1, 1, 0] + mid])[0] and not part.contains([now * [1, 1, 0] + mid])[0]
    assert "5.0 mm" in text and new["preserve"][1]["shape"]["path"] == _path(new, 1)


def _path(study, i):
    return study["keepOut"][i]["shape"]["shapes"][1]["path"]


def test_a_hole_with_a_pin_through_it_is_not_moved(plate):
    study, d = plate
    study["keepOut"].append({"id": "pin", "shape": {"type": "cylinder", "p0": [50, 10, -5], "p1": [50, 10, 12], "r": R}})
    new, _ = edits.apply("move-hole", study, d)
    assert _hole(new, 1) == _hole(study, 1) and _hole(new, 0) != _hole(study, 0)


def test_stretch_lengthens_the_part_and_keeps_holes_round(plate):
    study, d = plate
    new, _ = edits.apply("stretch-10", study, d)
    part = edits.space_mesh(new, d)
    assert part.is_watertight and part.extents == pytest.approx([1.1 * L, 20, T], abs=1e-3)
    gap = np.array(_hole(new, 1)["p0"]) - np.array(_hole(new, 0)["p0"])
    assert 40 < gap[0] < 46 and _hole(new, 1)["r"] == R
    # each seat is only moved: same volume, same size
    for i in (0, 1):
        a, b = (trimesh.load(f"{d}/{s['preserve'][i]['shape']['path']}") for s in (study, new))
        assert b.volume == pytest.approx(a.volume, rel=1e-4) and b.extents == pytest.approx(a.extents, abs=1e-3)
    ring = part.vertices[np.abs(np.linalg.norm(part.vertices[:, :2] - _hole(new, 1)["p0"][:2], axis=1) - R) < 0.02]
    assert len(ring) >= 96


def test_stretch_map_is_rigid_on_interfaces_and_refuses_a_part_with_no_gap():
    f = edits.stretch_map([[2, 4], [6, 8]], 0.0, 10.0, 1.0)
    x = np.array([0.0, 2, 4, 6, 8, 10])
    assert np.diff(f(x))[[1, 3]] == pytest.approx(2.0) and f(x)[-1] == pytest.approx(11.0)
    assert edits.stretch_map([[0, 9.5]], 0.0, 10.0, 1.0) is None


def test_loads_and_material(plate):
    study, d = plate
    assert edits.apply("load-x2", study, d)[0]["loadCases"][0]["loads"][0]["force"] == [60.0, 0.0, -20.0]
    side = edits.apply("load-side", study, d)[0]["loadCases"]
    f = np.array(side[1]["loads"][0]["force"])
    assert len(side) == 2 and np.linalg.norm(f) == pytest.approx(np.hypot(30, 10)) and abs(f[1]) == 30
    assert edits.apply("material-abs", study, d)[0]["material"] == "abs"
    metal = edits.apply("material-abs", dict(study, material="alsi10mg", process="lpbf"), d)[0]
    assert (metal["material"], metal["process"]) == ("abs", "fdm")


def test_the_validator_decides_not_the_arm(plate, tmp_path):
    study, d = plate
    work = tmp_path / "work"
    work.mkdir()
    path = tmp_path / "move-hole.json"
    path.write_text(json.dumps(edits.apply("move-hole", study, d)[0]))
    # the unchanged part under the changed study: its hole is in the wrong place, whatever its maker says
    edits.space_mesh(study, d).export(work / "part.stl")
    v = run._validate(str(path), str(work), (10_000, 20_000))
    assert not v["pass"] and any("keep-outs" in f or "missing" in f for f in v["failures"])
    assert len(v["readings"]) == 2
    row = {"part": "plate", "arm": "loadpath", "change": "move-hole", "seconds": 60.0, "peakGB": 1.0,
           "claims": {"passes": True}, **{k: v.get(k) for k in ("pass", "mass", "safetyFactor", "failures")}}
    assert "FAIL" in run._line(row) and "itself says pass" in run._line(row)
    assert "| loadpath | 0/1 | 0 | 1.0 | 1.0 | 1.0 |" in run.table([row])


def test_a_change_the_solid_envelope_cannot_take_is_counted_apart():
    row = lambda arm, change, ok, why=(): {"part": "p", "arm": arm, "change": change, "pass": ok, "mass": 1.0,  # noqa: E731
                                           "safetyFactor": 1.6, "failures": list(why)}
    t = run.table([row("cad-edit", "load-x2", False, ["SF 1.60 < 2.0 in 'a'"]), row("cad-edit", "move-hole", True),
                   row("loadpath", "load-x2", False, ["no part.stl"]), row("loadpath", "move-hole", True)])
    assert "too weak for: p load-x2 (SF 1.60)" in t and "| loadpath | 1/2, 1/1 |" in t


def test_a_pass_needs_the_whole_safety_factor_and_a_near_miss_is_counted_apart():
    def row(sf, *why):
        return dict(run.strict({"cases": [{"name": "a", "safetyFactor": 3.0}, {"name": "b", "safetyFactor": sf}],
                                "failures": list(why)}, 2.0), part="p", arm="loadpath", change="stretch-10", safetyFactor=sf)
    ok, near, low, other = row(2.0), row(1.996), row(1.5, "SF 1.50 < 2.0 in 'b'"), row(1.9, "2 bodies")
    assert [r["pass"] for r in (ok, near, low, other)] == [True, False, False, False]
    assert [r["nearMiss"] for r in (ok, near, low, other)] == [False, True, False, False]
    assert near["failures"] == ["SF 1.996 < 2.0 in 'b'"] and "| near miss |" in run._line(near)
    assert "| loadpath | 1/4 | 1 |" in run.table([ok, near, low, other])


def test_the_lowest_reading_decides_and_a_part_that_moves_with_the_grid_says_so():
    read = lambda sf, *why: {"safetyFactor": sf, "cases": [{"name": "a", "safetyFactor": sf}], "failures": list(why)}  # noqa: E731
    v = run.strict(run.lowest([read(2.5), read(1.9)]), 2.0)
    assert v["nearMiss"] and v["safetyFactor"] == 1.9 and v["readings"] == [2.5, 1.9]
    assert "not settled, 1.90 to 2.50 by grid" in run._line(dict(v, part="p", arm="loadpath", change="load-x2"))
    assert "not settled" not in run._line(dict(run.strict(run.lowest([read(2.1), read(2.2)]), 2.0), part="p", arm="cad-edit", change="a"))
    dead = run.strict(run.lowest([read(2.5), {"failures": ["verify failed: x"]}]), 2.0)
    assert not dead["pass"] and dead["failures"] == ["verify failed: x"]


def test_repeats_show_the_spread_and_count_every_run():
    rows = [{"part": "p", "arm": "loadpath", "change": "move-hole", "run": k, "pass": ok, "nearMiss": not ok, "mass": m,
             "safetyFactor": sf, "seconds": 60.0 * k} for k, ok, m, sf in ((1, True, 10.0, 2.1), (2, False, 12.5, 1.95))]
    t = run.table(rows)
    assert "| p | move-hole | loadpath | 1/2 | 1 | 10.0 to 12.5 | 1.95 to 2.10 | 1.0 to 2.0 |" in t
    assert "| loadpath | 1/2 | 1 |" in t and "repeated" not in run.table(rows[:1])


def test_held_out_parts_need_the_flag_and_every_part_says_where_its_load_comes_from(capsys):
    from loadpath.evals.changes.cases import CASES, HELD_OUT
    from loadpath.evals.truth import fetch

    m = fetch.load_manifest()
    known = {c["id"] for c in m["cases"] if c.get("import")}
    assert known.isdisjoint(c["id"] for c in CASES) and set(HELD_OUT) <= known | {c["id"] for c in CASES}
    assert all(c["source"] in {s["id"] for s in m["sources"]} and "ASSUMED" in c["physics"] for c in CASES)
    with pytest.raises(SystemExit):
        run.main([HELD_OUT[0]])
    assert "--held-out" in capsys.readouterr().err


def test_a_kept_part_speaks_through_rebuild_json(tmp_path):
    assert run._claims(str(tmp_path)) is None
    rec = {"mass": {"before": 10.0, "after": 10.0}, "validator": {"passes": True, "margin": 1.05}}
    (tmp_path / "rebuild.json").write_text(json.dumps(rec))
    assert run._claims(str(tmp_path)) == {"passes": True, "mass": 10.0, "margin": 1.05}


def test_measured_counts_the_whole_process_tree_and_stops_at_the_limit(tmp_path):
    child = "b = bytearray(300_000_000); import time; time.sleep(1.5)"
    m = run.measured([sys.executable, "-c", f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"],
                     str(tmp_path / "log"), 60, every=0.2)
    assert m["status"] == "ok" and 0.28 < m["peakGB"] < 0.6
    m = run.measured([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path / "log"), 0.5)
    assert m["status"].startswith("stopped") and m["seconds"] < 10


def test_a_run_is_stopped_before_the_box_is_out_of_memory(tmp_path, monkeypatch):
    from loadpath import membudget

    monkeypatch.setattr(membudget, "free_bytes", lambda: 1e8)
    m = run.measured([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path / "log"), 60)
    assert m["status"] == "stopped: out of memory" and m["seconds"] < 10


def test_agent_prompts_carry_every_number_the_validator_uses(plate):
    from loadpath.spec import study_from_dict

    study, d = plate
    mat = study_from_dict(study, base_dir=d).material
    texts = [prompts.change(a, study, mat, "Every load doubles.") for a in run.AGENTS]
    for t in texts:
        assert "Safety factor 2 " in t and f"{mat.strength_z:g} MPa across layers" in t and '"b-hole"' in t
    assert "Do not use or install loadpath" in " ".join(texts[0].split())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_an_edit_that_folds_the_part_is_collapsed_less_or_refused(monkeypatch):
    # so-arm-base-mount's moved hole: 58 faces crossing at 5 um, none at 2
    from loadpath import buildcheck

    said = iter([False, True])
    monkeypatch.setattr(buildcheck, "sound_check", lambda m: {"ok": next(said), "detail": "folds"})
    assert edits._one_body(trimesh.creation.box((10, 10, 10))).volume == pytest.approx(1000.0) and not list(said)
    monkeypatch.setattr(buildcheck, "sound_check", lambda m: {"ok": False, "detail": "folds"})
    with pytest.raises(edits.NotApplicable, match="folds"):
        edits._one_body(trimesh.creation.box((10, 10, 10)))


def test_a_design_space_that_crosses_itself_is_said_before_the_run():
    from loadpath.domain import _folded
    from loadpath.shapes import MeshShape

    a, b = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((10, 10, 10)).apply_translation((6.1, 2.3, 1.7))
    assert _folded(MeshShape(a)) is None
    assert "crosses itself" in _folded(MeshShape(trimesh.util.concatenate([a, b]), "space.stl"))
