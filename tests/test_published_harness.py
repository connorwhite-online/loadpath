"""The published-measurement harness (loadpath/evals/published): datasets are well formed, the comparison marks the
unsafe side, and the committed structural readings are what the docs say.

    python3 -m pytest -q tests/test_published_harness.py
"""
# ci-group: study
import copy

import pytest

from loadpath.evals.published import run, schema
from loadpath.evals.published.structural.models import MODELS, _notch

EVERY = [p for c in schema.categories() for p in schema.paths(c)]


@pytest.mark.parametrize("path", EVERY, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_dataset_is_well_formed_and_names_a_model(path):
    d = schema.load(path)
    assert run.model_of(path.parent.name, d["model"])


def test_a_malformed_dataset_says_everything_wrong_with_it():
    d = schema.load(schema.paths("structural")[0])
    bad = copy.deepcopy(d)
    del bad["source"]["licence"]
    bad["specimens"][0]["measured"] = {"x": {"value": 0, "unit": "N", "errs": "up", "from": "Table 1"}}
    said = "; ".join(schema.problems(bad, d["id"]))
    assert "source.licence" in said and "other than 0" in said and "errs" in said


def _specimen(errs, **k):
    return {"id": "a", "role": "test", "measured": {"q": {"value": 100.0, "unit": "N", "errs": errs, "from": "T1", **k}}}


@pytest.mark.parametrize("errs,predicted,unsafe", [("low", 120, True), ("low", 80, False), ("high", 80, True),
                                                   ("high", 120, False), ("none", 120, False)])
def test_the_unsafe_side_follows_the_quantity(errs, predicted, unsafe):
    row, = run.compare(_specimen(errs), {"q": predicted})
    assert row["ratio"] == predicted / 100 and row["unsafe"] is unsafe


def test_a_run_out_is_judged_as_a_bound_and_left_out_of_the_ratios():
    over, = run.compare(_specimen("low", bound="atLeast"), {"q": 150})
    under, = run.compare(_specimen("low", bound="atLeast"), {"q": 50})
    assert over["holds"] and not over["unsafe"] and not under["holds"] and not under["unsafe"]
    assert run.summary([over, under]) == []


def test_a_model_that_leaves_out_a_measured_quantity_is_an_error():
    with pytest.raises(ValueError, match="not the measured 'q'"):
        run.compare(_specimen("low"), {"other": 1.0})


def test_calibration_rows_stay_out_of_the_summary():
    rows = [{"quantity": "q", "role": r, "ratio": v, "unsafe": v > 1} for r, v in
            (("test", 0.8), ("calibration", 3.0), ("test", 0.6))]
    assert run.summary(rows) == [{"quantity": "q", "tests": 2, "median": 0.7, "lowest": 0.6, "highest": 0.8,
                                  "unsafe": 0}]


def test_the_notch_is_the_drawn_one():
    # 10 mm deep with a 1 mm root: parallel sides are a slot 2 mm wide; a 135 degree V opens tangent to its root
    slot, vee = _notch(10, 1, 0, 1), _notch(10, 1, 135, 1)
    for n in (slot, vee):
        assert n.bounds[3] == pytest.approx(10, abs=1e-3)
    assert slot.bounds[2] - slot.bounds[0] == pytest.approx(2, abs=1e-3)
    assert vee.area > 5 * slot.area and vee.convex_hull.area == pytest.approx(vee.area, rel=1e-3)


def test_every_structural_model_is_used():
    assert {schema.load(p)["model"] for p in schema.paths("structural")} <= set(MODELS)


def test_the_committed_readings_cover_every_dataset():
    """docs/VALIDATION.md quotes these files: a dataset changed without a new run would leave them stale."""
    import json
    from pathlib import Path

    results = Path(schema.__file__).parent / "results"
    for path in schema.paths("structural"):
        d = json.loads(Path(path).read_text())
        rows = json.loads((results / "structural" / f"{d['id']}.json").read_text())["rows"]
        want = {(s["id"], q): m["value"] for s in d["specimens"] if not s.get("unmatched") for q, m in s["measured"].items()}
        assert {(r["specimen"], r["quantity"]): r["measured"] for r in rows} == want, d["id"]


def test_the_older_experiments_are_the_same_measurements_here():
    """The pin plates and lattices also live in loadpath/data, which the fits and other tests read."""
    import json
    from pathlib import Path

    from loadpath.validation import load_experiments, measured

    data = Path(schema.__file__).parents[2] / "data"
    here = {s["id"]: s for p in schema.paths("structural") for s in schema.load(p)["specimens"]}
    pins = json.loads((data / "published_joints.json").read_text())["specimens"]
    lattices = load_experiments()["specimens"]
    assert (len(pins), len(lattices)) == (16, 33)
    for s in pins:
        assert here[s["id"]]["measured"]["failureLoad"]["value"] == s["failureLoad"]
        assert all(here[s["id"]][k] == s[k] for k in ("L", "W", "t", "D", "hole", "grip"))
    for s in lattices:
        m, got = measured(s), here[s["id"]]["measured"]
        assert abs(got["modulus"]["value"] - m["E"]) < 1e-3 and abs(got["strength"]["value"] - m["strength"]) < 1e-3
        assert here[s["id"]]["lattice"] == s["lattice"]
