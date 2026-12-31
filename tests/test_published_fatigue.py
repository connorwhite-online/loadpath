"""Published fatigue, creep and warp tests (loadpath/evals/published/{fatigue,creep,warp}) read as docs/VALIDATION.md
says they do. The misses are pinned with the matches: a change to durability.py or buildsim.py that moves one has to
move the docs too.

    python3 -m pytest -q tests/test_published_fatigue.py
"""
# ci-group: study
import numpy as np
import pytest

from loadpath.evals.published import run, schema
from loadpath.evals.published.warp import models as warp


def _rows(category, name):
    path = schema.ROOT / category / f"{name}.json"
    got = [run.run_specimen(category, str(path), s["id"]) for s in schema.load(path)["specimens"]]
    assert not [g["error"] for g in got if "error" in g]
    return [r for g in got for r in g["rows"]]


def _median(rows, starts=""):
    v = [r["ratio"] for r in rows if r["specimen"].startswith(starts) and "bound" not in r]
    return float(np.median(v))


def test_the_pla_curve_is_safe_on_printed_pla_abs_and_asa():
    rows = _rows("fatigue", "fff-pla-on-edge-2025") + _rows("fatigue", "fff-rotating-bending-2021")
    rows += [r for r in _rows("fatigue", "fff-four-plastics-2026") if r["specimen"].startswith(("asa", "pc-abs"))]
    assert max(r["ratio"] for r in rows if "bound" not in r) < 0.75


@pytest.mark.parametrize("name", ["fff-four-plastics-2026", "sls-pa12-section-2016", "sls-pa2200-one-way-2020"])
def test_pc_and_pa12_no_longer_promise_a_stress_that_broke_a_bar(name):
    # printed PC and sintered PA12 set their own curves; printed nylon 12 and the two other PA12 papers did not
    assert max(r["ratio"] for r in _rows("fatigue", name) if "bound" not in r) < 1.0


def test_sintered_pa12_is_safe_at_room_temperature_and_up_to_13_percent_high_at_40C():
    rows = [r for r in _rows("fatigue", "sls-pa12-2024") if r["role"] == "test" and "bound" not in r]
    assert max(r["ratio"] for r in rows if "20C" in r["specimen"]) < 1.0
    assert 1.0 < max(r["ratio"] for r in rows if "40C" in r["specimen"]) < 1.14


def test_upright_fatigue_is_recorded_as_unmatched():
    path = schema.ROOT / "fatigue" / "fff-abs-build-direction-2024.json"
    assert "unmatched" in run.run_specimen("fatigue", str(path), "upright-45")


def test_creep_of_sintered_pa12_against_the_paper_left_out_of_the_fit():
    rows = _rows("creep", "sls-pa12-1000h-2004")
    long = [r["ratio"] for r in rows if r["quantity"] == "strain1000h"]
    assert len(long) == 4 and 1.0 < min(long) and max(long) < 1.25
    assert min(r["ratio"] for r in rows) > 0.8


def test_thin_bars_have_no_warp_in_the_model():
    # measured: 0.17 to 0.51 mm
    assert warp.sls_bar({}, {"size": [50, 10, 1], "pitch": 0.5})["curl"] < 0.01


def test_the_bridge_keeps_its_twelve_windows():
    solid, _ = warp.bridge(0.5)
    foot = solid[:, 0, 0].astype(int)
    assert (np.diff(np.concatenate([[0], foot, [0]])) == 1).sum() == 13 and solid.shape == (150, 10, 25)
