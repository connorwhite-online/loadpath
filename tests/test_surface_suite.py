"""Reference-free surface grades after STEP exchange."""
# ci-group: step
import json

import pytest

from loadpath import surfacing
from loadpath.evals.surfaces import mutations, run


@pytest.mark.parametrize("angle, curvature, failure", [
    (0., 0., None),
    (.05, 0., None),
    (.25, 0., "G1"),
    (0., .005, None),
    (0., .05, "kink"),
])
def test_known_break(tmp_path, angle, curvature, failure):
    path = tmp_path / "join.step"
    surfacing.write_step(mutations.join(angle, curvature), str(path))
    case = tmp_path / "join.json"
    case.write_text(json.dumps({"step": path.name}))
    result = run.evaluate(case)
    counts = result["counts"]
    assert counts["graded"] == counts["edges"] == 1
    assert {k for k, n in counts["fail"].items() if n} == ({failure} if failure else set())
    assert (result["class"] == "none") == bool(failure)
    assert result["G0"] < 1e-9
    assert result["G1"] == pytest.approx(angle, abs=1e-9)
    assert result["G2"] == pytest.approx(curvature, abs=1e-9)
    # A flat side has no visible stripe to turn. A stripe can still end.
    assert result["stripeKink"] == pytest.approx(0., abs=1e-9)
    assert (result["stripeJump"] > 1) == (failure == "kink")


def test_curve_network_after_step():
    rows = dict(run.results(run.CASES / "curves.json"))
    assert set(rows) == {"curves-cubic", "curves-quintic"}
    for row in rows.values():
        assert row["counts"]["graded"] == 1
        assert len(row["extrema"]) == 2
    fit = rows["curves-quintic"]
    assert fit["class"] in {"A", "A+"}
    assert max(fit["extrema"]) <= 1
    assert fit["G1"] < 1e-7 and fit["G2"] < 1e-9
