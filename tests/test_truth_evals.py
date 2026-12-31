"""Ground-truth evals: manifest, fetch verification, answer key, grading."""
import json
import os
import tempfile

import numpy as np
import trimesh

from loadpath.evals.truth import answerkey, fetch, grade, run


def test_manifest_is_complete_and_licence_clean():
    m = fetch.load_manifest()
    ids = {s["id"] for s in m["sources"]}
    assert len(ids) == len(m["sources"])
    for s in m["sources"]:
        assert s["licence"] and s["url"].startswith("https://")
        if s.get("status") != "pending":
            assert len(s["sha256"]) == 64 and s["bytes"] > 0 and s["units"] == "mm" and len(s["realSizeMm"]) == 3
            assert s["publicOk"] is True, s["id"]          # only licence-clean sources are fetched by name
    for c in m["cases"]:
        assert c["kinds"] and set(c["tiers"]) <= {"fast", "full"}
        if "source" in c:
            assert c["source"] in ids
        else:
            assert c.get("synthetic") or c.get("eval")
    assert any("fast" in c["tiers"] for c in m["cases"])


def test_fetch_refuses_a_changed_file_and_caches_a_good_one():
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as up:
        os.environ["LOADPATH_TRUTH_CACHE"] = d
        f = os.path.join(up, "a.step")
        open(f, "wb").write(b"ISO-10303-21;")
        src = dict(id="x", url="file://" + f, sha256=fetch.sha256(f))
        p, h = fetch.fetch(src)
        assert os.path.exists(p) and h == src["sha256"]
        src["sha256"] = "0" * 64
        try:
            fetch.fetch(src)
            raise AssertionError("a wrong sha256 was accepted")
        except ValueError:
            assert not os.path.exists(p)                 # the bad file is not left in the cache


def test_signed_field_and_degrade_of_a_known_solid():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=15.0)
    F, lo = answerkey.signed_field(ball, 1.0)
    ax = [lo[i] + np.arange(F.shape[i]) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    exact = (np.linalg.norm(P, axis=1) - 15.0)
    err = np.abs(F.reshape(-1) - exact)[np.abs(exact) < 3]
    assert err.max() < 0.35, err.max()                   # a tessellated unit-pitch ball: facet sag + sampling
    noisy, info = answerkey.degraded(ball, "typical", 0, pitch=1.0)
    d = grade.two_way(noisy, ball, 4000)
    assert 0.05 < d["rms"] < 1.5 and info["lumps"] > 0


def test_grade_gates_a_result_worse_than_its_input_and_regressions_are_listed():
    truth = trimesh.creation.icosphere(subdivisions=3, radius=15.0)
    noisy = truth.copy()
    noisy.vertices = truth.vertices * (1 + 0.04 * np.sin(truth.vertices[:, 0] / 3.0))[:, None]
    good = dict(surface=truth, valid=True, freeEdges=0, faces=10, quality={})
    good["quality"] = {"pass": True, "counts": {"wiggleFaces": 0}}
    worse = dict(good, surface=truth.copy())
    worse["surface"].vertices = truth.vertices * 1.15
    a = grade.grade_surfacing("t", good, noisy, truth, 5.0, n=3000)
    b = grade.grade_surfacing("t", worse, noisy, truth, 5.0, n=3000)
    assert a["pass"] and not b["pass"]
    slow = grade.grade_surfacing("t", good, noisy, truth, 90.0, n=3000)
    assert slow["pass"]                                  # the 60 s target is tracked, it does not fail a case
    assert [c for c in slow["checks"] if c["check"] == "seconds"][0]["target"]
    assert run.regressions([b], [a]) and not run.regressions([a], [a])


def test_a_sealed_result_is_graded_against_the_truth_sealed_the_same_way():
    # The answer key carries a part inside its shell (a board behind the housing); the result is the
    # one skin resurface seals. Open, the inner part's surface counts against the skin; sealed alike, not.
    outer = trimesh.creation.icosphere(subdivisions=3, radius=15.0)
    inner = trimesh.creation.icosphere(subdivisions=2, radius=6.0)
    truth = trimesh.util.concatenate([outer, inner])
    noisy = truth.copy()
    noisy.vertices = truth.vertices * (1 + 0.01 * np.sin(truth.vertices[:, 0] / 3.0))[:, None]
    res = dict(surface=outer, valid=True, freeEdges=0, faces=10, quality={"pass": True, "counts": {}},
               seal=dict(pitch=0.5, limit=1.0))
    row = grade.grade_surfacing("t", res, noisy, truth, 5.0, n=3000)
    m = row["metrics"]
    assert m["toTruthRmsOpen"] > 2.0                     # the inner sphere: 16% of the area, 9 mm under the skin
    assert m["toTruthRms"] < 0.5 and row["pass"]


def test_every_source_is_tagged_and_the_coverage_table_is_current():
    """Agents choose a case by the cell of docs/BENCHMARK-MODELS.md they want to cover; the table is generated
    (`python -m loadpath.evals.truth.coverage --write`), so a source added without tags or a stale table fails here."""
    from loadpath.evals.truth import coverage

    m = coverage.load()
    for s in m["sources"]:
        assert s.get("industry") and isinstance(s.get("process"), list) and s.get("physics"), f"{s['id']} is untagged"
    assert coverage.current(open(coverage.DOC).read(), m), "run: python -m loadpath.evals.truth.coverage --write"


if __name__ == "__main__":
    test_every_source_is_tagged_and_the_coverage_table_is_current()
    test_manifest_is_complete_and_licence_clean()
    test_fetch_refuses_a_changed_file_and_caches_a_good_one()
    test_signed_field_and_degrade_of_a_known_solid()
    test_grade_gates_a_result_worse_than_its_input_and_regressions_are_listed()
    test_a_sealed_result_is_graded_against_the_truth_sealed_the_same_way()
    print("ok")
