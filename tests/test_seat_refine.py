"""A seated pass within 1.4x of its goal is read again on finer elements and the lower reading stands
(study._refined_if_marginal; the syringe carriage read 2.22 at 1.0 mm and about 1.7 at 0.9 to 0.75 mm)."""
from types import SimpleNamespace

from loadpath import crosscheck, study as st


def _run(sf, seated=True, fine_sf=1.7, fits=True, goal=2.0):
    calls = []

    def fake_crosscheck(study, mesh, size=None, contact_band=None, **kw):
        calls.append(size)
        return {"safetyFactor": fine_sf, "elementSize": size, "seated": True}

    real = (crosscheck.crosscheck, crosscheck.fit_size)
    crosscheck.crosscheck = fake_crosscheck
    crosscheck.fit_size = lambda volume, size, budget=None: size if fits else 2 * size
    try:
        study = SimpleNamespace(goal=SimpleNamespace(safety_factor=goal))
        o = SimpleNamespace(mesh=SimpleNamespace(volume=1000.0), report={})
        cc = {"safetyFactor": sf, "elementSize": 1.0, "seated": seated}
        return st._refined_if_marginal(study, o, cc, 2.0), calls, o
    finally:
        crosscheck.crosscheck, crosscheck.fit_size = real


def test_a_marginal_seated_pass_is_read_again_on_finer_elements_and_the_lower_stands():
    got, calls, o = _run(2.22)
    assert calls == [0.8] and got["safetyFactor"] == 1.7 and o.report["seatedRefinement"]["safetyFactor"] == 2.22


def test_a_finer_mesh_that_reads_higher_does_not_raise_the_result():
    got, _, _ = _run(2.22, fine_sf=2.6)
    assert got["safetyFactor"] == 2.22


def test_a_comfortable_or_failing_or_unseated_check_is_left_alone():
    for kw in (dict(sf=3.0), dict(sf=1.5), dict(sf=2.22, seated=False)):
        got, calls, _ = _run(**kw)
        assert calls == [] and got["safetyFactor"] == kw["sf"]


def test_a_finer_mesh_that_does_not_fit_the_memory_budget_is_not_tried_and_says_so():
    got, calls, o = _run(2.22, fits=False)
    assert calls == [] and got["safetyFactor"] == 2.22 and "not refined" in o.report["warnings"][0]


if __name__ == "__main__":
    test_a_marginal_seated_pass_is_read_again_on_finer_elements_and_the_lower_stands()
    test_a_finer_mesh_that_reads_higher_does_not_raise_the_result()
    test_a_comfortable_or_failing_or_unseated_check_is_left_alone()
    test_a_finer_mesh_that_does_not_fit_the_memory_budget_is_not_tried_and_says_so()
    print("all 4 passed")
