"""The packing eval's own answer keys: every made case has a layout that keeps its clearance."""
# ci-group: fitting
import pytest

pytest.importorskip("igl")

from loadpath.evals import packing as P  # noqa: E402


@pytest.mark.parametrize("kind", ["blocks", "stacked", "nested", "round", "turned"])
def test_a_made_case_has_a_layout(kind):
    c = P.made(kind, 0)
    room = P.least_room(P._tm(c["exterior"]), {n: P._tm(b) for n, b, _ in c["parts"]})
    assert min(room.values()) >= P.MARGIN


def test_a_simple_form_is_placed_and_read():
    r = P.score("turned-0", pitch=2.0)
    assert r["parts"] == 1 and r["outline"] and set(r) >= {"ok", "least", "asked", "seconds"}
