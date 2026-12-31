# ci-group: study
"""Minimum mass by direct sizing, independent of the index table."""
from dataclasses import replace
from math import sqrt

import pytest

from loadpath.materials import MATERIALS
from loadpath.selectmaterial import rank_materials


@pytest.mark.parametrize("function,area", [
    # Unit force, length and permitted deflection. Tie extension FL/EA.
    ("stiff-tie", lambda m: 1 / m.E),
    ("strong-tie", lambda m: 1 / m.strength),
    # Cantilever tip deflection FL³/(3EI), peak stress M/Z.
    # Square side b gives I=b⁴/12, Z=b³/6. Unit-width panel I=t³/12.
    ("stiff-beam", lambda m: sqrt(4 / m.E)),
    ("strong-beam", lambda m: ((6 / m.strength)**(1/3))**2),
    ("stiff-panel", lambda m: (4 / m.E)**(1/3)),
])
def test_lightest_first(function, area):
    masses = {name: m.density * area(m) for name, m in MATERIALS.items()}
    ranking = rank_materials(function)
    assert [name for name, _ in ranking] == sorted(masses, key=lambda n: (masses[n], n))
    for name, score in ranking:
        assert score * masses[name] == pytest.approx(ranking[0][1] * masses[ranking[0][0]])


def test_shortlist_and_ties():
    pla = MATERIALS["pla"]
    score = pla.strength / pla.density
    assert rank_materials("strong-tie", {"b": pla, "a": pla}) == [("a", score), ("b", score)]
    assert rank_materials("strong-tie", {}) == []


def test_invalid_inputs():
    with pytest.raises(ValueError, match="unknown function"):
        rank_materials("beam")
    for card in [replace(MATERIALS["pla"], density=0), replace(MATERIALS["pla"], E=float("nan"))]:
        with pytest.raises(ValueError, match="bad card"):
            rank_materials("stiff-beam", {"bad card": card})
