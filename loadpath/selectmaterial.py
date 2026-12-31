"""Rank material cards for minimum mass at fixed load and span.

Checked against the stiffness and strength indices in M. F. Ashby,
Materials Selection in Mechanical Design, 4th ed., ch. 5, and direct
sizing of ties, square beams and fixed-width panels. Assume the card's
in-plane properties govern, with no buckling or minimum gauge constraint.
These are screening indices, not design allowables.
"""
from math import isfinite

from .materials import MATERIALS

# Property and exponent in property**exponent / density. Area varies
# freely in a tie. For similar beam sections I scales as area squared
# and section modulus as area**(3/2). Panel width stays fixed, so I
# scales as thickness cubed.
INDICES = {
    "stiff-tie": ("E", 1),
    "strong-tie": ("strength", 1),
    "stiff-beam": ("E", 1/2),
    "strong-beam": ("strength", 2/3),
    "stiff-panel": ("E", 1/3),
}


def rank_materials(function, materials=None):
    """Return (card name, index) pairs, best first, breaking ties by name.

    Pass a mapping of names to Material objects to restrict the candidates.
    Scores use MPa and g/cm³ and compare only within one function.
    For example, rank_materials("stiff-beam")[:3] gives the top three.
    """
    if function not in INDICES:
        raise ValueError(f"unknown function {function!r}, choose from {', '.join(INDICES)}")
    prop, power = INDICES[function]
    cards = MATERIALS if materials is None else materials
    rows = []
    for name, card in cards.items():
        value = getattr(card, prop)
        if not all(isfinite(x) and x > 0 for x in (value, card.density)):
            raise ValueError(f"{name}: {prop} and density must be finite and positive")
        rows.append((name, value**power / card.density))
    return sorted(rows, key=lambda row: (-row[1], row[0]))
