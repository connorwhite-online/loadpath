"""A printed bracket in a printed housing: one made part against another (loadpath/madeclearance.py).

The tray of this package with a 10 x 14 x 10 mm bracket of the same PA12 in a pocket of four ribs on its floor, `play` wide both
ways, and a post of the lid `over` mm above it. Every gap is drawn, so each fault's size is exact; a `clash` is measured as shared
volume in tests/test_fitfaults.py.
"""
from __future__ import annotations

from . import Fault, box, mesh, tray

AT = (45.0, 14.0, 1.5)                              # the bracket's low corner, on the floor
SIZE = (10.0, 14.0, 10.0)
PLAY = 1.0                                          # of the pocket, both ways: PA12 by SLS takes 0.6 of it (docs/TOLERANCES.md)
OVER = 0.8                                          # and above it: under the 0.85 that seams calls stopped


def housed(play=PLAY, over=OVER, grown=(0, 0, 0), bracket=(), shell=(), lid=(), pocket="xy", post=True) -> dict:
    """`grown`: mm added to the bracket, half on each side (its height on top); `bracket`, `shell`, `lid`: (sign, solid) put to or taken from each;
    `pocket`: the axes its ribs stop it along."""
    (x, y, z), (a, b, c), h = AT, SIZE, play / 2
    ribs = []
    if "x" in pocket:
        ribs += [(1, box((1.2, b, 6), (x - h - 1.2, y, z))), (1, box((1.2, b, 6), (x + a + h, y, z)))]
    if "y" in pocket:
        ribs += [(1, box((a, 1.2, 6), (x, y - h - 1.2, z))), (1, box((a, 1.2, 6), (x, y + b + h, z)))]
    s = box([p + q for p, q in zip(SIZE, grown)], (x - grown[0] / 2, y - grown[1] / 2, z)) - box((a - 3, b - 3, c), (x + 1.5, y + 1.5, z + 1.5))
    for sign, by in bracket:
        s = s + by if sign > 0 else s - by
    posts = [(1, box((a, 4, 20.5 - z - c - over), (x, y + 5, z + c + over)))] if post else []
    p = tray(shell=[*ribs, *shell], lid=[*posts, *lid])
    p["name"] = "housed"
    p["parts"].append({"id": "bracket", "shape": mesh(s), "process": "sls", "material": "pa12"})
    return p


def rib(gap):
    """A rib under the lid beside the shell's boss at (55, 37), `gap` mm short of it along -x; nothing meets it the other way."""
    return [(1, box((1.5, 4, 8.5), (55 - 3 - gap - 1.5, 35, 12)))]


def stop(gap):
    """A rib under the lid on the bracket's +x side, `gap` mm off it."""
    (x, y, z), (a, b, c) = AT, SIZE
    return [(1, box((1.2, 8, 20.5 - z - 7), (x + a + gap, y + 3, z + 7)))]


_ONE = [(1, box((1.2, 14, 6), (AT[0] - 1.2, AT[1], AT[2])))]                      # the shell's stop on -x, the bracket drawn against it
GOOD = {
    "bracket in its pocket": housed,
    "bracket between shell and lid": lambda: housed(pocket="y", shell=_ONE, lid=stop(0.8)),
    "a rib of the lid 1 mm from a boss": lambda: housed(lid=rib(1.0)),
}
FAULTS = {
    **{f"bracket {d:g} over its pocket": Fault("seats", "bracket", d, lambda d=d: housed(grown=(PLAY + d, 0, 0)), clash=True, issue=257)
       for d in (0.1, 0.3)},
    "bracket 0.5 short of room in its pocket": Fault("closes", "bracket", 0.5, lambda: housed(play=0.1), issue=257),
    "a rib of the lid through a boss": Fault("seats", "lid", 1.5, lambda: housed(lid=rib(-2.0)), clash=True, issue=257),
    "the bracket's arm through a boss": Fault("seats", "bracket", 2.0, lambda: housed(
        bracket=[(1, box((2, 12, 3), (51, 26.5, 8.5)))]), clash=True, issue=257),
    "the lid's post 0.3 into the bracket": Fault("seats", "bracket", 0.3, lambda: housed(over=-0.3), clash=True, issue=257),
    "the lid's post drawn on the bracket": Fault("seats", "bracket", 0.0, lambda: housed(over=0.0), issue=257),
    "bracket with 0.05 between the shell and the lid's rib": Fault("seats", "bracket", 0.35, lambda: housed(
        pocket="y", shell=_ONE, lid=stop(0.05)), issue=257),
    "a rib of the lid 0.05 from a boss": Fault("seats", "lid", 0.35, lambda: housed(lid=rib(0.05)), issue=257),
}
