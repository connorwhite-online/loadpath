"""A board with a plug inside, a lead from it over a partition to a cell, and the ways that goes wrong (question `room`).

PA12 by SLS, 2 mm walls. J1 faces +x on the board's edge: mouth at x = 40, its plug 6 mm long and 4 more to come off. The partition
is 8 mm behind the plug, with a notch at its top. Plug and lead reach each fault below only by passing through something:

- a rib or ledge over the plug stops it by the size given; the ends of the board's rail are 11 mm high, so the board cannot come in under
  the ledge with the plug on, tilted or not (6.6 mm of board and plug, 2.2 of gap);
- a lead that leaves along +x and has 8 mm to turn in cannot bend at 12;
- the lid's tongue fills the notch, or the notch is narrower than the lead.
"""
from __future__ import annotations

from . import Fault, _product, box

LEAD = {"id": "lead", "from": "J1", "to": "cell", "diameter": 2.0, "minBendRadius": 3.0}


def wired(shell=None, lid=None, notch=6.0, **lead) -> dict:
    s = box((90, 50, 24), (0, 0, 0)) - box((86, 46, 24), (2, 2, 2))
    s += box((34, 24, 3.75), (8, 13, 2)) - box((26, 16, 3.75), (12, 17, 2))                              # board: seat
    s += box((34, 24, 9), (8, 13, 2)) - box((30.5, 20.5, 9), (9.75, 14.75, 2)) - box((6, 12, 9), (38, 19, 7))      # and its rail
    s += box((18, 24, 6), (64, 13, 2)) - box((14.5, 20.5, 9), (65.75, 14.75, 2))                         # the cell's rail
    s += box((2, 46, 21.8), (54, 2, 2)) - box((4, notch, 8), (53, 25 - notch / 2, 17))
    t = box((90, 50, 2), (0, 0, 24)) + box((85, 45, 2), (2.5, 2.5, 22)) - box((81, 41, 2), (4.5, 4.5, 22)) - box((4, 50, 2), (53, 0, 22))
    for y0, g in ((1.4, 1.2), (47.4, 48.0)):                                                             # a bead a side, 0.6 under the wall
        t += box((10, 1.2, 1), (20, y0, 22.3))
        s -= box((12, 0.8, 1.3), (19, g, 22.2))
    t += box((14, 14, 16.15), (14, 18, 7.85)) + box((10, 10, 13.5), (68, 20, 10.5))
    s, t = s + shell if shell is not None else s, t + lid if lid is not None else t
    return _product("wired", [{"id": "shell", "shape": s, "process": "sls", "material": "pa12"},
                              {"id": "lid", "shape": t, "process": "sls", "material": "pa12", "held": "snap"}],
                    [{"id": "board", "shape": box((30, 20, 1.6), (10, 15, 6)), "mass": 0.005},
                     {"id": "J1", "shape": box((6, 8, 5), (34, 21, 7.6)), "installedOn": "board", "mass": 0.0005,
                      "mates": {"toward": "-x", "size": [6, 8, 5], "travel": 4}},
                     {"id": "cell", "shape": box((14, 20, 8), (66, 15, 2.25)), "kind": "can-cell", "mass": 0.01}],
                    wires=[{**LEAD, **lead}], exterior=box((90, 50, 26), (0, 0, 0)))


def rib(gap):
    return box((1.5, 14, 14), (40 + gap, 18, 2))


GOOD = {"wired": wired}
FAULTS = {
    "a rib 1 mm before a socket inside": Fault("room", "J1", 5.0, lambda: wired(rib(1.0)), issue=244),
    "a rib 0.3 into a plug's place": Fault("room", "J1", 0.3, lambda: wired(rib(5.7)), issue=244),
    "a plug that fits and cannot be pulled": Fault("room", "J1", 3.0, lambda: wired(
        rib(7.0) + box((8, 14, 1.5), (40.5, 18, 13.2))), issue=244),
    "a lead bent tighter than it may": Fault("room", "J1", 4.0, lambda: wired(minBendRadius=12.0), issue=244),
    "a lead across the lid's tongue": Fault("room", "J1", 2.0, lambda: wired(lid=box((2, 5.4, 8), (54, 22.3, 17.3))), issue=244),
    "a notch 0.5 narrower than its lead": Fault("room", "J1", 0.5, lambda: wired(notch=1.5), issue=244),
}
