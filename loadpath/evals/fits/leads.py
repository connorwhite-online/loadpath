"""plugs.py's board and cell with two leads over the partition, and the ways leads go wrong at their own lengths (question `room`).

Both leads are 2.0 mm round and turn at 3. One goes from the plug of J1, one from a pad on the board, both to the near side of the cell.

- through a notch 4 mm square, 3.4 at its worst, one lead of 3 mm goes and two do not: their middles get 0.6 mm apart and want 3;
- a clip under the lid's tongue leaves the lead less than its width once the lid is on;
- the cell is 20 mm from the back of the plug, and the lead is 18;
- a lead of EI 2000 N mm2 (a 2 mm solid copper wire is 90 000) bent that way pushes on its joint with tens of newtons, and a pad 2 mm
  wide holds 1.4 (leadset.py's sources).
"""
from __future__ import annotations

from . import Fault, box
from .plugs import wired


def two(shell=None, notch=6.0, plug=None, pad=None) -> dict:
    p = wired(shell, notch=notch)
    cab = {"type": "round", "od": 2.0, "bendStiffness": 8.0, "gramsPerMeter": 5.0}
    bend = {"cable": cab, "minBendRadius": 3.0}
    p["wires"] = [{"id": "plug-lead", "from": {"component": "J1", "joint": "plug", "maxPull": 5.0},
                   "to": {"component": "cell", "at": [66, 27, 9.4], "direction": "-x", "joint": "solder", "pad": 5.0}, "length": 42, **bend, **(plug or {})},
                  {"id": "pad-lead", "from": {"component": "board", "at": [32, 17.5, 7.7], "direction": "+z", "joint": "solder", "pad": 2.0},
                   "to": {"component": "cell", "at": [66, 23, 9.4], "direction": "-x", "joint": "solder", "pad": 5.0}, "length": 62, **bend, **(pad or {})}]
    return p


STIFF = {"type": "round", "od": 2.0, "bendStiffness": 2000.0, "gramsPerMeter": 5.0}
THICK = {"cable": {"type": "round", "od": 3.0, "bendStiffness": 8.0, "gramsPerMeter": 9.0}}
GOOD = {"leads": two}
FAULTS = {
    "two leads through a notch for one": Fault("room", "board", 2.2, lambda: two(box((2, 4.2, 2.8), (54, 22.9, 21.0)), notch=4.0, plug=THICK, pad=THICK), issue=266),
    "a lead clipped under the lid's tongue": Fault("room", "J1", 1.5, lambda: two(plug={"length": 75, "via": [{"at": [50, 3.5, 22.0]}]}), issue=266),
    "a lead 2 shorter than its way is straight": Fault("room", "J1", 2.0, lambda: two(plug={"length": 18}), issue=266),
    "a stiff lead on a small pad": Fault("room", "board", 30.0, lambda: two(pad={"cable": STIFF}), issue=266),
}
