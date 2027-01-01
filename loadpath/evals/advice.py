"""`loadpath board-advice` on makers' own boards: `python -m loadpath.evals.advice OUT [multisensor] [silkscreen] [--flaw NAME]`.

Two openly licensed products whose maker published the `.kicad_pcb` (pinned in `truth/manifest.json`, never committed), each in its own form, and the same form
with one flaw of a known size planted in it. A well-made product should get few or no suggestions, and a planted flaw has to come out first. Issue #267.

- **multisensor** (ESPHome indoor multi-sensor, Mike Lawrence, CERN-OHL-P-2.0): the maker's own housing, openings, speaker box, air sensor and its cable, as in
  `interiors/multisensor.py`; the board is the maker's board file. What that file cannot know is taken from the maker's STEP of the populated board: how high each
  part stands, and the radar boards that plug onto J3, J4 and J6.
- **silkscreen** (Silkscreen e-paper reader mainboard, Rev 1.04, idc LLC, CERN-OHL-S-2.0): the maker's own case is not published, but what it has to be is
  (docs/HARDWARE.md, "Enclosure dimensions", read 2026-12-31). The form here is a box drawn to that table: inner walls 0.3 mm outside its least (x 43.1 and 105.6, y 150.4
  on KiCad's page, 7.5 mm below the board and 4.0 above), the panel against the front wall, USB-C aperture 9.3 x 3.6 mm, a 6 mm aperture for the header in the top
  wall. The table says the STEP is what counts, and there the two differ: it centres the USB-C aperture on y 103.975, the board file and the STEP have the socket
  on y 106.95. The form as it is follows the STEP; the flaw `table` follows the table, a real one and not planted. Panel 105.33 x 62.37 x 1.98 mm from the same table, cell 503035 (5 x 30 x 35 mm) in its bay from the README. Assumed: walls of 1.6 mm, the top wall's inner
  face at y 35.2 (the header's mouth is at 35.3 by the board file), the cell's height in its bay, its lead out of the middle of its end, and all wiring but that lead left out.

The other flaws are planted in the case, never in a board file:

- `port`: the USB-C opening 5 mm to one side of the socket.
- `roof`: the form lowered over one tall part, until it is 1.5 mm into that part's clearance.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .interiors import box, minus, source, union

PAGE = (74.2375, 92.625)                 # the silkscreen board's middle on KiCad's page


def _heights(bodies, faces, sides, past=()):
    """How high each part stands off its face in the maker's STEP (`boards.answer`) and how far its leads come out of the other, and the bodies in `past` apart."""
    out, leads, apart = {}, {}, []
    for ref, its in bodies.items():
        keep = [i for i in its if i["name"] not in past]
        apart += [i["mesh"] for i in its if i["name"] in past]
        if keep and ref in sides:
            up, down = max(i["hi"][2] for i in keep) - faces[1], faces[0] - min(i["lo"][2] for i in keep)
            out[ref], far = (up, down) if sides[ref] == "top" else (down, up)
            out[ref], leads[ref] = round(float(max(out[ref], 0.1)), 2), round(float(np.clip(far, 0.0, 2.5)), 2)      # 2.5 mm: IPC-A-610's most, trimmed
    return out, leads, apart


def _board(board_id):
    from .. import kicad
    from .boards import BOARDS, answer
    s = BOARDS[board_id]
    pcb = source(s["pcb"])
    b = kicad.read_board(pcb, use_models=False)
    return pcb, b, answer(source(s["step"]), pcb, b["origin"]), {p["ref"]: p["side"] for p in b["parts"]}


def multisensor(flaw=None):
    from .interiors import multisensor as own
    brief, meshes, _, _ = own.build()
    pcb, b, t, sides = _board("multisensor")
    radar = {i["name"] for ref in ("J3", "J4", "J6") for i in t["bodies"][ref] if max(np.ptp(i["mesh"].bounds[:, :2], axis=0)) > 16}
    heights, leads, apart = _heights(t["bodies"], t["faces"], sides, radar)
    # from the board's own frame to the case's: the front of the case is the board's underside
    o = b["origin"]
    frame = np.diag([-1.0, 1.0, -1.0, 1.0])
    frame[:3, 3] = [121.75 - o[0], 93.75 - o[1], 47.9 - 0.5 * (1.51 - b["thickness"])]
    back = np.linalg.inv(frame)
    meshes["speaker"] = meshes["speaker"].copy().apply_transform(back)
    for m in apart:
        m.apply_translation([0, 0, 0.5 * (b["thickness"] - sum(t["faces"]))])
    meshes["radars"] = union([box(*s.bounds) for m in apart for s in m.split(only_watertight=False) if max(np.ptp(s.bounds, axis=0)) > 1.5 and min(np.ptp(s.bounds, axis=0)) > 0.1])
    byid = {c["id"]: c for c in brief["components"]}
    brief["components"] = [
        {"id": "board", "rotate": [frame[:3, :3].tolist()], "margin": 0.1, "through": ["eye", "pipe"],
         "kicad": {"file": pcb, "heights": heights, "leadProtrusion": leads, "connectors": {"J2": {"opening": "port", "recess": 1.3}}}},
        {"id": "radars", "shape": "radars.stl", "installedOn": "board", "mass": 0.006, "margin": 0.1},
        byid["speaker"], byid["air-sensor"]]
    brief["wires"] = [{**own.AIR, "from": "air-sensor.socket", "to": "board-J1.mate"}]
    brief["loads"] = {"use": {"place": "wall"}}
    if flaw == "port":
        _port(brief, meshes, [5.0, 0.0, 0.0])
    elif flaw == "roof":
        raise ValueError("the multisensor's roof holds the radars and the motion sensor: no roof is planted there")
    return brief, {k: v for k, v in meshes.items() if k not in ("board", "usbc")}


def _port(brief, meshes, by):
    """The opening `port` moved, with the old hole filled (both forms are their own convex hull, less their holes)."""
    import trimesh
    old = meshes["port"]
    mid = old.bounds.mean(axis=0)
    plug = old.copy().apply_translation(-mid).apply_scale(1.01).apply_translation(mid)                  # a hair larger: no film of the old hole's wall left
    near = trimesh.boolean.intersection([plug, meshes["exterior"].convex_hull], engine="manifold")
    meshes["port"] = old.copy().apply_translation(by)
    meshes["exterior"] = minus(union([meshes["exterior"], near]), meshes["port"])


def silkscreen(flaw=None):
    pcb, b, t, sides = _board("silkscreen")
    heights, leads, _ = _heights(t["bodies"], t["faces"], sides)
    at = lambda x, y: (x - PAGE[0], PAGE[1] - y)
    w, th, air = 1.6, b["thickness"], 0.3
    (x0, y0), (x1, y1) = at(43.1 - air, 150.4 + air), at(105.6 + air, 35.2 - air)
    z0, z1 = -7.5 - air, th + 4.0 + air
    usb = at(0, 103.975 if flaw == "table" else 106.95)[1]
    jx = at(87.2, 0)[0], at(103.0, 0)[0]
    meshes = {"port": box([x1 - 0.1, usb - 4.65, -3.45], [x1 + w + 1.0, usb + 4.65, 0.15]),
              "header": box([jx[0], y1 - 0.1, -7.2], [jx[1], y1 + w + 1.0, -1.2])}
    form = box([x0 - w, y0 - w, z0 - w], [x1 + w, y1 + w, z1 + w])
    if flaw == "roof":
        # the form lowered over the coil L1 (4.0 mm): the board's underside is the case's back
        lo = -(heights["L1"] + 0.1 - 1.5) - w
        c = next(p for p in b["parts"] if p["ref"] == "L1")["at"]
        form = minus(form, box([c[0] - 5.5, c[1] - 5.5, z0 - w - 1.0], [c[0] + 5.5, c[1] + 5.5, lo]))
    meshes["exterior"] = minus(form, meshes["port"], meshes["header"])
    meshes["panel"] = box([-31.185, y1 - 0.2 - 105.33, z1 - 1.98], [31.185, y1 - 0.2, z1])                  # against the front wall
    bx, by = at(0.5 * (44.24 + 82.99), 0.5 * (37.0 + 67.5))
    meshes["cell"] = box([bx - 17.5, by - 15.0, -3.6], [bx + 17.5, by + 15.0, 1.4])
    brief = {
        "name": "silkscreen", "description": "An e-paper reader in a box drawn to its maker's table of enclosure dimensions.",
        "exterior": "exterior.stl", "skin": w,
        "openings": [{"id": "port", "shape": "port.stl", "inward": "-x"}, {"id": "header", "shape": "header.stl", "inward": "-y"}],
        "components": [
            {"id": "board", "rotate": "none", "margin": 0.1,
             "kicad": {"file": pcb, "heights": heights, "leadProtrusion": leads, "connectors": {"J1": {"opening": "port", "recess": round(w + air + 0.1, 2)}}}},
            {"id": "panel", "shape": "panel.stl", "mass": 0.02, "place": "given"},
            {"id": "cell", "shape": "cell.stl", "mass": 0.0105, "place": "given",
             "ports": [{"id": "lead", "at": [bx + 17.5, by, -1.1], "direction": "+x", "joint": "solder"}]}],
        "wires": [{"id": "cell-lead", "cable": {"type": "bundle", "wires": 2, "awg": 26, "insulation": "pvc"}, "from": "cell.lead", "to": "board-J5.mate"}],
        "split": {"normal": "z"}, "loads": {"use": {"place": "hand"}}, "material": "petg", "process": "fdm", "minMember": 1.2}
    if flaw == "port":
        _port(brief, meshes, [0.0, -5.0, 0.0])
    return brief, meshes


CASES = {"multisensor": multisensor, "silkscreen": silkscreen}


def write(case: str, out: str, flaw=None) -> str:
    """The case's brief and meshes in `out`; returns the brief's path."""
    brief, meshes = CASES[case](flaw)
    os.makedirs(out, exist_ok=True)
    for k, m in meshes.items():
        m.export(os.path.join(out, k + ".stl"))
    path = os.path.join(out, "brief.json")
    with open(path, "w") as fh:
        json.dump(brief, fh, indent=1)
    return path


def main(argv=None) -> int:
    from ..boardadvice import run
    a = list(sys.argv[1:] if argv is None else argv)
    flaw = a.pop(a.index("--flaw") + 1) if "--flaw" in a else None
    a = [x for x in a if x != "--flaw"]
    out, names = a[0], a[1:] or list(CASES)
    for n in names:
        d = os.path.join(out, n + (f"-{flaw}" if flaw else ""))
        r = run(write(n, d, flaw), d)
        print(f"== {n}{' with ' + flaw if flaw else ''}: {r['tries']} layouts, {r['seconds']} s")
        print(r["say"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
