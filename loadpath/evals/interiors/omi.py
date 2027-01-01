"""Omi pendant, consumer version V3 (Based Hardware, MIT): 25 mm round, 12 mm thick, 6061 aluminium, milled.

From the maker: one STEP assembly with every part, the populated board and the coin cell included, at its place. Nothing
here is placed by us; the assembly's y is turned to z (charging contacts up, light hole down).

As built: two milled cups (walls 0.7 to 0.9 mm) round one resin frame. The frame is a cradle that touches the cell all
round and above the board, carries the motor in a bore and four charger magnets in pockets, and three self-tapping
screws through the board hold board, cell and frame together; the lower cup snaps on a groove round the frame. So the frame does the holding and the aluminium only the outside.

Assumed: cell 3 g, board 1 g, motor 0.4 g, magnets 0.16 g each (7.5 g/cm^3); 500 g drops (a pendant on a hard floor). Mill +-0.05 mm (ISO 2768-f).
The brief says what the maker glues (charging contact, magnets, light); everything else loadpath has to hold.
Wiring, as the assembly draws it: the cell's two leads, 0.4 mm wires 12.3 and 6.3 mm long above the board, run under the cell and down
through two holes of the board, (-6.7, 6.5) and (-6.1, 6.6): it is
soldered there, so the two are placed as one (the brief left them free until 2026-12-31, and a board turned 90 degrees under
its cell read 82 of 88). The maker's bill of materials gives that cell 6 mm of AWG 32 lead; its guide says to plug the battery in, and no plug is drawn. A flex
3.0 mm wide and 0.1 thick goes from the charging ring down past the board's notch to a board-to-board plug under it (J1, ST-BTB-K3570606). The motor's own tail stands through the
board. From the light in the floor to the
cell under the contact board that stack has 0.1 mm of play in all, hence its margin.
Left out as bodies: the silicone band, the charging flex, the cell's leads, the acoustic meshes, and the board's six spring pins (they touch the
floor by design). The brief asks for the same outside in two printed nylon halves that also do the frame's work: `loadpath enclosure`
designs printed parts only (2026-12-31).
"""
from __future__ import annotations

import numpy as np

from . import board_body, minus, named, source, union


BOM = "the maker's omi-bom.csv, line 84: \"32AWG\", \"线长6mm\" (lead length 6 mm)"
DRAWN = "measured on the maker's assembly STEP, 2026-12-31"
LEAD = {"cable": {"type": "wire", "awg": 32, "insulation": "ptfe", "od": 0.4, "minBendRadius": 0.7}, "sources": {"minBendRadius": f"as the maker bends them, 0.7 to 0.8 mm: {DRAWN}", "cable": f"{BOM}; 0.4 mm across: {DRAWN}; insulation assumed", "length": f"{DRAWN}, the part above the board"}}
# (id, leaves the cell there and that way, the board's hole, mm)
LEADS = (("battery-lead-long", [1.41, 1.6, 1.65], [-0.776, 0.63, 0.0], [-6.67, 6.51, 0.25], 12.3), ("battery-lead-short", [-4.13, 3.66, 1.65], [-0.77, 0.637, 0.0], [-6.11, 6.56, 0.25], 6.3))
FLEX = {"id": "charging-flex", "cable": {"type": "fpc", "width": 3.0, "thickness": 0.1}, "length": 8.0, "sources": {
    "cable": f"{DRAWN}; the maker's page says 0.3 mm, stiffener and all", "length": f"{DRAWN}: the straight run between its two folds; the folds are made before it goes in",
    "plug": "Suntech ST-BTB-K3570606M on ST-BTB-K3570606F (J1), the maker's bill of materials; contacts not counted: 6 signal and 4 power"}}
RING, NOTCH = [-2.93, 8.35, 7.4], [-2.93, 8.35, -0.6]


def build():
    import trimesh
    turn = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    parts = [(n, m.apply_transform(turn)) for n, m in named(source("omi-assembly-step")) if "CHARGERV2" not in n]
    of = lambda *keys: [m for n, m in parts if any(k in n for k in keys)]
    lower, upper, frame = union(of("CASE-B")), union(of("CASE-A")), union(of("FRAME1"))
    cell = max(of("1654BATTERY"), key=lambda m: m.volume)
    motor, light, magnets = union(of("MOTOR")), union(of("LEDGUIED")), of("MAGNET-0330")
    board = board_body([m for n, m in parts if "OMI_V04_ASM" in n and "POGOPIN" not in n and m.convex_hull.volume > 0.5], [0, 0, 1])
    disc = lambda r, lo, hi: trimesh.creation.cylinder(r, segment=[[0, 0, lo], [0, 0, hi]], sections=96)
    contact = union([union(of("TOUCHPIN", "PAD-PPT")).convex_hull, *of("ENHANCEPLATE_2"), disc(4.0, 7.6, 8.1)])      # disc: the flex between
    pad, eye = disc(5.0, 7.9, 9.5), disc(0.8, -4.0, -2.0)
    meshes = {"exterior": minus(union([lower, upper]).convex_hull, pad, eye), "pad": pad, "eye": eye, "board": board,
              "light": light, "battery": cell, "motor": motor, "contact": contact}
    # the maker leaves 0.4 mm of aluminium over each magnet; the brief's nylon wall is 0.8, so there they sit 0.8 lower
    meshes.update({f"magnet-{i}": m.copy().apply_translation([0, 0, -0.8]) for i, m in enumerate(magnets)})
    mags = [f"magnet-{i}" for i in range(len(magnets))]
    brief = {
        "name": "omi",
        "description": "A pendant printed in nylon (MJF) in two halves: keep the outside, hold the board with its light at the "
                       "hole, the cell, the motor and the four magnets that find the charger. It survives a drop.",
        "exterior": "exterior.stl", "skin": 0.8,
        "openings": [{"id": "pad", "shape": "pad.stl", "inward": "-z"}, {"id": "eye", "shape": "eye.stl", "inward": "+z"}],
        "components": [
            {"id": "contact", "shape": "contact.stl", "mass": 0.0003, "place": "given", "held": "glue",
             "ports": [{"id": "flex", "at": RING, "direction": "-z", "up": "+y", "joint": "solder"}]},
            *[{"id": k, "shape": k + ".stl", "mass": 0.00016, "place": "given", "held": "glue"} for k in mags],
            {"id": "board", "shape": "board.stl", "mass": 0.001, "watts": 0.1, "rotate": "z", "margin": 0.02,
             "ports": [{"id": "J1", "at": NOTCH, "direction": "+z", "up": "+y", "joint": "plug", "plug": "st-btb-k3570606"},
                       *({"id": k, "at": hole, "direction": "+z", "joint": "solder"} for k, _p, _d, hole, _l in LEADS)]},
            {"id": "light", "kind": "light-pipe", "shape": "light.stl", "installedOn": "board", "mass": 0.0001, "margin": 0.02, "held": "glue",
             "alignTo": {"opening": "eye", "face": "-z", "recess": 0.0}},
            {"id": "battery", "shape": "battery.stl", "kind": "coin-cell", "mass": 0.003, "installedOn": "board", "margin": 0.02,
             "ports": [{"id": k, "at": p, "direction": d, "joint": "solder"} for k, p, d, _h, _l in LEADS]},
            {"id": "motor", "shape": "motor.stl", "mass": 0.0004, "rotate": "z", "margin": 0.1, "joint": "solder"}],
        "wires": [*({"id": k, **LEAD, "length": n, "from": f"battery.{k}", "to": f"board.{k}"} for k, _p, _d, _h, n in LEADS), {**FLEX, "from": "contact.flex", "to": "board.J1"}],
        "split": {"normal": "z", "search": "flat"},
        "rest": "-z",
        "loads": {"use": {"place": "worn"}},
        "material": "pa12", "process": "mjf", "minMember": 0.8, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 0.35}}
    product = {
        "name": "omi-original", "exterior": "../exterior.stl",
        "parts": [{"id": "upper", "shape": "upper.stl", "process": "milling", "material": "6061-t6", "accuracy": 0.05},
                  {"id": "frame", "shape": "frame.stl", "process": "sla", "material": "resin-tough"},
                  {"id": "lower", "shape": "lower.stl", "process": "milling", "material": "6061-t6", "accuracy": 0.05, "held": "snap"}],
        "components": [
            {"id": "board", "shape": "../board.stl", "mass": 0.001, "held": "screw"},
            {"id": "light", "kind": "light-pipe", "shape": "../light.stl", "mass": 0.0001, "held": "glue"},
            {"id": "contact", "shape": "../contact.stl", "installedOn": "upper", "mass": 0.0003, "held": "glue"},
            {"id": "battery", "shape": "../battery.stl", "mass": 0.003, "kind": "coin-cell"},
            {"id": "motor", "shape": "../motor.stl", "mass": 0.0004, "joint": "solder"},
            *[{"id": k, "shape": k + ".stl", "mass": 0.00016, "held": "glue"} for k in mags]],
        "wires": [*({"id": k, **LEAD, "length": n, "from": {"component": "battery", "at": p, "direction": d, "joint": "solder"},
                     "to": {"component": "board", "at": hole, "direction": "+z", "joint": "solder"}} for k, p, d, hole, n in LEADS),
                  {**FLEX, "from": {"component": "contact", "at": RING, "direction": "-z", "up": "+y", "joint": "solder"},
                   "to": {"component": "board", "at": NOTCH, "direction": "+z", "up": "+y", "joint": "plug", "plug": "st-btb-k3570606"}}],
        "openings": []}
    return brief, meshes, {"lower": lower, "upper": upper, "frame": frame,
                           **{f"magnet-{i}": m for i, m in enumerate(magnets)}}, product
