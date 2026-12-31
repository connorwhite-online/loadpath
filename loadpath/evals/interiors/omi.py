"""Omi pendant, consumer version V3 (Based Hardware, MIT): 25 mm round, 12 mm thick, 6061 aluminium, milled.

From the maker: one STEP assembly with every part, the populated board and the coin cell included, at its place. Nothing
here is placed by us; the assembly's y is turned to z (charging contacts up, light hole down).

As built: two milled cups (walls 0.7 to 0.9 mm) round one resin frame. The frame is a cradle that touches the cell all
round and above the board, carries the motor in a bore and four charger magnets in pockets, and three self-tapping
screws through the board hold board, cell and frame together; the lower cup snaps on a groove round the frame. So the frame does the holding and the aluminium only the outside.

Assumed: cell 3 g, board 1 g, motor 0.4 g, magnets 0.16 g each (7.5 g/cm^3); 500 g drops (a pendant on a hard floor). Mill +-0.05 mm (ISO 2768-f).
The brief says what the maker glues (charging contact, magnets, light); everything else loadpath has to hold.
The cell's two tabs run down as 0.4 mm pins, 2 mm long, into two holes of the board, (-6.7, 6.5) and (-6.1, 6.6) as built: it is
soldered there, so the two are placed as one (the brief left them free until 2026-12-31, and a board turned 90 degrees under
its cell read 82 of 88). From the light in the floor to the
cell under the contact board that stack has 0.1 mm of play in all, hence its margin. The motor's leads are not drawn, and nothing here says where they land.
Left out: the silicone band, the charging flex, those pins, the acoustic meshes, and the board's six spring pins (they touch the
floor by design). The brief asks for the same outside in two printed nylon halves that also do the frame's work: `loadpath enclosure`
designs printed parts only (2026-12-31).
"""
from __future__ import annotations

import numpy as np

from . import board_body, minus, named, source, union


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
            {"id": "contact", "shape": "contact.stl", "mass": 0.0003, "place": "given", "held": "glue"},
            *[{"id": k, "shape": k + ".stl", "mass": 0.00016, "place": "given", "held": "glue"} for k in mags],
            {"id": "board", "shape": "board.stl", "mass": 0.001, "watts": 0.1, "rotate": "z", "margin": 0.02},
            {"id": "light", "shape": "light.stl", "installedOn": "board", "mass": 0.0001, "margin": 0.02, "held": "glue",
             "alignTo": {"opening": "eye", "face": "-z", "recess": 0.0}},
            {"id": "battery", "shape": "battery.stl", "kind": "coin-cell", "mass": 0.003, "installedOn": "board", "margin": 0.02},
            {"id": "motor", "shape": "motor.stl", "mass": 0.0004, "rotate": "z", "margin": 0.1}],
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
            {"id": "light", "shape": "../light.stl", "mass": 0.0001, "held": "glue"},
            {"id": "contact", "shape": "../contact.stl", "installedOn": "upper", "mass": 0.0003, "held": "glue"},
            {"id": "battery", "shape": "../battery.stl", "mass": 0.003, "kind": "coin-cell"},
            {"id": "motor", "shape": "../motor.stl", "mass": 0.0004},
            *[{"id": k, "shape": k + ".stl", "mass": 0.00016, "held": "glue"} for k in mags]],
        "openings": []}
    return brief, meshes, {"lower": lower, "upper": upper, "frame": frame,
                           **{f"magnet-{i}": m for i, m in enumerate(magnets)}}, product
