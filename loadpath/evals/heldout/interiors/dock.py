"""Omi charging dock (Based Hardware, MIT): 26 mm round, 7.4 mm thick, a cable out of one side, resin printed.

From the maker: every part at its place in the product's STEP assembly; the assembly's y is turned to z (pins down).

As built: a cup with 1.3 mm walls and a flat cap. Two M2 screws go through cap and board into posts of the cup, the four
magnets sit in open collars, the cable's moulded end is trapped between cup and cap, a silicone foot covers the screws.

Assumed: board 0.6 g, magnets 0.28 g each, cable end 1 g; 300 g drops; the two spring pins drawn pressed flush, 0.6 mm
shorter than free. Left out: the silicone foot, 1 mm proud of the cup.
"""
from __future__ import annotations

import numpy as np

from ...interiors import _manifold, minus, named, source, union


def build():
    import trimesh
    turn = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    parts = [(n, m.apply_transform(turn)) for n, m in named(source("omi-assembly-step")) if "CHARGERV2" in n]
    of = lambda key: [m for n, m in parts if key in n]
    cup, cap, magnets = union(of("CASEA")), union(of("CASEB")), of("MAGNET-4030")
    rod = lambda r, a, b: trimesh.creation.cylinder(r, segment=[a, b], sections=64)
    pins = union([q.convex_hull for q in of("POGOPIN")])
    board = _manifold(union(of("CHARGERV2-PCB") + [pins])).trim_by_plane([0, 0, 1.0], 9.1).to_mesh()
    board = trimesh.Trimesh(board.vert_properties[:, :3], board.tri_verts)
    cable = _manifold(union(of("USB-CABLE"))).trim_by_plane([0, 1.0, 0], -17.5).to_mesh()
    cable = trimesh.Trimesh(cable.vert_properties[:, :3], cable.tri_verts)
    v = cup.vertices
    nose = trimesh.points.PointCloud(v[v[:, 1] < -12.95]).convex_hull
    nose = trimesh.points.PointCloud(np.vstack([nose.vertices, nose.vertices + [0, 4.0, 0]])).convex_hull
    body = union([trimesh.points.PointCloud(v[np.hypot(v[:, 0], v[:, 1]) < 13.01]).convex_hull, nose])
    pin = [rod(1.05, [0, y, 8.0], [0, y, 10.2]) for y in (0.0, 3.2)]
    slot = trimesh.creation.box(bounds=[[-1.45, -18.0, 11.2], [1.45, -11.0, 14.3]])
    meshes = {"exterior": minus(body, *pin, slot), "pin-0": pin[0], "pin-1": pin[1], "slot": slot, "board": board, "cable": cable}
    mags = [f"magnet-{i}" for i in range(len(magnets))]
    meshes.update(zip(mags, magnets))
    brief = {
        "name": "dock",
        "description": "A small charging dock to print in resin in two halves: keep the outside, hold the board with its two "
                       "pins at their holes, the four magnets that find the pendant, and the cable so a pull does not reach the board.",
        "exterior": "exterior.stl", "skin": 1.0,
        "openings": [{"id": "pin-0", "shape": "pin-0.stl", "inward": "+z"}, {"id": "pin-1", "shape": "pin-1.stl", "inward": "+z"},
                     {"id": "slot", "shape": "slot.stl", "inward": "+y"}],
        "components": [
            *[{"id": k, "shape": k + ".stl", "mass": 0.00028, "place": "given", "held": "glue"} for k in mags],
            {"id": "cable", "shape": "cable.stl", "mass": 0.001, "place": "given"},
            {"id": "board", "shape": "board.stl", "mass": 0.0006, "rotate": "none", "margin": 0.1,
             "alignTo": {"opening": "pin-0", "face": "-z", "recess": 0.0}}],
        "split": {"normal": "z", "search": "flat", "screws": {"from": "+z", "size": "M2"}},
        "rest": "-z",
        "loads": {"drop": {"g": 300, "faces": ["-z", "+z", "-x", "+x"]}},
        "material": "resin-tough", "process": "sla", "minMember": 0.8, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 0.35}}
    product = {
        "name": "dock-original", "exterior": "../exterior.stl",
        "parts": [{"id": "cup", "shape": "cup.stl", "process": "sla", "material": "resin-tough"},
                  {"id": "cap", "shape": "cap.stl", "process": "sla", "material": "resin-tough", "held": "screw"}],
        "components": [
            {"id": "board", "shape": "../board.stl", "mass": 0.0006, "held": "screw"},
            {"id": "cable", "shape": "../cable.stl", "mass": 0.001},
            *[{"id": k, "shape": f"../{k}.stl", "mass": 0.00028, "held": "glue"} for k in mags]],
        "openings": []}
    return brief, meshes, {"cup": cup, "cap": cap}, product
