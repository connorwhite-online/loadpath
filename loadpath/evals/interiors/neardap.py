"""Near-DAP wireless debugger, slim case (jjh686, MIT): 31 x 48 x 12 mm, FDM, a development board in a snap-together box.

From the maker: both printed halves (STL), and the board as the boxes of their own reference model
(`scripts/build_neardap_case.py` at the pinned commit: board, radio module, shield, USB-C, light, two buttons, pin
headers and their tails), all in one frame: x across, y from the USB-C end, z up from the case's underside.

As built: the board lies on two rails under its long edges, 0.3 mm clear at its sides, between a rear stop and the front
wall; four snap legs reach down from the lid into windows in the side walls; a pad on the lid stops the shield 0.6 mm up.

Assumed: board with parts 8 g; PETG; carried in a pocket. The lettering is left off the outside, and so is the cable-tie
tunnel under the board. The headers stand 2.1 mm proud of the lid by design,
in slots the maker cut 0.11 mm clear of them at the USB end: hence the board's small margin.
"""
from __future__ import annotations

import numpy as np

from . import box, minus, source, union


BESIDE = ("pins-left", "pins-right")     # the lettering left off runs within 1 mm of these slots, and reads as holes left shut


def _pill(x0, y0, x1, y1, z0, z1, r):
    import trimesh
    from shapely.geometry import box as rect
    m = trimesh.creation.extrude_polygon(rect(x0, y0, x1, y1).buffer(-r).buffer(r, quad_segs=8), z1 - z0)
    return m.apply_translation([0, 0, z0])


def build():
    import trimesh
    base, lid = (union([trimesh.load(source("neardap-" + k), force="mesh")]) for k in ("base", "lid"))
    board = union([box([-12.70, 0.0, 4.0], [12.70, 38.12, 5.6]), box([-9.01, 18.24, 5.6], [9.01, 43.74, 6.48]),       # board, module
                   box([-7.92, 19.28, 6.45], [7.96, 36.71, 8.38]), box([-1.96, 11.23, 5.6], [2.97, 16.17, 7.21]),     # shield, light
                   *(box([a, 1.17, 5.6], [a + 3.02, 5.31, 6.9]) for a in (-9.61, 6.59)),                              # buttons
                   *(box([a, 0.01, 5.6], [a + 2.54, 38.11, 14.1]) for a in (-12.70, 10.16)),                          # headers
                   *(box([a, 1.0, 2.0], [a + 1.05, 37.1, 4.0]) for a in (-11.95, 10.90))])                            # their tails
    usb = box([-4.41, -1.33, 5.6], [4.41, 6.66, 8.82])
    top = (10.8, 13.0)                                   # through the brief's own 1.2 mm wall: cut as deep as the maker's 2.4 mm lid
                                                         # they were passages, and loadpath drew a 1.2 mm tube round each
    holes = {"pins-left": _pill(-12.9, -0.1, -10.0, 38.3, *top, 0.45), "pins-right": _pill(10.0, -0.1, 12.9, 38.3, *top, 0.45),
             "light": _pill(-2.32, 10.89, 3.28, 16.49, *top, 1.0),
             "reset": _pill(-9.05, 1.85, -6.95, 4.65, *top, 0.8), "boot": _pill(6.95, 1.85, 9.05, 4.65, *top, 0.8)}
    port = box([-6.2, -2.75, 3.8], [6.2, -0.35, 10.5])
    ext = minus(union([base, lid]).convex_hull, port, *holes.values())           # a rounded box; every hole in it is one of these
    meshes = {"exterior": ext, "port": port, **holes, "board": board, "usbc": usb}
    ports = [{"id": "port", "shape": "port.stl", "inward": "+y"}, *({"id": k, "shape": k + ".stl", "inward": "-z"} for k in holes)]
    brief = {
        "name": "neardap",
        "description": "A pocket case to print in PETG on a filament printer for a development board: keep the outside, hold "
                       "the board with its USB-C at the slot, its two pin rows standing out through the lid, its light and "
                       "two buttons under their holes. It snaps together without screws and survives a drop.",
        "exterior": "exterior.stl", "skin": 1.2, "openings": ports,
        "components": [
            {"id": "board", "shape": "board.stl", "mass": 0.007, "watts": 0.5, "rotate": "none", "margin": 0.05,
             "through": ["pins-left", "pins-right"]},
            {"id": "usbc", "shape": "usbc.stl", "installedOn": "board", "mass": 0.001, "margin": 0.15,
             "alignTo": {"opening": "port", "face": "-y", "recess": 0.42}}],
        "split": {"normal": "z", "search": "flat"},
        "rest": "-z",
        "loads": {"use": {"place": "pocket"}, "connector": {"component": "usbc", "type": "usb-c"}},
        "material": "petg", "process": "fdm", "minMember": 0.8, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 0.5}}
    product = {
        "name": "neardap-original", "exterior": "../exterior.stl",
        "parts": [{"id": "lid", "shape": "lid.stl", "process": "fdm", "material": "petg", "held": "snap", "build": "-z"},
                  {"id": "base", "shape": "base.stl", "process": "fdm", "material": "petg"}],
        "components": [{"id": "board", "shape": "../board.stl", "mass": 0.007},
                       {"id": "usbc", "shape": "../usbc.stl", "installedOn": "board", "alignTo": {"opening": "port"}}],
        "openings": [{**q, "shape": "../" + q["shape"]} for q in ports]}
    return brief, meshes, {"base": base, "lid": lid}, product
