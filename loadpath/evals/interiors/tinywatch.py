"""TinyWATCH S3 smartwatch, revision P10 (Unexpected Maker, GPL-3.0): 37 x 49 x 12.5 mm, FDM.

From the maker: case front, back and button (STEP), the assembled board (STEP, 279 solids). The board's place in the
real case follows from three fits that agree: its two mounting holes on the back's two screw holes (x -11.8, y +-15.5),
its three switches behind the case's three button holes, its USB-C on the port's centre (z -4.7). It sits face down.

Assumed: display 1.8 mm thick, the outline of the front's window less 0.15 mm (1.69 in module), 7 g; cell a stock 402025 (4 x 20 x 25 mm), 4 g
(the seller lists cells to 6 x 25 x 30; one 28 x 25 leaves 0.66 mm of case at the back's rounded edge); board 6 g; a 300 g drop; the display bonded in its window.
"""
from __future__ import annotations

import numpy as np

from . import board_body, box, minus, outer, solids, source, union


def window_fill(front, gap=0.15, thick=1.8):
    """A display the shape of the front's window at z = -1, `gap` smaller all round."""
    import trimesh
    p, _ = front.section([0, 0, 1], [0, 0, -1.0]).to_2D(to_2D=np.eye(4) + np.array([[0, 0, 0, 0]] * 2 + [[0, 0, 0, 1.0]] + [[0] * 4]))
    hole = max((r for q in p.polygons_full for r in q.interiors), key=lambda r: r.length)
    from shapely.geometry import Polygon
    m = trimesh.creation.extrude_polygon(Polygon(hole).buffer(-gap), thick)
    m.apply_translation([0, 0, -thick])
    return m


def build():
    front, back, cap = (union(solids(source("tinywatch-" + p))) for p in ("front-step", "back-step", "button-step"))
    pcb = solids(source("tinywatch-pcb-step"))
    flip = np.diag([-1.0, 1.0, -1.0, 1.0])
    flip[:3, 3] = [15.09, -18.62, -2.3]
    for m in pcb:
        m.apply_transform(flip)
    is_usb = lambda m: m.bounds[0][0] < -16.0 and np.ptp(m.bounds[:, 1]) > 8     # the one part past the board's edge
    usb, board = union([m for m in pcb if is_usb(m)]), board_body([m for m in pcb if not is_usb(m)], [0, 0, 1])
    left = np.diag([-1.0, 1.0, 1.0, 1.0])                          # the same cap in the two holes on the other side
    low = left.copy()
    low[1, 3] = -18.55
    caps = {"button-right": cap, "button-left": cap.copy(), "button-low": cap.copy()}
    caps["button-left"].apply_transform(left)
    caps["button-low"].apply_transform(low)
    for k in ("button-left", "button-low"):
        if caps[k].volume < 0:
            caps[k].invert()
    window = window_fill(front, gap=0.0, thick=3.4)                 # the front's own opening, rounded corners and all
    window.apply_translation([0, 0, 1.0])
    display = window_fill(front)
    for k, m in caps.items():                                       # as drawn a cap overlaps its switch by 0.15 mm (preload); the board sits 0.25 mm to the left
        m.apply_translation([0.35 if k == "button-right" else -0.1, 0, 0])
    port = box([-20.0, -6.3, -7.0], [-16.4, 3.3, -2.4])
    hole = lambda sx, y: box(sorted_lo(sx, y), sorted_hi(sx, y))
    sorted_lo = lambda sx, y: [16.4 if sx > 0 else -20.0, y - 2.1, -6.7]
    sorted_hi = lambda sx, y: [20.0 if sx > 0 else -16.4, y + 2.1, -2.6]
    holes = {"hole-right": hole(1, 8.03), "hole-left": hole(-1, 8.03), "hole-low": hole(-1, -10.37)}
    cuts = [window, port, *holes.values()]
    ext = minus(outer([front, back], cuts), *cuts)
    meshes = {"exterior": ext, "window": window, "port": port, "display": display, "board": board, "usbc": usb, **holes, **caps}
    brief = {
        "name": "tinywatch",
        "description": "A smartwatch to print in PETG on a filament printer: keep the outside, hold the board, the cell and "
                       "three side buttons, the display bonded in the front window. It opens to change the cell and "
                       "survives a drop from the wrist.",
        "exterior": "exterior.stl", "skin": 1.2,
        "openings": [{"id": "window", "shape": "window.stl", "inward": "-z"}, {"id": "port", "shape": "port.stl", "inward": "+x"},
                     *({"id": k, "shape": k + ".stl", "inward": "-x" if k == "hole-right" else "+x"} for k in holes)],
        "components": [
            {"id": "board", "shape": "board.stl", "mass": 0.006, "watts": 0.3, "rotate": "none", "margin": 0.1},
            {"id": "usbc", "shape": "usbc.stl", "installedOn": "board", "mass": 0.001, "margin": 0.1,
             "alignTo": {"opening": "port", "face": "-x", "recess": 1.9}},      # as built: the mouth is 1.9 mm inside
            {"id": "battery", "size": [25.0, 20.0, 4.0], "mass": 0.004, "rotate": "z", "against": "-z", "margin": 0.2},
            *({"id": k, "shape": k + ".stl", "place": "given", "mass": 0.0002} for k in caps),
            {"id": "display", "shape": "display.stl", "place": "given", "external": True, "mount": False, "mass": 0.007,
             "held": "glue"}],
        "split": {"normal": "z", "search": "flat", "screws": {"from": "-z", "size": "M2"}},      # the maker's two M2 go in from the back
        "rest": "-z",
        "loads": {"drop": {"g": 300, "faces": ["-z", "+z", "-x", "+x", "-y", "+y"]}, "connector": {"component": "usbc", "type": "usb-c"}},
        "material": "petg", "process": "fdm", "minMember": 0.8, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 0.5}}
    # as the maker builds it: two screws through the back into nuts on the board, whose edge the front holds, the back's hook opposite them,
    # the cell taped to the back (assumed: no feature for it is drawn)
    product = {
        "name": "tinywatch-original", "exterior": "../exterior.stl",
        "parts": [{"id": "front", "shape": "front.stl", "process": "fdm", "material": "petg"},
                  {"id": "back", "shape": "back.stl", "process": "fdm", "material": "petg", "held": "screw"}],
        "components": [
            {"id": "board", "shape": "../board.stl", "mass": 0.006, "held": "screw"},
            {"id": "usbc", "shape": "../usbc.stl", "installedOn": "board", "alignTo": {"opening": "port"}},
            {"id": "battery", "shape": "battery.stl", "mass": 0.004, "kind": "pouch-cell", "held": "tape"},
            *({"id": k, "shape": f"../{k}.stl"} for k in caps),
            {"id": "display", "shape": "../display.stl", "mass": 0.007, "held": "glue", "external": True}],
        "openings": [{"id": "port", "shape": "../port.stl", "inward": "+x"}]}
    battery = box([-12.5, -10.0, -11.4], [12.5, 10.0, -7.4])        # between the back's screw posts
    return brief, meshes, {"front": front, "back": back, "battery": battery}, product
