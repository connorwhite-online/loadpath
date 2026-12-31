"""Raspberry Pi 3 case (Reiser Lab, Janelia, Fly-Lab-Gear, CERN-OHL-W-2.0): 64 x 90 x 24 mm, FDM, a hood that a flat
bottom plate slides into; the plate carries the wall between the USB sockets too.

From the maker: both printed halves (STL). The Pi is boxes from Raspberry Pi's own mechanical drawing (RPI-3B-V1_2,
https://datasheets.raspberrypi.com/rpi3/raspberry-pi-3-b-mechanical-drawing.pdf, read 2026-12-31): outline, connector
places and heights. The maker's four posts give its place, and every connector then falls inside the maker's hole for it.
Frame: the maker's bottom plate; x across (HDMI side +), y along (USB end +), z up from the plate's inner face.

As built: the Pi stands on four posts, 4 mm up, M2.5 screws through its own holes; the plate slides in two grooves.

The maker's walls are 2.0 mm, but 1.5 at the USB end, where a 2.0 one runs into the board. A brief has one wall: 1.5.
The Pi stands 0.45 toward the HDMI side of those posts, in the middle of the USB and Ethernet holes: on the posts its
Ethernet socket touches one side of its hole, and 0.9 is left at the other.
Margin 0.1: the maker leaves the board 0.1 to that wall (0.2 to their own), the USB shells 0.1 behind them in the roof.

Assumed: Pi 45 g, 4 W; board 1.4 mm; the card goes in through its hole once the case is shut, so only its slot is drawn;
card slot and solder tails 1.5 mm under the board; micro-USB 3 mm high; PETG.
The outside is the hull of the hood, so the plate's 2 mm rim and shallow foot line are left off.
"""
from __future__ import annotations

from . import box, minus, source, union

BOARD = (27.95, -42.2, 4.0)     # the drawing's corner (HDMI side, card end) and the board's underside, from the posts
TOP = 1.4


def _on(l0, l1, w0, w1, z0, z1):
    """A box in the drawing's own frame (l along the 85 mm, w up from the HDMI edge), z from the board's underside."""
    x, y, z = BOARD
    return box([x - w1, y + l0, z + z0], [x - w0, y + l1, z + z1])


def pi3():
    up = lambda l0, l1, w0, w1, h, z0=0.5: _on(l0, l1, w0, w1, z0, TOP + h)
    usb = lambda w: (up(69.7, 87.1, w - 6.55, w + 6.55, 16.0, TOP + 1.0), up(70.0, 85.0, w - 6.0, w + 6.0, 10.0),
                     up(86.75, 87.2, w - 7.5, w + 7.5, 16.0, TOP + 1.0))                          # shell, foot and flange (0.3 mm in at the back: the maker's hood clears it)
    return union([_on(0, 85, 0, 56, 0, TOP), *usb(47.0), *usb(29.0),
                  up(65.7, 87.0, 2.4, 18.1, 13.5, TOP + 0.4), up(66.0, 85.0, 3.0, 17.5, 10.0),    # Ethernet
                  up(24.8, 39.3, 0.0, 10.5, 6.5), up(24.8, 39.3, -1.6, 0.5, 6.5, TOP), up(6.8, 14.5, 0.0, 4.5, 3.0),       # HDMI, power
                  up(6.8, 14.5, -1.1, 0.5, 3.0, TOP), up(50.0, 56.9, 0.0, 12.4, 6.0), up(50.5, 56.5, -2.5, 0.5, 6.0, TOP),  # sound
                  up(7.2, 58.0, 50.0, 55.0, 8.5), up(43.5, 46.4, 0.2, 22.6, 5.5), up(1.6, 5.5, 17.0, 39.0, 5.5),          # pins, camera, display
                  up(20.0, 34.0, 24.4, 38.6, 1.4),                                                                       # processor
                  _on(0.0, 15.0, 22.5, 33.5, -1.5, 0.5),                                                                  # card slot
                  _on(7.2, 58.0, 50.0, 55.0, -1.5, 0.5), _on(72.0, 83.0, 4.0, 52.0, -1.5, 0.5)])                          # tails


def build():
    import trimesh
    hood, plate = (trimesh.load(source("flylab-pi3-case-" + k), force="mesh") for k in ("top", "bottom"))
    hood.vertices = hood.vertices * [1, -1, -1] + [-145.0, 144.65, 21.6]        # printed roof down; turned over onto the plate
    out = hood.convex_hull
    side = lambda y0, y1, z0, z1: box([29.5, y0, z0], [34.0, y1, z1])
    end = lambda x0, x1, z0: box([x0, 41.0, z0], [x1, 46.0, 23.0])
    roof = lambda x0, x1, y0, y1: box([x0, y0, 19.0], [x1, y1, 23.0])
    mic = trimesh.creation.cylinder(3.25, 4.5, sections=48)
    mic.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [1, 0, 0])).apply_translation([31.75, 11.4, 8.9])
    holes = {"power": (side(-38.1, -25.1, 2.75, 11.25), "-x"), "hdmi": (side(-19.1, -1.8, 5.6, 12.6), "-x"), "sound": (mic, "-x"),
             "card": (box([-7.1, -47.0, 2.3], [6.6, -42.5, 4.5]), "+y"),
             "usb-a": (union([end(-26.1, -12.0, 6.4), roof(-26.1, -12.0, 27.4, 46.0)]), "-y"),
             "usb-b": (union([end(-8.1, 6.0, 6.4), roof(-8.1, 6.0, 27.4, 46.0)]), "-y"),
             "ethernet": (box([9.4, 41.0, 5.4], [26.0, 46.0, 19.6]), "-y"),
             **{f"air-{k}": (roof(-14.0, 14.0, y, y + 2.5), "-z") for k, y in enumerate((-37.8, -22.3, -6.8, 8.7))},
             **{f"air-{s}{k}": (roof(*x, y, y + 2.5), "-z") for s, x in (("l", (-29.0, -6.0)), ("r", (6.0, 29.0)))
                for k, y in enumerate((-30.05, -14.55, 0.95, 16.45))}}
    openings = [{"id": k, "shape": k + ".stl", "inward": way} for k, (_m, way) in holes.items()]
    ports = [k for k in holes if not k.startswith("air")]
    screws = [_hole(*q) for q in ((3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5))]
    pi = minus(pi3(), *screws)
    brief = {
        "name": "pi3case",
        "description": "A desktop case to print in PETG on a filament printer for a Raspberry Pi 3: keep the outside with its flat "
                       "bottom, every port at its hole, air through the roof, and open it to change the Pi.",
        "exterior": "exterior.stl", "skin": 1.5, "openings": openings,
        "components": [{"id": "pi", "shape": "pi.stl", "mass": 0.045, "watts": 4.0, "rotate": "none", "margin": 0.1, "through": ports}],
        "split": {"normal": "z"},
        "rest": "-z",
        "loads": {"use": {"place": "table"}},
        "material": "petg", "process": "fdm", "minMember": 0.8, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 1.0}}
    product = {
        "name": "pi3case-original", "exterior": "../exterior.stl",
        "parts": [{"id": "hood", "shape": "hood.stl", "process": "fdm", "material": "petg", "build": "-z"},
                  {"id": "plate", "shape": "plate.stl", "process": "fdm", "material": "petg", "build": "+z"}],
        "components": [{"id": "pi", "shape": "../pi.stl", "mass": 0.045, "alignTo": {"opening": "hdmi"},
                        "held": {"by": "screw", "screws": [{"size": "M2.5"}]}}],
        "openings": [{**q, "shape": "../" + q["shape"]} for q in openings]}
    # a hole through both outside and hood: the outside keeps the maker's port shapes, not the cut plate's grooves
    return brief, {"exterior": out, "pi": pi, **{k: m for k, (m, _w) in holes.items()}}, {"hood": hood, "plate": plate}, product


def _hole(l, w):
    import trimesh
    x, y, z = BOARD
    return trimesh.creation.cylinder(1.375, 8.0, sections=32).apply_translation([x - w, y + l, z])
