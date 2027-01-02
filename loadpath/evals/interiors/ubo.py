"""Ubo Pod (Ubo Technology, CERN-OHL-S-2.0): a 99 x 130 x 51 mm desktop computer round a Raspberry Pi 4.

From the maker: aluminium frame, back cover, front light ring, the side and front boards (STEP). The Pi is drawn here
as boxes from Raspberry Pi's own dimensions (85 x 56 mm; Ethernet and USB centred 45.75, 27 and 9 mm up the edge; 16 and
13.5 mm tall), because the model in the maker's repository has no known licence. Each file has its own frame; the poses here follow from fits that agree: the Pi's Ethernet and USB on
three of the frame's ports, the side board's two USB, audio, card and Ethernet-side jacks on five more, the two 40-pin
headers on each other, and the cover's posts in the frame with no overlap. The front (light ring) faces -z.

Wiring: none by cable. The front board plugs onto the Pi's 40-pin header and the side board's own plugs (HDMI, USB-C, sound) go into the Pi's sockets; a 2 x 8 header joins the
two (github.com/ubopod/ubo-pcb, boards/ubo-sideboard/v1.5.2-kicad/README.md, read 2026-12-31).

As built: the frame is an extrusion milled for ports, with card slots for the boards; the cover's four posts take the
screws and its louvres let the Pi breathe. The three boards plug into each other and go in as one stack.

How the ring stays on is not published, and its solid has nothing to snap by: four plain posts in holes (2026-12-31).

Assumed: boards 46 g (Pi), 35 g and 45 g; Pi 5 W, side board 1 W; 300 g drops. Left out: board parts whose hull is under
30 mm^3, the speaker holes and louvres, the keypad and display, which sit on the front board outside the brief's shell. The
maker's frame is aluminium; the brief asks for the same outside in two nylon halves (`loadpath enclosure` prints only).

The brief's wall is 1.6 mm and its room 0.1: the maker's boards touch the inside of a 2.0 mm wall at the ports, and one of the side
board's sockets stands 1.77 mm inside the outside. With 2.0 and 0.3, as the brief first said, no place existed (2026-12-31).
The port holes are as deep as the maker's wall. Drawn 1 mm deeper they were passages, which loadpath lines, and the lining took the
room the boards stand in.
"""
from __future__ import annotations

import numpy as np

from . import _manifold, board_body, box, minus, mouth, solids, source, union

PORTS = {   # where each port hole is in the frame's +x wall, y then z; the outline itself is read off the frame
    "ethernet": (-24.3, -11.4, -13.0, -2.3), "usb-a": (-5.8, 7.7, -17.4, -2.7), "usb-b": (12.2, 25.6, -17.4, -2.7),
    "usb-c": (38.1, 43.4, -20.0, -5.2), "usb-d": (49.9, 55.3, -20.0, -5.2), "hdmi": (57.1, 71.7, -5.6, 0.7),
    "audio": (29.2, 35.0, -8.4, -2.6), "jack": (67.3, 71.8, -0.3, 4.2), "card": (74.3, 77.5, -12.6, -3.7)}


def _pose(turn, move):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, move
    return m


def raspberry_pi_4():
    """x along the 85 mm side, y up from the board's middle, z towards the edge away from the 40-pin header."""
    b = lambda x0, x1, z0, z1, h: box([x0, 0.5, z0], [x1, h + 0.7, z1])
    return union([box([-42.5, -0.7, -28.0], [42.5, 0.7, 28.0]),
                  b(24.4, 45.5, -25.75, -9.75, 13.5), b(28.0, 45.3, -5.6, 7.6, 16.0), b(28.0, 45.3, 12.4, 25.6, 16.0),     # Ethernet, USB
                  b(-35.4, -15.4 + 31.0, -27.0, -22.0, 2.5), b(-20.8, -5.8, -8.0, 7.0, 2.4), b(-35.8, -26.8, 21.7, 29.0, 3.2),  # header, chip, USB-C
                  b(-19.8, -12.8, 21.0, 29.0, 3.0), b(-6.3, 0.7, 21.0, 29.0, 3.0), b(8.0, 15.0, 15.0, 29.5, 6.0)])     # HDMI, HDMI, audio


def build():
    import trimesh
    flip = np.diag([-1.0, 1.0, -1.0])
    poses = {"case": np.eye(4), "cover": _pose(np.eye(3), [3.3, 25, 18]), "ring": _pose(flip, [3.3, 25, -22.2]),
             "pi4": _pose([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [1.1, 0, -0.8]),
             "side-pcb": _pose(flip, [44.7, 26, -2.3]), "top-pcb": _pose(flip, [45.6, -36, -20.4])}
    big = {"side-pcb": 30.0, "top-pcb": 30.0}
    part = {}
    for k, pose in poses.items():
        if k == "pi4":
            part[k] = raspberry_pi_4().apply_transform(pose)
            continue
        ms = [m for m in solids(source(f"ubo-{k}-step"), 0.3 if k in big else 0.08) if k not in big or m.convex_hull.volume > big[k]]
        for m in ms:
            m.apply_transform(pose)
        part[k] = board_body(ms, [0, 0, 1], 0.5, 0.1) if k in big else union(ms)
        if k in big:                                                    # crumbs the collapsing cut loose
            part[k] = max(part[k].split(only_watertight=False), key=lambda m: abs(m.volume))
    holes = {k: mouth(part["case"], "x", 48.2, (a - 0.3, c - 0.3), (b + 0.3, d + 0.3), 46.6, 50.0) for k, (a, b, c, d) in PORTS.items()}
    front = mouth(part["ring"], "z", -26.0, (-48.0, -38.0), (46.0, 88.0), -29.0, -25.2)        # the ring's own window
    body = union([part["case"], part["cover"], part["ring"]]).convex_hull
    face = _manifold(part["top-pcb"]).trim_by_plane([0, 0, 1.0], -26.8).to_mesh()         # its display and keys end flush in the window
    part["top-pcb"] = trimesh.Trimesh(face.vert_properties[:, :3], face.tri_verts)
    meshes = {"exterior": minus(body, front, *holes.values()), "front": front, "pi": part["pi4"], "side": part["side-pcb"],
              "face": part["top-pcb"], **holes}
    brief = {
        "name": "ubo",
        "description": "A desktop computer case to print in nylon: keep the outside, hold a Raspberry Pi with its two boards "
                       "plugged on, every port at its hole, room for air, and open it to change the Pi.",
        "exterior": "exterior.stl", "skin": 1.6,
        "openings": [*[{"id": k, "shape": k + ".stl", "inward": "-x"} for k in PORTS], {"id": "front", "shape": "front.stl", "inward": "+z"}],
        "components": [
            {"id": "pi", "shape": "pi.stl", "mass": 0.046, "watts": 5.0, "rotate": "none", "margin": 0.1,
             "through": [*PORTS, "front"]},          # the stack's nine jacks each at its own hole, not one centred on it
            {"id": "side", "shape": "side.stl", "installedOn": "pi", "mass": 0.035, "watts": 1.0, "margin": 0.1, "joint": "plug"},
            {"id": "face", "shape": "face.stl", "installedOn": "pi", "mass": 0.045, "margin": 0.1, "joint": "plug"}],
        # (it opens again, as the maker's does by its screws: to change the Pi or its card)
        "split": {"normal": "z", "search": "flat", "snaps": {"returnAngle": 45}},
        "rest": "+z",
        "loads": {"use": {"place": "table"}},
        "material": "pa12", "process": "mjf", "minMember": 1.2, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 1.0}}
    product = {
        "name": "ubo-original", "exterior": "../exterior.stl",
        "parts": [{"id": "case", "shape": "case.stl", "process": "milling", "material": "6061-t6", "accuracy": 0.1},
                  {"id": "cover", "shape": "cover.stl", "process": "fdm", "material": "abs", "held": "screw", "build": "-z"},
                  {"id": "ring", "shape": "ring.stl", "process": "fdm", "material": "petg", "held": "unknown", "build": "+z"}],
        "components": [
            {"id": "pi", "shape": "../pi.stl", "mass": 0.046, "alignTo": {"opening": "ethernet"}},
            {"id": "side", "shape": "../side.stl", "installedOn": "pi", "mass": 0.035, "joint": "plug"},
            {"id": "face", "shape": "../face.stl", "installedOn": "pi", "mass": 0.045, "joint": "plug"}],
        "openings": [{"id": k, "shape": f"../{k}.stl", "inward": "-x"} for k in PORTS]}
    return brief, meshes, {"case": part["case"], "cover": part["cover"], "ring": part["ring"]}, product
