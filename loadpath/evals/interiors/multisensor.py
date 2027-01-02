"""ESPHome indoor multi-sensor, corner mount (Mike Lawrence, CERN-OHL-P-2.0): 55 x 62 x 40 mm, FDM, screwed into a corner.

From the maker: front body, back body, printed speaker box and the assembled board (1372 solids: radar, motion sensor,
CO sensor, USB-C), all STEP. The case files share one frame, drawn at 45 degrees; here the front faces +z, the USB-C
points to -y. The board's place follows from three fits that agree: USB-C on its slot's centre, motion sensor and light
pipe in their holes in the front, and the speaker box's feet 0.4 mm (its gasket) over the board's face.

As built: board trapped between the front's corner posts and the back's rim, speaker box screwed to the board, air sensor
between two ribs in the back and shut in by the wall plate, front snapped to back.

From the maker's .kicad_pcb, which the STEP agrees with (`board_file`): where the board's connectors open. Its body stays the STEP's, which has the radar
boards and the motion sensor's lens the board file cannot hold.

Assumed: air sensor 55.2 x 25.6 x 21.2 mm, 36 g (Sensirion SEN66, no open CAD: a box); board with modules 38 g, speaker box
9 g; a 200 g drop.

Wiring: "a small cable connects the SEN66 to the PCB [and] must be in place before" the bodies snap together (enclosure/README.md); J1 on the board is a JST GH of six
ways (BM06B-GHS-TBT), and Sensirion names GHR-06V-S for its own socket. J1's place is the board file's, the mated plug's back 0.5 mm below the header (assumed). Where the SEN66's socket is, is in a figure this was read without:
assumed: the middle of the long side toward J1, where the back leaves its two holders open. The speaker driver (Same Sky CMS-251437-24SP-X8, solder pads) sits in the printed
box over J5, "solder holes for up to 24 ga wire". Radar, motion and CO sensors sit in sockets and are part of the board's body here.
The air slots of a side (21 to 28, 2 mm wide) are one opening each; the back's six wall screw holes are left out.
"""
from __future__ import annotations

import numpy as np

from . import board_body, box, minus, mouth, solids, source, union


def slots(case, axis, sign, depth=1.1):
    """The maker's own air slots through one side of the case, as one cutter from 1 mm outside to `depth` inside."""
    import trimesh
    from shapely.geometry import Polygon
    face = case.bounds[int(sign > 0)][axis]
    n = np.eye(3)[axis]
    flat, back = case.section(plane_origin=n * (face - 0.25 * sign), plane_normal=n).to_2D()
    out = []
    for hole in (h for q in flat.polygons_full for h in q.interiors):
        if 6.0 < Polygon(hole).area < 20.0:                       # the port and slivers are not slots
            m = trimesh.creation.extrude_polygon(Polygon(hole), 1.0 + depth)
            m.apply_transform(back)
            k = m.bounds[int(sign > 0)][axis]
            m.apply_translation(n * (face + sign - k))
            out.append(m)
    return union(out)


def board_file(place, usb, eye):
    """Where a wire meets the board, off the maker's own board file, in the case's frame: J1 (air sensor's cable, JST GH). The file is used only if it is
    the board the STEP shows here: its USB-C mouth on the STEP's socket and its motion sensor on the eye's axis, seen from the front, both within 0.3 mm (0.01 and 0.004 read)."""
    from ... import kicad
    b = kicad.read_board(source("esphome-multisensor-kicad"), use_models=False)
    frame = np.eye(4)                          # KiCad exports a STEP in the page's place, y up, z 0 at the laminate's underside (1.51 thick, without copper)
    frame[:3, 3] = [b["origin"][0], -b["origin"][1], 0.5 * (1.51 - b["thickness"])]
    frame = place @ frame
    at = lambda p: (frame[:3, :3] @ [*p, 0.0] + frame[:3, 3])[:2]
    pir = at(next(p["at"] for p in b["parts"] if p["ref"] == "U15"))
    lo, hi = usb.bounds
    port = np.array(kicad.ports(b, ["J2"], frame)[0]["at"])[:2]
    off = {"USB-C": np.linalg.norm(port - [0.5 * (lo[0] + hi[0]), lo[1]]), "motion sensor": np.linalg.norm(pir - eye.bounds.mean(axis=0)[:2])}
    if max(off.values()) > 0.3:
        raise ValueError(f"the board file is not the board in the STEP: {off}")
    j1, = kicad.ports(b, ["J1"], frame)
    j1["at"] = [*j1["at"][:2], j1["at"][2] - 0.5]      # the cable leaves the back of the mated plug, 0.5 mm past the header (assumed)
    return [{**j1, "joint": "plug", "plug": "jst-gh-6"}]


AIR = {"id": "sen66-cable", "cable": {"type": "bundle", "wires": 6, "awg": 26, "insulation": "pvc", "od": 2.8, "minBendRadius": 3.0}, "sources": {
    "plug": "the board's bill of materials (J1); SEN6x datasheet, https://sensirion.com/media/documents/FAFC548D/693FBB15/PS_DS_SEN6x.pdf, read 2026-12-31",
    "cable": "AWG 26 or thicker (SEN6x datasheet); JST GH takes 30 to 26 and 1.0 mm of insulation; six side by side, 2.8 mm round, is 1.15 x sqrt(6) x 1.0",
    "minBendRadius": "assumed: wires.py's rule, 3 x one of its loose wires",
    "length": "assumed: the maker says only that it is small", "from.at": "assumed"}}
TALK = {"id": "speaker-lead", "cable": {"type": "bundle", "wires": 2, "awg": 26, "insulation": "pvc"}, "sources": {
    "cable": "assumed; the holes take up to AWG 24 (bill of materials, J5)", "length": "assumed: from the driver's pads to J5 inside the box"}}


def build():
    import trimesh
    s = 0.5 ** 0.5
    turn = np.array([[s, -s, 0, 0], [0, 0, 1, 0], [-s, -s, 0, 0], [0, 0, 0, 1.0]])
    front, back, speaker = (union(solids(source("esphome-multisensor-" + k))) for k in ("front", "back", "speaker"))
    for m in (front, back, speaker):
        m.apply_transform(turn)
    pcb = solids(source("esphome-multisensor-board"), 0.08)
    place = np.diag([-1.0, 1.0, -1.0, 1.0])
    place[:3, 3] = [121.75, 93.75, 47.9]
    is_usb = lambda m: 116.5 < m.bounds[0][0] and m.bounds[1][0] < 126.5 and m.bounds[0][1] < -90 and m.bounds[1][1] < -84
    usb = union([m for m in pcb if is_usb(m)])
    board = board_body([m for m in pcb if not is_usb(m) and m.convex_hull.volume > 2.0], [0, 0, 1])     # parts under 2 mm^3 left out
    for m in (usb, board):
        m.apply_transform(place)
    round_ = lambda r, x, y, lo, hi: trimesh.creation.cylinder(r, segment=[[x, y, lo], [x, y, hi]], sections=96)
    eye, pipe = round_(10.46, 0.0, 18.9, 58.5, 61.0), round_(2.75, 21.0, 55.7, 57.5, 59.2)      # the light's hole stops 0.5 mm short of the face
    air = union([box([-12.8, 6.5, 18.6], [12.8, 55.7, 39.8]), box([-9.8, 3.5, 18.6], [9.8, 58.7, 39.8])])    # corners cleared
    case = union([front, back])
    port = mouth(case, "y", 0.5, (-5.2, 42.4), (5.2, 47.0), -1.0, 1.1)
    rear = mouth(back, "z", 19.5, (-13.5, 2.8), (13.5, 59.4), 18.0, 20.6)
    sides = {"vent-left": (0, -1), "vent-right": (0, 1), "vent-bottom": (1, -1), "vent-top": (1, 1)}
    vents = {k: slots(case, *at) for k, at in sides.items()}
    cuts = [port, eye, rear, *vents.values()]
    ext = minus(case.convex_hull, *cuts)     # a convex case; every hole through it is one of these, the light's is from inside
    meshes = {"exterior": ext, **vents, "port": port, "eye": eye, "pipe": pipe, "rear": rear, "board": board, "usbc": usb, "speaker": speaker, "air-sensor": air}
    j1 = board_file(place, usb, eye)
    brief = {
        "name": "multisensor",
        "description": "A room sensor to print in PETG on a filament printer: keep the outside, hold the board behind its "
                       "motion-sensor and light holes with its USB-C at the slot, the speaker box on the board, and the "
                       "air slots open; the air sensor breathing through the back. It opens for assembly and survives a drop.",
        "exterior": "exterior.stl", "skin": 1.0,
        "openings": [{"id": "port", "shape": "port.stl", "inward": "+y"}, {"id": "eye", "shape": "eye.stl", "inward": "-z"},
                     {"id": "pipe", "shape": "pipe.stl", "inward": "-z"}, {"id": "rear", "shape": "rear.stl", "inward": "+z"},
                     *({"id": k, "shape": k + ".stl", "inward": ("-" if sign > 0 else "+") + "xy"[axis]} for k, (axis, sign) in sides.items())],
        "components": [
            {"id": "board", "shape": "board.stl", "mass": 0.038, "watts": 1.0, "rotate": "none", "margin": 0.1,
             "through": ["eye", "pipe"], "ports": j1},
            {"id": "usbc", "shape": "usbc.stl", "installedOn": "board", "mass": 0.001, "margin": 0.1,
             "alignTo": {"opening": "port", "face": "-y", "recess": 1.3}},
            {"id": "speaker", "shape": "speaker.stl", "installedOn": "board", "mass": 0.009, "margin": 0.1,
             "joint": {"by": "solder", "to": "board", "lead": 20, "source": "its two wires stay inside the box: soldered at J5 before the box goes on"}},
            {"id": "air-sensor", "shape": "air-sensor.stl", "mass": 0.036, "place": "given", "held": "clamp",
             "ports": [{"id": "socket", "at": [-12.8, 31.0, 34.0], "direction": "-x", "joint": "plug", "plug": "jst-gh-6"}]}],      # by the wall plate; it has to stand 0.4 mm proud of the back
        "wires": [{**AIR, "from": "air-sensor.socket", "to": "board.J1"}],
        "split": {"normal": "z", "search": "flat"},
        "rest": "-z",
        "loads": {"use": {"place": "wall"}, "connector": {"component": "usbc", "type": "usb-c"}},
        "material": "petg", "process": "fdm", "minMember": 1.0, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 0.6}}
    product = {
        "name": "multisensor-original", "exterior": "../exterior.stl",
        "parts": [{"id": "front", "shape": "front.stl", "process": "fdm", "material": "petg", "held": "snap", "build": "-z"},
                  {"id": "back", "shape": "back.stl", "process": "fdm", "material": "petg"}],
        "components": [
            {"id": "board", "shape": "../board.stl", "mass": 0.038},
            {"id": "usbc", "shape": "../usbc.stl", "installedOn": "board", "alignTo": {"opening": "port"}},
            {"id": "speaker", "shape": "../speaker.stl", "installedOn": "board", "mass": 0.009, "held": "screw",
             "process": "fdm", "material": "petg"},      # printed too
            {"id": "air-sensor", "shape": "../air-sensor.stl", "mass": 0.036, "held": "clamp"}],      # by the wall plate
        "wires": [{**AIR, "from": {"component": "air-sensor", "at": [-12.8, 31.0, 34.0], "direction": "-x", "joint": "plug", "plug": "jst-gh-6"},
                   "to": {"component": "board", **{k: j1[0][k] for k in ("at", "direction", "joint", "plug")}}, "length": 40},
                  {**TALK, "from": {"component": "speaker", "joint": "solder"}, "to": {"component": "board", "joint": "solder"}, "length": 20}],
        "openings": [{"id": "port", "shape": "../port.stl", "inward": "+y"}]}
    return brief, meshes, {"front": front, "back": back}, product
