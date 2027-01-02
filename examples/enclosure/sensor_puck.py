"""
A handheld sensor puck: the designer's exterior in, everything inside
designed (loadpath enclosure).

The exterior is a soft pebble, 67 x 56 x 24 mm, with a USB-C port at one
end (the opening the designer drew), split in two halves that snap
together. What goes inside is a list, not a layout: a 45 x 30 x 6 mm LiPo,
a 40 x 28 mm board with its USB-C receptacle, and a coin haptic motor on
its own adhesive. The agent places them (the receptacle out through its
port, the battery on the floor, the motor up under the top by the board),
finds how each goes in, draws the ribs that hold each on every side and
the snaps that hold the halves, and designs the rest of the inside for a
1.5 m drop on any face and a hard squeeze, in PA12 (SLS). The exterior is
never changed.

The battery lies across the puck so the board over it can stand on ribs
at both of its ends: lying along it, 18 of the board's 28 mm hung over the
cell with nothing under them.

--door writes the one-piece version instead: everything goes in through a
52 x 32 mm door underneath. Nothing here can fasten that door, and the
report says so.

    python examples/enclosure/sensor_puck.py [--out puck-out] [--door] [--run] [--quick]

Writes the exterior and component STLs and the brief to --out, then runs
`loadpath enclosure` (placement and study; --run designs and checks it).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np


def _stl(man, path):
    import trimesh
    m = man.to_mesh()
    trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(path)
    return os.path.basename(path)


def rounded_box(size, r, seg=48):
    import manifold3d as m3d
    sx, sy, sz = [s / 2 - r for s in size]
    return m3d.Manifold.batch_hull([m3d.Manifold.sphere(r, seg).translate((x, y, z))
                                    for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])


def stadium(w, h, seg=32):
    """A w x h slot with round ends, about the origin: the outline of a USB-C shell."""
    import manifold3d as m3d
    c = m3d.CrossSection.circle(h / 2, 4 * seg)
    return m3d.CrossSection.batch_hull([c.translate((x, 0)) for x in ((h - w) / 2, (w - h) / 2)])


def usb_c_receptacle():
    """A 16-pin USB-C receptacle, its mouth toward -y at y = 0 and its shell standing on z = 0. Sizes as on common datasheets (HRO
    TYPE-C-31-M-12 and its like): shell 8.94 x 3.16 x 7.3 mm, mouth 8.34 x 2.56, tongue 6.69 x 0.7 set 0.7 back. Legs and pins are left out."""
    import manifold3d as m3d

    def bar(section, y0, y1):
        return m3d.Manifold.extrude(section, y1 - y0).rotate((-90, 0, 0)).translate((0, y0, 3.16 / 2))
    return bar(stadium(8.94, 3.16), 0, 7.3) - bar(stadium(8.34, 2.56), -1, 6.2) + bar(m3d.CrossSection.square((6.69, 0.7), True), 0.7, 6.5)


def write(out, door=False, length=None):
    import manifold3d as m3d
    length = length or (84.0 if door else 67.0)          # the door and the cell behind it need the longer one
    os.makedirs(out, exist_ok=True)
    L, W, H = float(length), 56.0, 24.0
    ext = rounded_box((L, W, H), 9.0)
    # the USB-C port: a slot through the -y end
    # (each opening is drawn just through the 1.2 mm skin: a deeper cut would
    # be a pocket in the exterior, with walls of its own)
    # as round as the receptacle behind it, 0.7 mm clear of its shell all round
    port = m3d.Manifold.extrude(stadium(8.94 + 1.4, 3.16 + 1.4), 5.4).rotate((-90, 0, 0)).translate((0, -W / 2 - 4.0, 1.5))
    hatch = m3d.Manifold.cube((52.0, 32.0, 3.4)).translate((-26.0, -16.0, -H / 2 - 2.0))
    files = {
        "exterior": _stl(ext - port - hatch if door else ext - port, os.path.join(out, "exterior.stl")),
        "port": _stl(port, os.path.join(out, "port.stl")),
    }
    if door:
        files["door"] = _stl(hatch, os.path.join(out, "door-opening.stl"))
        # the door itself: the designer's, fills the opening's inner 1.6 mm
        files["lid"] = _stl(m3d.Manifold.cube((51.6, 31.6, 1.4)).translate((-25.8, -15.8, -H / 2 + 0.0)),
                            os.path.join(out, "door.stl"))
    # the board and its receptacle in the board's own frame (as its CAD would be)
    board = m3d.Manifold.cube((40.0, 28.0, 1.6)).translate((-20.0, -14.0, -0.8)) + \
        m3d.Manifold.cube((14.0, 10.0, 2.5)).translate((-2.0, -4.0, 0.8))      # the tallest parts on top
    usbc = usb_c_receptacle().translate((0, -14.0 - 2.6, 0.8))   # overhangs the edge
    files["board"] = _stl(board, os.path.join(out, "board.stl"))
    files["usbc"] = _stl(usbc, os.path.join(out, "usbc.stl"))
    brief = {
        "name": "sensor-puck",
        "description": "a handheld sensor puck: battery, board, USB-C, haptic motor inside a designer's pebble",
        "exterior": files["exterior"], "skin": 1.2,
        "openings": [{"id": "usb-port", "shape": files["port"], "inward": "+y"}],
        "components": [
            {"id": "board", "shape": files["board"], "mass": 0.008, "watts": 0.3, "rotate": "z",
             "margin": 0.3},
            {"id": "usbc", "shape": files["usbc"], "installedOn": "board", "mass": 0.001, "connector": "usb-c",
             "alignTo": {"opening": "usb-port", "face": "-y", "recess": 0.2}},
            {"id": "battery", "size": [30.0, 45.0, 6.0], "mass": 0.032, "against": "-z", "rotate": "none",
             "kind": "pouch-cell"},
            {"id": "motor", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 3.2, "r": 5.0},
             "mass": 0.002, "near": ["board"], "against": "+z", "rotate": "none", "held": "tape"}],
        # in the order they go in: the battery under the board, the motor into the cover
        "assembly": ["battery", "board", "motor"],
        "split": {"normal": "z", "at": 3.0},
        "rest": "+z",
        "loads": {"use": {"place": "hand"}, "connector": {"component": "usbc", "type": "usb-c"}},
        "material": "pa12", "process": "sls", "minMember": 1.2,
        "goal": {"safetyFactor": 1.5},
        # cells of 0.6 mm: two across the 1.2 mm skin (`run` warns under that)
        "resolution": {"pitch": 0.6},
    }
    if not door:
        # the leads: the cell's pair folds up beside its end, as a cell's taped-back leads do (straight out, the rounded
        # wall leaves them no room), to a plug at the board's near edge; the motor's go down to two pads. Where the board
        # has its plug and pads is this example's own choice, and so are the pads' widths and the plug: a Molex PicoBlade, whose
        # maker publishes what pulls it off (leadset.SOURCES), where JST's SH sheet does not
        by = {c["id"]: c for c in brief["components"]}
        by["board"]["ports"] = [{"id": "batt", "at": [10.0, 13.0, 1.8], "direction": "+y", "joint": "plug", "plug": "PicoBlade-2"},
                                {"id": "haptic", "at": [-15.0, 9.0, 0.8], "direction": "+z", "joint": "solder", "pad": 2.0}]
        by["battery"]["ports"] = [{"id": "lead", "at": [8.0, 22.0, 3.0], "direction": "+z", "relief": 0.5, "joint": "solder", "pad": 2.0}]
        by["motor"]["ports"] = [{"id": "leads", "at": [-5.0, 0.0, -0.6], "direction": "-x", "joint": "solder", "pad": 1.5}]
        brief["wires"] = [{"id": "battery-lead", "from": "battery.lead", "to": "board.batt", "current": 1.0,
                           "cable": {"type": "bundle", "wires": 2, "awg": 28, "insulation": "silicone"}},
                          {"id": "motor-leads", "from": "motor.leads", "to": "board.haptic",
                           "cable": {"type": "bundle", "wires": 2, "awg": 30, "insulation": "pvc"}}]
    if door:
        brief.pop("split")
        brief["openings"].append({"id": "battery-door", "shape": files["door"], "inward": "+z"})
        cell = next(c for c in brief["components"] if c["id"] == "battery")
        cell.update(size=[45.0, 30.0, 6.0], rotate="z")
        brief["components"].append({"id": "door", "shape": files["lid"], "place": "given", "external": True,
                                    "mount": False})
        brief["assembly"] = ["motor", "board", "battery", "door"]
    path = os.path.join(out, "sensor-puck.brief.json")
    json.dump(brief, open(path, "w"), indent=1)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="puck-out")
    ap.add_argument("--door", action="store_true", help="one piece, everything in through a battery door")
    ap.add_argument("--length", type=float, help="mm of the exterior: the same corners, width and port "
                    "(default 67, 84 with --door; 84 without leaves about 18 mm empty at each end)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    brief = write(a.out, door=a.door, length=a.length)
    cmd = [sys.executable, "-m", "loadpath", "enclosure", brief, "--out", os.path.join(a.out, "enclosure")] + \
        (["--run"] if a.run else []) + (["--quick"] if a.quick else [])
    sys.exit(subprocess.call(cmd))
