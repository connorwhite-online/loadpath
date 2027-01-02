"""
Generic products for the enclosure evals: a designer's exterior and a
plain-language parts list each, written out as a `loadpath enclosure` brief
(enclosure.py). None of them is a real product; each one stands for a kind
of thing a designer hands over:

- **remote**: a TV-style remote in rigid PA12 (SLS). A long thin bar with
  an IR window in its nose and a battery door underneath; the board is
  longer than any opening, so the shell splits into a top and a bottom
  (shells.py). Buttons pressed hard, drops on every face, a squeeze.
- **band-pod**: the pod of a fitness band, one piece of SLS TPU 88A with a
  window underneath that the rigid sensor back closes. Soft to pinch, and
  the battery cushioned in a drop (feel.py).
- **speaker**: a portable speaker in PETG (FDM), from a generated mesh
  (unit scale, Y-up, holes, a doubled shell, debris: the exterior intake
  wraps it). Everything goes in through the grille opening on top; the amp
  makes heat, so the interior is designed to carry it out (cooling.py).
- **tool-grip**: the body of a cordless rotary tool, a barrel and a
  handle, from a generated mesh, in PA12 (MJF). The motor's shaft out
  through the nose, the cell in the handle, a trigger switch under the
  finger; a clamshell split down the middle.
- **smart-button**: a smart-home button, one piece of SLS TPU 88A over a
  rigid back. A tactile switch under the middle of the dome; the dome
  clicks at a set force anywhere on it (switch.py through handoff).
- **desk-hub**: a desk USB hub in rigid PA12 (SLS), a base and a cover that
  loadpath splits it into and closes, its USB-C out through the end wall.
- **hub-door**: the same hub in one piece with a service door drawn by hand
  underneath. Nothing holds that door, so it is no finished product: it is
  here for its way in. The board is longer than the door and its
  connector has to reach out through a port in the end wall: there is no
  straight way in, only nose first at a tilt and then laid flat
  (motion.py).

    from loadpath.evals.products import write
    brief_path = write("remote", "out/remote")

Every exterior is the designer's: nothing here or downstream edits it.

**What goes in them**, in the products MAKERS lists, is parts that can be
bought, drawn in code at their maker's dimensions and with what holds them: the holes of a flange, the
threads of a motor's face, the round edge of a cell. The functions under
"makers' parts" say which sheet each number was read in; the rest come
from partlib.py and devboards.py, which do the same. Three boards are
drawn and marked so, because no part sold fits what the product is about:
the remote's (a remote's board is made for its buttons), the smart
button's (its switch stands in the middle) and the hub's (longer than its
door; the hub boards found are shorter).

Wiring: each has every connection its parts need (`wires`, `joint`; wiringneeds.py). A lead leaves its part where the maker puts the pad,
the hole, the lug or the socket; its gauge and insulation are assumed where the maker sells the part without one, in the sizes such
parts are sold with (`sources` beside each), and its length, where none is given, is left to the layout: what it is laid at is what it
is cut to. The tool's charge socket is on no list and is not wired.
"""
from __future__ import annotations

import json
import os

import numpy as np

__all__ = ["MAKERS", "PRODUCTS", "write"]


# ---------------------------------------------------------------- helpers

def _tm(man):
    import trimesh
    m = man.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))


def _stl(man, out, name):
    _tm(man).export(os.path.join(out, name))
    return name


def _rounded_box(size, r, seg=40):
    import manifold3d as m3d
    sx, sy, sz = [s / 2 - r for s in size]
    return m3d.Manifold.batch_hull([m3d.Manifold.sphere(r, seg).translate((x, y, z))
                                    for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])


def _box(lo, hi):
    import manifold3d as m3d
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def _cyl(p0, axis, length, r, seg=48):
    """A cylinder from p0 along a signed axis ('+x', '-z', ...)."""
    import manifold3d as m3d
    c = m3d.Manifold.cylinder(length, r, r, seg)
    a = axis.lstrip("+-")
    sgn = -1.0 if axis.startswith("-") else 1.0
    if a == "x":
        c = c.rotate((0, 90 * sgn, 0))
    elif a == "y":
        c = c.rotate((-90 * sgn, 0, 0))
    elif sgn < 0:
        c = c.rotate((180, 0, 0))
    return c.translate(tuple(p0))


def _slot(center, axis, size, length, long="x"):
    """A slot with round ends: what a USB-C shell, its plug and so its port are."""
    from ..shapes import Slot
    return Slot(center, axis, size, length, long).to_manifold()


# a 16-pin USB-C receptacle's shell and mouth, mm, as on common datasheets (HRO TYPE-C-31-M-12 and its like: 8.94 x 3.16
# outside, 8.34 x 2.56 inside, 7.3 deep), legs and pins left out
_USBC, _USBC_MOUTH, _USBC_DEEP = (8.94, 3.16), (8.34, 2.56), 7.3


def _usbc(mouth, axis, long):
    """That receptacle with the middle of its mouth at `mouth`, opening along `axis` ("-y"), its wide side along `long`."""
    k = "xyz".index(axis[1])
    into = np.eye(3)[k] * (-1.0 if axis[0] == "+" else 1.0)
    c = np.asarray(mouth, float)
    return (_slot(c + into * _USBC_DEEP / 2, axis[1], _USBC, _USBC_DEEP, long)
            - _slot(c + into * (_USBC_DEEP / 2 - 1.0), axis[1], _USBC_MOUTH, _USBC_DEEP, long))


def _generated(clean, out, name, seed=0, holes=((0.0, 0.0, 0.0, 0.0),)):
    """The clean exterior as a generator would hand it back (see
    docs/tutorials/generated-exterior/generated_standin.py): open (holes
    torn at `holes`, each (x, y, z, r) snapped to the surface), a duplicate
    inner shell 0.6 mm in, a patch doubled proud of the surface, a patch of
    flipped triangles, vertex jitter, floating debris; unit scale, Y-up, as
    GLB. Returns (file name, the longest extent in mm), so the brief reads
    it back with {"path", "scale", "up": "+y", "place": "keep"}."""
    import trimesh
    m = _tm(clean)
    # a generator's mesh is dense and even, not a CAD tessellation
    m = m.subdivide_to_size(1.2, max_iter=8)
    rng = np.random.default_rng(seed)
    F = m.faces.copy()
    c = m.triangles_center
    keep = np.ones(len(F), bool)
    for x, y, z, r in holes:
        if r <= 0:
            continue
        at = m.nearest.on_surface([[x, y, z]])[0][0]
        keep &= np.linalg.norm(c - at, axis=1) > r
    k0 = int(rng.integers(len(F)))
    flip = np.linalg.norm(c - c[k0], axis=1) < 4.0
    F[flip] = F[flip][:, ::-1]
    parts = [trimesh.Trimesh(m.vertices.copy(), F[keep], process=False)]
    inner = m.copy()
    inner.vertices = inner.vertices - 0.6 * inner.vertex_normals
    parts.append(inner)
    k1 = int(rng.integers(len(F)))
    sel = np.linalg.norm(c - c[k1], axis=1) < 5.0
    patch = m.submesh([np.nonzero(sel)[0]], append=True)
    patch.vertices = patch.vertices + 0.3 * patch.vertex_normals * np.linspace(-1, 1, len(patch.vertices))[:, None]
    parts.append(patch)
    lo, hi = m.bounds
    for _ in range(4):
        s = trimesh.creation.icosphere(1, radius=float(rng.uniform(0.3, 0.8)))
        s.vertices += np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1]), hi[2] + rng.uniform(2, 5)])
        parts.append(s)
    g = trimesh.util.concatenate(parts)
    g.vertices = g.vertices + rng.normal(0, 0.03, g.vertices.shape)
    L = float(np.ptp(m.vertices, axis=0).max())
    g.vertices = g.vertices / L
    # z up -> y up (glTF): the intake's up="+y" turns it back
    g.vertices = g.vertices @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float).T
    g.export(os.path.join(out, name))
    return name, L


def _lead(wire_id, a, b, cable, current, cable_from="a part of this size is sold with such leads", length=None, given=None):
    """A lead between two `component.port`s. With no length it is cut to the layout; one is given where the shortest way turns too
    sharply and a longer lead does not. given: what the maker says of the lead, where the part is sold with it."""
    return {"id": wire_id, "from": a, "to": b, "cable": cable, "current": current, **({"length": length} if length else {}),
            "sources": {"cable": given or f"assumed: {cable_from}", "ends": "assumed", **({"length": "assumed"} if length else {})}}


def _pair(awg, across=None):
    """Two loose wires; `across`: mm over one, where its insulation is thinner than wires.py takes it to be, for the bend (3 x that)."""
    return {"type": "bundle", "wires": 2, "awg": awg, "insulation": "pvc", **({"minBendRadius": round(3 * across, 2)} if across else {})}


def _port(port_id, at, direction, joint="solder", **more):
    return {"id": port_id, "at": at, "direction": direction, "joint": joint, **more}


# ---------------------------------------------------------------- makers' parts
# Each in its own frame, mm; a figure marked "scaled" was measured off the drawing's own scale because it gives no number.
# Sheets read on 2027-01-01.

def _listed(name):
    """A part partlib.py or devboards.py knows by name: its Part, with a source for every figure."""
    from types import SimpleNamespace
    from ..devboards import find as board
    from ..partlib import find as part
    line = SimpleNamespace(n=1, name=name, text="", refs=[], mpn="", maker="", size=None, mass=None, file=None)
    p = board(line) or part(line)
    if p is None or p.solid is None:
        raise ValueError(f"{name}: no such part")
    return p


def _man(mesh):
    """A Part's solid, to move and join with the ones drawn here."""
    import manifold3d as m3d
    return m3d.Manifold(m3d.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))


def _ir_led():
    """Vishay TSAL6200, 5 mm infrared emitter, looking out along +x, its back at x = 0. Its leads are cut and bent to the board and not drawn.
    Diameter 5, flange 5.8, 8.7 long, 7.7 of it past the flange, a 2.49 mm ball at its end: vishay.com/docs/81010/tsal6200.pdf, drawing
    6.544-5259.06-4."""
    import manifold3d as m3d
    return (_cyl((0, 0, 0), "+x", 1.0, 2.9) + _cyl((0, 0, 0), "+x", 8.7 - 2.49, 2.5)
            + (m3d.Manifold.sphere(2.49, 48).translate((8.7 - 2.49, 0, 0)) - _box((-9, -9, -9), (8.7 - 2.49 - 0.1, 9, 9))))


def _aaa_holder():
    """Eagle Plastic Devices 12BHC421A-GR, an open tray for two AAA side by side, its floor at z = 0 and its cells toward -z; its two AWG 26
    leads leave the +x end. 51.8 x 25.0 x 13.0, ends 1.5 thick, side walls 11.5 tall and 6.5 in the middle 15.5, three 3.0 mm holes
    through the floor, 30.0 and 4.7 between the outer two: drawing EPD-200938, mouser.com/catalog/specsheets/eagleplasticdevices_07062015_EPD-200938.pdf. The
    drawing does not say how thick its floor and sides are: taken as 1.5, its ends'. Its cells are Panasonic's LR03 (partlib.py)."""
    import manifold3d as m3d
    L, W, H, t = 51.8, 25.0, 13.0, 1.5
    tray = _box((-L / 2, -W / 2, 0), (L / 2, W / 2, H)) - _box((-L / 2 + t, -W / 2 + t, t), (L / 2 - t, W / 2 - t, H + 1))
    tray -= _box((-L / 2 + t, -W, 11.5), (L / 2 - t, W, H + 1)) + _box((-15.5 / 2, -W, 6.5), (15.5 / 2, W, H + 1))
    tray -= m3d.Manifold.batch_boolean([_cyl((x, y, -1), "+z", 3, 1.5) for x, y in ((-15.0, 2.35), (0.0, 0.0), (15.0, -2.35))], m3d.OpType.Add)
    aaa = _man(_listed("LR03").solid).rotate((0, 90, 0))
    cells = m3d.Manifold.batch_boolean([aaa.translate((0, y, t + 5.25 - 0.02)) for y in (-5.75, 5.75)], m3d.OpType.Add)
    return (tray + cells).rotate((180, 0, 0)), tray.volume()


def _pouch_cell():
    """GMB 351824 (PCM), 110 mAh, lying flat, its lead end toward +x: at most 26.0 x 18.5 x 3.7 mm with the protection board folded in at
    that end, 3.0 g, charged at 0 to 45 C: powerstream.com/lip/GMB351824-110mAh-pcb.pdf, pages 4, 8 and 10. The sheet rounds its edges
    and gives no radius: 1.2 mm along it and at its closed end is taken, and none at the taped lead end."""
    import manifold3d as m3d
    L, W, T, r = 26.0, 18.5, 3.7, 1.2
    y, z = W / 2 - r, T / 2 - r
    ball = m3d.Manifold.sphere(r, 24)
    return m3d.Manifold.batch_hull([ball.translate((-L / 2 + r, a, b)) for a in (-y, y) for b in (-z, z)]
                                   + [_cyl((L / 2 - 1.0, a, b), "+x", 1.0, r, 24) for a in (-y, y) for b in (-z, z)])


def _coin_motor():
    """Jinlong C0827B059F coin vibration motor on z = 0, its contacts' tab toward +x: 8.0 across and 2.7 tall (each +-0.1) with a 0.2 mm
    sponge over it, 6.75 across, and a flexible tab 12.2 from its middle to the end, 5.4 wide over the last 3.7: specification KOTL-S15060,
    page 7, datasheet.chipsfind.com/C0827B059F-719060.pdf. The tab is soft: drawn flat, its neck 2.5 wide (scaled) and 0.2 thick (taken)."""
    return (_cyl((0, 0, 0), "+z", 2.7, 4.0) + _cyl((0, 0, 2.6), "+z", 0.3, 3.375)
            + _box((0, -1.25, 0), (9.0, 1.25, 0.2)) + _box((12.2 - 3.7, -2.7, 0), (12.2, 2.7, 0.2)))


def _motor():
    """Mabuchi RS-380SH, 3 to 9 V, for cordless drills and screwdrivers, 71 g, its shaft along +x and its face at x = 0: 27.7 across and 37.8
    long, a 10.0 boss 2.6 out of each end, a 2.3 shaft to 16.4 from the face, two M2.6 x 0.45 threads 16.0 apart that take 4.0 mm of
    screw, and two 2.8 x 0.4 terminals 22.6 apart, 6.9 out of its back: page 15 of
    mikrocontroller.net/attachment/641472/Mabuchi_Motors_Complete.pdf. The threads are drawn at their 2.2 mm core and stood 12 degrees off
    the vertical, as there."""
    import manifold3d as m3d
    m = _cyl((-37.8, 0, 0), "+x", 37.8, 13.85, 96) + _cyl((-40.4, 0, 0), "+x", 43.0, 5.0) + _cyl((0, 0, 0), "+x", 16.4, 1.15, 24)
    m -= m3d.Manifold.batch_boolean([_cyl((-4.0, 8 * np.sin(a), 8 * np.cos(a)), "+x", 5.0, 1.1, 24)
                                     for a in np.radians((12.0, 192.0))], m3d.OpType.Add)
    return m + _box((-37.8 - 6.9, -1.4, 11.1), (-37.7, 1.4, 11.5)) + _box((-37.8 - 6.9, -1.4, -11.5), (-37.7, 1.4, -11.1))


def _trigger_switch():
    """Omron D2F, 3 A, 0.5 g, its plunger toward +x and its length along z, its mounting holes' line at x = 0: 12.8 x 5.8 x 6.5, 5.0 of it over
    that line; two 2.0 holes through it 6.5 apart, 3.15 from its ends; a plunger 1.2 x 2.9, 6.0 over the line when free (it works at 5.5,
    0.5 in), 5.2 from the far hole; three terminals 0.9 x 0.4, 3.5 long, 5.08 apart: pages 4 and 5 of
    shop.cpu.com.tw/upload/2012/03/d2f-series-en.pdf."""
    import manifold3d as m3d
    s = _box((-1.5, -2.9, -6.4), (5.0, 2.9, 6.4)) + _box((4.9, -1.45, 3.25 - 5.2 - 0.6), (6.0, 1.45, 3.25 - 5.2 + 0.6))
    s -= m3d.Manifold.batch_boolean([_cyl((0, -4, z), "+y", 8, 1.0, 24) for z in (-3.25, 3.25)], m3d.OpType.Add)
    return s + m3d.Manifold.batch_boolean([_box((-5.0, -0.2, z - 0.45), (-1.4, 0.2, z + 0.45)) for z in (-5.08, 0.0, 5.08)], m3d.OpType.Add)


def _motor_board():
    """Adafruit 5648, a MOSFET driver for a motor, 3 to 30 V, 1.5 A (3 A for a moment), 2.4 g, its underside at y = 0 and its parts toward
    -y. 25.4 x 17.78 x 1.57: the motor's two spring clamps open toward +x, with a 2.5 mounting hole each side of them, 2.54 from the
    edges; its JST PH socket (V+, GND, In; 2 A) opens toward -x; its four 1.0 mm solder holes stand along its lower edge. The clamps, the
    socket and its pins, and the diode at their own places: read off Adafruit's STEP of it (github.com/adafruit/Adafruit_CAD_Parts, MIT,
    commit 0be074c1) and its guide (learn.adafruit.com/adafruit-mosfet-driver/pinouts); what is under 1.2 mm tall is left out. Its page
    gives 7.2 mm over all, 0.8 more than the STEP."""
    import manifold3d as m3d
    b = m3d.Manifold.batch_hull([_cyl((x, y, 0), "+z", 1.57, 2.54) for x in (2.54, 22.86) for y in (2.54, 15.24)])
    b -= _cyl((22.86, 2.54, -1), "+z", 4, 1.25, 24) + _cyl((22.86, 15.24, -1), "+z", 4, 1.25, 24)
    b += _box((11.1, 4.94, 1.5), (24.2, 12.84, 6.07)) + _box((0.44, 3.94, 1.5), (8.04, 13.84, 6.37)) + _box((8.0, 6.6, 1.5), (9.04, 11.2, 4.92))
    b += _box((8.77, 14.43, 1.5), (11.81, 17.07, 2.69)) + _box((10.77, 3.24, 1.5), (14.37, 4.9, 2.92))
    return b.translate((-12.7, -8.89, 0)).rotate((90, 0, 0))


def _coin_holder():
    """A CR2032 in its retainer, Keystone 3034, the cell's underside at z = 0 and the solder tabs along x: 0.25 mm phosphor bronze, 21.2
    across, 16.1 along and 4.1 tall, 23.2 over its tabs, which are 5.1 wide with their middle 7.4 from one edge: farnell.com/cad/1703961.pdf.
    The sheet gives no size for its cut corners: 4.0 mm is taken, which is what stops a 20 mm cell in its middle. Its springs are one block.
    The cell is partlib.py's (Panasonic), and stands 2 mm out of the retainer on both sides. Returns (solid, the retainer's mm3)."""
    import manifold3d as m3d
    x, y, c, t = 10.6, 8.05, 4.0, 0.25
    shape = lambda d: m3d.CrossSection([np.asarray([(x - d, -y + c), (x - d, y - c), (x - c, y - d), (c - x, y - d), (d - x, y - c), (d - x, c - y),
                                                    (c - x, d - y), (x - c, d - y)], float)])
    shell = m3d.Manifold.extrude(shape(0.0), 4.1) - m3d.Manifold.extrude(shape(t), 4.1 - t)
    shell -= _box((c - x + 0.1, -9, -1), (x - c - 0.1, 9, 4.1 - t))               # open between its corners, where the cell stands out
    shell += _box((-11.6, 7.4 - y - 2.55, 0), (-x + 0.1, 7.4 - y + 2.55, t)) + _box((x - 0.1, 7.4 - y - 2.55, 0), (11.6, 7.4 - y + 2.55, t))
    cell = _man(_listed("CR2032").solid).translate((0, 0, 1.6))
    return shell + cell + _box((-6.0, -2.0, 3.1), (6.0, 2.0, 4.0)), shell.volume()


# ---------------------------------------------------------------- products

def remote(out):
    """A TV-style remote, 150 x 44 x 22 mm, rigid PA12 (SLS)."""
    L, W, H = 150.0, 44.0, 22.0
    ext = _rounded_box((L, W, H), 7.0)
    # the IR window high in the nose (the cells go under the board); the
    # battery door under the back half
    win = _box((L / 2 - 4.0, -6.0, 3.5), (L / 2 + 2.0, 6.0, 7.5))
    door = _box((-62.0, -14.0, -H / 2 - 2.0), (-6.0, 14.0, -H / 2 + 1.2))
    f = {"exterior": _stl(ext - win - door, out, "exterior.stl"),
         "window": _stl(win, out, "ir-window.stl"), "door": _stl(door, out, "battery-door.stl"),
         "lid": _stl(_box((-61.8, -13.8, -H / 2), (-6.2, 13.8, -H / 2 + 1.2)), out, "door.stl")}
    # the board, drawn: a remote's is made for its buttons. Its IR LED is a
    # part (_ir_led) at its end, a lead each side of it, and domes on top.
    # The leads are 0.5 thick and 2.54 apart (the same sheet), so they have
    # 0.44 to spare on a 1.6 board: the LED sits 0.2 up, its lower lead on
    # the board, and the domes get that much more room under the top
    board = _box((-55.0, -17.0, -0.8), (55.0, 17.0, 0.8)) + _box((-20.0, -14.0, 0.8), (40.0, 14.0, 2.4))
    led = _ir_led().translate((55.0, 0.0, 0.2))
    holder, plastic = _aaa_holder()
    f["board"] = _stl(board, out, "board.stl")
    f["led"] = _stl(led, out, "ir-led.stl")
    f["batteries"] = _stl(holder, out, "two-aaa-holder.stl")
    return {
        "name": "remote",
        "description": "A TV-style remote in rigid PA12 (SLS): an IR window in the nose, a battery door "
                       "underneath, a clamshell split. Parts: a 110 x 34 mm board with button domes and an IR LED "
                       "at its end (looking out the window), a holder with its two AAA cells over the door. Drops on "
                       "every face, a hard squeeze, a thumb on the buttons.",
        "exterior": f["exterior"], "skin": 1.4,
        "openings": [{"id": "ir-window", "shape": f["window"], "inward": "-x"},
                     {"id": "battery-door", "shape": f["door"], "inward": "+z"}],
        "components": [
            {"id": "board", "shape": f["board"], "mass": 0.012, "rotate": "none", "against": "+z", "margin": 0.3,
             "ports": [_port("batt", [5.0, 6.0, -0.8], "-z")]},
            {"id": "led", "shape": f["led"], "installedOn": "board", "mass": 0.0005,
             "alignTo": {"opening": "ir-window", "face": "+x", "recess": 0.5}},
            # over the door (its face 1.7 mm in: the door's 1.2 mm and a gap)
            # two cells of 11 g and the tray's polypropylene at 0.9 g/cm3
            {"id": "batteries", "shape": f["batteries"], "mass": round(0.022 + plastic * 0.9e-6, 4), "rotate": "z",
             "alignTo": {"opening": "battery-door", "face": "-z", "recess": 1.7},
             # out of the end, as the drawing has them; how high on it is not given
             "ports": [_port("leads", [25.9, 6.0, -3.0], "+x")]},
            {"id": "door", "shape": f["lid"], "place": "given", "external": True, "mount": False}],
        "wires": [_lead("battery-leads", "batteries.leads", "board.batt", _pair(26), 0.2, given="the holder's own two AWG 26 leads, drawing EPD-200938")],
        "assembly": ["board", "batteries", "door"],
        "split": {"normal": "z", "search": "flat"},
        "rest": "-z",
        "loads": {"drop": {"g": 300, "faces": ["-z", "+z", "-x", "+x", "-y", "+y"]},
                  "squeeze": {"axis": "y", "force": 120, "radius": 10},
                  "press": [{"name": "thumb", "face": "+z", "at": [20.0, 0.0], "force": 30, "radius": 6}]},
        "material": "pa12", "process": "sls", "minMember": 1.2,
        "goal": {"safetyFactor": 1.5},
        "resolution": {"pitch": 0.7},
    }


def band_pod(out):
    """A fitness-band pod, 42 x 30 x 15 mm, SLS TPU 88A in one piece.

    The back closes it as a hard module sits in a soft sleeve: a 0.8 mm flange behind its face stands 0.5 mm past the window
    all round, under the 1 mm rim the skin leaves there. Its corners are round, since a rim stretches most there. Pushed
    straight in, the window's 100 mm edge stretches to the flange's 102.3, 2.3% of the 5% a snap of 88A is allowed
    (waysin._rim_way reads it, with the sizes it may be made to). The board and motor come with the back, stuck to it, so what
    the soft shell holds is the cell, in a rim round it and the foam it hangs from: two layers of PORON 4790-92-12049, 2.49 mm,
    15.6 x 7 mm, which is as little as its charts cushion best at for 3 g (feel.FOAMS). Assumed: 0.5 mm of tape under the board,
    clear of the cell's two bare leads there, and that two layers stuck together cushion as one.
    Ribs grown soft enough to be the spring instead met the drop too, and left slots that powder stays in."""
    import manifold3d as m3d
    L, W, H = 42.0, 30.0, 15.0
    ext = _rounded_box((L, W, H), 6.0)
    win = _box((-15.0, -10.0, -H / 2 - 2.0), (15.0, 10.0, -H / 2 + 1.0))
    back = _box((-14.8, -9.8, -H / 2), (14.8, 9.8, -H / 2 + 1.1)) + m3d.Manifold.batch_hull(
        [_cyl([x, y, -H / 2 + 1.05], "+z", 0.8, 1.0) for x in (-14.5, 14.5) for y in (-9.5, 9.5)])
    back -= _box((-12.9, -9.2, -H / 2 + 1.05), (12.9, 9.2, H))              # the board lies in it
    at_board, at_motor, at_cell = -H / 2 + 1.55, -H / 2 + 1.55 + 2.6, H / 2 - 1.0 - 2.49 - 1.85   # its underside, the top of its shield, the cell's middle
    board = _listed("XIAO nRF52840")                                   # Seeed Studio's, from its KiCad file (devboards.py)
    f = {"exterior": _stl(ext - win, out, "exterior.stl"), "window": _stl(win, out, "sensor-window.stl"),
         "back": _stl(back, out, "sensor-back.stl"), "board": _stl(_man(board.solid).translate((0, 0, at_board)), out, "board.stl"),
         "cell": _stl(_pouch_cell().rotate((0, 0, 180)).translate((0, 0, at_cell)), out, "cell.stl"), "pad": _stl(_box((-7.8, -3.5, at_cell + 1.85), (7.8, 3.5, H / 2 - 1.0)), out, "pad.stl"),
         "motor": _stl(_coin_motor().rotate((0, 0, 180)).translate((-2.2, -1.5, at_motor)), out, "motor.stl")}
    return {
        "name": "band-pod",
        "description": "The pod of a fitness band, one piece of SLS TPU 88A; a window underneath that the "
                       "rigid sensor back closes, its flange popped in under the soft rim. Parts: a XIAO nRF52840 board (21 x 17.8 mm, charged from its USB-C with the "
                       "back off) taped to the back, a 110 mAh pouch cell (26 x 18.5 x 3.7 mm with its protection board) on a foam pad, an "
                       "8 mm coin vibration motor stuck to the board's shield. Soft to pinch (10 N gives 0.2-0.8 mm), and the cell cushioned in a "
                       "1.2 m fall onto its face.",
        "exterior": f["exterior"], "skin": 1.0,
        "openings": [{"id": "sensor-window", "shape": f["window"], "inward": "+z"}],
        "components": [
            {"id": "board", "shape": f["board"], "mass": round(board.value("mass"), 4), "installedOn": "back",
             "held": "tape",
             # the cell's pads are under it, at x 0.3 and 2.2, 4.4 off the middle. A lead does not fit between the board and the back
             # (0.5 mm, the tape's): its bare ends go under, 3.4 mm, and it is drawn from the board's edge, which it runs along. The motor's two
             # holes are at the other edge (3V3 and D10), all off Seeed's KiCad file. A pin cannot give a motor's current: the
             # transistor between them is on no list and not drawn
             "ports": [_port("batt", [1.3, 9.7, at_board + 1.8], "-x", pad=1.5), _port("motor", [1.3, -7.6, at_board + 2.3], "-x", pad=1.5)]},
            # 2.49 mm of foam over the cell, which its cushioning takes (its top lands first, and it comes in from below)
            {"id": "cell", "shape": f["cell"], "mass": 0.003, "place": "given", "held": "tape", "kind": "pouch-cell",
             "ports": [_port("tabs", [-13.0, 0.0, at_cell], "-x", pad=2.0)]},
            {"id": "pad", "shape": f["pad"], "mass": 0.0002, "installedOn": "cell", "held": "tape", "joint": "none"},
            # by the sponge it is sold with, its tab away from the socket
            {"id": "motor", "shape": f["motor"], "mass": 0.0006, "installedOn": "board", "held": "tape",
             "ports": [_port("leads", [-14.4, -1.5, at_motor + 0.1], "-x", pad=1.5)]},
            {"id": "back", "shape": f["back"], "place": "given", "external": True, "mount": False, "held": "snap"}],
        # the cell is sold with 75 mm of lead: cut to what its way to the pads takes
        "wires": [_lead("cell-leads", "cell.tabs", "board.batt", _pair(30, 0.7), 0.1, length=28,
                        given="the cell's own AWG 30 leads, GMB 351824 page 8; 0.7 mm over each is assumed"),
                  _lead("motor-leads", "motor.leads", "board.motor", _pair(32, 0.6), 0.08, "leads soldered to the motor's tab, 0.6 mm over each")],
        "assembly": ["cell", "back"],
        "rest": "-z",
        "feel": {
            "targets": [
                {"kind": "squeeze", "name": "pinch", "direction": "-y", "force": 10, "travel": [0.2, 0.8],
                 "hold": {"face": "-y"}, "press": {"face": "+y"}},
                {"kind": "drop", "name": "face-drop", "lands": {"face": "+z"}, "mass": {"region": "mount-cell"},
                 "kg": 0.003, "height": 1.2, "maxG": 2000, "maxTravel": 1.6,
                 "cushion": {"thickness": 2.49, "area": 109, "foam": "poron-4790-92-12", "what": "two layers of 4790-92-12049-04P, stuck to the roof and the cell"}},
            ]},
        "material": "tpu88a", "process": "sls", "minMember": 1.0,
        "goal": {"volumeFraction": 0.3},
        "resolution": {"pitch": 0.8},
    }


def speaker(out):
    """A portable speaker, 72 mm across and 96 mm tall, PETG (FDM), from a
    generated mesh."""
    import manifold3d as m3d
    R, H = 36.0, 96.0
    body = m3d.Manifold.batch_hull([
        m3d.Manifold.cylinder(H - 16.0, R, R, 72).translate((0, 0, -H / 2 + 8.0)),
        m3d.Manifold.cylinder(H, R - 8.0, R - 8.0, 72).translate((0, 0, -H / 2))])
    grille = m3d.Manifold.cylinder(4.0, 25.0, 25.0, 72).translate((0, 0, H / 2 - 2.5))
    # as round as the receptacle behind it, and as far off its shell as it needs in this process (portshape.port_gap)
    port = _slot((0, -R + 0.5, -H / 2 + 14.5), "y", (10.17, 4.39), 5.0)
    clean = body - grille - port
    ext, Ls = _generated(clean, out, "speaker-generated.glb", seed=3,
                         holes=((20.0, 25.0, 0.0, 2.5), (-30.0, -10.0, -20.0, 1.5)))
    cover = m3d.Manifold.cylinder(1.5, 24.8, 24.8, 72).translate((0, 0, H / 2 - 1.5))
    f = {"grille": _stl(grille, out, "grille.stl"), "port": _stl(port, out, "usb-port.stl"),
         "cover": _stl(cover, out, "grille-cover.stl")}
    driver = _cyl((0, 0, 0), "+z", 4.0, 22.0) + _cyl((0, 0, -14.0), "+z", 14.0, 12.0)
    amp = _box((-16.0, -13.0, -0.8), (16.0, 13.0, 0.8)) + _box((-6.0, -6.0, 0.8), (6.0, 6.0, 2.2))
    usbc = _usbc((0, -13.0 - 2.6, 0.8 + _USBC[1] / 2), "-y", "x")
    f["driver"] = _stl(driver, out, "driver.stl")
    f["amp"] = _stl(amp, out, "amp.stl")
    f["usbc"] = _stl(usbc, out, "usbc.stl")
    return {
        "name": "speaker",
        "description": "A portable speaker in PETG (FDM) from a generated mesh: a 50 mm grille opening on top "
                       "(a cover closes it) and a USB-C port low on the back. Parts: a 44 mm driver facing up "
                       "out the grille, an 18650 cell, a 32 x 26 mm amp board losing 1 W (a class-D amp at "
                       "about 5 W out), with its USB-C receptacle in the port. Drops on the base and sides; the amp under 85 C and the shell "
                       "cool enough to pick up and carry.",
        "exterior": {"path": ext, "scale": Ls, "up": "+y", "place": "keep"}, "skin": 1.6,
        "openings": [{"id": "grille", "shape": f["grille"], "inward": "-z"},
                     {"id": "usb-port", "shape": f["port"], "inward": "+y"}],
        "components": [
            {"id": "driver", "shape": f["driver"], "kind": "speaker", "mass": 0.055, "rotate": "none", "watts": 0.5,
             "ports": [_port("tabs", [0.0, -18.0, 0.0], "-z")],
             "alignTo": {"opening": "grille", "face": "+z", "recess": 1.0}},
            {"id": "cell", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 65.0, "r": 9.2},
             "mass": 0.046, "rotate": "none", "maxTemp": 45.0, "ports": [_port("leads", [0.0, -9.2, -28.0], "-y")]},
            {"id": "amp", "shape": f["amp"], "mass": 0.010, "watts": 1.0, "maxTemp": 85.0, "rotate": "x",
             "margin": 0.3, "ports": [_port("out", [12.0, 8.0, 0.8], "+z"), _port("batt", [-12.0, 8.0, 0.8], "+z", "plug", plug="jst-ph-2")]},
            {"id": "usbc", "shape": f["usbc"], "installedOn": "amp", "mass": 0.001, "connector": "usb-c",
             "alignTo": {"opening": "usb-port", "face": "-y", "recess": 0.3}},
            {"id": "cover", "shape": f["cover"], "place": "given", "external": True, "mount": False}],
        "wires": [_lead("cell-leads", "cell.leads", "amp.batt", _pair(24), 1.5, "a wrapped cell with its plug on, as thick as a JST PH contact takes"),
                  _lead("driver-leads", "driver.tabs", "amp.out", _pair(26), 1.1)],
        "assembly": ["amp", "cell", "driver", "cover"],
        "rest": "-z",
        "loads": {"drop": {"g": 150, "faces": ["-z", "-x", "+x", "-y", "+y"]}},
        # a speaker is set down to play and picked up to carry: touched for
        # minutes, not held for hours (IEC 62368-1's 1-10 min class). The USB
        # port pins the amp's edge behind the back wall at any board size, so
        # a PETG skin there reads 50-55 C whatever is inside (a 25 x 20 mm
        # board ran hotter)
        "cooling": {"ambient": 25.0, "skin": {"contact": "brief"}},
        "material": "petg", "process": "fdm", "printDirection": "+z", "minMember": 1.2,
        "goal": {"safetyFactor": 1.5},
        "resolution": {"pitch": 1.0},
    }


def tool_grip(out):
    """A cordless rotary tool's body: a 34 mm barrel 130 mm long and a
    handle under it, PA12 (MJF), from a generated mesh."""
    import manifold3d as m3d
    Rb, Lb = 17.0, 130.0
    barrel = m3d.Manifold.batch_hull([m3d.Manifold.sphere(Rb, 48).translate((x, 0, 0))
                                      for x in (-Lb / 2 + Rb, Lb / 2 - Rb - 6.0)] +
                                     [_cyl((Lb / 2 - 8.0, 0, 0), "+x", 8.0, 10.0)])
    handle = m3d.Manifold.batch_hull([m3d.Manifold.sphere(15.0, 40).translate((-36.0, 0, -4.0)),
                                      m3d.Manifold.sphere(15.5, 40).translate((-39.0, 0, -84.0))])
    nose = _cyl((Lb / 2 - 3.0, 0, 0), "+x", 5.0, 5.0)
    plug = _box((-45.0, -6.0, -103.0), (-33.0, 6.0, -97.8))
    clean = (barrel + handle) - nose - plug
    ext, Ls = _generated(clean, out, "tool-generated.glb", seed=7,
                         holes=((0.0, 17.0, 0.0, 2.0), (-40.0, -14.0, -60.0, 3.0)))
    f = {"nose": _stl(nose, out, "nose.stl"), "plug": _stl(plug, out, "charge-port.stl")}
    f |= {"motor": _stl(_motor(), out, "motor.stl"), "trigger": _stl(_trigger_switch(), out, "trigger.stl"),
          "board": _stl(_motor_board(), out, "board.stl"), "cell": _stl(_man(_listed("INR18650-35E").solid), out, "cell.stl")}
    return {
        "name": "tool-grip",
        "description": "The body of a cordless rotary tool in PA12 (MJF) from a generated mesh: a barrel with "
                       "the shaft out through its nose, a handle with a charge port at its foot, a clamshell "
                       "split. Parts: a 27.7 mm motor on two face screws, an 18650 cell in the handle, a trigger "
                       "switch where the finger falls, a 25.4 x 17.8 mm motor driver board. Drops on every side, a hard grip.",
        "exterior": {"path": ext, "scale": Ls, "up": "+y", "place": "keep"}, "skin": 1.5,
        "openings": [{"id": "nose", "shape": f["nose"], "inward": "-x"},
                     {"id": "charge-port", "shape": f["plug"], "inward": "+z"}],
        "components": [
            {"id": "motor", "shape": f["motor"], "mass": 0.071, "rotate": "none",
             "alignTo": {"opening": "nose", "face": "+x", "recess": 0.5},
             # a terminal each side of its back: the pair is drawn from where it meets, behind the boss between them
             "ports": [_port("tabs", [-41.2, 0.0, 0.0], "-x")]},
            {"id": "cell", "shape": f["cell"], "mass": 0.050, "rotate": "none", "against": "-z", "ports": [_port("leads", [0.0, 0.0, 32.9], "+z")]},
            # where the index finger falls: on the front of the handle
            # just under the barrel, pressed toward the palm
            {"id": "trigger", "shape": f["trigger"], "mass": 0.0005, "rotate": "none",
             "under": {"at": [-21.0, 0.0, -21.0], "direction": "-x", "gap": 1.0},
             # along its row of terminals and up: straight back is the cell
             "ports": [_port("leads", [-4.0, 1.1, 5.1], "+z")]},
            # in the tail, behind the motor: AWG 22 leads do not turn from the motor's back into the clamps in less than 30 mm
            {"id": "board", "shape": f["board"], "mass": 0.0024, "rotate": "none", "against": "-x",
             # where the board has them (_motor_board): the motor in the two clamps, the cell and the trigger in two each of the four
             # holes along its lower edge, flat on its face. Its JST PH socket stays empty: against the tail there is no room for the
             # plug and the turn behind it. Which hole is which is not read
             "ports": [_port("motor", [11.6, -3.5, 0.0], "+x", "spring"), _port("batt", [2.5, -2.9, -7.0], "-z"),
                       _port("trigger", [-2.5, -2.5, -7.0], "-z")]}],
        # 1.5 A is what the board gives for long (3 A for a moment), less than this motor can ask for under load
        "wires": [_lead("motor-leads", "motor.tabs", "board.motor", _pair(22), 1.5),
                  _lead("cell-leads", "cell.leads", "board.batt", _pair(22), 1.5),
                  _lead("trigger-leads", "trigger.leads", "board.trigger", _pair(28, 0.8), 0.01)],
        "assembly": ["cell", "board", "trigger", "motor"],
        # screwed from one side, as power tools are: the handle is too full
        # of cell, and its wall too round, for snaps at both ends
        "split": {"normal": "y", "at": 0.0, "screws": {"from": "-y", "size": "M3"}},
        "rest": "-y",
        "loads": {"drop": {"g": 200, "faces": ["-z", "-x", "+x", "-y", "+y"]},
                  "squeeze": {"axis": "y", "force": 250, "radius": 10, "at": [-37.5, 0.0, -55.0]}},
        "material": "pa12", "process": "mjf", "minMember": 1.2,
        "goal": {"safetyFactor": 1.5},
        "resolution": {"pitch": 1.0},
    }


def smart_button(out):
    """A smart-home button, 56 mm across and 17 mm tall, SLS TPU 88A in one
    piece over a rigid back.

    The soft cap stretches over a hard core, as the makers' do: the back carries everything. Its 0.8 mm flange stands 0.5 mm past the
    window all round, under the 1 mm rim the skin leaves there (2.3% of stretch, of the 5% a snap of 88A is allowed; waysin._rim_way).
    Four posts on it hold the board by its corners, and the coin cell's retainer is soldered under the board, where the cell slides
    out between the posts. Beside the board the cell had no room on the back: it hung from the soft cap, over nothing. Assumed: the
    board is glued to its posts."""
    import manifold3d as m3d
    R, H = 28.0, 17.0
    dome = m3d.Manifold.batch_hull([
        m3d.Manifold.cylinder(6.0, R, R, 96),
        m3d.Manifold.cylinder(H - 6.0, R - 2.0, R - 8.0, 96).translate((0, 0, 6.0))])
    win = m3d.Manifold.cylinder(3.0, 22.0, 22.0, 96).translate((0, 0, -2.0))
    under = 2.05                                             # the retainer's roof, 0.2 mm off the back
    back = m3d.Manifold.cylinder(1.1, 21.8, 21.8, 96) + _cyl([0, 0, 1.05], "+z", 0.8, 22.5) + m3d.Manifold.batch_boolean(
        [_box((min(x, x - a * 1.8), min(y, y - b * 1.8), 1.0), (max(x, x - a * 1.8), max(y, y - b * 1.8), under + 4.1))
         for a in (-1, 1) for b in (-1, 1) for x, y in [(12.0 * a, 12.0 * b)]], m3d.OpType.Add)
    f = {"exterior": _stl(dome - win, out, "exterior.stl"), "window": _stl(win, out, "back-opening.stl"),
         "back": _stl(back, out, "back.stl")}
    # the board, drawn, on the posts; the switch soldered on it: C&K's PTS645SM43SMTR92, 1.6 N (163 gf) and 4.3 mm over the
    # board (partlib.py); under it the coin cell in its retainer, which hangs from its tabs upside down
    on = under + 4.1 + 1.2
    board = _box((-12.0, -12.0, on - 1.2), (12.0, 12.0, on))
    f["switch"] = _stl(_man(_listed("PTS645SM43SMTR92").solid).translate((0, 0, on)), out, "switch.stl")
    holder, metal = _coin_holder()
    f["cell"] = _stl(holder.rotate((180, 0, 0)).translate((0, 0, on - 1.2)), out, "cr2032-retainer.stl")
    f["board"] = _stl(board, out, "board.stl")
    return {
        "name": "smart-button",
        "description": "A smart-home button, one piece of SLS TPU 88A over a rigid back plate. Parts: a 6 x 6 mm "
                       "tactile switch under the middle of the dome, on a 24 mm board on the back's four posts, a CR2032 "
                       "cell in its retainer under the board. The back's flange pops in under the cap's soft rim. The dome clicks at 150-400 gf at the middle and anywhere within 9 mm of it.",
        "exterior": f["exterior"], "skin": 1.0,
        "openings": [{"id": "back-opening", "shape": f["window"], "inward": "+z"}],
        "components": [
            {"id": "back", "shape": f["back"], "place": "given", "role": "seat", "external": True,
             "mount": False, "held": "snap"},
            {"id": "switch", "shape": f["switch"], "place": "given", "role": "switch", "installedOn": "back",
             "joint": {"by": "solder", "to": "board"}},
            {"id": "board", "shape": f["board"], "place": "given", "mass": 0.003, "installedOn": "back", "held": "glue"},
            {"id": "cell", "shape": f["cell"], "mass": round(0.0028 + metal * 8.8e-6, 4), "place": "given", "installedOn": "board",
             # its cell's other pole is a pad under it on Keystone's drawing, and is not drawn here
             "joint": {"by": "solder", "to": "board"}}],
        "assembly": ["back"],
        "rest": "-z",
        "switch": {"unit": "gf", "trigger": 160, "travel": 0.25, "gap": 0.4,
                   "presses": [{"at": [0, 0], "min": 150, "max": 400},
                               {"at": [9, 0], "min": 150, "max": 400}, {"at": [-9, 0], "min": 150, "max": 400},
                               {"at": [0, 9], "min": 150, "max": 400}, {"at": [0, -9], "min": 150, "max": 400}]},
        "material": "tpu88a", "process": "sls", "minMember": 1.0,
        "goal": {"volumeFraction": 0.3},
        "resolution": {"pitch": 1.0},
    }


def _hub_board(out):
    """The hub's board, and the connector hung under its end (3 mm past the edge)."""
    return {"board": _stl(_box((-27.0, -11.0, 0.0), (27.0, 11.0, 1.6)), out, "board.stl"),
            # a hub's one port to its computer, USB-C: the only common socket this size (it was a 10 x 3.6 x 9 mm block)
            "connector": _stl(_usbc((-30.0, 0, -_USBC[1] / 2), "-x", "y"), out, "connector.stl")}


def hub_door(out):
    """A desk USB hub, 70 x 34 x 18 mm, rigid PA12 (SLS) in one piece. The
    board is longer than the service door under it, and its connector has
    to end up out through the port in the end wall: no straight way in.
    By hand it goes nose first into the port at a tilt, then is laid flat.

    The foot lies in a recess of the base, 1.2 mm deep and 1.9 mm wider all round than the door, and is stuck to the ledge that
    leaves with 0.15 mm of double-sided tape: a plate flush in a plain hole stood on nothing and fell out. The port takes
    the largest USB-C overmould (12.35 x 6.5 mm) with 0.25 mm a side; any larger, and the rim round it keeps the board off the wall."""
    L, W, H = 70.0, 34.0, 18.0
    ext = _rounded_box((L, W, H), 3.0)
    # round-ended, as the plug is, and wider than its socket needs: the board tilts in through it
    port = _slot((-L / 2 + 0.5, 0, -1.5), "x", (13.0, 7.0), 3.5, "y")
    recess = _box((-19.9, -13.9, -H / 2 - 2.0), (31.9, 13.9, -H / 2 + 1.2))
    door = _box((-18.0, -12.0, -H / 2 - 2.0), (30.0, 12.0, -H / 2 + 2.4))
    f = {"exterior": _stl(ext - port - recess - door, out, "exterior.stl"), "port": _stl(port, out, "port.stl"),
         "door": _stl(door, out, "service-door.stl"),
         "foot": _stl(_box((-19.7, -13.7, -H / 2), (31.7, 13.7, -H / 2 + 1.05)), out, "foot.stl")}
    f.update(_hub_board(out))
    return {
        "name": "hub-door",
        "description": "A desk USB hub in rigid PA12 (SLS), one piece: a port in the end wall and a service "
                       "door underneath that a foot plate closes, taped into a recess. Parts: a 54 x 22 mm board with a USB-C "
                       "receptacle under its end, out through the port. The board is 6 mm longer than the door, so it "
                       "goes in nose first at a tilt and is laid flat. A drop on its base and a squeeze.",
        "exterior": f["exterior"], "skin": 1.2,
        "openings": [{"id": "port", "shape": f["port"], "inward": "+x"},
                     {"id": "service-door", "shape": f["door"], "inward": "+z"}],
        "components": [
            {"id": "board", "shape": f["board"], "mass": 0.014, "rotate": "none", "watts": 0.4},
            {"id": "connector", "shape": f["connector"], "installedOn": "board", "mass": 0.002, "connector": "usb-c",
             "alignTo": {"opening": "port", "face": "-x", "recess": 0.4}},
            {"id": "foot", "shape": f["foot"], "place": "given", "external": True, "mount": False, "held": "tape"}],
        "assembly": ["board", "foot"],
        "tilt": 45,
        # held by its top for the analysis: the door takes the middle of its base
        "rest": "+z",
        "loads": {"drop": {"g": 200, "faces": ["-z", "+z"]},
                  "squeeze": {"axis": "y", "force": 80, "radius": 8}},
        "material": "pa12", "process": "sls", "minMember": 1.2,
        "goal": {"safetyFactor": 1.5},
        "resolution": {"pitch": 0.8},
    }


def desk_hub(out):
    """A desk USB hub, 70 x 34 x 18 mm, rigid PA12 (SLS): a base and a cover that loadpath splits it into and closes.
    The port in the end wall is the only opening drawn."""
    L, W, H = 70.0, 34.0, 18.0
    ext = _rounded_box((L, W, H), 3.0)
    # the same port: round-ended, as the plug is, and drawn as deep as the wall it goes through. (2 mm deep in a 1.2 mm wall, the wall
    # behind it stood in the board's way, and the socket 0.45 mm inside.)
    port = _slot((-L / 2 - 0.1, 0, -1.5), "x", (13.0, 6.0), 2.6, "y")
    f = {"exterior": _stl(ext - port, out, "exterior.stl"), "port": _stl(port, out, "port.stl")}
    f.update(_hub_board(out))
    return {
        "name": "desk-hub",
        "description": "A desk USB hub in rigid PA12 (SLS): a port in the end wall, and a base and a cover that close on "
                       "what loadpath draws for them. Parts: a 54 x 22 mm board with a USB-C receptacle under its end, "
                       "out through the port. A drop on its base and its top and a squeeze.",
        "exterior": f["exterior"], "skin": 1.2,
        "openings": [{"id": "port", "shape": f["port"], "inward": "+x"}],
        "components": [
            {"id": "board", "shape": f["board"], "mass": 0.014, "rotate": "none", "watts": 0.4},
            {"id": "connector", "shape": f["connector"], "installedOn": "board", "mass": 0.002, "connector": "usb-c",
             # the largest overmould is 12.35 x 6.5 mm, so it stays outside this port: USB-IF tests such a plug with the socket's
             # mouth up to 0.2 mm inside (compliance document rev 1.2, p. 46 and 59; interior.SOURCES "usb-c")
             "alignTo": {"opening": "port", "face": "-x", "recess": 0.1}}],
        "split": {"normal": "z", "search": "flat"},
        "rest": "-z",
        "loads": {"drop": {"g": 200, "faces": ["-z", "+z"]},
                  "squeeze": {"axis": "y", "force": 80, "radius": 8}},
        "material": "pa12", "process": "sls", "minMember": 1.2,
        "goal": {"safetyFactor": 1.5},
        "resolution": {"pitch": 0.8},
    }


PRODUCTS = {"remote": remote, "band-pod": band_pod, "speaker": speaker, "tool-grip": tool_grip,
            "smart-button": smart_button, "desk-hub": desk_hub, "hub-door": hub_door}

# whose each component is; None for one that is drawn, because nothing sold fits it. A door, back or cover belongs to the product and is not here
MAKERS = {
    "remote": {"board": None, "led": "Vishay TSAL6200", "batteries": "Eagle Plastic Devices 12BHC421A-GR, two Panasonic LR03"},
    "band-pod": {"board": "Seeed Studio XIAO nRF52840", "cell": "GMB 351824 (PCM)", "motor": "Jinlong C0827B059F", "pad": "Rogers PORON 4790-92-12049-04P"},
    "tool-grip": {"motor": "Mabuchi RS-380SH", "cell": "Samsung INR18650-35E", "trigger": "Omron D2F", "board": "Adafruit 5648"},
    "smart-button": {"switch": "C&K PTS645SM43SMTR92", "board": None, "cell": "Panasonic CR2032 in a Keystone 3034"}}


def write(name: str, out: str) -> str:
    """Write product `name`'s exterior, parts and brief into `out`; the
    brief's path."""
    os.makedirs(out, exist_ok=True)
    brief = PRODUCTS[name](out)
    path = os.path.join(out, f"{name}.brief.json")
    with open(path, "w") as fh:
        json.dump(brief, fh, indent=1)
    return path
