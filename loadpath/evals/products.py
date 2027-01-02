"""
Generic products for the enclosure evals: a designer's exterior and a
plain-language parts list each, written out as a `loadpath enclosure` brief
(enclosure.py). None of them is a real product; each one stands for a kind
of thing a designer hands over:

- **remote**: a TV-style remote in rigid PA12 (SLS). A long thin bar with
  an IR window in its nose and a battery door underneath; the board is
  longer than any opening, so the shell splits into a top and a bottom
  (shells.py). Buttons pressed hard, drops on every face, a squeeze.
- **band-pod**: the pod of a fitness band in SLS TPU 88A, a base and a cover
  that loadpath splits it into and closes. Soft to pinch, and the battery
  cushioned in a drop (feel.py; each half its own, splittargets.py).
- **speaker**: a portable speaker in PETG (FDM), from a generated mesh
  (unit scale, Y-up, holes, a doubled shell, debris: the exterior intake
  wraps it). Everything goes in through the grille opening on top; the amp
  makes heat, so the interior is designed to carry it out (cooling.py).
- **tool-grip**: the body of a cordless rotary tool, a barrel and a
  handle, from a generated mesh, in PA12 (MJF). The motor's shaft out
  through the nose, the cell in the handle, a trigger switch under the
  finger; a clamshell split down the middle.
- **smart-button**: a smart-home button in SLS TPU 88A, a base and a dome
  that loadpath splits it into and closes. A tactile switch on the board
  under the middle of the dome; the dome clicks at a set force anywhere on
  it (switch.py through handoff), and the base's seat takes the press.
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

Wiring: each has every connection its parts need (`wires`, `joint`; wiringneeds.py). No maker stands behind these, so a
lead's gauge, insulation and ends are assumed, in the sizes such parts are sold with (`sources` beside each), and its
length, where none is given, is left to the layout: what it is laid at is what it is cut to. The tool's charge socket is on no list and is not wired.
"""
from __future__ import annotations

import json
import os

import numpy as np

__all__ = ["PRODUCTS", "write"]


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


def _lead(wire_id, a, b, cable, current, cable_from="a part of this size is sold with such leads", length=None):
    """A lead between two `component.port`s. With no length it is cut to the layout; one is given where the shortest way turns too
    sharply and a longer lead does not."""
    return {"id": wire_id, "from": a, "to": b, "cable": cable, "current": current, **({"length": length} if length else {}),
            "sources": {"cable": f"assumed: {cable_from}", "ends": "assumed", **({"length": "assumed"} if length else {})}}


def _pair(awg, across=None):
    """Two loose wires; `across`: mm over one, where its insulation is thinner than wires.py takes it to be, for the bend (3 x that)."""
    return {"type": "bundle", "wires": 2, "awg": awg, "insulation": "pvc", **({"minBendRadius": round(3 * across, 2)} if across else {})}


def _port(port_id, at, direction, joint="solder", **more):
    return {"id": port_id, "at": at, "direction": direction, "joint": joint, **more}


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
    # the board with its IR LED at one end and the button domes on top
    board = _box((-55.0, -17.0, -0.8), (55.0, 17.0, 0.8)) + _box((-20.0, -14.0, 0.8), (40.0, 14.0, 2.4))
    led = _cyl((55.0, 0.0, 1.6), "+x", 6.0, 2.5)
    f["board"] = _stl(board, out, "board.stl")
    f["led"] = _stl(led, out, "ir-led.stl")
    return {
        "name": "remote",
        "description": "A TV-style remote in rigid PA12 (SLS): an IR window in the nose, a battery door "
                       "underneath, a clamshell split. Parts: a 110 x 34 mm board with button domes and an IR LED "
                       "at its end (looking out the window), a two-AAA battery holder over the door. Drops on "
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
            {"id": "batteries", "size": [50.0, 22.0, 10.5], "mass": 0.024, "rotate": "z",
             "alignTo": {"opening": "battery-door", "face": "-z", "recess": 1.7},
             "ports": [_port("leads", [25.0, 6.0, 2.0], "+x")]},
            {"id": "door", "shape": f["lid"], "place": "given", "external": True, "mount": False}],
        # two AAA cells in an open holder come with wire leads (Keystone 2469), or with pins
        "wires": [_lead("battery-leads", "batteries.leads", "board.batt", _pair(26), 0.2, "an open holder's two wire leads")],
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
    """A fitness-band pod, 42 x 30 x 15 mm, SLS TPU 88A: a base and a cover that loadpath splits it into and closes."""
    return {
        "name": "band-pod",
        "description": "The pod of a fitness band in SLS TPU 88A: a base and a cover that close on what loadpath draws for "
                       "them. Parts: a 26 x 18 mm board, a 22 x 16 x 4 mm cell, a coin vibration motor taped down, two M1.4 "
                       "screws from underneath. Soft to pinch (10 N gives 0.2-0.8 mm), and the cell cushioned in a 1.2 m fall onto its face.",
        "exterior": _stl(_rounded_box((42.0, 30.0, 15.0), 6.0), out, "exterior.stl"), "skin": 1.0,
        "components": [
            {"id": "board", "size": [26.0, 18.0, 1.2], "mass": 0.002, "against": "-z", "rotate": "z",
             "ports": [_port("batt", [-11.0, 4.0, 1.5], "-x"), _port("motor", [-11.0, -4.0, 1.5], "-x")]},
            # 4 mm of cell with 1.8 mm of foam stuck on its upper face, which is stuck to the face that lands: taped flat to that
            # face with the 1.8 mm left as air it had 0.09 mm of travel. What locates it is loadpath's to draw
            {"id": "cell", "size": [22.0, 16.0, 5.8], "mass": 0.006, "against": "+z", "rotate": "z",
             "margin": 0.4, "kind": "pouch-cell", "held": "tape",
             "ports": [_port("tabs", [-11.0, 4.0, -0.9], "-x")]},
            {"id": "motor", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 2.7, "r": 4.0},
             "mass": 0.001, "near": ["board"], "rotate": "none", "ports": [_port("leads", [-4.0, 0.0, 0.0], "-x")],
             # coin motors come with tape on one face (vybronics.com/product/vg1040001d, as partlib.py has them)
             "held": "tape"}],
        # long enough to solder the board with it 12 mm out of its half
        "wires": [_lead("cell-leads", "cell.tabs", "board.batt", _pair(28, 0.8), 0.1, "a small cell's leads, 0.8 mm over each", length=26),
                  _lead("motor-leads", "motor.leads", "board.motor", _pair(32, 0.6), 0.08, "a coin motor's leads, 0.6 mm over each", length=28)],
        # screws from the skin side, as Garmin closes a band's pod (vivofit 3's owner's manual: "remove the four screws on the back
        # of the device"; 1.1 mm ones in the Forerunner 10, iFixit guide 89106)
        "split": {"normal": "z", "search": "flat", "screws": {"from": "-z", "size": "M1.4"}},
        "rest": "-z",
        # what holds the halves together has the same fall to take
        "loads": {"use": {"place": "worn", "drop": 1.2}},
        "feel": {
            "targets": [
                {"kind": "squeeze", "name": "pinch", "direction": "-y", "force": 10, "travel": [0.2, 0.8],
                 "hold": {"face": "-y"}, "press": {"face": "+y"}},
                {"kind": "drop", "name": "face-drop", "lands": {"face": "+z"}, "mass": {"region": "mount-cell"},
                 "kg": 0.006, "height": 1.2, "maxG": 2000, "maxTravel": 1.6,
                 # G = J h / T. Rogers' Shock Control Design Guide: typical cushions J = 3 to 6, PORON 92-12 about 2 at 80 kJ/m3
                 # (this fall is 111); 3 is taken, so the foam has to be an impact grade. Assumed, not measured
                 "cushion": {"thickness": 1.8, "area": 352.0, "factor": 3.0, "what": "impact grade urethane foam on the whole face of the cell",
                             "from": "https://tools.rogerscorp.com/documents/992/hpf/poron/industrial/Shock-Control-Design-Guide.aspx"}},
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
    motor = _cyl((-19.0, 0, 0), "+x", 38.0, 13.5) + _cyl((19.0, 0, 0), "+x", 12.0, 2.5)
    f["motor"] = _stl(motor, out, "motor.stl")
    return {
        "name": "tool-grip",
        "description": "The body of a cordless rotary tool in PA12 (MJF) from a generated mesh: a barrel with "
                       "the shaft out through its nose, a handle with a charge port at its foot, a clamshell "
                       "split. Parts: a 27 mm motor, an 18650 cell in the handle, a trigger switch where the "
                       "finger falls, a 40 x 16 mm controller board. Drops on every side, a hard grip.",
        "exterior": {"path": ext, "scale": Ls, "up": "+y", "place": "keep"}, "skin": 1.5,
        "openings": [{"id": "nose", "shape": f["nose"], "inward": "-x"},
                     {"id": "charge-port", "shape": f["plug"], "inward": "+z"}],
        "components": [
            {"id": "motor", "shape": f["motor"], "mass": 0.095, "rotate": "none",
             "alignTo": {"opening": "nose", "face": "+x", "recess": 0.5}, "ports": [_port("tabs", [-19.0, 0.0, 6.0], "-x")]},
            {"id": "cell", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 65.0, "r": 9.2},
             "mass": 0.046, "rotate": "none", "against": "-z", "ports": [_port("leads", [0.0, 0.0, 32.5], "+z")]},
            # where the index finger falls: on the front of the handle
            # just under the barrel, pressed toward the palm
            {"id": "trigger", "size": [7.0, 8.0, 12.0], "mass": 0.004, "rotate": "none",
             "under": {"at": [-21.0, 0.0, -21.0], "direction": "-x", "gap": 1.0}, "ports": [_port("leads", [0.0, 4.0, 3.0], "+y")]},
            {"id": "board", "size": [40.0, 1.6, 16.0], "mass": 0.006, "rotate": "none", "near": ["motor", "cell"],
             # flat on one face, each toward its part: the motor's over the top edge, the other two under the bottom one
             "ports": [_port("motor", [5.0, 2.3, 3.0], "+z"), _port("batt", [-14.0, 2.3, -4.0], "-z"),
                       _port("trigger", [-4.0, 1.8, 0.0], "-z")]}],
        "wires": [_lead("motor-leads", "motor.tabs", "board.motor", _pair(22), 4.0),
                  _lead("cell-leads", "cell.leads", "board.batt", _pair(22), 4.0),
                  _lead("trigger-leads", "trigger.leads", "board.trigger", _pair(28, 0.8), 0.01, length=30)],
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
    """A smart-home button, 56 mm across and 17 mm tall, SLS TPU 88A: a base and a dome that loadpath splits it into and
    closes. The switch is soldered to the board, so what holds the board in the base takes the press."""
    import manifold3d as m3d
    R, H = 28.0, 17.0
    dome = m3d.Manifold.batch_hull([
        m3d.Manifold.cylinder(6.0, R, R, 96),
        m3d.Manifold.cylinder(H - 6.0, R - 2.0, R - 8.0, 96).translate((0, 0, 6.0))])
    # a 6 x 6 mm tactile switch on top of the board, 3.5 mm tall under its stem
    sw = _box((-3.0, -3.0, 3.2), (3.0, 3.0, 6.7)) + _cyl((0, 0, 6.7), "+z", 1.5, 1.7)
    f = {"exterior": _stl(dome, out, "exterior.stl"), "switch": _stl(sw, out, "switch.stl"),
         "board": _stl(_box((-12.0, -12.0, 2.0), (12.0, 12.0, 3.2)), out, "board.stl")}
    return {
        "name": "smart-button",
        "description": "A smart-home button in SLS TPU 88A: a base and a dome that close on what loadpath draws for them. "
                       "Parts: a 24 mm board with a 6 x 6 mm tactile switch soldered to it under the middle of the dome, a "
                       "CR2032 cell, two M2 screws from underneath. The dome clicks at 150-400 gf at the middle and anywhere within 9 mm of it.",
        "exterior": f["exterior"], "skin": 1.0,
        "components": [
            {"id": "board", "shape": f["board"], "place": "given", "mass": 0.003},
            {"id": "switch", "shape": f["switch"], "place": "given", "role": "switch", "installedOn": "board",
             "joint": {"by": "solder", "to": "board"}},
            {"id": "cell", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 3.2, "r": 10.0},
             "mass": 0.003, "against": "-z", "rotate": "none", "joint": "spring"}],        # a clip on the board, not drawn
        "split": {"normal": "z", "search": "flat", "screws": {"from": "-z", "size": "M2"}},
        "rest": "-z",
        # picked up and pressed in the hand, so it is dropped from one (1 m, useloads.py)
        "loads": {"use": {"place": "hand"}},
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
    By hand it goes nose first into the port at a tilt, then is laid flat."""
    L, W, H = 70.0, 34.0, 18.0
    ext = _rounded_box((L, W, H), 3.0)
    # round-ended, as the plug is, and wider than its socket needs: the board tilts in through it
    port = _slot((-L / 2 + 0.5, 0, -1.5), "x", (13.0, 6.0), 3.0, "y")
    door = _box((-18.0, -13.5, -H / 2 - 2.0), (31.0, 13.5, -H / 2 + 1.2))
    f = {"exterior": _stl(ext - port - door, out, "exterior.stl"), "port": _stl(port, out, "port.stl"),
         "door": _stl(door, out, "service-door.stl"),
         "foot": _stl(_box((-17.8, -13.3, -H / 2), (30.8, 13.3, -H / 2 + 1.2)), out, "foot.stl")}
    f.update(_hub_board(out))
    return {
        "name": "hub-door",
        "description": "A desk USB hub in rigid PA12 (SLS), one piece: a port in the end wall and a service "
                       "door underneath that a foot plate closes. Parts: a 54 x 22 mm board with a USB-C "
                       "receptacle under its end, out through the port. The board is 5 mm longer than the door, so it "
                       "goes in nose first at a tilt and is laid flat. A drop on its base and a squeeze.",
        "exterior": f["exterior"], "skin": 1.2,
        "openings": [{"id": "port", "shape": f["port"], "inward": "+x"},
                     {"id": "service-door", "shape": f["door"], "inward": "+z"}],
        "components": [
            {"id": "board", "shape": f["board"], "mass": 0.014, "rotate": "none", "watts": 0.4},
            {"id": "connector", "shape": f["connector"], "installedOn": "board", "mass": 0.002, "connector": "usb-c",
             "alignTo": {"opening": "port", "face": "-x", "recess": 0.4}},
            {"id": "foot", "shape": f["foot"], "place": "given", "external": True, "mount": False}],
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
    # the same port: round-ended, as the plug is
    port = _slot((-L / 2 + 0.5, 0, -1.5), "x", (13.0, 6.0), 3.0, "y")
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
             "alignTo": {"opening": "port", "face": "-x", "recess": 0.4}}],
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


def write(name: str, out: str) -> str:
    """Write product `name`'s exterior, parts and brief into `out`; the
    brief's path."""
    os.makedirs(out, exist_ok=True)
    brief = PRODUCTS[name](out)
    path = os.path.join(out, f"{name}.brief.json")
    with open(path, "w") as fh:
        json.dump(brief, fh, indent=1)
    return path
