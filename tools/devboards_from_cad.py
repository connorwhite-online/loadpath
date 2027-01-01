"""Development boards out of their makers' STEP and KiCad files, into loadpath/data/devboards.json.

    python tools/devboards_from_cad.py --steps DIR [--only qt-py-esp32-s3] [--check]

DIR holds the files named in BOARDS below, as their makers publish them (`source` says where; none is copied into the repo). For each
board this measures the outline, its thickness, its holes and pins, a body for every part on it, and the section each connector or button
shows the outside. `--check` measures the file again and prints how far the record's own solid is from it, instead of writing.

A connector or a button is written as slabs: slices along the way it faces whose section stays the same, each the hull of the sections cut
through it (a shell is a bent sheet: what is inside it is the plug's), so a USB-C shell keeps its rounded wall and its tabs do not make it a
block. What it has inside the board or under it (legs, pegs) is a box of its own. Any other part is its box.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "loadpath", "data", "devboards.json")
ADA = "https://github.com/adafruit/Adafruit_CAD_Parts (MIT), commit 0be074c1, {}"
ARD = "https://github.com/arduino/docs-content (CC-BY-SA 4.0), commit 35a348a5, {}"
TOL = 0.004             # mm the mesh may stand off the drawn surface
STEP = 0.1              # mm between the sections a slab is made of
SAME = 0.12             # mm two sections may differ and still be one slab
LIP = 1.0               # mm in from its front that a connector's mouth is read over: a flared lip belongs to it

# file, record id, name, the maker's own numbers, other words for it, what the parts are (a name or its start -> kind, id)
_ADA_KINDS = {"USB_C": "usb-c", "4UCONN_20329": "usb-micro-b", "BTN_": "button", "KMR2": "button", "EVQ-Q2": "button",
              "JST_SH": "jst-sh", "JSTPH": "jst-ph", "TFT_": "screen"}


def _ada(file, id_, name, number, path, **kw):
    return {"file": file, "id": id_, "name": name, "maker": "Adafruit", "numbers": [number], "source": ADA.format(path),
            "kinds": _ADA_KINDS, **kw}


_UNO = {"CX90B": "usb-c", "TETactile": "button", "pj-102ah": "barrel", "SM04B": "jst-sh"}

BOARDS = [
    _ada("4600_QTPy.step", "qt-py-samd21", "QT Py SAMD21", "4600", "4600 QT Py"),
    _ada("4900_QTPY-RP2040.step", "qt-py-rp2040", "QT Py RP2040", "4900", "4900 QTPy RP2040"),
    _ada("5325_QTPy_ESP32S2.step", "qt-py-esp32-s2", "QT Py ESP32-S2", "5325", "5325 QTPy ESP32S2"),
    _ada("5405_QTPy_ESP32_C3.step", "qt-py-esp32-c3", "QT Py ESP32-C3", "5405", "5405 QTPy ESP32 C3"),
    _ada("5426_QT_Py_ESP32-S3.step", "qt-py-esp32-s3", "QT Py ESP32-S3", "5426", "5426 QT Py ESP32-S3"),
    _ada("5302_KB2040.step", "kb2040", "KB2040", "5302", "5302 KB2040"),
    _ada("4884_Feather_RP2040.step", "feather-rp2040", "Feather RP2040", "4884", "4884 Feather RP2040"),
    _ada("6000_Feather_RP2350.step", "feather-rp2350", "Feather RP2350", "6000", "6000 Feather RP2350"),
    _ada("5303_Feather_ESP32-S2.step", "feather-esp32-s2", "Feather ESP32-S2", "5303", "5303 Feather ESP32-S2"),
    _ada("5323_Feather_ESP32-S3.step", "feather-esp32-s3", "Feather ESP32-S3", "5323", "5323 Feather ESP32-S3"),
    _ada("5400_ESP32_Feather_V2.step", "feather-esp32-v2", "Feather ESP32 V2", "5400", "5400 ESP32 Feather V2"),
    _ada("5483_Feather_ESP32-S3_TFT.step", "feather-esp32-s3-tft", "Feather ESP32-S3 TFT", "5483", "5483 Feather ESP32-S3 TFT"),
    _ada("5691_ESP32_S3_Reverse_TFT_Feather.step", "feather-esp32-s3-reverse-tft", "Feather ESP32-S3 Reverse TFT", "5691",
         "5691 Feather ESP32 S3 Reverse TFT"),
    _ada("3857_Adafruit_Feather_M4_Express.step", "feather-m4-express", "Feather M4 Express", "3857", "3857 Feather M4 Express"),
    _ada("3403_Feather_M0_Express.step", "feather-m0-express", "Feather M0 Express", "3403", "3403 Feather M0 Express"),
    _ada("3405_Adafruit_HUZZAH32_ESP32_Feather.step", "huzzah32", "HUZZAH32 ESP32 Feather", "3405", "3405 ESP32 Feather HUZZAH"),
    _ada("4888_ItsyBitsy_RP2040.step", "itsybitsy-rp2040", "ItsyBitsy RP2040", "4888", "4888 ItsyBitsy RP2040"),
    _ada("4481_ItsyBitsy_nRF52840.step", "itsybitsy-nrf52840", "ItsyBitsy nRF52840", "4481", "4481 ItsyBitsy nRF52840"),
    _ada("3800-ItsyBitsy-M4.step", "itsybitsy-m4", "ItsyBitsy M4", "3800", "3800 ItsyBitsy M4"),
    {"file": "x_ABX00083/NANO_ESP32.step", "id": "nano-esp32", "name": "Nano ESP32", "maker": "Arduino", "numbers": ["ABX00083"],
     "source": ARD.format("nano-esp32/downloads/ABX00083-step.zip"), "kinds": {"CX90B": "usb-c", "PTS820": "button"},
     "leave": ["Header _Fem"], "says": {"holes": "the maker's model draws the board with no holes at all"}},
    {"file": "x_ABX00142/PCB(ABX00142).step", "id": "nano-r4", "name": "Nano R4", "maker": "Arduino", "numbers": ["ABX00142"],
     "source": ARD.format("nano-r4/downloads/ABX00142-step.zip"), "kinds": {"CX90B": "usb-c", "PTS820": "button", "SM04B": "jst-sh"}},
    {"file": "ABX00071-cad-files.step", "id": "nano-33-ble-rev2", "name": "Nano 33 BLE Rev2", "maker": "Arduino", "numbers": ["ABX00071"], "headed": ["ABX00072"],
     "source": ARD.format("nano-33-ble-rev2/downloads/ABX00071-cad-files.zip: NANO33BLE.step"), "kinds": {"ZX62": "usb-micro-b", "PTS820": "button"}},
    {"file": "ABX00112-cad-files.step", "id": "nano-matter", "name": "Nano Matter", "maker": "Arduino", "numbers": ["ABX00112"], "headed": ["ABX00137"],
     "source": ARD.format("nano-matter/downloads/ABX00112-cad-files.zip: ABX00112.step"), "kinds": {"CX90B": "usb-c", "PTS820": "button"}},
    {"file": "ABX00080-cad-files.step", "id": "uno-r4-minima", "name": "UNO R4 Minima", "maker": "Arduino", "numbers": ["ABX00080"],
     "source": ARD.format("uno-r4-minima/downloads/ABX00080-cad-files.zip: PCB(ABX00080).step"), "kinds": _UNO, "sockets": "Header",
     "drill": "ABX00080-cad-files--PCB-RoundHoles.TXT", "moved": {"pj-102ah": [0.0, 0.2, 1.2]},
     "assumed": {"thickness": "1.69 mm as modelled; the datasheet's own drawing prints 1 mm, and the UNO R4 WiFi's model has 1.61",
                 "barrel height": "its maker's model sinks the jack 1.2 mm into the board; stood as in the same maker's UNO R4 WiFi model (ABX00087-step.zip), the same jack"}},
    {"file": "ABX00087-step.step", "id": "uno-r4-wifi", "name": "UNO R4 WiFi", "maker": "Arduino", "numbers": ["ABX00087"],
     "source": ARD.format("uno-r4-wifi/downloads/ABX00087-step.zip"), "kinds": _UNO, "sockets": "Header",
     "drill": "ABX00087-cad-files--PCB-RoundHoles.TXT", "assumed": {"thickness": "1.61 mm as modelled; the datasheet's own drawing prints 1 mm"}},
]

SEEED = "https://github.com/Seeed-Studio/OPL_Kicad_Library (CC-BY-SA 4.0), commit b0035c51, {}"
KICAD = [
    {"file": "xiao-esp32s3.kicad_pcb", "id": "xiao-esp32s3", "name": "XIAO ESP32S3", "maker": "Seeed Studio", "numbers": ["113991114"],
     "source": SEEED.format("Seeed Studio XIAO ESP32S3/ESP32S3.kicad_pcb"), "usb": "USB0", "buttons": ["K1", "K2"]},
    {"file": "xiao-nrf52840.kicad_pcb", "id": "xiao-nrf52840", "name": "XIAO nRF52840", "maker": "Seeed Studio", "numbers": [],
     "source": SEEED.format("Seeed Studio XIAO nRF52840 v1.3/Seeed Studio XIAO nRF52840 v1.3.kicad_pcb"), "usb": "USB1", "buttons": ["K1"]},
]


SPK = "https://github.com/sparkfun/{} (CC BY-SA 4.0), commit {}, {}"
_SPARK = {"J5": ("qt-py-rp2040", "usb-c", (0.0, -1.0), (0.0, -7.7)), "S1": ("feather-rp2040", "button", 0, (0.0, 0.0)), "S2": ("feather-rp2040", "button", 0, (0.0, 0.0)),
          "J2": ("qt-py-rp2040", "jst-sh", (0.0, -1.0), (0.0, -4.6))}
_SAME = "a board file has no shapes: the USB-C and the Qwiic socket and the buttons are the same parts (USB-C 16 pin top mount, SM04B-SRSS-TB, 4.6 x 2.8 mm switch) as measured on Adafruit's models of the {}, put where this board's file puts them"
EAGLE = [
    {"file": "SparkFun_ProMicro-RP2040.brd", "id": "pro-micro-rp2040", "name": "Pro Micro RP2040", "maker": "SparkFun", "numbers": ["DEV-17717", "17717"], "thickness": 0.8,
     "source": SPK.format("SparkFun_Pro_Micro-RP2040", "6d461a6c", "Hardware/SparkFun_ProMicro-RP2040.brd; thickness: Hardware/Production/ordering_instructions.txt"),
     "ports": _SPARK, "assumed": {"connector shapes": _SAME.format("QT Py RP2040 and Feather RP2040")}},
    {"file": "SparkFun_ProMicro_RP2350.brd", "id": "pro-micro-rp2350", "name": "Pro Micro RP2350", "maker": "SparkFun", "numbers": ["DEV-24870", "24870"], "thickness": 0.8,
     "source": SPK.format("SparkFun_Pro_Micro_RP2350", "8d3bbac8", "Hardware/SparkFun_ProMicro_RP2350.brd; thickness: Production/ordering_instructions.txt"),
     "ports": _SPARK, "assumed": {"connector shapes": _SAME.format("QT Py RP2040 and Feather RP2040")}},
    {"file": "SparkFun_Dev_ESP32_C3_MINI.brd", "id": "pro-micro-esp32-c3", "name": "Pro Micro ESP32-C3", "maker": "SparkFun", "numbers": ["DEV-23484", "23484"], "thickness": 0.8,
     "source": SPK.format("SparkFun_Pro_Micro-ESP32C3", "b302fbc4", "Hardware/SparkFun_Dev_ESP32_C3_MINI.brd, its own note for the thickness"),
     "ports": {"J1": _SPARK["J5"], "RESET": _SPARK["S1"], "BOOT": _SPARK["S2"], "J5": ("feather-rp2350", "jst-sh", 0, (0.0, 2.29))},
     "tall": {"ESP32-C3-MINI-1": (2.4, "the module, ESP32-C3-MINI-1 datasheet")},
     "assumed": {"connector shapes": _SAME.format("QT Py RP2040, Feather RP2040 and Feather RP2350")}},
    {"file": "A000005-cad-files--NanoV3.3.brd", "id": "nano", "name": "Arduino Nano", "maker": "Arduino", "numbers": ["A000005"], "thickness": 1.6, "fitted": "pin headers",
     "source": ARD.format("nano/downloads/A000005-cad-files.zip: NanoV3.3.brd; thickness, header and USB height: nano/datasheet/assets/nano_mechanical_dimension.png"),
     "ports": {"J3": ("259_USB.step", ("USB-MINIB", "usb-mini-b"), (0.0, 1.0), (1.6002, 8.89)), "SW1": ("button", [0.9, 1.7], None, (1.995, 0.0))},
     "tall": {"J4": (8.5, "the 2x3 header, 18.6 mm over all on the drawing")}, "bare": ("HEAD15-NOSS",), "no pins": ("2X03",),
     "assumed": {"connector shapes": "a board file has no shapes: the mini-B socket as on Adafruit's model of the 259 charger (259 USB Lilon Lipoly Charger.step), 3.96 mm high; Arduino's drawing shows 3.75, read to 0.15",
                 "buttons": "1.7 mm high and its cap read off the drawing, within 0.15 mm"}},
    {"file": "A000066-cad-files--UNO-TH_Rev3e.brd", "id": "uno-r3", "name": "UNO R3", "maker": "Arduino", "numbers": ["A000066"], "thickness": 1.6,
     "source": ARD.format("uno-rev3/downloads/A000066-cad-files.zip: UNO-TH_Rev3e.brd"), "sockets": ("IOL", "IOH", "AD", "POWER"),
     "ports": {"X1": ("uno-r4-wifi", "barrel", (0.0, 1.0), (0.174, 7.294)), "X2": ("box", ["usb-b", 10.9], (0.0, -1.0), (0.0, -10.15)), "RESET": ("button", [1.5, 3.1], None, (0.0, 0.0))},
     "tall": {**{k: (8.5, "the pin sockets, H8.5 in the board file") for k in ("IOL", "IOH", "AD", "POWER")}, "ICSP": (8.5, "a 2x3 pin header"), "ICSP1": (8.5, "a 2x3 pin header"),
              "DIL28-3": (8.0, "a DIP-28 in its socket"), "PANASONIC_D": (5.8, "a 6.3 mm can, size D"), "QS": (3.7, "an HC-49/US crystal")}, "bare": ("2X02",), "no pins": ("2X03", "DIL28", "QS"),
     "assumed": {"thickness": "1.6 mm, the commonest laminate: the board file gives none",
                 "usb-b height": "10.9 mm, as through-hole USB-B sockets are commonly made; no drawing of this one was read. Its plan is the board file's",
                 "barrel height": "the jack as in the same maker's model of the UNO R4 WiFi, whose drilled slots for it are in the same places",
                 "buttons": "3.1 mm high from its number (TS42031), its cap as the UNO R4's"}},
]


# ------------------------------------------------------------------ the file
def _mesh(shape, tol=TOL):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    BRepMesh_IncrementalMesh(shape, tol, False, 0.1, True)
    V, F, n = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face(ex.Current()) if hasattr(TopoDS, "Face") else TopoDS.Face_s(ex.Current())
        loc = TopLoc_Location()
        t = BRep_Tool.Triangulation_s(f, loc)
        if t is not None:
            tr = loc.Transformation()
            for i in range(1, t.NbNodes() + 1):
                p = t.Node(i).Transformed(tr)
                V.append((p.X(), p.Y(), p.Z()))
            for i in range(1, t.NbTriangles() + 1):
                a, b, c = t.Triangle(i).Get()
                F.append((a, b, c) if f.Orientation() != TopAbs_REVERSED else (a, c, b))
                F[-1] = tuple(x - 1 + n for x in F[-1])
            n = len(V)
        ex.Next()
    return np.asarray(V, float).reshape(-1, 3), np.asarray(F, int).reshape(-1, 3)


def read(path):
    """[(name, vertices, triangles)] of every part the file places, each placement its own."""
    from loadpath.stepparts import parts_in
    out = []
    for p in parts_in(path):
        for s in (p.shape, *p.others):
            V, F = _mesh(s)
            if len(F):
                out.append((p.name, V, F))
    return out


def section(V, F, axis, at):
    """The filled section of a mesh across an axis, in the other two axes in x, y, z order. The parts' models are often open
    or overlapping sheets, so the pieces' outsides are filled, never subtracted."""
    k = "xyz".index(axis)
    uv = [i for i in range(3) if i != k]
    T = V[F]
    d = T[..., k] - at
    d = np.where(d == 0, 1e-9, d)
    hit = (d.min(1) < 0) & (d.max(1) > 0)
    seg = []
    for t, e in zip(T[hit], d[hit]):
        p = []
        for i in range(3):
            j = (i + 1) % 3
            if e[i] * e[j] < 0:
                s = e[i] / (e[i] - e[j])
                p.append((t[i] + s * (t[j] - t[i]))[uv])
        if len(p) == 2 and np.linalg.norm(p[0] - p[1]) > 1e-9:
            seg.append(p)
    return _fill(seg)


def _fill(seg):
    from shapely import set_precision
    from shapely.geometry import MultiLineString
    from shapely.ops import polygonize
    if not seg:
        return Polygon()
    lines = set_precision(MultiLineString([[tuple(a), tuple(b)] for a, b in seg]), 1e-4)
    return unary_union([Polygon(p.exterior) for p in polygonize(unary_union(lines))])


# ------------------------------------------------------------------ shapes, small
def _r(v, n=3):
    return [round(float(x), n) + 0.0 for x in v]


def pack(poly, tol=0.01):
    """A polygon as [u0, v0, u1, v1, r] when a rounded rectangle is within `tol` everywhere, else as its points."""
    a, b, c, d = poly.bounds
    best = None
    for r in np.arange(0.0, min(c - a, d - b) / 2 + 0.011, 0.01):
        r = min(r, min(c - a, d - b) / 2)
        q = rounded(a, b, c, d, r)
        off = q.hausdorff_distance(poly)
        if best is None or off < best[0] - 1e-9:
            best = (off, r)
    if best[0] <= tol * 2.5:
        return _r([a, b, c, d]) + [round(float(best[1]), 2)]
    q = poly.simplify(tol)
    return [_r(p) for p in list(q.exterior.coords)[:-1]]


def rounded(a, b, c, d, r):
    if r <= 1e-6:
        return box(a, b, c, d)
    m = min(c - a, d - b) / 2
    r = min(r, m)
    core = box(a + r, b + r, c - r, d - r) if min(c - a, d - b) / 2 - r > 1e-6 else None
    if core is None:
        from shapely.geometry import LineString
        core = LineString([(a + r, b + r), (c - r, d - r)])
    return core.buffer(r, quad_segs=24)


def _polys(g):
    if g.is_empty:
        return []
    return [p for p in (g.geoms if isinstance(g, MultiPolygon) or g.geom_type == "GeometryCollection" else [g])
            if p.geom_type == "Polygon" and p.area > 0.02]


def slabs(V, F, axis, board, front):
    """[[axis, from, to, polygon], ...]: the part above its board as slices whose section stays the same, then its legs as a box. `board`:
    (outline, the z's its laminate is between, whether the part is on top); `front`: the end its mouth is at."""
    outline, t0, t1, top = board
    k = "xyz".index(axis)
    lo, hi = V[:, k].min(), V[:, k].max()
    n = max(int(np.ceil((hi - lo) / STEP)), 1)
    cuts = np.linspace(lo, hi, n + 1)
    if front > 0.5 * (lo + hi):
        cuts = cuts[::-1]
    out, legs = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        s = unary_union([section(V, F, axis, a + (b - a) * w) for w in (0.02, 0.5, 0.98)])
        if k != 2 and not s.is_empty:
            a0, b0, a1, b1 = outline.bounds if k == 1 else (outline.bounds[1], 0, outline.bounds[3], 0)
            e0, e1 = (outline.bounds[1], outline.bounds[3]) if k == 1 else (outline.bounds[0], outline.bounds[2])
            if min(a, b) >= e0 - 1e-6 and max(a, b) <= e1 + 1e-6:
                under = box(a0, -99, a1, t1 - 0.01) if top else box(a0, t0 + 0.01, a1, 99)
                legs += [(min(a, b), max(a, b), *p.bounds) for p in _polys(s.intersection(under))]
                s = s.difference(under)
        if s.is_empty or s.area < 0.02:
            continue
        s = s.convex_hull
        if out and abs(out[-1][1] - a) < 1e-9 and s.hausdorff_distance(out[-1][3]) < SAME:
            out[-1][1] = b                       # the first of a run, the one nearest the mouth, is what the rest are held to
            out[-1][2] = out[-1][2].union(s).convex_hull if s.difference(out[-1][2].buffer(0.02)).area > 0.01 else out[-1][2]
        else:
            out.append([a, b, s, s])
    rows, seen, known = [], [], ([], [])
    for a, b, s, _ in out:                        # a shell seen again behind a tab is the same shell, and what is level with it is level
        q = next((q for g, q in seen if g.hausdorff_distance(s) < 0.06), None)
        if q is None:
            q = _level(pack(s, 0.02), known)
            seen.append((s, q))
        rows.append([axis, *_r(sorted([a, b])), q])
    for g in _runs(legs):
        rows.append(["z", *_r(sorted([g[3], g[5]])), _r([g[2], g[0], g[4], g[1]]) + [0.0]] if k == 1 else
                    ["z", *_r(sorted([g[3], g[5]])), _r([g[0], g[2], g[1], g[4]]) + [0.0]])
    return rows


def _level(q, known):
    """A section with its flats moved (0.04 mm at most) onto those already seen, so slabs meet in one plane and not a step no one drew."""
    def snap(v, i):
        w = next((x for x in known[i] if abs(x - v) < 0.04), None)
        if w is None:
            known[i].append(v)
        return v if w is None else w
    if not isinstance(q[0], list):
        return [snap(q[0], 0), snap(q[1], 1), snap(q[2], 0), snap(q[3], 1), q[4]]
    return [[snap(u, 0), snap(v, 1)] for u, v in q]


def _runs(legs):
    """Pieces of legs that touch along the axis and across it, as one box each: [from, to, u0, z0, u1, z1]."""
    out = []
    for q in legs:
        q = list(q)
        for g in out:
            if q[0] <= g[1] + 1e-6 and q[1] >= g[0] - 1e-6 and q[2] <= g[4] + 1e-6 and q[4] >= g[2] - 1e-6:
                g[0], g[1], g[2], g[3], g[4], g[5] = (min(g[0], q[0]), max(g[1], q[1]), min(g[2], q[2]), min(g[3], q[3]),
                                                      max(g[4], q[4]), max(g[5], q[5]))
                break
        else:
            out.append(q)
    return out if len(out) < 2 or len(out) == len(legs) else _runs(out)


# ------------------------------------------------------------------ one board
def measure(spec, path):
    parts = read(path)
    flat = [(i, np.ptp(V[:, 0]) * np.ptp(V[:, 1])) for i, (_, V, _) in enumerate(parts) if 0.6 < np.ptp(V[:, 2]) < 2.1]
    ib = max(flat, key=lambda q: q[1])[0]
    Vb, Fb = parts[ib][1:]
    z0, z1 = Vb[:, 2].min(), Vb[:, 2].max()
    # (sections through the board keep its holes: rings are nested, so the outside is the largest and the rest are holes)
    rings = _rings(Vb, Fb, 0.5 * (z0 + z1))
    outer = max(rings, key=lambda p: p.area)
    a, b, c, d = outer.bounds
    o = np.array([0.5 * (a + c), 0.5 * (b + d), z0])
    shift = lambda g: affinity.translate(g, -o[0], -o[1])
    outline = shift(outer)
    holes, pins, cut, filled = [], [], [], []
    plain = outline.buffer(3.0, join_style="round", quad_segs=64).buffer(-3.0, quad_segs=64).simplify(0.002)
    for p in _polys(plain.difference(outline)):                             # half holes along an edge: whole ones that the edge cuts
        q = np.array(p.exterior.coords)[:-1]
        q = q[[outline.exterior.distance(Point(w)) < 0.01 and outline.convex_hull.exterior.distance(Point(w)) > 0.05 for w in q]]
        if len(q) >= 4:
            (cx, cy, k), *_ = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q ** 2).sum(1), rcond=None)
            dia = 2 * np.sqrt(max(k + cx * cx + cy * cy, 0.0))
            if 0.8 <= dia <= 1.6 and np.ptp(np.hypot(q[:, 0] - cx, q[:, 1] - cy)) < 0.05:
                pins.append([cx, cy, dia])
                filled.append(p.convex_hull.buffer(0.01, join_style="mitre"))
    if filled:                                                              # any other notch in the edge is the board's own
        outline = unary_union([outline, *filled]).intersection(outline.convex_hull).buffer(0.002).buffer(-0.002).simplify(0.001)
    for p in rings:
        if p is outer or not outer.contains(p.representative_point()):
            continue
        q = shift(p)
        dia = 2 * np.sqrt(q.area / np.pi)
        cx, cy = q.centroid.x, q.centroid.y
        if q.hausdorff_distance(Point(cx, cy).buffer(dia / 2, quad_segs=32)) > 0.08:
            if q.area > 2:
                cut.append(pack(q))
        elif dia >= 0.8:
            pins.append([cx, cy, dia])
    t = float(z1 - z0)
    if spec.get("drill"):                                                   # a model with no holes in its board: the maker's own drill file has them
        pins = [[x - 0.5 * (c - a), y - 0.5 * (d - b), q] for x, y, q in excellon(os.path.join(os.path.dirname(path), spec["drill"])) if q >= 0.8]
    in_rows, left = rows(pins)
    holes = [_r(p) for p in left if p[2] >= 1.5]                            # what a screw goes through: no pin's row, and big enough
    rec = {k: spec[k] for k in ("name", "maker", "numbers", "source")}
    rec["read"] = "2026-12-31"
    rec.update({"from": "cad", "size": _r([c - a, d - b, t], 2), "outline": pack(outline), "holes": holes, "rows": in_rows})
    for k in ("says", "headed", "assumed"):
        if spec.get(k):
            rec[k] = spec[k]
    if cut:
        rec["cutouts"] = cut
    boxes, ports = [], []
    for i, (name, V, F) in enumerate(parts):
        if i == ib or any(name.startswith(x) for x in spec.get("leave", [])):
            continue
        V = V - o + next((v for k, v in spec.get("moved", {}).items() if name.startswith(k)), 0.0)
        lo, hi = V.min(0), V.max(0)
        if lo[2] > -1e-3 and hi[2] < t + 0.03 or np.prod(hi - lo) < 0.002:
            continue                                                     # copper, print, a hole's lining
        kind = next((v for k, v in spec["kinds"].items() if name.startswith(k)), None)
        if kind is None or kind == "screen":
            boxes.append(_r(np.concatenate([lo, hi]), 2) + ([kind] if kind else []))
            continue
        ports.append(_port(kind, V, F, lo, hi, t, outline))
    boxes = [b for i, b in enumerate(boxes) if len(b) > 6 or not any(                  # one inside another is said by the other
        i != j and all(b[k] >= c[k] - 0.02 and b[k + 3] <= c[k + 3] + 0.02 for k in range(3)) and (b[:6] != c[:6] or i > j)
        for j, c in enumerate(boxes))]
    seen = {}
    for p in ports:
        seen[p["kind"]] = seen.get(p["kind"], 0) + 1
        p["id"] = p["kind"] if seen[p["kind"]] == 1 else f"{p['kind']}-{seen[p['kind']]}"
    rec["parts"], rec["ports"] = boxes, [{"id": p.pop("id"), **p} for p in ports]
    if spec.get("sockets"):
        rec["sockets"] = sockets(rec, [np.concatenate([(V - o).min(0), (V - o).max(0)]) for n, V, _ in parts if n.startswith(spec["sockets"])])
    return rec


def sockets(rec, over):
    """The rows under the pin sockets sold on the board (`over`, their boxes). They and any other row a header stands in are taken out of `rows`, which are
    free holes."""
    top = max(q[5] for q in over)
    full = lambda r, by: all(any(q[0] - 0.01 <= r[0] + r[2] * i <= q[3] + 0.01 and q[1] - 0.01 <= r[1] + r[3] * i <= q[4] + 0.01 for q in by) for i in range(r[4]))
    held = [r for r in rec["rows"] if full(r, over)]
    rec["rows"] = [r for r in rec["rows"] if not full(r, [q for q in rec["parts"] if q[5] > top - 0.1])]
    return {"face": "+z", "height": round(top - rec["size"][2], 2), "rows": [r[:5] for r in held]}


def excellon(path):
    """[[x, y, diameter]] in mm out of a drill file as Altium writes one (INCH,LZ, 2:5); slots are left out."""

    dia, out, tool, x, y, slot = {}, [], None, 0.0, 0.0, False
    num = lambda s: float((s + "0000000")[:7]) * 1e-5 * 25.4 if s[0] != "-" else -float((s[1:] + "0000000")[:7]) * 1e-5 * 25.4
    text = open(path).read()
    if "INCH,LZ" not in text or "FILE_FORMAT=2:5" not in text:
        raise ValueError(f"{path}: not INCH,LZ 2:5")
    for w in text.splitlines():
        if m := re.match(r"T(\d+)F\d+S\d+C([\d.]+)", w):
            dia[m[1]] = float(m[2]) * 25.4
        elif m := re.match(r"T(\d+)$", w):
            tool = m[1]
        elif w in ("M15", "M16"):
            slot = w == "M15"
        elif m := re.match(r"(G0[01])?(?:X(-?\d+))?(?:Y(-?\d+))?$", w):
            if not (m[2] or m[3]):
                continue
            x, y = num(m[2]) if m[2] else x, num(m[3]) if m[3] else y
            if not m[1] and not slot and tool:
                out.append([x, y, dia[tool]])
    return out


def _rings(V, F, z):
    from shapely import set_precision
    from shapely.geometry import MultiLineString
    from shapely.ops import polygonize
    seg = []
    T = V[F]
    d = T[..., 2] - z
    d = np.where(d == 0, 1e-9, d)
    for t, e in zip(T, d):
        p = [(t[i] + e[i] / (e[i] - e[(i + 1) % 3]) * (t[(i + 1) % 3] - t[i]))[:2] for i in range(3) if e[i] * e[(i + 1) % 3] < 0]
        if len(p) == 2 and np.linalg.norm(p[0] - p[1]) > 1e-9:
            seg.append([tuple(p[0]), tuple(p[1])])
    faces = polygonize(unary_union(set_precision(MultiLineString(seg), 1e-4)))
    out = []
    for f in faces:
        out.append(Polygon(f.exterior))
    return out


def rows(pins):
    """Pins as rows: [x, y, dx, dy, n, d], the first pin, the step to the next, how many, the drill."""
    left, out = [np.array(p) for p in pins], []
    while left:
        best = [left[0]]
        for p in left:
            for q in left:
                s = (q - p)[:2]
                if abs(np.linalg.norm(s) - 2.54) > 0.03 or min(abs(s)) > 0.03 or s.sum() < 0 or abs(p[2] - q[2]) > 0.2:
                    continue
                run = [p]
                while True:
                    nxt = [w for w in left if np.linalg.norm(w[:2] - run[0][:2] - s * len(run)) < 0.06 and abs(w[2] - p[2]) < 0.2]
                    if not nxt:
                        break
                    run.append(nxt[0])
                if len(run) > len(best):
                    best = run
        s = (best[-1] - best[0])[:2] / max(len(best) - 1, 1)
        if len(best) < 3:
            break
        out.append(_r([*best[0][:2], *s]) + [len(best), round(float(best[0][2]), 2)])
        left = [p for p in left if not any(p is q for q in best)]
    return out, left


def _port(kind, V, F, lo, hi, t, outline):
    top = 0.5 * (lo[2] + hi[2]) > 0.5 * t
    a, b, c, d = outline.bounds
    past = {"-x": a - lo[0], "+x": hi[0] - c, "-y": b - lo[1], "+y": hi[1] - d}
    edge = max(past, key=past.get)
    if kind == "button":
        # a cap that stands out of the board's edge is pressed sideways, else down on its face
        face = edge if past[edge] > 0.3 else ("+z" if top else "-z")
    elif kind == "jst-sh" and hi[2] - lo[2] > 3.5 and min(hi[:2] - lo[:2]) < 4:
        face = "+z" if top else "-z"                                    # the upright one
    else:
        face = edge
    k, s = "xyz".index(face[1]), 1 if face[0] == "+" else -1
    end = hi[k] if s > 0 else lo[k]
    # the mouth: a button's cap just under its top, a connector's front over its first LIP mm, both as hulls
    cuts = [0.1] if kind == "button" else np.arange(0.03, LIP, 0.1)
    sec = unary_union([section(V, F, face[1], end - s * x) for x in cuts])
    if k != 2 and abs(end) < abs((a, b, c, d)["-x -y +x +y".split().index(face)]):        # behind the edge: the board is not its mouth
        sec = sec.difference(box(-999, -99, 999, t) if top else box(-999, 0, 999, 99))
    sec = sec.convex_hull
    u0, v0, u1, v1 = sec.bounds
    cen = [0.5 * (u0 + u1), 0.5 * (v0 + v1)]
    at = list(cen)
    at.insert(k, end)
    return {"kind": kind, "face": face, "at": _r(at), "mouth": pack(affinity.translate(sec, -cen[0], -cen[1]), 0.012),
            "body": slabs(V, F, face[1], (outline, 0.0, t, top), end)}


def from_kicad(spec, path):
    """A record out of the maker's own board file. A board file has places and no shapes: what stands how high comes from the length x width x
    height its footprints' names end in, and what they do not say is listed in `assumed`."""
    from loadpath.kicad import parse_sexpr, read_board
    b = read_board(path)
    t = b["thickness"]
    byref = {p["ref"]: p for p in b["parts"]}
    out = Polygon(b["outline"])
    rec = {k: spec[k] for k in ("name", "maker", "numbers", "source")}
    pins = [[*q["at"], 1.0] for r in ("J1", "J2") for q in byref[r]["pads"]]
    rec.update({"read": "2026-12-31", "from": "cad", "size": _r([*b["size"][:2], t], 2), "outline": pack(out, 0.02), "holes": [],
                "rows": rows(_apart(pins))[0]})
    # the shell as the maker's silk draws it: its width, its back and its front
    usb = byref[spec["usb"]]
    fp = next(f for f in parse_sexpr(open(path, encoding="utf-8").read())[1:] if isinstance(f, list) and f[0] == "footprint" and
              ["property", "Reference", spec["usb"]] == f[[i for i, x in enumerate(f) if isinstance(x, list) and x[:2] == ["property", "Reference"]][0]][:3])
    P = np.array([[float(v) for v in w[1:3]] for g in fp if isinstance(g, list) and g[0] == "fp_line" and ["layer", "F.SilkS"] in g
                  for w in g if isinstance(w, list) and w[0] in ("start", "end")])
    a = np.radians(usb["angle"])
    xu, yu = P[:, 0], -P[:, 1]
    Q = np.column_stack([np.cos(a) * xu - np.sin(a) * yu, np.sin(a) * xu + np.cos(a) * yu]) + usb["at"]
    lo, hi = Q.min(0), Q.max(0)
    size = np.array(b["size"][:2]) / 2
    past = {"-x": -size[0] - lo[0], "+x": hi[0] - size[0], "-y": -size[1] - lo[1], "+y": hi[1] - size[1]}
    face = max(past, key=past.get)
    k, s = "xy".index(face[1]), 1 if face[0] == "+" else -1
    w, h = float((hi - lo)[1 - k]), 3.2
    at = [0.0, 0.0, t + h / 2]
    at[k], at[1 - k] = float(hi[k] if s > 0 else lo[k]), float(0.5 * (lo + hi)[1 - k])
    mouth = _r([-w / 2, -h / 2, w / 2, h / 2]) + [round(h / 2, 2)]
    ports = [{"id": "usb-c", "kind": "usb-c", "face": face, "at": _r(at), "mouth": mouth,
              "body": [[face[1], *_r([lo[k], hi[k]]), _r([at[1 - k] - w / 2, t, at[1 - k] + w / 2, t + h]) + [round(h / 2, 2)]]]}]
    for i, r in enumerate(spec["buttons"]):
        p = byref[r]
        c = Polygon(p["plan"]).centroid
        d = np.ptp(np.array(p["plan"]), axis=0)
        u, v = (1.3, 0.8) if d[0] > d[1] else (0.8, 1.3)
        ports.append({"id": "button" + (f"-{i + 1}" if i else ""), "kind": "button", "face": "+z", "at": _r([c.x, c.y, t + p["height"]]),
                      "mouth": _r([-u, -v, u, v, 0]), "body": [["z", t, round(t + p["height"], 3), _r([c.x - u, c.y - v, c.x + u, c.y + v, 0])]]})
    parts, unsaid = [], []
    for p in b["parts"]:
        if p["ref"] in ("J1", "J2", spec["usb"], *spec["buttons"]) or p["side"] == "bottom" or p["value"].startswith("DNP") or \
                p["footprint"].startswith("dummy"):
            continue                                       # the back holds bare pads only; DNP is not fitted
        z = p["height"]
        if p["heightFrom"] == "assumed":
            unsaid.append(p["ref"])
            z = 1.0 if not p["footprint"][:5] in ("C0201", "R0201", "L0201") else 0.33
        lo, hi = np.min(p["plan"], axis=0), np.max(p["plan"], axis=0)
        parts.append(_r([*lo, t, *hi, t + z], 2))
    rec["parts"], rec["ports"] = parts, ports
    rec["assumed"] = {
        "thickness": "KiCad's default 1.6 mm: the maker's board file gives no stackup",
        "usb-c height": "3.2 mm and full round ends, as a top-mount receptacle (GCT USB4085, USB4105: 3.2 to 3.3 mm); the maker's file gives its "
                        "width, place and overhang",
        "part heights": f"1.0 mm (0.33 mm for 0201 chips) for the {len(unsaid)} parts whose footprint names say none",
        "buttons": "the switch's body as the footprint's name gives it, 2.6 x 1.6 x 0.53 mm; its cap is not drawn"}
    return rec


def _apart(pins):
    """Pads as holes: a half hole's two pads (the one on the edge, the one on the face) are one place."""
    out = []
    for p in pins:
        if not any(np.hypot(p[0] - q[0], p[1] - q[1]) < 0.3 for q in out):
            out.append(p)
    return out


# what an EAGLE package stands over the board when nothing closer is known: by how its name starts, mm, and from what
_TALL = [("0402", 0.55, "a 0402 chip"), ("0603", 0.95, "a 0603 chip"), ("0805", 1.45, "the tallest 0805 chip"), ("LED-0603", 0.8, "a 0603 light"), ("CHIPLED_0805", 0.8, "an 0805 light"),
         ("CHIP-LED0805", 0.8, "an 0805 light"), ("SOT23", 1.45, "JEDEC MO-178"), ("SOT-23", 1.12, "JEDEC TO-236"), ("SOD-323", 1.1, "SOD-323"), ("QFN", 1.0, "JEDEC MO-220"),
         ("VQFN", 1.0, "JEDEC MO-220"), ("MLF", 1.0, "JEDEC MO-220"), ("WSON", 0.8, "a WSON-8"), ("RP2350A", 0.9, "JEDEC MO-220"), ("CRYSTAL-SMD-2X2.5", 0.7, "a 2.5 x 2.0 mm crystal"),
         ("WS2812-2020", 0.9, "a 2.0 x 2.0 mm light"), ("1008", 1.2, "a 2520 inductor"), ("APS6404", 0.6, "a USON-8"), ("SSOP28", 2.0, "JEDEC MO-150"), ("LINEAR_SOT223", 1.8, "JEDEC TO-261"),
         ("SOT223", 1.8, "JEDEC TO-261"), ("TAN-A", 1.8, "EIA 3216-18"), ("CAY16", 0.6, "a 1.6 x 3.2 mm resistor array"), ("DO220", 1.0, "DO-220AA"), ("RESONATOR", 1.0, "a 3.2 x 1.3 mm resonator"),
         ("SMB", 2.45, "JEDEC DO-214AA"), ("MINIMELF", 1.5, "a MiniMELF"), ("MSOP08", 1.1, "JEDEC MO-187"), ("L1812", 0.9, "a 1812 fuse")]
_BARE = ("1X", "FIDUCI", "FD-", "TP-", "PAD.", "SJ", "SMT-JUMPER", "USB-SOLDER-PADS", "FRAME", "CREATIVE", "ORDERING", "MICRO-FID")         # print, bare copper and holes for a header


def _spun(port, n, at, dz):
    """A port turned n quarter turns about its front's middle and set down at `at`, dz higher."""
    import copy
    from loadpath.devboards import _section
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][n % 4]
    x0, y0, z0 = port["at"]
    go = lambda x, y: (c * (x - x0) - s * (y - y0) + at[0], s * (x - x0) + c * (y - y0) + at[1])
    way = ["+x", "+y", "-x", "-y"]
    out = copy.deepcopy(port)
    out["face"] = port["face"] if "z" in port["face"] else way[(way.index(port["face"]) + n) % 4]
    out["at"] = _r([*at, z0 + dz])
    # the mouth is in its face's own two axes, taken in x, y, z order: a half turn, or a quarter onto an axis that runs the other way, mirrors u
    if "z" not in port["face"]:
        out["mouth"] = _mirrored(port["mouth"], c if n % 2 == 0 else -s if port["face"][1] == "x" else s)
    elif n % 4:
        q = _section(port["mouth"])
        out["mouth"] = pack(Polygon(np.column_stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]])), 0.012)
    body = []
    for axis, lo, hi, sec in port["body"]:
        if axis == "z":
            q = _section(sec)
            pts = np.array([go(x, y) for x, y in q])
            body.append(["z", round(lo + dz, 3), round(hi + dz, 3), pack(Polygon(pts), 0.012)])
            continue
        q = _section(sec)                                     # (y, z) across x, (x, z) across y
        ends = [go(v, 0) if axis == "x" else go(0, v) for v in (lo, hi)]
        new = axis if n % 2 == 0 else {"x": "y", "y": "x"}[axis]
        e = sorted(p["xy".index(new)] for p in ends)
        u = np.array([go(0, v) if axis == "x" else go(v, 0) for v in q[:, 0]])[:, 1 - "xy".index(new)]
        if isinstance(sec[0], list):
            body.append([new, *_r(e), [_r(p) for p in np.column_stack([u, q[:, 1] + dz])]])
        else:
            w = np.array([go(0, v) if axis == "x" else go(v, 0) for v in (sec[0], sec[2])])[:, 1 - "xy".index(new)]
            body.append([new, *_r(e), _r([w.min(), sec[1] + dz, w.max(), sec[3] + dz]) + [sec[4]]])
    out["body"] = body
    return out


def _mirrored(q, sign):
    if sign > 0:
        return q
    if isinstance(q[0], list):
        return [[round(-u, 3) + 0.0, v] for u, v in q][::-1]
    return _r([-q[2], q[1], -q[0], q[3]]) + [q[4]]


def from_eagle(spec, path):
    """A record out of an EAGLE board file: outline, holes, pins and each part's place and plan. It has no shapes and no heights: a connector or a
    button is the same one measured on a STEP file (`ports`: {element: (record, port, which way, where in the package its front is)}), and what stands
    how high is `_TALL` or the spec's own `tall`; all of it is listed in `assumed`."""
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot().find(".//board")
    known = json.load(open(DATA))["boards"]
    packs = {(l.get("name"), q.get("name")): q for l in root.iter("library") for q in l.iter("package")}
    edge = [(float(w.get("x1")), float(w.get("y1")), float(w.get("x2")), float(w.get("y2")), float(w.get("curve") or 0))
            for w in root.find("plain") if w.tag == "wire" and w.get("layer") == "20"]
    loop = _loop(edge)
    mid = 0.5 * (loop.min(0) + loop.max(0))
    size, t = np.ptp(loop, axis=0), spec["thickness"]
    outline = Polygon(loop - mid)
    pins, boxes, ports, over, tall = [], [], [], [], set()
    holes = [[float(h.get("x")) - mid[0], float(h.get("y")) - mid[1], float(h.get("drill"))] for h in root.find("plain").iter("hole")]
    for e in root.iter("element"):
        q, name, pk = packs[(e.get("library"), e.get("package"))], e.get("name"), e.get("package")
        rot = e.get("rot") or "R0"
        a = np.radians(float(rot.lstrip("SMR")))
        under, m = "M" in rot, np.array([-1.0 if "M" in rot else 1.0, 1.0])
        at = np.array([float(e.get("x")), float(e.get("y"))]) - mid
        go = lambda p: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ (np.array(p, float) * m) + at
        if not any(pk.startswith(k) for k in spec.get("no pins", [])) and name not in spec["ports"]:
            pins += [[*go((float(w.get("x")), float(w.get("y")))), float(w.get("drill"))] for w in q if w.tag in ("pad", "hole")]
        if name in spec["ports"]:
            rid, pid, out, front = spec["ports"][name]
            f = go(front)
            if rid == "button":                                 # pid: [cap's radius, how high], and what it sits on is the package's own plan
                P = np.array([go(p) for p in _plan(q)])
                lo, hi, (cap, high) = P.min(0), P.max(0), pid
                ports.append({"kind": "button", "face": "+z", "at": _r([*f, t + high]), "mouth": [-cap, -cap, cap, cap, cap],
                              "body": [["z", round(t + 0.7 * high, 3), round(t + high, 3), _r([*(f - cap), *(f + cap)]) + [cap]], ["z", t, round(t + 0.7 * high, 3), _r([*lo, *hi]) + [0.0]]]})
                continue
            if rid == "box":                                    # pid: [kind, how high]: the package's plan stood up, where no model of it is at hand
                P = np.array([go(p) for p in _plan(q)])
                lo, hi, (kind, high) = P.min(0), P.max(0), pid
                d = go(np.array(front) + out) - f
                k = int(np.argmax(abs(d)))
                w = hi[1 - k] - lo[1 - k]
                f[1 - k] = 0.5 * (lo + hi)[1 - k]
                ports.append({"kind": kind, "face": ("+" if d[k] > 0 else "-") + "xy"[k], "at": _r([*f, t + high / 2]), "mouth": _r([-w / 2, -high / 2, w / 2, high / 2]) + [0.0],
                              "body": [["xy"[k], *_r([lo[k], hi[k]]), _r([lo[1 - k], t, hi[1 - k], t + high]) + [0.0]]]})
                continue
            r = _model(os.path.join(os.path.dirname(path), rid), *pid) if rid.endswith(".step") else known[rid]
            src = r["ports"][0] if rid.endswith(".step") else next(p for p in r["ports"] if p["id"] == pid)
            if "z" in src["face"]:
                ports.append(_spun(src, int(round(np.degrees(a) / 90)) + out, f, t - r["size"][2]))
            else:
                d = go(np.array(front) + out) - f
                face = ("+" if d[np.argmax(abs(d))] > 0 else "-") + "xy"[int(np.argmax(abs(d)))]
                way = ["+x", "+y", "-x", "-y"]
                ports.append(_spun(src, (way.index(face) - way.index(src["face"])) % 4, f, t - r["size"][2]))
            continue
        h = next((v for k, v in spec.get("tall", {}).items() if k in (name, pk)), None)
        P = _plan(q)
        if P is None or e.get("value") == "DNP" or pk in spec.get("bare", ()) or h is None and pk.startswith(_BARE):
            continue
        h = h or next(((v, w) for k, v, w in _TALL if re.sub(r"^[RCTN/]+(?=0[468]0)", "", pk).startswith(k)), None)
        if h is None:
            raise ValueError(f"{spec['id']}: nothing says how high {name} ({pk}) stands")
        tall.add(f"{h[1]} {h[0]}")
        (x0, y0), (x1, y1) = P.min(0), P.max(0)
        c = np.array([go(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
        lo, hi = c.min(0), c.max(0)
        if abs(np.sin(2 * a)) > 0.1:                            # stood at a slant: a box of it along the board is larger, said in `assumed`
            tall.add("parts set at an angle are the box round them")
        boxes.append(_r([*lo, -h[0], *hi, 0.0] if under else [*lo, t, *hi, t + h[0]], 2))
        if name in spec.get("sockets", ()):
            over.append(boxes[-1])
    half = size / 2
    inner = [p for p in _apart(pins) if p[2] >= 0.8 and abs(p[0]) < half[0] + 0.05 and abs(p[1]) < half[1] + 0.05]
    in_rows, left = rows(inner)
    rec = {k: spec[k] for k in ("name", "maker", "numbers", "source")}
    rec.update({"read": "2026-12-31", "from": "cad", "size": _r([*size, t], 2), "outline": pack(outline), "holes": [_r(h) for h in holes if h[2] >= 1.5], "rows": in_rows})
    for k in ("says", "headed", "version", "fitted", "missing"):
        if spec.get(k):
            rec[k] = spec[k]
    seen = {}
    for p in ports:
        seen[p["kind"]] = seen.get(p["kind"], 0) + 1
        p["id"] = p["kind"] if seen[p["kind"]] == 1 else f"{p['kind']}-{seen[p['kind']]}"
    rec["parts"], rec["ports"] = boxes, ports
    if spec.get("sockets"):
        rec["sockets"] = sockets(rec, over)
    rec["assumed"] = {**spec.get("assumed", {}), "part heights": "an EAGLE board file has none, so each part stands as high as its package at most: " + ", ".join(sorted(tall)) + " mm"}
    return rec


def _plan(package):
    """The points of a package's drawn body, its pads' corners where none is drawn, or None."""
    body = [(float(w.get(x)), float(w.get(y))) for w in package if w.tag in ("wire", "rectangle") and w.get("layer") in ("51", "21") for x, y in (("x1", "y1"), ("x2", "y2"))]
    pads = [(float(w.get("x")) + i * float(w.get("dx")) / 2, float(w.get("y")) + j * float(w.get("dy")) / 2) for w in package.findall("smd") for i in (-1, 1) for j in (-1, 1)]
    return np.array(body or pads) if body or pads else None


def _model(path, part, kind):
    """One connector out of a STEP file of another board, as a record with that port alone."""
    parts = read(path)
    V, F = max((p[1:] for p in parts if 0.6 < np.ptp(p[1][:, 2]) < 2.1), key=lambda p: np.ptp(p[0][:, 0]) * np.ptp(p[0][:, 1]))
    o, t = np.array([*(0.5 * (V.min(0) + V.max(0)))[:2], V[:, 2].min()]), float(np.ptp(V[:, 2]))
    outline = max(_rings(V, F, V[:, 2].min() + 0.5 * t), key=lambda q: q.area)
    _, V, F = next(p for p in parts if p[0].startswith(part))
    V = V - o
    return {"size": [0, 0, t], "ports": [_port(kind, V, F, V.min(0), V.max(0), t, affinity.translate(outline, -o[0], -o[1]))]}


def _loop(edge):
    """An outline's wires, in any order and either way round, as one loop of points; a curved one is its arc."""
    left, pts = list(edge), []
    x1, y1, x2, y2, c = left.pop(0)
    chain = [(x1, y1, x2, y2, c)]
    while left:
        e = chain[-1][2:4]
        i = next((i for i, w in enumerate(left) if np.hypot(w[0] - e[0], w[1] - e[1]) < 0.01 or np.hypot(w[2] - e[0], w[3] - e[1]) < 0.01), None)
        if i is None:
            raise ValueError(f"the outline is open at {e}")
        w = left.pop(i)
        chain.append(w if np.hypot(w[0] - e[0], w[1] - e[1]) < 0.01 else (w[2], w[3], w[0], w[1], -w[4]))
    for x1, y1, x2, y2, c in chain:
        pts.append((x1, y1))
        if c:
            A, B, k = np.array([x1, y1]), np.array([x2, y2]), np.radians(c)
            M, d = 0.5 * (A + B), B - A
            C = M + np.array([-d[1], d[0]]) / (2 * np.tan(k / 2))
            for f in np.linspace(0, 1, 13)[1:-1]:
                w = f * k
                pts.append(tuple(C + np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]) @ (A - C)))
    return np.array(pts)


def _apart_from(rec, P):
    """How far each point is outside a record's boxes and slabs (0 inside), mm."""
    import shapely
    from loadpath.devboards import _section
    t = rec["size"][2]
    bodies = [["z", 0.0, t, rec["outline"]]] + [["z", q[2], q[5], [q[0], q[1], q[3], q[4], 0.0]] for q in rec["parts"]] + [
        s for p in rec["ports"] for s in p["body"]]
    best = np.full(len(P), np.inf)
    for axis, lo, hi, sec in bodies:
        k = "xyz".index(axis)
        uv = P[:, [i for i in range(3) if i != k]]
        side = np.maximum(np.maximum(lo - P[:, k], P[:, k] - hi), 0.0)
        best = np.minimum(best, np.hypot(side, shapely.distance(Polygon(_section(sec)), shapely.points(uv))))
    return best


def check(spec, path, rec):
    """The record against the maker's file, measured again on the file's own points: the worst of the outline, the holes, the pins, each
    connector's front and its section there, and how far anything of the model stands out of the record's solid."""
    from loadpath.devboards import _section
    parts = read(path)
    ib = max((i for i, (_, V, _) in enumerate(parts) if 0.6 < np.ptp(V[:, 2]) < 2.1), key=lambda i: np.prod(np.ptp(parts[i][1][:, :2], axis=0)))
    parts = [(n, V + next((v for k, v in spec.get("moved", {}).items() if n.startswith(k)), 0.0), F) for n, V, F in parts]
    Vb = parts[ib][1]
    o = np.array([*(0.5 * (Vb.min(0) + Vb.max(0)))[:2], Vb[:, 2].min()])
    rings = [affinity.translate(r, -o[0], -o[1]) for r in _rings(Vb, parts[ib][2], 0.5 * (Vb[:, 2].min() + Vb[:, 2].max()))]
    outer = max(rings, key=lambda r: r.area)
    ours = Polygon(_section(rec["outline"]))
    # a half hole is inside the outline and is a pin's: the outline is held to the points of the edge that are on no half hole
    E = np.array(outer.exterior.coords)
    pin = np.array([[x + dx * i, y + dy * i, d] for x, y, dx, dy, n, d in rec["rows"] for i in range(n)]).reshape(-1, 3)
    free = np.array([not len(pin) or np.min(np.hypot(*(pin[:, :2] - e).T) - pin[:, 2] / 2) > 0.03 for e in E])
    out = {"outline": max(ours.exterior.distance(Point(e)) for e in E[free])}
    circles = [(r.centroid.x, r.centroid.y, 2 * np.sqrt(r.area / np.pi)) for r in rings if r is not outer]
    if spec.get("drill"):
        circles = [(x + outer.bounds[0], y + outer.bounds[1], q) for x, y, q in excellon(os.path.join(os.path.dirname(path), spec["drill"]))]
    near = lambda q: min((np.hypot(q[0] - c[0], q[1] - c[1]) for c in circles), default=np.inf)
    out["holes"] = max((near(h) for h in rec["holes"]), default=0.0)
    w, h = np.array(rec["size"][:2]) / 2
    out["pins"] = max((near(q) for q in pin if abs(q[0]) < w - 0.2 and abs(q[1]) < h - 0.2), default=0.0)
    front, shape = 0.0, 0.0
    for p in rec["ports"]:
        k, s = "xyz".index(p["face"][1]), 1 if p["face"][0] == "+" else -1
        uv = [i for i in range(3) if i != k]
        q = affinity.translate(Polygon(_section(p["mouth"])), *[p["at"][i] for i in uv])
        best = None
        for n, V, F in parts:
            if not any(n.startswith(x) for x in spec["kinds"]):
                continue
            V = V - o
            d = abs((V[:, k].max() if s > 0 else V[:, k].min()) - p["at"][k])
            c = np.hypot(*(0.5 * (V.min(0) + V.max(0)) - np.array(p["at"]))[uv])
            if best is None or c + d < best[0]:
                best = (c + d, d, V, F)
        _, d, V, F = best
        front = max(front, d)
        if p["kind"].startswith(("usb", "button")):
            cut = [section(V, F, p["face"][1], p["at"][k] - s * x) for x in ([0.12] if p["kind"] == "button" else np.arange(0.08, 1.0, 0.15))]
            shape = max(shape, unary_union(cut).convex_hull.exterior.hausdorff_distance(q.exterior))
    out["front"], out["mouth"] = front, shape
    P = np.vstack([V - o for i, (n, V, _) in enumerate(parts) if i != ib and not any(n.startswith(x) for x in spec.get("leave", []))])
    P = P[(P[:, 2] < -0.05) | (P[:, 2] > rec["size"][2] + 0.05)]
    out["stands out"] = float(_apart_from(rec, P).max())
    return {k: round(float(v), 3) for k, v in out.items()}


RPI_DOC = "https://github.com/raspberrypi/documentation (CC BY-SA 4.0), commit 691dd272, documentation/asciidoc/computers/raspberry-pi/power-supplies.adoc"
# what a maker says of a board's heat and mass beside its shape: record -> {"amps" at 5.1 V of the bare board at work, "watts", "maxTemp" the board may see, C, "mass" g}
SAID = {**{k: {"amps": a} for k, a in (("pi-3b-plus", 0.5), ("pi-4b", 0.6), ("pi-5", 0.8), ("pi-zero-2-w", 0.35), ("pi-zero", 0.1), ("pi-zero-w", 0.15))},
        "nano": {"maxTemp": 80, "mass": 7, "at": "nano"}, "nano-33-ble-rev2": {"maxTemp": 85, "mass": 5, "at": "nano-33-ble-rev2"}, "nano-matter": {"maxTemp": 85, "at": "nano-matter"},
        "nano-r4": {"maxTemp": 85, "at": "nano-r4"}, "nano-esp32": {"maxTemp": 85, "at": "nano-esp32"}, "uno-r3": {"maxTemp": 85, "mass": 25, "at": "uno-rev3"},
        "uno-r4-minima": {"maxTemp": 85, "watts": 0.17, "how": "33.39 mA typical at 5 V over USB-C, running blink", "at": "uno-r4-minima"}, "uno-r4-wifi": {"maxTemp": 85, "at": "uno-r4-wifi"}}


def said(id_, rec):
    """A record with what its maker says of its heat and mass."""
    q = SAID.get(id_)
    if not q:
        return rec
    if "amps" in q:
        rec["watts"] = [round(q["amps"] * 5.1, 2), f"typical bare-board active current {1000 * q['amps']:.0f} mA at 5.1 V, {RPI_DOC}"]
        return rec
    page = ARD.format(q["at"] + "/")
    if "watts" in q:
        rec["watts"] = [q["watts"], f"{q['how']}, {page}datasheet/en-datasheet.md"]
    if "maxTemp" in q:
        rec["maxTemp"] = [q["maxTemp"], f"the board's own operating limit, {page}datasheet"]
    if "mass" in q:
        rec["mass"] = [q["mass"], f"{page}tech-specs.yml"]
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", required=True)
    ap.add_argument("--only")
    ap.add_argument("--check", action="store_true", help="measure each file again and print how far its record is from it, mm")
    ap.add_argument("--out", default=DATA)
    a = ap.parse_args(argv)
    data = json.load(open(a.out)) if os.path.exists(a.out) else {"boards": {}}
    for spec in BOARDS + KICAD + EAGLE:
        if a.only and spec["id"] != a.only:
            continue
        if a.check:
            if spec in BOARDS:
                print(f"{spec['id']:30}", check(spec, os.path.join(a.steps, spec["file"]), data["boards"][spec["id"]]), flush=True)
            continue
        rec = (from_kicad if spec in KICAD else from_eagle if spec in EAGLE else measure)(spec, os.path.join(a.steps, spec["file"]))
        old = data["boards"].get(spec["id"], {})
        rec = said(spec["id"], rec)
        data["boards"][spec["id"]] = {**rec, **{k: old[k] for k in old if k not in rec}}
        print(spec["id"], rec["size"], "holes", len(rec["holes"]), "rows", [(r[4]) for r in rec["rows"]], "parts", len(rec["parts"]),
              [(p["id"], p["face"], p["at"], p["mouth"] if len(p["mouth"]) == 5 else f"{len(p['mouth'])} points", len(p["body"]))
               for p in rec["ports"]])
        dump(data, a.out)


def dump(data, path):
    """One line a list of numbers, so a change to one figure is one line of the diff."""

    s = json.dumps(data, indent=1, ensure_ascii=False)
    s = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", s)
    s = re.sub(r"\[\n\s+(\[[^\[\]]*\](?:,\s+\[[^\[\]]*\])*)\n\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", s)
    with open(path, "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    sys.exit(main())
