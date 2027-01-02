"""Standard parts by name: `find(line)` turns a line of a parts list into a Part with an accurate solid.

A housing is only as good as the shapes it is drawn round. A USB-C socket drawn as a box gives a square port, a cell read a
millimetre short does not go in. So each part here has its true section where it shows (a socket's rounded slot, a round cap, a
racetrack cone), and every figure says where it is from: `data/parts.json` holds what was read in makers' sheets, with document,
address and date; a size read from a part's own code says so; anything else is "assumed" with its reason, or is asked for in `missing`.

    find(SimpleNamespace(n=1, name="LiPo 503035 500 mAh", text="", refs=[], mpn="", maker="", size=None, mass=None, file=None))

What it knows: pouch cells by size code or by sheet, coin and round cells by code, 18650 holders, USB-C sockets, tactile, slide and key
switches, EC11 encoders, coin vibration motors, a micro servo, small speakers, axial fans, display panels bare and on their boards, charger, amplifier,
microphone and sensor boards by number, small snap-action switches, magnets. A name that does not settle the part ("3.7V battery", "small speaker")
comes back with nothing to place and the question to ask; a line about something else is None. So is a line with its own CAD (`file`).

**Pouch cells.** 503035 is 5.0 x 30 x 35 mm: thickness in tenths, width, length, for the bare cell (EEMB). It does not always hold, so:
a cell of 10 mm and more is written in whole mm (LP103450 is 10 mm thick, not 1.0) and so are PowerStream's 0850100 and 061216, while
Motoma's LIP094648 is 0.9 mm: a code that starts under 20 is read by the capacity on the line, or asked about. A length of 100 mm
takes three digits (LPHD5026053 is 5.0 x 26 x 53). Some makers put the length before the width (PowerStream's PGEB504020 is 20 wide),
and a code may just be off (GM402535 is 4.5 mm). A pack is longer than its cell by the board on its end: 36 for 35 mm on LiPol's LP503035.

**Coin and round cells.** CR2032 is 20 x 3.2 mm, but the code's diameter is cut to whole mm: 24 stands for 24.5 mm, 12 for 12.5, 11 for
11.6. Rechargeable LIR coins do not follow their code's height (LIR2477 is 8.4 mm), so only the sizes in a sheet are known.

**Parts on a board.** An OLED module, a charger, a camera: `_board` draws the laminate with its corners, ears and holes from the maker's print, the
glass or the socket at its own place, and what else stands on it as blocks. The glass is one figure and what lights up inside it another (the mouth
is what lights up). Most makers' prints give no thickness, so 1.6 mm is assumed and says so. A board sold under many names (the 0.96 inch
OLED with four pins, the TP4056 charger) is drawn as one seller's sheet has it, every figure assumed, with the question that settles it;
a bare "0.96 inch OLED" or "0.91 inch OLED" may be the panel alone, so it stays a question, and the question lists the sizes that were read for
that name. Where a seller gives an outside and no drawing (an L298N board), a block of that size stands on a board without holes, and the holes are asked for.

**What may be held.** A module's glass must not carry its board, so `Part.zones` marks it, a bare panel's window and the flat cable that leaves it. A speaker is
held by its rim; the line between rim and cone is the opening its maker asks for in front of it (25.1 mm for a 28 mm speaker), and the room its cone needs is kept clear.

**Fans.** The name cuts the depth: fans of 40 x 10 mm are 10.6 mm (Same Sky) and 11 mm (Noctua), so one known by its size alone is drawn as the deepest read.

**Keys, knobs and slides.** A key switch's mouth is its stem and an encoder's its shaft: their caps are parts of their own. A slide switch's
knob is drawn over the whole of its travel, 3.5 mm long for a 1.5 mm knob that moves 2, so that what is cut for it lets it move.

**USB-C.** The standard's figure 3-1 gives the opening: 8.34 x 2.56 mm, ends at full radius, and allows a flat of 0.7 mm at each end.
Shells are drawn here with that flat, the widest section allowed. Two CAD models of real sockets measure 0.66 to 0.71 mm there.

Frames: a cell or panel lies flat, thickness along z, length along x. A socket's mouth faces -y at y = 0 and its shell stands on z = 0,
the board's top. A switch, an encoder or a holder stands on z = 0 and is worked at +z; a speaker's cone and a panel's glass face +z. A part on its own
board has the board's underside at z = 0, its glass up at +z, its socket out at -y. mm and kg.

Checked against the CAD of four open products (tests/test_partlib.py has the table): two USB-C shells within 0.01 and 0.03 mm of outline,
where a fully round-ended slot is 0.14 and 0.16 off and a rectangle 0.5; Omron's and E-Switch's switches within 0.05 mm of size; the Omi
pendant's 1654 cell 0.25 mm thicker than its code. On 2026-12-31 the figures of 15 sheets were looked up again on the drawings themselves
and not in their text: all 95 looked at were right, and four things had been left out (the DX07S024JAA's legs, the UJ20's contacts past its
shell, the TL3315's cut corners, and the CDM-20008's rim, which is given and was called assumed). The speakers, motors, displays and most cells have no CAD to check against, and nothing
here has been checked on a part in the hand.
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .partrecord import Figure, Mate, Mouth, Part, Zone

__all__ = ["find", "known", "circle", "slot", "rounded", "outline_gap"]

CHORD = 0.005                 # mm an outline's flats may stand off its arcs
STEEL = 7.9                   # g/cm3: what a part with no published mass weighs at most
POUCH_DENSITY = 2.0           # g/cm3 of outer size
POUCH_WHY = ("2.0 g/cm3 of its outer size; eleven weights read in the LiPol, EEMB, Dubilier and PowerStream sheets of data/parts.json give 1.5 "
             "to 2.3, and 2.9 for a small pack with heavy leads")
PCM_LENGTH = 1.0              # mm
DENSEST = 0.23                # mAh/mm3: twice the densest pouch cell read (0.116, LiPol LPHD5026053), so a reading above it is wrong

_CELLISH = re.compile(r"\bLI[\s-]?PO\b|\bLIPOLY\b|LI[\s-]?ION|LITHIUM|POLYMER|\bPOUCH\b|BATTER|\bCELL\b|\bM?AH\b|\d\s*MAH\b|\b3\.7\s*V", re.I)
_NOT_CELL = re.compile(r"HOLDER|CHARGER|\bCLIP|SOCKET|RETAINER|\bDOOR\b|\bCOVER\b|ADAPT[EO]R|SPRING|\bCONTACTS?\b|\bTAPE\b|\bSTRAP|\bSTICKER", re.I)
_NOT_CELL_BARE = re.compile(r"CONNECTOR|CABLE|\bWIRE|MANAGE|PROTECT|GAUGE|MONITOR|BOARD|MODULE|\bPCB|\bIC\b|SWITCH|SENSOR|TERMINAL|\bBOX\b|\bCASE\b", re.I)
_PACK = re.compile(r"\bPCM\b|PROTECT|\bJST\b|CONNECTOR|\bLEADS?\b|\bWIRES?\b|\bPACK\b", re.I)
_SIZE3 = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:MM)?\s*[X×*]\s*(\d+(?:\.\d+)?)\s*(?:MM)?\s*[X×*]\s*(\d+(?:\.\d+)?)(?![\d.])", re.I)
_SIZE2 = re.compile(r"(?<![\d.X×*])[ØD]?\s*(\d+(?:\.\d+)?)\s*(?:MM)?\s*[X×*]\s*[HT]?(\d+(?:\.\d+)?)(?![\d.])(?!\s*(?:MM)?\s*[X×*]\s*\d)", re.I)


# what the list's reader found the line's own noun to be (bom.Line.kind), where that is nothing kept here: a "gasket for the speaker" is no speaker
NOT_HERE = frozenset({"filter", "foot", "mechanism", "optic", "tag", "pogo", "antenna", "adapter", "knob", "jack", "camera"})


# ------------------------------------------------------------------ the data
@lru_cache(maxsize=1)
def _data() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "data", "parts.json")) as f:
        return json.load(f)


def _ref(src, at=None) -> str:
    s = _data()["sources"][src]
    return f"{s['doc']}{', ' + at if at else ''}; {s['url']} (read {s.get('read', _data()['read'])})"


def _pattern(name, tail=None):
    """A part number as people type it: any hyphen may be a space or gone."""
    body = r"[\s_-]*".join(re.escape(w) for w in re.split(r"[-_\s]+", name))
    return re.compile(rf"(?<![A-Z0-9]){body}(?:{tail})?(?![A-Z0-9])(?!-[A-Z0-9])", re.I)


@lru_cache(maxsize=1)
def _index() -> list:
    """[(pattern, name, entry)], longest names first, so B3U-1000P-B is not read as B3U-1000P. A socket's own number goes before the name of what plugs into it."""
    rows = [(_pattern(n, e.get("tail")), n, e) for e in _data()["parts"] for n in e["names"]]
    return sorted(rows, key=lambda r: (r[2]["kind"] != "socket", -len(r[1])))


def known() -> list:
    """Every part number and size with a sheet behind it: [(name, kind, maker)]."""
    return [(n, e["kind"], e.get("maker", "")) for e in _data()["parts"] for n in e["names"]]


# ------------------------------------------------------------------ outlines
def _quarter(r) -> int:
    """Segments in a quarter turn of radius r with no flat more than CHORD off the arc."""
    return max(2, math.ceil(math.pi / 4 / math.acos(1 - min(CHORD / r, 0.5)))) if r > 0 else 1


def rounded(w, h, r) -> list:
    """A w x h rectangle with corners of radius r, as a closed loop of [u, v] about its middle."""
    r = min(r, w / 2, h / 2)
    if r <= 0:
        return [[w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2]]
    a = np.linspace(0, math.pi / 2, _quarter(r) + 1)
    q = [[sx * (w / 2 - r) + r * math.cos(t + k * math.pi / 2), sy * (h / 2 - r) + r * math.sin(t + k * math.pi / 2)]
         for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))) for t in a]
    out = [p for i, p in enumerate(q) if math.dist(p, q[i - 1]) > 1e-9]
    return [[round(u, 6), round(v, 6)] for u, v in out]


def slot(w, h) -> list:
    """A round-ended slot."""
    return rounded(w, h, min(w, h) / 2)


def circle(d) -> list:
    return rounded(d, d, d / 2)


def _cut_corners(w, h, c) -> list:
    x, y = w / 2, h / 2
    return [[x, -y + c], [x, y - c], [x - c, y], [-x + c, y], [-x, y - c], [-x, -y + c], [-x + c, -y], [x - c, -y]]


def outline_gap(a, b) -> float:
    """The farthest any point of either loop is from the other loop, mm."""
    from shapely.geometry import LinearRing, Point
    ra, rb = LinearRing(a), LinearRing(b)
    dense = lambda r: [r.interpolate(t, normalized=True) for t in np.linspace(0, 1, 800, endpoint=False)] + [Point(p) for p in r.coords]
    return float(max(max(rb.distance(p) for p in dense(ra)), max(ra.distance(p) for p in dense(rb))))


# ------------------------------------------------------------------ solids
def _up(loop, z0, z1, at=(0.0, 0.0)):
    """`loop` in x, y stood up from z0 to z1."""
    import manifold3d as m3d
    return m3d.Manifold.extrude(m3d.CrossSection([np.asarray(loop, float) + at]), z1 - z0).translate((0, 0, z0))


def _back(loop, y0, y1, z):
    """`loop` in x, z, run back along +y from y0 to y1, its middle at height z."""
    import manifold3d as m3d
    turned = [[u, -v] for u, v in loop][::-1]
    return m3d.Manifold.extrude(m3d.CrossSection([np.asarray(turned, float)]), y1 - y0).rotate((-90, 0, 0)).translate((0, y0, z))


def _box(x0, x1, y0, y1, z0, z1):
    import manifold3d as m3d
    return m3d.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def _all(solids):
    import manifold3d as m3d
    return m3d.Manifold.batch_boolean(solids, m3d.OpType.Add)


def _mesh(solid):
    import trimesh
    k = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(k.vert_properties[:, :3], float), np.asarray(k.tri_verts), process=False)


# the standard's own figures for the inside of the socket (figure 3-1)
USB_C = {"opening": (8.34, 2.56), "flat": 0.7, "tongue": (6.69, 0.7), "floor": 6.2, "tongueLength": 4.45}


def _usb_c(width, height, depth, tabs=None, legs=None, pins=None, lift=0.0):
    """(solid, outside of the shell at its mouth). lift: how far the shell stands off the board."""
    ow, oh = USB_C["opening"]
    wall = min(width - ow, height - oh) / 2
    inner = (oh - USB_C["flat"]) / 2
    out, z = rounded(width, height, inner + wall), lift + height / 2
    floor = min(USB_C["floor"], depth - 0.6)
    s = _back(out, 0, depth, z) - _back(rounded(ow, oh, inner), -1, floor, z)
    s += _back(rounded(*USB_C["tongue"], 0.3), floor - USB_C["tongueLength"], floor + 0.1, z)
    if tabs:                                      # soldered down beside it
        for y, w in zip(tabs["at"], tabs["along"]):
            for x0, x1 in ((-tabs["across"] / 2, -width / 2 + 0.3), (width / 2 - 0.3, tabs["across"] / 2)):
                s += _box(x0, x1, y - w / 2, y + w / 2, 0, tabs["thick"])
                s += _box(*((x1 - 0.3, x1) if x0 < 0 else (x0, x0 + 0.3)), y - w / 2, y + w / 2, 0, z)
    if legs:                                      # down through the board
        for y0, y1 in legs["y"]:
            for x in (-legs["x"], legs["x"]):
                s += _box(x - legs["thick"] / 2, x + legs["thick"] / 2, y0, y1, -legs["below"], z)
    if pins:
        s += _box(-3.35, 3.35, depth - 0.1, depth + pins, 0, lift + 0.15)
    return s, out


def _tact(body, cap, total, legs=None, boss=None, notch=None):
    """A top-press switch on z = 0. body: [across the legs' ends, along, height]; notch: what is cut from each corner, [across, along]."""
    w, h, b = body
    s = _box(-w / 2, w / 2, -h / 2, h / 2, 0, b)
    if notch:
        a, c = w / 2 - notch[0], h / 2 - notch[1]
        s -= _all([_box(*sorted((q * a, q * w)), *sorted((r * c, r * h)), -1, b + 1) for q in (-1, 1) for r in (-1, 1)])
    if total > b:
        s += _up(circle(cap), b - 0.1, total)
    if boss:
        s += _up(circle(boss[0]), -boss[1], 0.1)
    if legs:
        t, half = legs.get("thick", 0.2), legs["across"] / 2
        ys = (0.0,) if legs["count"] == 2 else (-legs["pitch"] / 2, legs["pitch"] / 2)
        for y in ys:
            s += _box(-half, half, y - legs["along"] / 2, y + legs["along"] / 2, 0, t)
            if legs.get("down"):                  # through-hole legs, kinked out to `across`
                for q in (-1, 1):
                    a, c = sorted((q * half, q * (w / 2 - 0.2)))
                    s += _box(a, c, y - legs["along"] / 2, y + legs["along"] / 2, -legs["down"], b / 2)
    return s


def _speaker(d):
    """Its front face at z = 0, the rest behind it. Returns (solid, the cone's outline)."""
    import manifold3d as m3d
    depth = d["depth"]
    front = circle(d["round"]) if "round" in d else rounded(*d["frame"], d.get("corner", 0.0))
    s = _up(front, -d.get("rim", depth), 0)
    for q in ("collar", "can"):
        if q in d:
            s += _up(circle(d[q][0]), -d[q][1], -d.get("rim", depth) + 0.1)
    if "holes" in d:
        px, py = d["holes"]["pitch"]
        hole = _up(circle(d["holes"]["d"]), -depth - 1, 1)
        s -= m3d.Manifold.compose([hole.translate((x, y, 0)) for x in (-px / 2, px / 2) for y in (-py / 2, py / 2)])
    c = d["cone"]
    cone = circle(c["round"]) if "round" in c else slot(*c["slot"]) if "slot" in c else _cut_corners(*c["size"], c["chamfer"])
    return s, cone


MICRO_B = [[2.7, -0.925], [3.45, -0.175], [3.45, 0.925], [-3.45, 0.925], [-3.45, -0.175], [-2.7, -0.925]]    # data/ports.json's shell, inside


def _sockets(d) -> list:
    """Every socket on a board's front edge, -y: [{"kind", "x", "out", "depth", "section", "up"}]; up is its middle over the board."""
    got = d.get("usb", [])
    out = []
    for q in [got] if isinstance(got, dict) else got:
        q = {"kind": "usb-c", "x": 0.0, **q}
        if q["kind"] == "usb-micro-b":
            grow = lambda v: math.copysign(abs(v) + 0.25, v)
            q.update(section=[[grow(u), grow(v) if abs(v) > 0.5 else v] for u, v in MICRO_B], up=1.175)
        elif q["kind"] == "audio-3.5":
            q.update(section=circle(q["d"]), up=q["d"] / 2)
        else:
            q.update(section=_usb_c(8.94, 3.16, q["depth"])[1], up=1.58)
        out.append(q)
    return out


def _pane(g) -> list:
    """A display's glass as a loop about its middle: a rectangle, or round with the tongue its flat cable leaves by, at -y."""
    if "round" not in g:
        return rounded(*g["size"], g.get("corner", 0.0))
    from shapely.geometry import Polygon, polygon
    (a, b), r = g["tab"], g["round"] / 2
    end = g["size"][1] - r                        # below the middle of the round part
    whole = Polygon(circle(g["round"])).union(Polygon([[-a / 2, -math.sqrt(r * r - a * a / 4)], [-b / 2, -end], [b / 2, -end], [a / 2, -math.sqrt(r * r - a * a / 4)]]))
    return [[round(u, 6), round(v, 6)] for u, v in list(polygon.orient(whole).exterior.coords)[:-1]]


def _lit(d) -> tuple:
    """(loop, middle) of what lights up on a board's display."""
    if "active_round" in d:
        return circle(d["active_round"]), d["glass"]["at"]
    a, b, x, y = d["active"]
    return rounded(a, b, d.get("active_corner", 0.0)), [x, y]


def _board(d):
    """(solid, {"laminate", "glass", "rest": mm3}, thickness) of parts on a board: its underside at z = 0, its display, lens or sockets up, a USB-C
    socket's mouth out at -y. Of what stands on it the big parts are drawn, at their own height; small ones share a block."""
    import manifold3d as m3d
    (w, h), t, r = d["board"], d["t"], d.get("corner", 0.0)
    if "disc" in d:                               # round, with a tab for its pins at -y
        s = _up(circle(w), 0, t, (0.0, (h - w) / 2)) + _up(rounded(d["disc"]["tab"], h / 2, r), 0, t, (0.0, -h / 4))
    else:
        s = _up(rounded(w, h, r), 0, t)
    for a, b, c, e, q in d.get("tabs", []):       # ears with its holes in, past its edges
        s += _up(rounded(b - a, e - c, q), 0, t, ((a + b) / 2, (c + e) / 2))
    for a, b, c, e in d.get("notches", []):       # cut from its edge
        s -= _box(a, b, c, e, -1, t + 1)
    if "ears" in d:                               # the lower holes stand on two ears past the board
        across, long = d["ears"]
        ear = _up(rounded(across, long, across / 2), 0, t)
        s += _all([ear.translate((q * (w - across) / 2, (h - long) / 2, 0)) for q in (-1, 1)])
    holes = d.get("holes", {"at": [], "d": 0})
    if holes["at"]:
        s -= _all([_up(circle(holes["d"]), -1, t + 1, at) for at in holes["at"]])
    vol, parts = {"laminate": s.volume(), "glass": 0.0}, []
    clear = _all([_up(circle(2 * holes["d"]), -50, 50, at) for at in holes["at"]]) if holes["at"] else m3d.Manifold()       # a screw's head and its washer
    if "glass" in d:
        g = d["glass"]
        glass = _up(_pane(g), t - 0.05, t + g["thick"], g["at"])
        vol["glass"] = glass.volume() * g["thick"] / (g["thick"] + 0.05)
        s += glass
    if d.get("behind"):
        x, y = w / 2 - 1, h / 2 - 1
        room = _box(-x, x, -y, y, -d["behind"], 0.05) - clear
        if "disc" in d:
            room ^= _up(circle(w - 2), -50, 50, (0.0, (h - w) / 2)) + _box(-d["disc"]["tab"] / 2 + 1, d["disc"]["tab"] / 2 - 1, -h / 2 + 1, 0, -50, 50)
        parts.append(room)
    parts += [_box(a, b, c, e, t - 0.05, t + up) for a, b, c, e, up in d.get("blocks", [])]
    parts += [_box(a, b, c, e, -down, 0.05) for a, b, c, e, down in d.get("back", [])]
    if "lens" in d:
        parts.append(_up(circle(d["lens"]["d"]), t, t + d["lens"]["to"], d["lens"]["at"]))
    for q in _sockets(d):
        if q["kind"] == "usb-c":
            shell = _usb_c(8.94, 3.16, q["depth"])[0]
        else:
            shell = _back([[u, v] for u, v in q["section"]], 0, q["depth"], q["up"])
        parts.append(shell.translate((q["x"], -h / 2 - q["out"], t)) + _box(q["x"] - 2.5, q["x"] + 2.5, -h / 2 + 0.5, -h / 2 + 3, t - 0.05, t + 0.3))
    if parts:
        s += _all(parts)
    vol["rest"] = s.volume() - vol["laminate"] - vol["glass"]
    return s, vol, t


def _keyswitch(top, flange, body, stem, below, boss):
    """A key's switch on z = 0, its board's top. flange: [across, from, thick]; body: [across, across its top]; top: where its housing ends;
    stem: [loops, up to]; below: [[loop, x, y], down]; boss: [across, along, up to] of the step the stem comes out of."""
    import manifold3d as m3d
    across, z0, thick = flange
    lower = _up(rounded(body[0], body[0], 0.8), 0, z0 + 0.05)
    rim = _up(rounded(across, across, 1.0), z0, z0 + thick)
    k = body[1] / body[0]
    upper = m3d.Manifold.extrude(m3d.CrossSection([np.asarray(rounded(body[0], body[0], 0.8))]), top - z0 - thick + 0.05, scale_top=(k, k)).translate((0, 0, z0 + thick - 0.05))
    out = [lower, rim, upper, _up(rounded(boss[0], boss[1], 0.5), top - 0.05, boss[2])]
    out += [_up(q, top - 0.1, stem[1]) for q in stem[0]]
    return _all(out + [_up(q, -down, 0.05, (x, y)) for q, x, y, down in below])


def _encoder(d):
    """A rotary encoder with a push switch on z = 0, its shaft up. Returns (solid, the shaft's section)."""
    w, h, up = d["body"]
    bush, shaft = d["bushing"], d["shaft"]
    end = up + d["length"]
    flat = np.asarray([p for p in circle(shaft["d"]) if p[1] <= shaft["flat"] - shaft["d"] / 2 + 1e-9])
    c = shaft["flat"] - shaft["d"] / 2            # the flat is this far from the middle
    x = math.sqrt(shaft["d"] ** 2 / 4 - c * c)
    section = [[x, c], [-x, c]] + sorted(flat.tolist(), key=lambda p: (math.atan2(p[1], p[0]) - math.pi / 2) % (2 * math.pi))
    section = [p for i, p in enumerate(section) if math.dist(p, section[i - 1]) > 1e-6]
    s = [_box(-w / 2, w / 2, -h / 2, h / 2, 0, up), _up(circle(bush["d"]), up - 0.05, up + bush["to"]), _up(circle(shaft["d"]), up, end - shaft["along"]),
         _up(section, end - shaft["along"] - 0.05, end)]
    s += [_box(*sorted((q * (w / 2 - 0.2), q * d["tabs"][0] / 2)), -d["tabs"][1] / 2, d["tabs"][1] / 2, -d["down"], up - 0.5) for q in (-1, 1)]
    s += [_box(x - 0.4, x + 0.4, y - 0.4, y + 0.4, -d["down"], 0.5) + _box(x - 0.4, x + 0.4, *sorted((y + math.copysign(0.4, y), math.copysign(h / 2 - 0.3, y))), 0.0, 0.5)
          for x, y in d["pins"]]
    return _all(s), section


def _fan(d):
    """An axial fan lying on z = 0, blowing along z: its frame, the round way through it and its hub."""
    w, t, h = d["frame"], d["deep"], d["holes"]
    at = [(x * h["pitch"] / 2, y * h["pitch"] / 2) for x, y in ((-1, -1), (-1, 1), (1, 1), (1, -1))][:h.get("count", 4)]
    s = _up(rounded(w, w, d["corner"]), 0, t) - _up(circle(d["bore"]), -1, t + 1)
    s += _up(circle(d["hub"]), 0, t) + _all([_up(rounded(d["bore"] + 1, 1.5, 0.0), 0, 1.5).rotate((0, 0, q)) for q in (20, 80, 140)])
    for q in at:
        s -= _up(circle(h["d"]), -1, t + 1, q)
    return s, at


def _basic(d):
    """A small snap-action switch on z = 0 with its plunger up: [length, width, height] of its body, its terminals as [x0, x1, y0, y1, z0, z1]."""
    l, w, h = d["body"]
    pl, pw, x, free = d["plunger"]
    s = [_box(-l / 2, l / 2, -w / 2, w / 2, 0, h), _up(rounded(pl, pw, 0.2), h - 0.1, free, (x, 0))]
    s += [_box(*q) for q in d["terminals"]] + [_up(circle(q["d"]), -q["down"], 0.1, (q["x"], 0)) for q in d.get("bosses", [])]
    return _all(s)


def _servo(d):
    """A micro servo standing on z = 0, its shaft up at +x."""
    (l, w, b), (over, z0, thick), (tower, t1), (hub, top), x = d["body"], d["ears"], d["tower"], d["hub"], d["axis"]
    s = _all([_box(-l / 2, l / 2, -w / 2, w / 2, 0, b), _box(-over / 2, over / 2, -w / 2, w / 2, z0, z0 + thick),
              _up(circle(tower), b - 0.05, t1, (x, 0)), _up(circle(hub), t1 - 0.05, top, (x, 0))])
    return s


def _turned(rings):
    """A body of revolution about z: [[across, height]] up its outside."""
    import manifold3d as m3d

    from .m3dcompat import cross_section
    half = [[0.0, rings[0][1]], *[[a / 2, z] for a, z in rings]]
    return m3d.Manifold.revolve(cross_section([np.array([p for k, p in enumerate(half) if k == 0 or p != half[k - 1]])], "positive"), 96)


def _holder(d):
    """An open holder standing on z = 0 with its cells in it, lying along x: a trough, two ends and the cells above them."""
    l, w = d["holder"]
    r, pitch = 18.55 / 2, d.get("pitch", 0.0)
    mid = r                                       # they lie on the board: the 18.0 mm to the top of one in the drawing is 0.55 short of the largest
    ys = [(k - (d["cells"] - 1) / 2) * pitch for k in range(d["cells"])]
    cells = [_up(circle(2 * r), -34, 34).rotate((0, 90, 0)).translate((0, y, mid)) for y in ys]
    ends = [_box(*sorted((q * l / 2, q * (l / 2 - 5))), -w / 2, w / 2, 0, d["top"] - 3) for q in (-1, 1)]
    s = _all([_box(-l / 2, l / 2, -w / 2, w / 2, 0, mid), *ends, *cells])
    if "over" in d:
        s += _all([_box(-d["over"] / 2, d["over"] / 2, y - 2, y + 2, 0, 0.3) for y in ys])
    if "pins" in d:
        s += _all([_box(q * 35.8 - 0.5, q * 35.8 + 0.5, y - 0.5, y + 0.5, -d["pins"], 0.05) for q in (-1, 1) for y in ys])
    return s


# ------------------------------------------------------------------ building a part
def _text(line) -> str:
    got = [getattr(line, k, None) for k in ("mpn", "name", "text")]
    return " ".join(str(g) for g in got if g)


def _id(line, kind) -> str:
    refs = getattr(line, "refs", None) or []
    base = str(refs[0]) if refs else f"{kind}-{getattr(line, 'n', 1)}"
    return re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")


def _part(line, kind, solid=None, size=None, grams=None, mouths=(), **figures) -> Part:
    """size and grams are Figures (grams in g); what the line itself says about mass wins."""
    p = Part(id=_id(line, kind), name=str(getattr(line, "name", "") or getattr(line, "mpn", "")), kind=kind,
             solid=None if solid is None else _mesh(solid), mouths=list(mouths), component={"kind": kind})
    if size is not None:
        if solid is not None:                     # the figure is the body's whole outside, legs and all
            size = Figure([round(float(x), 3) for x in p.solid.extents], size.kind, size.ref)
        p.figures["size"] = size
    given = getattr(line, "mass", None)
    if given:
        p.figures["mass"] = Figure(float(given), "given")
    elif grams is not None:
        p.figures["mass"] = Figure(round(grams.value / 1000, 7), grams.kind, grams.ref)
    p.figures.update({k: v for k, v in figures.items() if v is not None})
    if "held" in p.figures:
        p.component["held"] = p.figures["held"].value
    _against_list(p, line)
    return p


def _against_list(p, line):
    """A size on the list that the part does not have is a question, not an average."""
    said, own = getattr(line, "size", None), p.figures.get("size")
    if not said or own is None or own.kind == "given":
        return
    off = np.abs(np.sort(np.asarray(said, float)) - np.sort(np.asarray(own.value, float)))
    if off.max() > 1.0:
        x = lambda s: " x ".join(f"{v:g}" for v in s)
        p.missing.append({"what": "size", "why": f"the list says {x(said)} mm, {own.ref.split(';')[0]} gives {x(own.value)}",
                          "ask": f"Which is right for {p.name}: {x(said)} mm or {x(own.value)} mm?"})


def _ask(line, kind, what, why, ask, **figures) -> Part:
    p = _part(line, kind, **figures)
    p.missing.append({"what": what, "why": why, "ask": ask})
    return p


def _steel(solid) -> Figure:
    return Figure(solid.volume() / 1000 * STEEL, "assumed", "no mass published: its solid as steel throughout, so at most this")


# ------------------------------------------------------------------ cells
def _capacity(text):
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(M?)AH\b", text, re.I)
    return None if m is None else float(m[1].replace(",", ".")) * (1 if m[2] else 1000)


def _pouch_readings(code) -> list:
    """[(thickness, width, length)] mm a size code can mean, thinnest first."""
    n, cuts = len(code), []
    if n == 6:
        cuts = [(2, 4)]
    elif n == 7:
        cuts = [(2, 4), (3, 5)]                   # TT WW LLL, TTT WW LL
    elif n == 8:
        cuts = [(3, 5), (2, 5)]
    out = []
    for i, j in cuts:
        t, w, l = code[:i], int(code[i:j]), int(code[j:])
        if n == 7 and i == 2 and code[j] not in "012":
            continue
        for scale in ((10,) if int(t) >= 20 else (10, 1)):          # tenths, or whole mm under 20
            q = (int(t) / scale, float(w), float(l))
            if 0.4 <= q[0] <= 20 and q[0] < min(q[1:]) and min(q[1:]) >= 8 and max(q[1:]) <= 250 and q not in out:
                out.append(q)
    return sorted(out)


def _pouch(line, dims, kind, ref, grams=None, hot=None) -> Part:
    l, w, t = dims
    solid = _box(-l / 2, l / 2, -w / 2, w / 2, -t / 2, t / 2)
    grams = grams or Figure(l * w * t / 1000 * POUCH_DENSITY, "assumed", POUCH_WHY)
    return _part(line, "pouch-cell", solid, Figure([l, w, t], kind, ref), grams,
                 growth=Figure(round(0.1 * t, 3), "assumed", "10% of its thickness, the most a cell is said to grow by " + _ref("jauch-guide")),
                 maxTemp=hot or Figure(45, "assumed", "the limit while charging, 60 C in use: the same in " + _ref("jauch-guide")
                                       + " and in EEMB's and Dubilier's sheets"),
                 tolerance=Figure([1.0, 0.5, 0.3], "assumed", "length, width and thickness as " + _ref("eemb-faq")))


def _pouch_code(line, text) -> Part | None:
    found = {m[2]: m[1] for m in re.finditer(
        r"(?<![A-Z0-9.])((?:LI?P[A-Z]{0,3}|PL|GMB?|LI?PO|P?GEB|JA?|ICP|YDL|UFX|SP|H|CL)?[\s-]?)(\d{6,8})(?![0-9.])", text, re.I)
        if not re.search(r"(?:SKU|ASIN|ITEM|ORDER|P/?N|NO\.?|#)\s*:?\s*$", text[:m.start()], re.I)}
    if not found:
        return None
    if not _CELLISH.search(text) and not any(re.match(r"LI?P|P?GEB", p, re.I) for p in found.values()):
        return None
    if len(found) > 1:
        return _ask(line, "pouch-cell", "size", f"more than one size code: {', '.join(found)}", f"Which cell is it: {' or '.join(found)}?")
    code = next(iter(found))
    read, mah = _pouch_readings(code), _capacity(text)
    if mah:
        # a thin reading that would need an impossible cell is not it; nor a thick one a tenth as dense as any
        read = [q for q in read if DENSEST / 20 <= mah / math.prod(q) <= DENSEST]
    show = lambda q: f"{q[0]:g} x {q[1]:g} x {q[2]:g} mm"
    if not read:
        return _ask(line, "pouch-cell", "size", f"{code} does not read as a cell's size" + (f" at {mah:g} mAh" if mah else ""),
                    f"What are the thickness, width and length of the cell {code}, in mm?")
    if len(read) > 1:
        return _ask(line, "pouch-cell", "size", f"{code} can be read as {' or '.join(map(show, read))}: makers differ under 20",
                    f"Is the cell {code} {', or '.join(map(show, read))}? Its capacity in mAh would settle it.")
    t, w, l = read[0]
    ref = f"{code} read as {show(read[0])}, the bare cell: " + _ref("eemb-faq")
    kind = "code"
    if _PACK.search(text):
        l, kind = l + PCM_LENGTH, "assumed"
        ref += f"; {PCM_LENGTH:g} mm longer for the board on its end, as on " + _ref("lipol-503035")
    return _pouch(line, (l, w, t), kind, ref)


def _round(line, kind, d, h, size, grams, hot) -> Part:
    return _part(line, kind, _up(circle(d), -h / 2, h / 2), size, grams, maxTemp=hot)


def _coin_code(line, text) -> Part | None:
    m = re.search(r"(?<![A-Z0-9])(LIR|ML|VL|CR|BR|CP|LR|SR|PR|AG)[\s-]?(\d{2})(\d{2})?(?!\d)", text, re.I)
    if not m or (m[3] is None and m[2] != "44"):
        return None
    chem, dia, tenths = m[1].upper(), m[2], m[3]
    table, code = _data()["coin_diameters"], f"{chem}{dia}{tenths or ''}"
    if m[3] is None:                              # LR44, SR44: a case number, not a size
        if chem not in ("LR", "SR"):
            return None
        d, h, ref = 11.6, 5.4, f"{code}'s case number stands for 11.6 x 5.4 mm: " + _ref("button-codes")
    elif chem in ("CR", "BR", "LR", "SR", "PR", "CP") and (dia in table["table"] or chem == "CP"):
        d, h = (table["table"][dia] if chem != "CP" else float(dia)), int(tenths) / 10
        ref = f"{code} read as {d:g} x {h:g} mm: " + _ref("button-codes")
        if chem == "CP":
            ref = f"{code} read as {d:g} x {h:g} mm like its sister CP1254, 12.1 +0/-0.3 x 5.4 +0.2/-0.1 mm in " + _ref("varta-cp1254")
        if h < 1.0 or h >= d:
            return None
    else:
        return _ask(line, "coin-cell", "size", f"{chem} cells do not always follow their size code, and {code} is in no sheet read here",
                    f"What are the diameter and height of the {code}, in mm?")
    vol = math.pi / 4 * d * d * h / 1000
    if chem in ("LR", "SR", "PR"):
        grams = Figure(vol * STEEL / 2, "assumed", "no sheet read: half as dense as steel")
        hot = None
    else:
        grams = Figure(vol * 2.8, "assumed", "2.8 g/cm3; Panasonic's CR2025, CR2032 and CR2450 and VARTA's CP1254 are 2.6 to 2.9")
        hot = (Figure(45, "assumed", "while charging, 60 C in use, as " + _ref("varta-cp1254")) if chem == "CP" else
               Figure(70, "assumed", "Panasonic asks to be consulted above it for its CR cells: " + _ref("panasonic-cr2032")))
    return _round(line, "coin-cell", d, h, Figure([d, d, h], "code", ref), grams, hot)


def _round_code(line, text) -> Part | None:
    codes = "|".join(map(str, _data()["round_codes"]))
    m = re.search(rf"(?<![0-9.])(?:[A-Z]{{0,4}})({codes})(?![0-9])", text, re.I)
    if not m:
        return None
    dd, ll = int(m[1][:2]), int(m[1][2:]) / 10
    d, h = dd + 0.55, ll + 0.25
    ref = (f"{m[1]}: a code cuts the diameter to whole mm ({_ref('round-codes')}), so it is taken as far over its code as the largest "
           f"Samsung INR18650-35E, 18.55 x 65.25 mm ({_ref('samsung-35e')})")
    p = _round(line, "cylindrical-cell", d, h, Figure([d, d, h], "assumed", ref),
               Figure(math.pi / 4 * d * d * h / 1000 * 2.84, "assumed", "2.84 g/cm3 as the Samsung INR18650-35E at its heaviest, 50 g"),
               Figure(45, "assumed", "while charging, 60 C in use, as " + _ref("samsung-35e")))
    if re.search(r"PROTECT|\bPCB\b|\bPCM\b", text, re.I):
        p.missing.append({"what": "length", "why": "a protected cell carries a board on its end and is longer than its code",
                          "ask": f"How long is the protected {m[1]}, in mm?"})
    return p


def _cell(line, text) -> Part | None:
    if _NOT_CELL.search(text):
        return None
    for read in (_coin_code, _round_code, _pouch_code):
        p = read(line, text)
        if p is not None:
            return p
    if not re.search(r"BATTER|\bLI[\s-]?PO\b|\bLIPOLY\b|COIN CELL|BUTTON CELL|\bCELL\b(?=.*\b(?:V|MAH)\b)|\b3\.7\s*V\b.*\bCELL\b", text, re.I) or _NOT_CELL_BARE.search(text):
        return None
    size, soft = getattr(line, "size", None), re.search(r"LI[\s-]?PO|POLYMER|POUCH", text, re.I)
    if size and soft:
        t, w, l = sorted(float(x) for x in size)
        return _pouch(line, (l, w, t), "given", "")
    if size:
        return None                               # a battery of some kind with a size: the list's own size will do
    coin = re.search(r"COIN|BUTTON", text, re.I)
    return _ask(line, "coin-cell" if coin else "pouch-cell" if soft else "battery", "size", "no size code and no size: a voltage or a capacity does not say how big it is",
                f"Which cell is \"{getattr(line, 'name', '')}\"? " + ("Its code (such as CR2032) is enough." if coin else
                "Its size code (such as 503035) or its thickness, width and length in mm."))


# ------------------------------------------------------------------ connectors, switches, motors, speakers, displays, magnets
def _usb_part(line, dims, size, hot=None) -> Part:
    solid, out = _usb_c(**dims)
    w, h = dims["width"], dims["height"]
    mouth = Mouth("mouth", "-y", [0.0, 0.0, round(dims.get("lift", 0.0) + h / 2, 4)], out, connector="usb-c", use="plug", source=Figure(
        [w, h], "standard", f"the shell's outside, {w:g} x {h:g} mm: its ends are the standard's, full radius with the 0.7 mm flat it allows; " + _ref("usb-if")))
    return _part(line, "usb-c", solid, size, _steel(solid), [mouth], maxTemp=hot,
                 opening=Figure(list(USB_C["opening"]), "standard", _ref("usb-if")),
                 held=Figure("solder", "assumed", "a board-mounted socket: its shell's legs are soldered"))


def _usb(line, text) -> Part | None:
    if not re.search(r"\bUSB[\s_-]*(?:3\.\d|2\.0)?[\s_-]*(?:TYPE)?[\s_-]*C\b|\bTYPE[\s_-]*C\b|USB4\d{3}", text, re.I):
        return None
    if re.search(r"CABLE|\bPLUG\b|(?<!FE)\bMALE\b|BREAKOUT|\bBOARD\b(?!\s*(?:MOUNT|EDGE))|MODULE|CHARGER|ADAPT[EO]R|\bHUB\b|\bLEAD\b|EXTENSION|PANEL|\bTO\s+USB", text, re.I):
        return None
    says = re.search(r"RECEPT|CONN|SOCKET|\bJACK\b|\bPORT\b|FEMALE|USB4\d{3}|TYPE[\s_-]*C[\s_-]*\d", text, re.I)
    if not says and not any(str(r).upper().startswith("J") for r in getattr(line, "refs", None) or []) and len(text) > 24:
        return None
    unread = next((n for n, (k, _) in _data()["unread"].items() if k == "usb-c" and re.search(rf"(?<![A-Z0-9]){n}", text, re.I)), None)
    number = unread or getattr(line, "mpn", None)
    ask = f"What does the drawing of {number} say: the shell's length, how far it overhangs the board, its height over the board?" if number \
        else "Which USB-C socket is it? Its part number or its drawing gives the shell's length and how it sits on the board."
    why = (f"{number}: " + (_data()["unread"][unread][1] if unread else "not among the drawings read here")) if number else "no part number"
    odd = re.search(r"VERTICAL|MID[\s-]?MOUNT|WATER[\s-]?PROOF|\bIP[X6]\d|SINK|TOP[\s-]?ENTRY", text, re.I)
    if odd:
        return _ask(line, "usb-c", "size", f"{why}; a {odd[0].lower()} socket is not shaped like the common one on top of a board", ask)
    p = _usb_part(line, {"width": 8.94, "height": 3.16, "depth": 7.3}, Figure(
        None, "assumed", "a generic socket on top of its board, 7.3 mm long, 8.94 x 3.16 mm shell, as " + _ref("samesky-uj20") + "; JAE's are 6.9 and 9.17 mm long"))
    p.missing.append({"what": "part number", "why": f"{why}: drawn as a generic one", "ask": ask})
    return p


def _tact_part(line, d, size, grams=None, cap=None, **figures) -> Part:
    solid = _tact(**d)
    mouth = Mouth("cap", "+z", [0.0, 0.0, d["total"]], circle(d["cap"]), use="press", source=cap or size)
    return _part(line, "tact-switch", solid, size, grams or _steel(solid), [mouth],
                 held=Figure("solder", "assumed", "a board-mounted switch: its legs are soldered"), **figures)


def _switch(line, text) -> Part | None:
    m = re.search(r"(?<![A-Z0-9])PTS[\s-]?645[A-Z]{1,2}(\d{2})", text, re.I)
    H = _data()["pts645_heights"]
    ck = lambda total, down, smt_j: {"body": [6.0, 6.0, 3.45], "cap": 3.5, "total": total, "legs": {
        "across": 7.9 if down else 6.6 if smt_j else 9.0, "along": 0.7, "count": 4, "pitch": 4.5, "thick": 0.3, **({"down": 3.0} if down else {})}}
    if m and m[1] in H:
        rest = text[m.end():m.end() + 8].upper()
        return _tact_part(line, ck(H[m[1]], "SMT" not in rest, "JSMT" in rest), Figure(None, "datasheet", _ref("ck-pts645")),
                          travel=Figure(0.25, "datasheet", _ref("ck-pts645")), maxTemp=Figure(85, "datasheet", _ref("ck-pts645")))
    unread = next((n for n, (k, _) in _data()["unread"].items() if k == "tact-switch" and re.search(rf"(?<![A-Z0-9]){n}", text, re.I)), None)
    if not unread and not re.search(r"\bTACT(?:ILE)?\b|MOMENTARY|PUSH[\s-]?BUTTON|\bPTS[\s-]?\d{3}|\bB3[FUW]-|\bTL33\d\d", text, re.I):
        return None
    if re.search(r"\bCAPS?\b(?!\s*SWITCH)|KEYCAP|PANEL|MODULE|BREAKOUT", text, re.I):
        return None
    s = _SIZE3.search(text)
    dims = sorted(getattr(line, "size", None) or ([float(x) for x in s.groups()] if s else []))
    ask = "What are its body, its cap's shape and width, and its height over the board? A part number is enough."
    if len(dims) == 3 and [6.0, 6.0] in (dims[:2], dims[1:]) and sum(dims) - 12 > 3.45:
        total = sum(dims) - 12
        as_ck = Figure(3.5, "assumed", f"a 6 x 6 mm switch {total:g} mm tall, its 3.5 mm round cap, 3.45 mm body and legs as " + _ref("ck-pts645"))
        return _tact_part(line, ck(total, not re.search(r"SMD|SMT|SURFACE", text, re.I), False), Figure(None, "assumed", as_ck.ref), cap=as_ck)
    return _ask(line, "tact-switch", "size", f"{unread}: {_data()['unread'][unread][1]}" if unread else "the name does not say which switch", ask,
                size=Figure(dims, "given") if len(dims) == 3 else None)


def _speaker_zones(d, cone, size, e) -> list:
    """Its rim, where it is held and sealed, and its cone, which nothing may touch. The opening its maker asks for in the housing (`baffle`) is the line
    between the two; where the sheet gives none it is the cone's own edge, and a cone drawn as wide as the frame leaves no rim to speak of."""
    front = circle(d["round"]) if "round" in d else rounded(*d["frame"], d.get("corner", 0.0))
    if "baffle" in d:
        line, how = circle(d["baffle"]["d"]), size
        clear = Figure(d["baffle"]["clear"], size.kind, size.ref)
    else:
        line, how = cone, Figure("rim", "assumed", f"the sheet asks for no opening: its rim is taken as what is round its cone; {size.ref}")
        clear = Figure(1.0, "assumed", "mm the cone may move: Same Sky asks for 0.6 in front of its CMS-2847 and 1.0 in front of its CMS-2854; " + _ref("samesky-cms2854"))
    out = [Zone("cone", "never", "+z", [0.0, 0.0, 0.0], line, clear=clear.value, source=clear)]
    if np.ptp(front, axis=0).min() - np.ptp(line, axis=0).min() > 0.4:
        out.append(Zone("rim", "hold", "+z", [0.0, 0.0, 0.0], front, [line], source=how))
    return out


def _board_part(line, d, kind, size, grams=None, guess=None, hot=None) -> Part:
    """A part on its own board: its glass or socket is what shows, and its board's holes are what holds it."""
    from .fasteners import METRIC
    solid, vol, t = _board(d)
    grams = grams or Figure((vol["laminate"] * 1.85 + vol["glass"] * 2.5 + vol["rest"] * 0.5) / 1000, "assumed", "no mass published: its laminate at 1.85 g/cm3, its glass at "
                            "2.5 and what stands on it at 0.5 of the blocks it is drawn as; so read, seven boards here with a published weight come to 0.6 to 1.3 of it")
    said = guess or {}
    mouths = []
    zones, glass = [], {}
    if "active" in d or "active_round" in d:
        g, (loop, (x, y)) = d["glass"], _lit(d)
        why, top = said.get("active"), round(t + g["thick"], 4)
        fig = lambda v, w: Figure(v, "assumed" if w or size.kind == "assumed" else size.kind, f"{w}; {size.ref}" if w else size.ref)
        mouths.append(Mouth("glass", "+z", [x, y, top], loop, use="look", source=fig("what lights up", why)))
        glass = {"glass": fig([*g["size"], g["thick"]], said.get("glass")), "window": fig([round(float(v), 3) for v in np.ptp(loop, axis=0)], why)}
        zones.append(Zone("glass", "never", "+z", [*g["at"], top], _pane(g), source=Figure("its glass", glass["glass"].kind, "the board carries it: a stop on the glass carries the board's load through it; " + glass["glass"].ref
                                                                                           if glass["glass"].kind == "assumed" else glass["glass"].ref)))
    if "lens" in d:
        mouths.append(Mouth("lens", "+z", [*d["lens"]["at"], round(t + d["lens"]["to"], 4)], circle(d["lens"]["d"]), use="look", source=size))
    ports = []
    for q in _sockets(d):
        kind_, why, n = q["kind"], said.get("usb"), len([m for m in mouths if m.id.startswith(q["kind"])])
        if kind_ == "usb-c":
            shape = Figure([8.94, 3.16], "assumed", f"{why or 'its shell drawn as the common one on top of its board'}; its opening's shape is the standard's, {_ref('usb-if')}; {size.ref}")
        else:
            shape = Figure([round(float(v), 2) for v in np.ptp(q["section"], axis=0)], "assumed", f"{why or 'its place, off the drawing'}; its section as in data/ports.json; {size.ref}")
        mouths.append(Mouth(kind_ + (f"-{n + 1}" if n else ""), "-y", [q["x"], round(-d["board"][1] / 2 - q["out"], 4), round(t + q["up"], 4)], q["section"], connector=kind_, source=shape))
        ports.append({"id": mouths[-1].id, "at": list(mouths[-1].centre), "direction": "-y"})
    for q in d.get("show", []):                   # what else of it has to be reached, seen or heard: {"id", "use", "at", "d"}
        mouths.append(Mouth(q["id"], q.get("face", "+z"), q["at"], circle(q["d"]), use=q["use"], source=Figure(q["d"], "assumed" if q["id"] in said else size.kind, f"{said[q['id']]}; {size.ref}" if q["id"] in said else size.ref)))
    holes = d.get("holes")
    screw = holes and max((k for k in METRIC if float(k[1:]) < holes["d"] - 0.05), key=lambda k: float(k[1:]), default=None)
    p = _part(line, kind, solid, size, grams, mouths, maxTemp=hot, thickness=Figure(t, "assumed", f"{said['t']}; {size.ref}") if "t" in said else Figure(t, size.kind, size.ref), **glass)
    p.zones = zones
    if "pins" in d:                               # the contacts it plugs into another board by, out of its back
        q, why = d["pins"], said.get("pins")
        z = -q["stand"]
        at = np.array(q["at"], float)
        p.mates.append(Mate("pins", "header", "-z", [*(0.5 * (at.min(axis=0) + at.max(axis=0))).round(4).tolist(), z], True, [[x, y, z] for x, y in q["at"]],
                            source=Figure(q["stand"], "assumed" if why else size.kind, f"{why}; {size.ref}" if why else size.ref), names=list(q["names"])))
    if "header" in d:
        p.figures["header"] = Figure(d["header"], size.kind, f"mm its pins stand behind its board if they are soldered on, which is not drawn here; {size.ref}")
    if holes:
        p.figures["holes"] = Figure([{"at": a, "drill": holes["d"]} for a in holes["at"]], "assumed" if "holes" in said else size.kind, f"{said['holes']}; {size.ref}" if "holes" in said else size.ref)
    if screw:
        p.component["mount"] = {"type": "holes", "thickness": t, "holes": [{"at": a, "screw": screw, "pad": 0.0, "drill": holes["d"], "ref": f"H{i + 1}"} for i, a in enumerate(holes["at"])]}
    if ports:
        p.component["ports"] = ports
    return p


_INCH = re.compile(r"(?<![\d.])(\d{0,2}\.\d{1,2}|\d{1,2})\s*(?:-\s*)?(?:\"|”|″|''|INCH|IN\b|ZOLL)|(?<![\d.])(\d?\.\d{1,2}|\d\.\d)(?=\s*(?:TFT|OLED|LCD|IPS|ROUND))", re.I)


def _inches(text):
    """The diagonal a display's name gives, in inches, or None."""
    m = _INCH.search(text)
    return None if m is None else float(m[1] or m[2])


@lru_cache(maxsize=1)
def _sizes() -> list:
    """Every display, speaker and fan whose outside was read, drawn here or not: [{"name", "maker", "kind", "inch", "tech", "size", "bare"}]."""
    out = [dict(q, name=q["what"]) for q in _data()["sizes"]]
    for e in _data()["parts"]:
        d, name, maker = e["dims"], e["names"][0], e.get("maker", "")
        if e["kind"] not in ("display", "speaker", "fan") or e["kind"] == "display" and not e.get("inch") or "closed" in d:
            continue
        p = _sheet(SimpleNamespace(n=1, name=name, text="", mpn="", maker=maker, refs=[], size=None, mass=None), name, e)
        whole = [round(float(v), 1) for v in (p.solid.bounds[1] - p.solid.bounds[0])]
        out.append({"name": "Adafruit " + name[3:] if name.startswith("ADA") else name if name.startswith(maker.split()[0]) else f"{name} ({maker.split(' (')[0]})", "kind": e["kind"], "inch": e.get("inch"),
                    "tech": e.get("tech"), "size": whole, "bare": e["kind"] == "display" and e.get("shape") != "board"})
    return out


def _options(rows) -> tuple:
    """(rows for `missing`, words): the sizes a name covers, each once."""
    seen, out = set(), []
    for q in rows:
        k = tuple(sorted(q["size"]))
        if k not in seen:
            seen.add(k)
            out.append({"name": q["name"], "size": list(q["size"])})
    return out, "; ".join(f"{q['name']}, {' x '.join(f'{v:g}' for v in q['size'])} mm" for q in out)


def _generic(line, text) -> Part | None:
    """A common board sold under many names: drawn as one sheet has it, every figure assumed, with the question that settles it. `as` names the part here
    whose drawing that is; `outside` is all its seller gives: a plain block of that size on a board, and no holes."""
    if getattr(line, "size", None):
        return None
    for e in _data()["generics"]:
        if not all(re.search(e[k], text, re.I) for k in ("like", "and", "and2") if k in e) or re.search(e["unless"], text, re.I):
            continue
        ref, other = f"{e['why']}; {_ref(e['src'])}", []
        dims, guess, ask = e.get("dims"), {}, e["ask"]
        if "as" in e:
            own = next(q for q in _data()["parts"] if e["as"] in q["names"])
            dims, guess = own["dims"], {**own.get("scaled", {}), **own.get("guess", {})}
            if own.get("inch"):
                other, words = _options(q for q in _sizes() if q.get("inch") == own["inch"] and q.get("tech") == own["tech"] and not q.get("bare"))
                ask = f"{ask} Sizes read here: {words}. Its number on its line of the list settles it."
        elif "outside" in e:
            w, h, top = e["outside"]
            t = min(1.6, top / 2)
            dims = {"board": [w, h], "t": t, "blocks": [[-w / 2 + 1, w / 2 - 1, -h / 2 + 1, h / 2 - 1, top - t]]}
            guess = {"t": "a 1.6 mm board", "blocks": "what stands on it is not measured: the whole of it is taken as high as the tallest part, but for 1 mm round its edge"}
        p = _board_part(line, dims, e["kind"], Figure(None, "assumed", ref), Figure(e["grams"], "assumed", ref) if e.get("grams") else None, {k: v for k, v in guess.items() if not isinstance(v, list)})
        p.missing.append({"what": "part number", "why": f"no maker's name: drawn as {e['why'].split(';')[0]}", "ask": ask, **({"options": other} if other else {})})
        return p
    return None


PLASTIC = 1.4                 # g/cm3


def _moulded(solid, why="") -> Figure:
    return Figure(solid.volume() / 1000 * PLASTIC, "assumed", f"no mass published{why}: its solid as moulded plastic throughout, {PLASTIC:g} g/cm3")


def _keys(line, text) -> Part | None:
    """A mechanical keyboard's switch, without its keycap."""
    if re.search(r"KEY[\s-]?CAPS?|SOCKET|HOT[\s_-]?SWAP|PLATE|STABILI|PULLER|TESTER", text, re.I):
        return None
    if re.search(r"PG[\s-]?1350|\bCHOC\b", text, re.I) and not re.search(r"CHOC[\s-]*V?[\s-]*2|\bMINI\b|PG[\s-]?1(?:353|232|425)|SUNSET|AMBIENT", text, re.I):
        exact = re.search(r"PG[\s-]?135001D01", text, re.I)
        solid = _keyswitch(5.0, [15.0, 2.2, 0.8], [13.8, 12.4], [[rounded(5.0, 11.0, 0.5)], 8.5], [(circle(3.2), 0, 0, 2.65), (circle(1.8), 0, 5.5, 2.65), (circle(1.8), 0, -5.5, 2.65),
                           (circle(1.2), -5.9, 0, 3.0), (circle(1.2), -3.8, -5.0, 3.0)], [6.6, 12.4, 5.5])
        size = Figure(None, "datasheet", _ref("kailh-pg1350")) if exact else Figure(None, "assumed", "a Choc of the first kind is Kailh's PG1350: " + _ref("kailh-pg1350"))
        p = _part(line, "key-switch", solid, size, _moulded(solid), [Mouth("stem", "+z", [0.0, 0.0, 8.5], rounded(5.0, 11.0, 0.5), use="press", source=Figure(
            [5.0, 11.0], "assumed", "its stem's outline and the step it comes out of, off the drawing's scale; " + _ref("kailh-pg1350")))],
            travel=Figure(3.0, size.kind, size.ref), held=Figure("solder", "assumed", "its pins are soldered to a board, or it snaps into a plate 13.8 mm across under its flange"))
        return p
    if not re.search(r"\bMX\b", text, re.I) or not re.search(r"SWITCH", text, re.I) or re.search(r"LOW[\s_-]?PROFILE|\bULP\b", text, re.I):
        return None
    cross = [rounded(4.5, 1.1, 0.0), rounded(1.1, 4.5, 0.0)]
    solid = _keyswitch(11.0, [15.6, 5.0, 1.0], [14.0, 10.1], [cross, 15.2], [(circle(4.0), 0, 0, 2.6), (circle(1.5), -3.81, 2.54, 3.3), (circle(1.5), 2.54, 5.08, 3.3)], [6.2, 6.2, 11.6])
    size = Figure(None, "assumed", "any MX-style switch is made to take the same plate, board and keycap as Cherry's: 15.6 mm across its flange, which is 5.0 mm up, 15.2 mm to the top of its stem; the 14 mm "
                  "of its body under the flange is the plate's usual hole, not in this sheet; " + _ref("cherry-mx"))
    from shapely.geometry import Polygon
    plus = Polygon(cross[0]).union(Polygon(cross[1]))
    return _part(line, "key-switch", solid, size, _moulded(solid), [Mouth("stem", "+z", [0.0, 0.0, 15.2], [[round(u, 6), round(v, 6)] for u, v in list(plus.exterior.coords)[:-1]],
                 use="press", source=Figure([4.5, 1.1], "assumed", "the cross its keycap goes on, off the drawing's scale; " + _ref("cherry-mx")))], travel=Figure(4.0, "assumed", _ref("cherry-mx")),
                 maxTemp=Figure(70, "assumed", _ref("cherry-mx")), held=Figure("solder", "assumed", "its pins are soldered to a board, or it snaps into a plate under its flange"))


def _knob(line, text) -> Part | None:
    """An EC11 rotary encoder: the 11 mm size every maker of them keeps to, here with Alps's figures."""
    if not re.search(r"(?<![A-Z0-9])EC[\s-]?11(?!\d)", text, re.I) or re.search(r"\bCAP\b|MODULE|KY-?040|BREAKOUT|(?<!WITH )(?<!W/ )\bKNOBS? (?:FOR|ONLY)", text, re.I):
        return None
    m = re.search(r"(?<![\d.])(1[0-9]|2[0-9]|30)(?:\.0)?\s*MM\b", text, re.I)
    length = float(m[1]) if m else 20.0
    d = {"body": [11.7, 12.0, 4.5], "bushing": {"d": 7.0, "to": min(7.0, length - 3)}, "shaft": {"d": 6.0, "flat": 4.5, "along": min(10.0, length - 8)}, "length": length,
         "tabs": [13.5, 2.5], "down": 3.5, "pins": [[-2.5, -7.5], [0.0, -7.5], [2.5, -7.5], [-2.5, 7.0], [2.5, 7.0]]}
    solid, shaft = _encoder(d)
    ref = ("the 11 mm size as Alps draws it; its bushing's 7 mm and its lugs' 13.5 are off the drawing's scale" + (f"; {length:g} mm on the line taken as its shaft's length from the body, bushing included"
           if m else "") + "; " + _ref("alps-ec11e"))
    p = _part(line, "encoder", solid, Figure(None, "assumed", ref), _steel(solid), [Mouth("shaft", "+z", [0.0, 0.0, 4.5 + length], shaft, use="reach", source=Figure([6.0, 4.5], "assumed", ref))],
              shaft=Figure(length, "assumed", ref), held=Figure("solder", "assumed", "its pins and two lugs are soldered; its bushing may have a nut too"))
    if not m:
        p.missing.append({"what": "shaft length", "why": "EC11s are sold with shafts of several lengths; drawn at the 20 mm of Alps's drawing",
                          "ask": f"How long is the shaft of {p.name}, from its body to its end, in mm?"})
    return p


def _slide(line, text) -> Part | None:
    """The small slide switches known by their type numbers: SS-12D00 (knob up) and SK-12D07 (knob to the side)."""
    legs = [_box(x - 0.25, x + 0.25, -0.15, 0.15, -3.0, 0.05) for x in (-2.5, 0.0, 2.5)]
    held = Figure("solder", "assumed", "a board-mounted switch: its legs are soldered")
    m = re.search(r"(?<![A-Z0-9])SS-?12D00[\s-]?G?[\s-]*(\d{1,2})?", text, re.I)
    if m:
        k = m[1] or (re.search(r"(?<![\d.x*])(\d{1,2})\s*MM\b", text[m.end():], re.I) or [None, None])[1]
        if k is None or not 2 <= int(k) <= 15:
            return _ask(line, "slide-switch", "size", "SS-12D00 is sold with knobs of 2 to 10 mm", f"How long is the knob of {getattr(line, 'name', '')}, in mm?")
        g, ref = float(k), f"SS-12D00 G{k}: a body of 8.8 x 3.9 x 3.5 mm and a knob {k} mm long, as " + _ref("sofng-ss12d00")
        # the knob is drawn over the whole of its travel, so that a hole or a cap for it lets it move
        solid = _all([_box(-4.4, 4.4, -1.95, 1.95, 0, 3.5), _box(-1.75, 1.75, -0.75, 0.75, 3.45, 3.5 + g), *legs])
        return _part(line, "slide-switch", solid, Figure(None, "assumed", ref), Figure(solid.volume() / 1000 * 2.5, "assumed", "no mass published: 2.5 g/cm3 for its steel cover, brass and plastic"),
                     [Mouth("knob", "+z", [0.0, 0.0, 3.5 + g], rounded(3.5, 1.5, 0.0), use="reach", source=Figure([3.5, 1.5], "assumed", "its knob, 1.5 x 1.5 mm, over its 2 mm of travel; " + ref))],
                     travel=Figure(2.0, "assumed", ref), held=held)
    m = re.search(r"(?<![A-Z0-9])SK-?12D07[\s-]?VG[\s-]?(\d{1,2})", text, re.I)
    if m:
        g = float(m[1])
        ref = f"SK-12D07 VG{m[1]}: " + _ref("shouhan-sk12d07") + "; " + _ref("ck-sk") + "; its knob's 1.5 x 1.5 mm and height, the middle of its body, are taken as on the SS-12D00"
        solid = _all([_box(-4.35, 4.35, 0, 4.4, 0, 4.7), _box(-1.75, 1.75, -g, 0.05, 1.6, 3.1), *[q.translate((0, 2.2, 0)) + _box(x - 0.25, x + 0.25, 2.05, 2.35, -3.3, 0.05) for q, x in zip(legs, (-2.5, 0.0, 2.5))]])
        p = _part(line, "slide-switch", solid, Figure(None, "assumed", ref), Figure(solid.volume() / 1000 * 2.5, "assumed", "no mass published: 2.5 g/cm3 for its steel cover, brass and plastic"),
                  [Mouth("knob", "-y", [0.0, -g, 2.35], rounded(3.5, 1.5, 0.0), use="reach", source=Figure([3.5, 1.5], "assumed", "its knob over its 2 mm of travel; " + ref))],
                  travel=Figure(2.0, "assumed", ref), held=held)
        p.missing.append({"what": "knob", "why": "its drawing could not be opened from here", "ask": f"How wide and tall is the knob of {p.name}, and how high over the board is its middle, in mm?"})
        return p
    return None


def _motor_part(line, d, h, size, tail=None, **figures) -> Part:
    solid = _up(circle(d), -h / 2, h / 2)
    if tail:                                      # the tab its contacts are on, level with its taped face
        solid += _box(0, tail["to"] - d / 2, -tail["width"] / 2, tail["width"] / 2, -h / 2, -h / 2 + tail["thick"]) ^ _box(
            d / 2 - 0.5, 99, -99, 99, -99, 99)
    figures.setdefault("held", Figure("tape", "assumed", "coin motors come with tape on one face, as " + _ref("vybronics-vg1040")))
    grams = Figure(math.pi / 4 * d * d * h / 1000 * 4.7, "assumed", "4.7 g/cm3 as " + _ref("ineed-c1027"))
    return _part(line, "vibration-motor", solid, size, grams, **figures)


def _motor(line, text) -> Part | None:
    if not re.search(r"VIBRAT|HAPTIC|\bLRA\b|\bERM\b|COIN MOTOR|PANCAKE", text, re.I) or re.search(r"DRIVER|DRV26|\bIC\b|MODULE|BREAKOUT|CONTROLLER", text, re.I):
        return None
    m = re.search(r"(?<![A-Z0-9.])(?:VC|VG|C|G|B)?(0[4-9]|1[0-2])(\d{2})(?!\d)", text, re.I)
    s = _SIZE2.search(text)
    hot = Figure(60, "assumed", "as " + _ref("ineed-c1027"))
    if s:
        d, h = sorted((float(s[1]), float(s[2])), reverse=True)
        if 3 <= d <= 16 and 1.5 <= h <= 6 and h < d:
            return _motor_part(line, d, h, Figure(None, "given"), maxTemp=hot)
    if m and 15 <= int(m[2]) <= 60:
        d, h = float(m[1]), int(m[2]) / 10
        return _motor_part(line, d, h, Figure(None, "code", f"{m[1]}{m[2]} read as {d:g} x {h:g} mm, as C1027 is 10 x 2.7 and VG1040 10 x 4.05: "
                                              + _ref("ineed-c1027") + "; " + _ref("vybronics-vg1040")), maxTemp=hot)
    if getattr(line, "size", None):
        return None
    return _ask(line, "vibration-motor", "size", "the name does not say how big it is, or whether it is a coin or a cylinder",
                "Which vibration motor is it? Its part number, or its diameter and thickness in mm.")


def _magnet(line, text) -> Part | None:
    m = re.search(r"(?<![A-Z0-9])S-(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)-([A-Z]\d*[A-Z]*)(?![A-Z0-9])", text, re.I)
    word = re.search(r"\bMAGNETS?\b|NEODYM", text, re.I) and not re.search(r"MAGNETIC|SENSOR|HOLDER|\bHALL\b|\bWIRE\b", text, re.I)
    if not m and not word:
        return None
    dense = "7.6 g/cm3 as " + _ref("sm-0403") + " and " + _ref("sm-0803")
    if m:
        d, h, grade = float(m[1]), float(m[2]), m[3].upper()
        size = Figure(None, "code", f"{m[0]} is a disc {d:g} mm across and {h:g} mm high, by the maker's numbering: " + _ref("sm-0803"))
    else:
        many = re.compile(r"(?<![\w.])\d+[x×]\s+(?=[\d.]+[x×][\d.])", re.I)               # "4x 4x2mm" is four of them
        three, two = (q.search(many.sub("", text)) for q in (_SIZE3, _SIZE2))
        own = getattr(line, "size", None)
        if three or not two:
            if three and own and len(own) == 3 and not getattr(line, "round", False):
                l, w, h = map(float, own)         # a block
                hot = Figure(80, "assumed", "a plain N grade, as " + _ref("sm-0803")) if not re.search(r"\bN\d{2}(?!N?\b)", text, re.I) else None
                return _part(line, "magnet", _box(-l / 2, l / 2, -w / 2, w / 2, -h / 2, h / 2), Figure(None, "given"), Figure(l * w * h / 1000 * 7.6, "assumed", dense), maxTemp=hot,
                             held=Figure("glue", "assumed", "as the disc magnets here"))
            if three or own:
                return None                       # a ring or half a size: the list's own will do
            return _ask(line, "magnet", "size", "no size", "What are the magnet's diameter and height, in mm, and its grade?")
        d, h, grade = float(two[1]), float(two[2]), (re.search(r"\bN\d{2}[A-Z]{0,2}\b", text, re.I) or [""])[0].upper()
        if re.search(r"BLOCK|\bBAR\b|CUBE|SQUARE|RECT|RING", text, re.I):
            return None
        size = Figure(None, "given")
    plain = re.fullmatch(r"N(\d{2}N?)?|", grade)  # the plain grades; H, SH and the like stand more
    return _disc(line, d, h, size, Figure(math.pi / 4 * d * d * h / 1000 * 7.6, "assumed", dense),
                 Figure(80, "assumed", "a plain N grade, as " + _ref("sm-0803")) if plain else None)


def _disc(line, d, h, size, grams, hot) -> Part:
    return _part(line, "magnet", _up(circle(d), -h / 2, h / 2), size, grams, maxTemp=hot,
                 held=Figure("glue", "assumed", "how the Omi pendant's maker holds its four (loadpath/evals/interiors/omi.py)"))


_FAN = re.compile(r"\bFANS?\b|\bBLOWER\b", re.I)
_NO_FAN = re.compile(r"CONTROL|DRIVER|CABLE|GRILL|GUARD|FILTER|SCREW|\bHAT\b|\bSHIM\b|BLOWER", re.I)


def _fan_size(line, text) -> Part | None:
    """An axial fan named by its size (4010, 40 x 40 x 10 mm). The name cuts its depth to whole mm: the 40 x 10 ones read here are 10.6 and 11 mm deep, so
    it is drawn as the deepest read of its name. A size no sheet here has is left to the list's own figures."""
    if not _FAN.search(text) or _NO_FAN.search(text):
        return None
    m, own = re.search(r"(?<![\d.])(25|30|35|40|50|60|80|92)(06|07|08|10|15|20|25)(?!\d)", text), getattr(line, "size", None)
    s3 = _SIZE3.search(text)
    dims = sorted(float(v) for v in (own or (s3.groups() if s3 else []))) or ([float(m[2]), float(m[1]), float(m[1])] if m else [])
    if len(dims) != 3 or dims[1] != dims[2]:
        return None
    near = [e for e in _data()["parts"] if e["kind"] == "fan" and e["dims"]["frame"] == dims[2] and -0.05 <= e["dims"]["deep"] - dims[0] <= 1.05]
    if not near:
        return None
    e = max(near, key=lambda q: q["dims"]["deep"])
    p = _sheet(SimpleNamespace(**{**{k: getattr(line, k, None) for k in ("n", "name", "text", "mpn", "maker", "refs", "mass")}, "size": None}), e["names"][0], {**e, "figure": "assumed"})
    said = f"{dims[2]:g} x {dims[0]:g}"
    _, words = _options(q for q in _sizes() if q["kind"] == "fan" and q["size"][0] == dims[2] and -0.05 <= q["size"][2] - dims[0] <= 1.05)
    p.missing.append({"what": "part number", "why": f"{said} mm is a fan's name and not its depth: drawn as the deepest read here", "ask": f"Which fan is {p.name}? Sizes read here for it: {words}."})
    return p


def _unnamed(line, text) -> Part | None:
    """A speaker, a fan or a display that no sheet was read for: always a question, with the sizes that were read for its name."""
    if getattr(line, "size", None):
        return None
    name = re.sub(r"\bWITH\b.*|\bINCL.*", "", str(getattr(line, "name", "") or text), flags=re.I)        # "with 24-pin connector" is not what it is
    more = lambda rows: (lambda o: ({"options": o[0]}, f" Sizes read here for it: {o[1]}." if o[0] else ""))(_options(rows))
    across = re.search(r"(?<![\d.])(\d{2})\s*MM\b", text, re.I)
    if re.search(r"SPEAKER", text, re.I) and not re.search(r"MESH|GRILLE|AMP|WIRE|CABLE|DRIVER IC|BLUETOOTH", name, re.I):
        rows, words = more(q for q in _sizes() if q["kind"] == "speaker" and across and round(q["size"][0]) == int(across[1]))
        p = _ask(line, "speaker", "size", f"{across[1]} mm across does not say how deep it is" if across else "the name does not say which speaker", "Which speaker is it? Its part number, or whether it is round "
                 "or oblong, how wide, and how deep behind its front, in mm." + words)
        p.missing[-1].update(rows if rows["options"] else {})
        return p
    if _FAN.search(name) and not _NO_FAN.search(name):
        rows, words = more(q for q in _sizes() if q["kind"] == "fan" and across and q["size"][0] == int(across[1]))
        p = _ask(line, "fan", "size", "a width does not say how deep it is" if across else "the name does not say how big it is", "Which fan is it? Its part number, or its width, depth and the spacing of its holes, in mm." + words)
        p.missing[-1].update(rows if rows["options"] else {})
        return p
    if re.search(r"\bOLED\b|\bTFT\b|\bLCD\b|DISPLAY|E-?INK|E-?PAPER|GC9A01", text, re.I) and not re.search(r"DRIVER|CABLE|\bFPC\b|PORT|CONNECTOR|HDMI|INTERCONNECT|TABLET|PHONE", name, re.I):
        inch, tech = _inches(text), "OLED" if re.search("OLED", text, re.I) else "TFT" if re.search(r"TFT|LCD|IPS|ST77|ILI9|GC9A", text, re.I) else None
        rows, words = more(q for q in _sizes() if q["kind"] == "display" and inch and q.get("inch") == inch and tech in (None, q.get("tech")))
        p = _ask(line, "display", "size", "a diagonal does not say if it is the bare panel or a board with the panel on it, nor where its glass sits",
                 "Which display is it? Its part number, or its outside, thickness and visible area in mm, and whether it is on a board." + words)
        p.missing[-1].update(rows if rows["options"] else {})
        return p
    return None


# ------------------------------------------------------------------ parts with a sheet
def _sheet(line, name, e) -> Part:
    d, kind = e["dims"], e["figure"] if "figure" in e else "datasheet"
    ref = f"{name}: " + _ref(e["src"], e.get("at"))
    size = Figure(None, kind, ref)
    grams = Figure(e["grams"], kind, ref) if e.get("grams") else None
    rest = _ref(e["also"]) if "also" in e else ref                # where heat and travel are, if in another sheet
    hot = Figure(e["maxTemp"], kind, rest) if e.get("maxTemp") else None
    held = Figure(e["held"][0], "datasheet", f"{e['held'][1]}; {ref}") if e.get("held") else None
    k = e["kind"]
    if e.get("shape") == "board":
        p = _board_part(line, d, k, size, grams, {**e.get("scaled", {}), **e.get("guess", {})}, hot)
    elif k == "servo":
        solid = _servo(d)
        p = _part(line, k, solid, size, grams, [Mouth("shaft", "+z", [d["axis"], 0.0, d["hub"][1]], circle(d["hub"][0]), use="reach", source=size)], maxTemp=hot,
                  held=Figure("ears", "assumed", "screws through the ears it is made with; the sheet gives no hole"))
    elif k == "fan":
        solid, at = _fan(d)
        front = circle(d["bore"])
        p = _part(line, k, solid, size, grams, [Mouth("air", "+z", [0.0, 0.0, d["deep"]], front, use="air", source=size)], maxTemp=hot,
                  holes=Figure([{"at": list(q), "drill": d["holes"]["d"]} for q in at], size.kind, size.ref))
        from .fasteners import METRIC
        screw = max((q for q in METRIC if float(q[1:]) < d["holes"]["d"] - 0.05), key=lambda q: float(q[1:]))
        p.component["mount"] = {"type": "holes", "thickness": d["deep"], "holes": [{"at": list(q), "screw": screw, "pad": 0.0, "drill": d["holes"]["d"], "ref": f"H{i + 1}"} for i, q in enumerate(at)]}
        edge = rounded(d["frame"], d["frame"], d["corner"])
        for f, z in (("+z", d["deep"]), ("-z", 0.0)):
            p.zones += [Zone("blades " + f, "never", f, [0.0, 0.0, z], front, clear=3.0, source=Figure(3.0, "assumed", "mm kept free over its blades; a fan's own sheet gives none")),
                        Zone("frame " + f, "hold", f, [0.0, 0.0, z], edge, [front], source=size)]
    elif k in ("socket", "pin-header"):           # soldered to a board: its height is what is wanted of it, and how long it is where the number or the line says
        m = re.search(_pattern(name, e["tail"]), _text(line))
        got = m.groupdict() if m and all(m.groupdict().values()) else {}
        two = re.search(r"(?<!\d)0?([12])\s*X\s*0*(\d{1,2})(?!\d)", _text(line), re.I)
        rows, n = (2 if got["r"].upper() == "D" else 1, int(got["n"])) if got else (int(two[1]), int(two[2])) if two else (1, 1)
        solid = _box(*(q * v / 2 for v in (n * d["pitch"] + d.get("over", 0.0), d["wide"][rows - 1]) for q in (-1, 1)), 0, d["high"])
        p = _part(line, k, solid, size, grams or _moulded(solid), maxTemp=hot, pitch=Figure(d["pitch"], kind, ref), held=Figure("solder", "assumed", "soldered to its board"))
        if not (got or two):
            p.missing.append({"what": "contacts", "why": "its number does not say how many", "ask": f"How many contacts has {p.name}, as 2x04?"})
    elif k == "motion-sensor":
        solid = _turned(d["turned"])
        across, z = d["lens"]
        p = _part(line, k, solid, size, grams or Figure(solid.volume() / 1000 * 1.0, "assumed", "no mass published: 1.0 g/cm3, its sensor and its hollow lens together"),
                  maxTemp=hot, held=Figure("solder", "assumed", "a board-mounted sensor: its leads are soldered"),
                  turned=Figure([across, z], kind, f"mm its dome is across and how high over its board it starts, all of it round about the middle of its leads; {ref}"), stickout=Figure(d["stickout"], kind, f"mm of its lens that have to stand out of the housing; {ref}"))
    elif k == "basic-switch":
        solid = _basic(d)
        pl, pw, x, free = d["plunger"]
        p = _part(line, k, solid, size, grams or _steel(solid), [Mouth("plunger", "+z", [x, 0.0, free], rounded(pl, pw, 0.2), use="press", source=size)], maxTemp=hot,
                  travel=Figure(e["travel"], kind, ref), held=Figure("solder", "assumed", "a board-mounted switch: its terminals are soldered"))
    elif k == "battery-holder":
        solid = _holder(d)
        p = _part(line, k, solid, size, Figure(d["cells"] * 50 + (d["holder"][0] * d["holder"][1] * 2.0 / 1000 + 4) * 1.15, "assumed", f"its {d['cells']} cell(s) at 50 g, as Samsung's INR18650-35E "
                  "at its heaviest, and its nylon taken as 2 mm thick under them: no mass published"), maxTemp=hot, cells=Figure(d["cells"], kind, ref),
                  held=Figure("solder", "assumed", "a board-mounted holder: its contacts are soldered"))
    elif "closed" in d:
        l, w, t = d["closed"]
        p = _part(line, k, _box(-l / 2, l / 2, -w / 2, w / 2, -t / 2, t / 2), size, grams)
        p.missing.append({"what": "mouth", "why": "its page gives its outside, not where the sound comes out", "ask": f"Which side of {p.name} does the sound come out of, and how big is that opening, in mm?"})
    elif k == "usb-c":
        p = _usb_part(line, d, size, hot)
    elif k == "pouch-cell":
        p = _pouch(line, (float(d["length"]), float(d["width"]), float(d["thick"])), kind, ref, grams, hot)
    elif k in ("coin-cell", "cylindrical-cell"):
        dia, h = d["diameter"], d["height"]
        p = _round(line, k, dia, h, size, grams, hot)
    elif k == "tact-switch":
        cap = e.get("other", {}).get("cap")
        p = _tact_part(line, d, size, grams, Figure(d["cap"], cap[0], f"{cap[2]}; {_ref(cap[1])}") if cap else None, maxTemp=hot,
                       travel=Figure(e["travel"], kind, rest))
    elif k == "vibration-motor":
        p = _motor_part(line, d["diameter"], d["height"], size, d.get("tail"), maxTemp=hot, **({"held": held} if held else {}))
    elif k == "magnet":
        p = _disc(line, d["diameter"], d["height"], size, grams, hot)
    elif k == "speaker":
        solid, cone = _speaker(d)
        grams = grams or Figure(solid.volume() / 1000 * 3.0, "assumed", "no mass published: 3.0 g/cm3 as " + _ref("samesky-cms15113"))
        p = _part(line, k, solid, size, grams, [Mouth("cone", "+z", [0.0, 0.0, 0.0], cone, use="sound", source=size)], maxTemp=hot)
        p.zones = _speaker_zones(d, cone, size, e)
        if e.get("spring"):
            p.figures["contacts"] = Figure(e["spring"], kind, f"mm its spring contacts stand behind it, free (the S and SP kinds); {ref}")
    else:
        p = _display(line, d, size, grams, hot, {**e.get("scaled", {}), **e.get("guess", {})})
    for what, how in {**e.get("scaled", {}), **e.get("guess", {})}.items():
        if isinstance(how, list):                 # [value, why]
            p.figures[what] = Figure(how[0], "assumed", f"{how[1]}; {ref}")
            continue
        if what in ("t", "active", "pins") and e.get("shape") == "board" or what in p.figures and p.figures[what].kind == "assumed":
            continue                              # already said on its thickness, its mouth or its holes
        v = d.get(what, d.get("cone", {}).get(what) if isinstance(d.get("cone"), dict) else None)
        p.figures[what] = Figure(v, "assumed", f"{how}; {ref}")
    for what, why, ask in e.get("ask", []):
        p.missing.append({"what": what, "why": why, "ask": ask.format(p.name)})
    return p


def _display(line, d, size, grams, hot, said=None) -> Part:
    """A bare panel, its face at z = 0. Its glass, the window that lights up in it and the flat cable that leaves it at -y are figures of their own."""
    t, said = d["depth"], said or {}
    if "round" in d:
        r, end = d["round"] / 2, d["long"] - d["round"] / 2
        a, b = d["tab"]
        neck = [[-a / 2, -math.sqrt(r * r - a * a / 4)], [-b / 2, -end], [b / 2, -end], [a / 2, -math.sqrt(r * r - a * a / 4)]]
        solid = _up(circle(d["round"]), -t, 0) + _up(neck, -t, 0)
        see, at = circle(d["active_round"]), [0.0, 0.0, 0.0]
        what = "what lights up; the drawing asks for a window 0.3 mm larger on each side"
        front, clean, wide, low = circle(d["round"]), circle(d["active_round"] + 0.6), [d["round"], d["long"]], -end
    else:
        w, h = d["panel"]
        solid = _box(-w / 2, w / 2, -h / 2, h / 2, -t, 0)
        see = rounded(*d["active"], 0.0)
        at = [d.get("side", 0.0), round(h / 2 - d["from_top"] - d["active"][1] / 2, 4), 0.0]
        what = f"what lights up; the dark border round it is clear to {d['view'][0]:g} x {d['view'][1]:g} mm"
        front, clean, wide, low = rounded(w, h, 0.0), (np.asarray(rounded(*d["view"], 0.0)) + at[:2]).round(6).tolist(), [w, h], -h / 2
    if grams is None:
        grams = Figure(solid.volume() / 1000 * 2.5, "assumed", "its sheet leaves the mass open: glass throughout, 2.5 g/cm3")
    window = Figure([round(float(v), 3) for v in np.ptp(see, axis=0)], "assumed" if "active" in said else size.kind, size.ref)
    p = _part(line, "display", solid, size, grams, [Mouth("glass", "+z", at, see, use="look", source=Figure(what, size.kind, size.ref))], maxTemp=hot,
              held=Figure("tape", "assumed", "a bare panel has nothing to screw: taped round the back of its window"),
              glass=Figure([*wide, t], size.kind, size.ref), window=window)
    touch = Figure("glass", "assumed", f"bare glass: nothing in front of what is seen, and only what spreads the load, tape or foam, on its border and its back; {size.ref}")
    p.zones = [Zone("window", "never", "+z", [0.0, 0.0, 0.0], clean, source=touch), Zone("border", "bond", "+z", [0.0, 0.0, 0.0], front, [clean], source=touch),
               Zone("back", "bond", "-z", [0.0, 0.0, -t], front, source=touch)]
    if "cable" in d:
        c = d["cable"]
        turn = round(11.0 * c["thick"], 2)        # its outside, bent as tight as wires.py lets a flat cable be bent once
        p.figures["cable"] = Figure({k: c[k] for k in ("width", "out", "thick", "at") if k in c}, size.kind, f"mm: how wide its flat cable is, how far it reaches past the glass laid flat, how thick it is and "
                                    f"how far its middle is to the side, where it leaves the glass at -y; not drawn here; {size.ref}")
        p.zones.append(Zone("cable", "never", "-y", [c.get("at", 0.0), round(low, 4), round(-t / 2, 4)], rounded(c["width"], t, 0.0), clear=turn, source=Figure(
            turn, "assumed", f"mm kept free where the flat cable turns to go behind the glass: ten times its thickness as its radius, the house rule of wires.py; {size.ref}")))
    return p


def _named(line, text) -> Part | None:
    for pattern, name, e in _index():
        if not pattern.search(text):
            continue
        if "cell" in e["kind"] and _NOT_CELL.search(text) or e.get("unless") and re.search(e["unless"], text, re.I):
            continue
        if name in ("AA", "AAA") and not re.search(r"BATTER|\bCELL|ALKALINE|NI-?MH", text, re.I):
            continue
        if e.get("needs") and not re.search(e["needs"], f"{text} {getattr(line, 'maker', '') or ''}", re.I):
            continue                              # another maker's cell of the same code is not this one
        return _sheet(line, name, e)
    if re.search(r"\bADAFRUIT\b", text, re.I):    # by its product number alone, or by what only one of theirs is
        ours = [(n, e) for _, n, e in _index() if n.startswith("ADA")]
        found = [(n, e) for n, e in ours if re.search(rf"(?<![\w.]){n[3:]}(?![\w.]*\d)", text)]
        if not found and not re.search(r"\bPRODUCT\s+\d|\bP/?N\b", text, re.I):
            found = [(n, e) for n, e in ours if e.get("says") and re.search(e["says"], text, re.I) and not re.search(e.get("unless", "(?!)"), text, re.I)]
        if len(found) == 1:
            return _sheet(line, *found[0])
    return None


def find(line) -> Part | None:
    """The part a line of a parts list names, or None when it names none of the kinds known here.

    `line` has name, text, mpn, maker, refs, size, mass, file (bom.Line). A part that is only half named comes back with `missing`
    and the question, and nothing to place unless its shape is known anyway (a USB-C socket's mouth is the standard's)."""
    if getattr(line, "file", None):
        return None
    text = _text(line)
    if getattr(line, "kind", None) in NOT_HERE:   # but for the few of those kinds that have a sheet
        return {"knob": _knob, "camera": _named}.get(line.kind, lambda *_: None)(line, text)
    for look in (_named, _generic, _fan_size, _keys, _knob, _slide, _usb, _switch, _motor, _magnet, _cell, _unnamed):
        p = look(line, text)
        if p is not None:
            return p
    return None


def _table() -> str:
    """Every part with a sheet: its outside, mass, and which of its figures are assumed."""
    rows, clean = [], 0
    for name, kind, maker in ((e["names"][0], e["kind"], e.get("maker", "")) for e in _data()["parts"]):
        p = find(SimpleNamespace(n=1, name=f"{maker} {name}", text="", mpn="", maker=maker,
                                 refs=[], size=None, mass=None, file=None))
        a = [q["what"] for q in p.assumed if q["what"] != "held"]
        clean += not a
        rows.append(f"{name:26s}{kind:18s}" + f"{' x '.join(f'{x:g}' for x in p.value('size')):24s}{p.value('mass') * 1000:7.2f} g  " + (", ".join(a) or "-"))
    return "\n".join([f"{'part':26s}{'kind':18s}{'outside, mm':24s}{'mass':>9s}  assumed (but how it is held)", *rows,
                      f"{clean} of {len(rows)} have every figure from a source"])


if __name__ == "__main__":
    print(_table())
