"""Standard parts by name: `find(line)` turns a line of a parts list into a Part with an accurate solid.

A housing is only as good as the shapes it is drawn round. A USB-C socket drawn as a box gives a square port, a cell read a
millimetre short does not go in. So each part here has its true section where it shows (a socket's rounded slot, a round cap, a
racetrack cone), and every figure says where it is from: `data/parts.json` holds what was read in makers' sheets, with document,
address and date; a size read from a part's own code says so; anything else is "assumed" with its reason, or is asked for in `missing`.

    find(SimpleNamespace(n=1, name="LiPo 503035 500 mAh", text="", refs=[], mpn="", maker="", size=None, mass=None, file=None))

What it knows: pouch cells by size code or by sheet, coin and round cells by code, USB-C sockets, tactile switches, coin vibration
motors, small speakers, bare display panels, disc magnets. A name that does not settle the part ("3.7V battery", "small speaker")
comes back with nothing to place and the question to ask; a line about something else is None. So is a line with its own CAD (`file`).

**Pouch cells.** 503035 is 5.0 x 30 x 35 mm: thickness in tenths, width, length, for the bare cell (EEMB). It does not always hold, so:
a cell of 10 mm and more is written in whole mm (LP103450 is 10 mm thick, not 1.0) and so are PowerStream's 0850100 and 061216, while
Motoma's LIP094648 is 0.9 mm: a code that starts under 20 is read by the capacity on the line, or asked about. A length of 100 mm
takes three digits (LPHD5026053 is 5.0 x 26 x 53). Some makers put the length before the width (PowerStream's PGEB504020 is 20 wide),
and a code may just be off (GM402535 is 4.5 mm). A pack is longer than its cell by the board on its end: 36 for 35 mm on LiPol's LP503035.

**Coin and round cells.** CR2032 is 20 x 3.2 mm, but the code's diameter is cut to whole mm: 24 stands for 24.5 mm, 12 for 12.5, 11 for
11.6. Rechargeable LIR coins do not follow their code's height (LIR2477 is 8.4 mm), so only the sizes in a sheet are known.

**USB-C.** The standard's figure 3-1 gives the opening: 8.34 x 2.56 mm, ends at full radius, and allows a flat of 0.7 mm at each end.
Shells are drawn here with that flat, the widest section allowed. Two CAD models of real sockets measure 0.66 to 0.71 mm there.

Frames: a cell or panel lies flat, thickness along z, length along x. A socket's mouth faces -y at y = 0 and its shell stands on z = 0,
the board's top. A switch stands on z = 0 and is pressed at +z; a speaker's cone and a panel's glass face +z. mm and kg.

Checked against the CAD of four open products (tests/test_partlib.py has the table): two USB-C shells within 0.01 and 0.03 mm of outline,
where a fully round-ended slot is 0.14 and 0.16 off and a rectangle 0.5; Omron's and E-Switch's switches within 0.05 mm of size; the Omi
pendant's 1654 cell 0.25 mm thicker than its code. The speakers, motors, displays and most cells have no CAD to check against, and nothing
here has been checked on a part in the hand.
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache

import numpy as np

from .partrecord import Figure, Mouth, Part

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
_SIZE2 = re.compile(r"(?<![\d.X×*])[ØD]?\s*(\d+(?:\.\d+)?)\s*(?:MM)?\s*[X×*]\s*(\d+(?:\.\d+)?)(?![\d.])(?!\s*(?:MM)?\s*[X×*]\s*\d)", re.I)


# what the list's reader found the line's own noun to be (bom.Line.kind), where that is nothing kept here: a "gasket for the speaker" is no speaker
NOT_HERE = frozenset({"filter", "foot", "mechanism", "optic", "tag", "pogo", "antenna", "adapter", "knob", "jack", "camera"})


# ------------------------------------------------------------------ the data
@lru_cache(maxsize=1)
def _data() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "data", "parts.json")) as f:
        return json.load(f)


def _ref(src, at=None) -> str:
    s = _data()["sources"][src]
    return f"{s['doc']}{', ' + at if at else ''}; {s['url']} (read {_data()['read']})"


def _pattern(name, tail=None):
    """A part number as people type it: any hyphen may be a space or gone."""
    body = r"[\s_-]*".join(re.escape(w) for w in re.split(r"[-_\s]+", name))
    return re.compile(rf"(?<![A-Z0-9]){body}(?:{tail})?(?![A-Z0-9])(?!-[A-Z0-9])", re.I)


@lru_cache(maxsize=1)
def _index() -> list:
    """[(pattern, name, entry)], longest names first, so B3U-1000P-B is not read as B3U-1000P."""
    rows = [(_pattern(n, e.get("tail")), n, e) for e in _data()["parts"] for n in e["names"]]
    return sorted(rows, key=lambda r: -len(r[1]))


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


def _mesh(solid):
    import trimesh
    k = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(k.vert_properties[:, :3], float), np.asarray(k.tri_verts), process=False)


# the standard's own figures for the inside of the socket (figure 3-1)
USB_C = {"opening": (8.34, 2.56), "flat": 0.7, "tongue": (6.69, 0.7), "floor": 6.2, "tongueLength": 4.45}


def _usb_c(width, height, depth, tabs=None, legs=None, pins=None):
    """(solid, outside of the shell at its mouth)."""
    ow, oh = USB_C["opening"]
    wall = min(width - ow, height - oh) / 2
    inner = (oh - USB_C["flat"]) / 2
    out, z = rounded(width, height, inner + wall), height / 2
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
        s += _box(-3.35, 3.35, depth - 0.1, depth + pins, 0, 0.15)
    return s, out


def _tact(body, cap, total, legs=None, boss=None):
    """A top-press switch on z = 0. body: [across the legs' ends, along, height]."""
    w, h, b = body
    s = _box(-w / 2, w / 2, -h / 2, h / 2, 0, b)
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
    mouth = Mouth("mouth", "-y", [0.0, 0.0, round(h / 2, 4)], out, connector="usb-c", use="plug", source=Figure(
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
        three, two = _SIZE3.search(text), _SIZE2.search(text)
        if three or not two:
            if three or getattr(line, "size", None):
                return None                       # a block: the list's own size will do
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


def _unnamed(line, text) -> Part | None:
    """A speaker or display that no sheet was read for: always a question."""
    if getattr(line, "size", None):
        return None
    if re.search(r"SPEAKER", text, re.I) and not re.search(r"MESH|GRILLE|AMP|WIRE|CABLE|DRIVER IC|BLUETOOTH", text, re.I):
        return _ask(line, "speaker", "size", "the name does not say which speaker", "Which speaker is it? Its part number, or whether it is round "
                    "or oblong, how wide, and how deep behind its front, in mm.")
    if re.search(r"\bOLED\b|\bTFT\b|\bLCD\b|DISPLAY|GC9A01", text, re.I) and not re.search(r"DRIVER|CABLE|\bFPC\b|PORT|CONNECTOR|HDMI", text, re.I):
        return _ask(line, "display", "size", "a diagonal does not say if it is the bare panel or a board with the panel on it, nor where its glass sits",
                    "Which display is it? Its part number, or its outside, thickness and visible area in mm, and whether it is on a board.")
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
    if k == "usb-c":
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
        p = _part(line, k, solid, size, grams, [Mouth("cone", "+z", [0.0, 0.0, 0.0], cone, use="sound", source=size)], maxTemp=hot)
        if e.get("spring"):
            p.figures["contacts"] = Figure(e["spring"], kind, f"mm its spring contacts stand behind it, free (the S and SP kinds); {ref}")
    else:
        p = _display(line, d, size, grams, hot)
    for what, how in e.get("scaled", {}).items():
        v = d.get(what, d.get("cone", {}).get(what))
        p.figures[what] = Figure(v, "assumed", f"{how}; {ref}")
    return p


def _display(line, d, size, grams, hot) -> Part:
    t = d["depth"]
    if "round" in d:
        r, end = d["round"] / 2, d["long"] - d["round"] / 2
        a, b = d["tab"]
        neck = [[-a / 2, -math.sqrt(r * r - a * a / 4)], [-b / 2, -end], [b / 2, -end], [a / 2, -math.sqrt(r * r - a * a / 4)]]
        solid = _up(circle(d["round"]), -t, 0) + _up(neck, -t, 0)
        see, at = circle(d["active_round"]), [0.0, 0.0, 0.0]
        what = "what lights up; the drawing asks for a window 0.3 mm larger on each side"
    else:
        w, h = d["panel"]
        solid = _box(-w / 2, w / 2, -h / 2, h / 2, -t, 0)
        see = rounded(*d["active"], 0.0)
        at = [0.0, round(h / 2 - d["from_top"] - d["active"][1] / 2, 4), 0.0]
        what = f"what lights up; the dark border round it is clear to {d['view'][0]:g} x {d['view'][1]:g} mm"
    if grams is None:
        grams = Figure(solid.volume() / 1000 * 2.5, "assumed", "its sheet leaves the mass open: glass throughout, 2.5 g/cm3")
    return _part(line, "display", solid, size, grams, [Mouth("glass", "+z", at, see, use="look", source=Figure(what, size.kind, size.ref))], maxTemp=hot,
                 held=Figure("tape", "assumed", "a bare panel has nothing to screw: taped round the back of its window"))


def _named(line, text) -> Part | None:
    for pattern, name, e in _index():
        if not pattern.search(text):
            continue
        if "cell" in e["kind"] and _NOT_CELL.search(text):
            continue
        if name in ("AA", "AAA") and not re.search(r"BATTER|\bCELL|ALKALINE|NI-?MH", text, re.I):
            continue
        if e.get("needs") and not re.search(e["needs"], f"{text} {getattr(line, 'maker', '') or ''}", re.I):
            continue                              # another maker's cell of the same code is not this one
        return _sheet(line, name, e)
    return None


def find(line) -> Part | None:
    """The part a line of a parts list names, or None when it names none of the kinds known here.

    `line` has name, text, mpn, maker, refs, size, mass, file (bom.Line). A part that is only half named comes back with `missing`
    and the question, and nothing to place unless its shape is known anyway (a USB-C socket's mouth is the standard's)."""
    if getattr(line, "file", None) or getattr(line, "kind", None) in NOT_HERE:
        return None
    text = _text(line)
    for look in (_named, _usb, _switch, _motor, _magnet, _cell, _unnamed):
        p = look(line, text)
        if p is not None:
            return p
    return None


def _table() -> str:
    """Every part with a sheet: its outside, mass, and which of its figures are assumed."""
    from types import SimpleNamespace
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
