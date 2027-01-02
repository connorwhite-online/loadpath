"""Boards named on a parts list: a development board by its name, and a list that comes with its .kicad_pcb.

    find(line)                      # "XIAO ESP32S3" -> the board: outline, holes, ports, buttons, what stands on it
    on_board(lines, "x.kicad_pcb")  # which lines are soldered to that board, and what they say that its file does not

A name on a list is worth a board only if it is that board's. `find` holds the boards whose makers publish their shape (`data/devboards.json`;
every record says which file or drawing and where it is), and answers with one only when every word of the name is spoken for: "XIAO ESP32S3
Sense" is another board than "XIAO ESP32S3", and "a XIAO" is a dozen. Those come back with nothing to place and a question in `missing`.
What is not a development board's name at all is None, for the next to look at.

A record's frame is the board's own: the middle of its outline, z = 0 its underside, +z the face its maker calls the top. Its solid is the
laminate with its holes, a box for each part, and for each connector and button slices of the maker's own model, so a USB-C shell stays round.
The mouths are the shell's sections there; a lead's socket (JST) mates inside a product and is a `port`, not a mouth. What the maker does not publish
(a drawing has no heights; a KiCad file has no shapes) is taken from the nearest thing published and listed as assumed.

Pin headers are the board's own property: `headers` is "fitted", "none" or "sockets" and `header height` how far they stand off the board. The maker's number,
the maker's way of selling it and the line's own words settle it, in that order of trust from last to first.

Checked, by tools/devboards_from_cad.py --check, against the makers' own files (25 STEP models of Adafruit's and Arduino's), and each board added since against a
second source of the same maker: the numbers are in tests/test_devboards.py. A model is not the board: against the 13 sizes Adafruit measures and prints, its models are up to 0.8 mm short along the
USB and 0.9 mm thin (no leads under the board). Where they differ by more than 0.3 mm the part says so in `missing`.

`on_board` matches by reference and nothing else, because a value ("10k") is on a board fifty times. A line whose package or connector is not the
one its reference has on the board is a list and a board that disagree: it is reported and nothing is taken from it.
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache

import numpy as np

from .partrecord import Figure, Mate, Mouth, Part

__all__ = ["boards", "find", "on_board", "OnBoard", "part_of", "screws_for", "solid_of"]

FR4, COPPER = 1850.0, 8960.0          # kg/m3, as kicad.py weighs a board
HEADER = {"insulator": 2.5, "pin": 6.0, "wide": 2.54, "square": 0.64, "tail": 1.5}      # mm, 2.54 mm pin header: kicad._HEIGHTS, IPC-A-610 leads

# what each kind of port is to someone outside the product; the rest take a lead inside it
_USE = {"usb-c": "plug", "usb-micro-b": "plug", "usb-mini-b": "plug", "usb-b": "plug", "usb-a": "plug", "hdmi-c": "plug", "hdmi-a": "plug", "audio-3.5": "plug", "barrel": "plug",
        "microsd": "reach", "button": "press", "hdmi-d": "plug", "rj45": "plug", "usb-a-stack": "plug"}


@lru_cache(maxsize=1)
def boards() -> dict:
    """{id: record} of every board known, as in data/devboards.json."""
    with open(os.path.join(os.path.dirname(__file__), "data", "devboards.json"), encoding="utf-8") as f:
        return json.load(f)["boards"]


# ------------------------------------------------------------------ the name
# the words that make each board itself, written as `_words` writes them. Every other word in a name has to be harmless, one of these boards'
# `also`, or a question.
_KEYS = {
    "xiao-esp32s3": ("xiao esp32s3", ""), "xiao-nrf52840": ("xiao nrf52840", "nrf"),
    "qt-py-samd21": ("qt py samd21", "samd21e18"), "qt-py-rp2040": ("qt py rp2040", ""), "qt-py-esp32-s2": ("qt py esp32s2", ""),
    "qt-py-esp32-c3": ("qt py esp32c3", ""), "qt-py-esp32-s3": ("qt py esp32s3", ""), "kb2040": ("kb2040", "rp2040 kee boar driver"),
    "feather-rp2040": ("feather rp2040", ""), "feather-rp2350": ("feather rp2350", "hstx"), "feather-esp32-s2": ("feather esp32s2", ""),
    "feather-esp32-s3": ("feather esp32s3", ""), "feather-esp32-v2": ("feather esp32 v2", "huzzah huzzah32"),
    "feather-esp32-s3-tft": ("feather esp32s3 tft", ""), "feather-esp32-s3-reverse-tft": ("feather esp32s3 tft reverse", ""),
    "feather-m4-express": ("feather m4 express", "atsamd51 samd51"), "feather-m0-express": ("feather m0 express", "atsamd21 samd21"),
    "huzzah32": ("huzzah32", "esp32 feather"), "itsybitsy-rp2040": ("itsybitsy rp2040", ""),
    "itsybitsy-nrf52840": ("itsybitsy nrf52840", "express"), "itsybitsy-m4": ("itsybitsy m4", "express atsamd51 samd51"),
    "nano-esp32": ("nano esp32", "esp32s3"), "nano-r4": ("nano r4", "ra4m1"), "pico": ("pico pi", "rp2040"),
    "pico-w": ("pico w", "rp2040"), "pico-2": ("pico2", "rp2350"), "pico-2-w": ("pico2 w", "rp2350"), "pi-3b-plus": ("pi3 modelb plus", "bcm2837b0"),
    "pi-4b": ("pi4", "modelb bcm2711"), "pi-5": ("pi5", "modelb bcm2712"),
    "pi-zero-2-w": ("pi zero 2 w", "rp3a0"), "esp32-s3-devkitc-1": ("esp32s3 devkitc1", "wroom1 wroom"),
    "nano": ("nano", "atmega328 atmega328p v3 v3.0 v3.3"), "nano-33-ble-rev2": ("nano 33 ble rev2", "nrf52840"), "nano-matter": ("nano matter", "mgm240s"),
    "uno-r3": ("uno r3", "atmega328 atmega328p dip"), "uno-r4-minima": ("uno r4 minima", "ra4m1"), "uno-r4-wifi": ("uno r4 wifi", "ra4m1 esp32s3"),
    "xiao-rp2040": ("xiao rp2040", ""), "xiao-rp2350": ("xiao rp2350", ""), "xiao-esp32c3": ("xiao esp32c3", ""), "xiao-esp32c6": ("xiao esp32c6", ""),
    "pi-zero": ("pi zero", "v1.2 v1.3 bcm2835"), "pi-zero-w": ("pi zero w", "v1.1 bcm2835"), "teensy-4.0": ("teensy 4.0", ""), "teensy-4.1": ("teensy 4.1", ""),
    "nanopi-neo-air": ("nanopi neo air", "friendlyarm"), "lolin-s2-mini": ("s2 mini", "esp32 esp32s2"), "esp32-devkitc-v4": ("devkitc wroom32", "esp32 v4"), "esp32-c3-devkitm-1": ("esp32c3 devkitm1", "v1 v1.0 mini1"),
    "pro-micro-rp2040": ("pro micro rp2040", ""), "pro-micro-rp2350": ("pro micro rp2350", ""), "pro-micro-esp32-c3": ("pro micro esp32c3", "")}
# a name others use too: whose board it has to be said to be. Without it a "nano" is no board's name, and a "Pro Micro RP2040" may be a copy's
_WHOSE = {"nano": "arduino", "lolin-s2-mini": "lolin wemos", "pro-micro-rp2040": "sparkfun", "pro-micro-rp2350": "sparkfun", "pro-micro-esp32-c3": "sparkfun"}
_MAKERS = {"Seeed Studio": "seeed seeedstudio studio", "Adafruit": "adafruit industries", "Arduino": "arduino", "Raspberry Pi": "raspberry pi",
           "Espressif": "espressif systems", "SparkFun": "sparkfun electronics", "PJRC": "pjrc", "FriendlyElec": "friendlyelec", "WEMOS": "wemos lolin"}
_HARMLESS = set("board boards dev development module microcontroller mcu wifi wi fi ble bluetooth lora the a an with and by of iot main controller genuine "
                "official original new series flash psram no low power tiny compact stemma qwiic usb c usbc type 1x x1 pcs pc qty wireless computer sbc single ram memory".split())
_HARMLESS_LIKE = re.compile(r"^(\d+[mg]b|n\d+(r\d+v?)?|dual|core)$")
# words that are harmless on most boards and name another one here: the 4 MB flash and 2 MB PSRAM S3 boards are Adafruit's 5477 and 5700
# (titles read at adafruit.com/product/5477 and /5700, 2026-12-31), and whether theirs is the same laminate is not published
_OTHERS = {"feather-esp32-s3": {"4mb", "2mb"}, "qt-py-esp32-s3": {"4mb", "2mb"}}
# a family's name alone: enough to know a board is meant, not which
_FAMILIES = [("xiao",), ("qt", "py"), ("feather",), ("itsybitsy",), ("pi", "zero"), ("pi", "pico"), ("raspberry", "pi"), ("raspberry", "pico"), ("pico2",), ("pi3",), ("pi4",), ("pi5",),
             ("pico", "w"), ("nano", "arduino"), ("nano", "esp32"), ("nano", "33"), ("arduino",), ("huzzah32",), ("kb2040",), ("uno", "r4"), ("pro", "micro"), ("teensy",), ("nanopi",), ("nano", "33", "ble")]
_CHIP_BOARD = re.compile(r"^(esp32\w*|rp2040|rp2350|nrf52840)$")
# what is made for a board and is not one
_FOR_ONE = set("case cable camera hat phat bonnet shield wing featherwing bff cowbell picowbell expansion heatsink cooler display screen adapter charger supply "
               "psu screw screws standoff standoffs antenna battery cell stand holder mount bracket sticker enclosure socket sockets book "
               "card sdcard hub breakout grove base carrier terminal".split())
_HEADERS = re.compile(r"\b(?P<no>without|no|un-?soldered|loose)?\s*(?:with|w/|and|incl\.?|including)?\s*(?:pre-?|male |female |stacking |stackable |socket |pin |soldered )*"
                      r"(?:headers?|pre-?soldered|(?<=with )pins)(?: pins?)?(?: (?P<after>not )?(?:soldered|fitted|installed))?\b", re.I)


# a height said of the headers, before or after the word; a pitch is not one
_TALL = re.compile(r"\b(\d+(?:\.\d+)?)\s*mm[\s\-]+(?:tall|high|long)?[\s\-]*(?:male|female|pin|stacking)?[\s\-]*(?=headers?\b)|(?<=headers)[\s,(:]*(\d+(?:\.\d+)?)\s*mm\b(?![\s\-]*(?:pitch|spacing))", re.I)


def _words(text) -> list:
    """A name's words, the ways of writing one chip or one board made the same."""
    s = str(text or "").lower().replace("®", " ").replace("™", " ")
    for pat, to in ((r"stemma[\s\-_]*qt(\s*/?\s*qwiic)?", "stemma"), (r"esp32[\s\-_]*([schp]\d)\b", r"esp32\1"), (r"esp32[\s\-_]*([schp]\d)(?=[\s\-_])", r"esp32\1"),
                    (r"dev[\s\-_]*kit[\s\-_]*([cm])[\s\-_]*(\d)(?![.\d])", r"devkit\1\2 "), (r"\bqt[\s\-_]*py", "qt py"), (r"itsy[\s\-_]*bitsy", "itsybitsy"),
                    (r"\brpi\b|raspberrypi", "raspberry pi"), (r"\braspi\b", "raspberry pi"), (r"wroom[\s\-_]*(\d)", r"wroom\1"), (r"huzzah[\s\-_]*32", "huzzah32"),
                    (r"\b(pico|zero|pi)(\d)", r"\1 \2"), (r"\b(\d)(wh?)\b", r"\1 \2"), (r"nrf[\s\-_]*52840", "nrf52840"), (r"\b(rp|kb)[\s\-_]+(\d{4})", r"\1\2"),
                    (r"\bnano[\s\-_]*r4\b", "nano r4"), (r"\buno[\s\-_]*r(?:ev)?[\s.\-_]*([34])\b", r"uno r\1"), (r"\brev[\s.]*(\d)\b", r"rev\1"), (r"\bteensy[\s\-_v]*(\d(?:\.\d)?)\b", r"teensy \1"), (r"\bzero[\s\-_]*(2[\s\-_]*)?wh\b", r"zero \1 w"), (r"devkit[\s\-_]*c[\s\-_]*v[\s\-_]*4\b", "devkitc v4"),
                    (r"\bdev[\s\-_]*kit[\s\-_]*c\b", "devkitc"), (r"\bnano[\s\-]*pi\b", "nanopi"), (r"\bwi[\s\-]fi\b", "wifi"),
                    (r"(?:\besp32[\s\-_]*)?wroom[\s\-_]*32[de]?\b", "wroom32"), (r"devkitc[\s\-_]*32[de]\b", "devkitc wroom32"), (r"\besp32s2[\s\-_]*mini\b(?![\s\-_]*\d)", "s2 mini"),
                    (r"\bpro[\s\-_]*micro\b", "pro micro"), (r"\b(?:usb|type)[\s\-_]*c\b", "usbc"), (r"\b(\d+)\s*(mb|m)(it|yte)?\b", r"\1mb"), (r"\b(\d+)\s*gb?(yte)?\b", r"\1gb"), (r"\braspberry[\s\-_]+pico\b", "raspberry pi pico"),
                    # "Pi 4B", "Pi 4 Model B" and "Pi 3 B+" are one token and their letters; "Pico, 2 pcs" is not a Pico 2
                    (r"\bpi[\s\-_]+([345])(?![\d.])(?!\s*(?:pcs?|x|pieces?|inch|mm|v)\b)", r"pi\1 "), (r"\bpico[\s\-_]+2(?![\d.])(?!\s*(?:pcs?|x|pieces?|inch|mm|v)\b)", "pico2 "),
                    (r"\bpi([345])\s+(computer\s+)?(model\s*)?([abc])(?![a-z0-9])(\s*(\+|plus\b))?", lambda m: f"pi{m[1]} model{m[4]} " + ("plus " if m[5] else "")), (r"\bw\.?fl\b", "wfl"), (r"\bu\.?fl\b", "ufl")):
        s = re.sub(pat, to, s)
    return re.findall(r"v\d+(?:\.\d+)*|[a-z0-9]+(?:\.\d+)?", s)


def _headers(text):
    """True or False as the line says pin headers are on the board or not, None when it says nothing."""
    if re.search(r"\bzero[\s\-_]*(2[\s\-_]*)?wh\b", str(text or ""), re.I):                 # Raspberry Pi's own name for it with them on
        return True
    for m in _HEADERS.finditer(str(text or "")):
        return not (m.group("no") or m.group("after"))
    return None


def _header_kind(text):
    """(what the line says the headers are, "pins" or "sockets" or None; how far it says they stand off the board, mm, or None)."""
    s = str(text or "")
    a = re.search(r"\b(female|sockets?|stacking|stackable)[\s\-]+(?:pin[\s\-]+)?headers?\b|\bheader[\s\-]+sockets?\b", s, re.I)
    h = _TALL.search(s)
    h = float(h.group(1) or h.group(2)) if h else None
    return ("sockets" if a else None), (h if h and h > 2.54 + 0.01 else None)


def _candidates(words) -> list:
    """The boards whose family the words name."""
    w = set(words)
    out = []
    for k, (key, _) in _KEYS.items():
        q = key.split()
        if q[0] in w and (q[0] != "pi" or "zero" in w) and (q[0] != "qt" or "py" in w) and (q[0] != "pro" or "micro" in w):
            out.append(k)
    return out


def _line(line, key, default=None):
    return line.get(key, default) if isinstance(line, dict) else getattr(line, key, default)


def find(line) -> Part | None:
    """The development board a line names, as a Part; a Part with nothing to place and a question in `missing` when the name is nearly one or
    covers several; None when the line names no such board."""
    name, text = str(_line(line, "name") or ""), str(_line(line, "text") or "")
    mpn, maker = str(_line(line, "mpn") or "").strip(), str(_line(line, "maker") or "")
    by_number = _numbered(mpn, f"{maker} {name} {text}") or _numbered(name, maker)
    saw = None
    for where in (name, mpn, text if not name else ""):
        if not where:
            continue
        # one stretch of the name between brackets, commas and dashes says the board; the rest may describe it
        bare = _HEADERS.sub(" ", _TALL.sub(" ", where.split(" for ")[0]))
        whole = _words(bare)
        parts = [_words(q) for q in re.split(r"[()\[\],;:/|]|\s[-\u2013\u2014]+\s", bare)]
        for words in (whole, *parts):
            got = _named(words, [w for q in parts if q is not words for w in q] if words is not whole else [], maker)
            if got is None:
                continue
            if got[0] == "board":
                if by_number and by_number != got[1]:
                    return _ask(line, [got[1], by_number], f"the name is the {boards()[got[1]]['name']}'s and the number {mpn or name} the {boards()[by_number]['name']}'s")
                other = _foreign(mpn, got[1])
                if other:
                    return _ask(line, [got[1]], f"the {boards()[got[1]]['name']} known here is {_number_words(got[1])}, and the line's number is {other}")
                return part_of(got[1], line)
            if got[2].startswith("\u201c") or not set(whole) & _FOR_ONE:                 # a bare family name beside "heatsink" is what the heatsink fits
                saw = saw or got
    if by_number:
        return part_of(by_number, line)
    return _ask(line, saw[1], saw[2]) if saw else None


def _named(words, beside, maker):
    """("board", id), ("ask", ids, why) or None for one stretch of a name; `beside` is the rest of the name's words."""
    w = set(words)
    if not w or w & _FOR_ONE:
        return None
    fits = [k for k, (key, _) in _KEYS.items() if set(key.split()) <= w]
    whose = {k: any(v in w or v in beside or v in maker.lower() for v in vs.split()) for k, vs in _WHOSE.items()}
    fits = [k for k in fits if k != "nano" or whose[k]]
    fits = [k for k in fits if not any(set(_KEYS[k][0].split()) - {"pi"} < set(_KEYS[j][0].split()) - {"pi"} for j in fits)]
    if len(fits) == 1:
        k = fits[0]
        rec = boards()[k]
        own = set(_KEYS[k][0].split()) | set(_KEYS[k][1].split()) | set(_MAKERS[rec["maker"]].split()) | {n.lower() for n in rec["numbers"]}
        if rec.get("version"):
            own.add(rec["version"])
        left = [x for x in words if x in _OTHERS.get(k, ()) or (x not in own and x not in _HARMLESS and not _HARMLESS_LIKE.match(x))]
        # beside the name: only what other boards are told apart by
        apart = {x for key, _ in _KEYS.values() for x in key.split()} | {"sense", "plus", "wh", "can", "sense2", "mini", "pro", "max"}
        left += [x for x in beside if x in _OTHERS.get(k, ()) or (x in apart and x not in own)]
        if "usbc" in w | set(beside) and not any(p["kind"] == "usb-c" for p in rec["ports"]):
            left.append("USB-C")
        if not left and not whose.get(k, True):
            return "ask", [k], f"others make boards called \u201c{' '.join(words)}\u201d of other sizes, and the line does not say it is {rec['maker']}'s"
        if not left:
            return "board", k
        return "ask", [k], f"\u201c{' '.join(left)}\u201d is not in the name of the {rec['name']}, and may make it another board"
    if len(fits) > 1:
        return "ask", fits, "the name fits more than one board"
    fam = any(set(f) <= w for f in _FAMILIES) or any(re.match(r"devkit[cm]\d?$", x) for x in w)
    chip = any(_CHIP_BOARD.match(x) for x in w) and (w & {"board", "development", "dev", "devkit", "devkitc", "devkitm", "kit", "supermini", "mini", "nodemcu"})
    if fam or chip:
        near = _candidates(words)
        if {"pro", "micro"} <= w and w & {"arduino", "leonardo", "atmega32u4", "32u4"}:             # the first Pro Micro, before the name went to other chips
            return "ask", [], "a Pro Micro with the ATmega32U4 is made with a micro-USB and with a USB-C socket, by several makers, and none of them is known here"
        return "ask", near, ("the name covers several boards of different sizes" if len(near) > 1 else
                             f"its size and ports are not known here{'; of that family only one board is' if near else ''}")
    return None


def _numbered(s, beside):
    """The board a maker's own number is, where the text is just that number. Four digits are Adafruit's only where the line says Adafruit."""
    if re.match(r"^\d{4}$", str(s or "").strip()) and "adafruit" not in beside.lower():
        return None
    s = re.sub(r"^(ADA|adafruit)[\s\-#:]*", "", str(s or "").strip(), flags=re.I)
    return next((k for k, r in boards().items() if s and s.upper() in (*r["numbers"], *r.get("headed", ()))), None)


def _number_words(k):
    n = boards()[k]["numbers"]
    return "number " + " or ".join(n) if n else "listed with no number"


def _foreign(mpn, k):
    """The line's number when it is one of that maker's and not this board's."""
    rec = boards()[k]
    pat = {"Adafruit": r"(?:ADA|adafruit)?[\s\-#:]*(\d{3,4})$", "Arduino": r"(A[BKS]X\d{5}|A\d{6})$", "SparkFun": r"((?:DEV|WRL)-\d{5})$", "Seeed Studio": r"(\d{9})$"}.get(rec["maker"])
    m = re.match(pat, mpn, re.I) if pat and mpn else None
    return m.group(1) if m and rec["numbers"] and m.group(1).upper() not in (*rec["numbers"], *rec.get("headed", ())) else None


def _ask(line, ids, why):
    known = [boards()[k]["name"] for k in ids]
    name = str(_line(line, "name") or _line(line, "text") or "")
    ask = (f"Is it the {known[0]}?" if len(known) == 1 else f"Which one is it: {', '.join(known[:-1])} or {known[-1]}?" if known else "Which board is it?")
    ask += (" If it is another, give" if known else " Give its full name, or") + " its STEP file, its .kicad_pcb, or its size."
    return Part(id=f"board-{_line(line, 'n', 1)}", name=name, kind="dev-board", missing=[{"what": "which board", "why": why, "ask": ask}])


# ------------------------------------------------------------------ the board as a part
def _section(q, segs=24):
    """A record's section as points: [u0, v0, u1, v1, r] or the points themselves."""
    if isinstance(q[0], list):
        return np.asarray(q, float)
    a, b, c, d, r = q
    r = min(r, (c - a) / 2, (d - b) / 2)
    if r <= 1e-6:
        return np.array([[a, b], [c, b], [c, d], [a, d]], float)
    out = []
    for cx, cy, t0 in ((c - r, b + r, -90), (c - r, d - r, 0), (a + r, d - r, 90), (a + r, b + r, 180)):
        t = np.radians(np.linspace(t0, t0 + 90, segs + 1))
        out.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]))
    q = np.vstack(out)
    return q[np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1) > 1e-6]


def _slab(axis, lo, hi, section):
    """A section stood from lo to hi along an axis; its u and v are the other two axes in x, y, z order."""
    import manifold3d as m3d

    from .m3dcompat import cross_section
    q = _section(section)
    if 0.5 * float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) < 0:
        q = q[::-1]
    m = m3d.Manifold.extrude(cross_section([q], "positive"), float(hi - lo)).translate((0.0, 0.0, float(lo)))
    k = "xyz".index(axis)
    if k == 2:
        return m
    u, v = [i for i in range(3) if i != k]
    T = np.zeros((3, 4))
    T[u, 0] = T[v, 1] = T[k, 2] = 1.0
    return m.transform(T)


def _pin_rows(rec):
    """The rows a header goes in: long ones that are not on the edge."""
    (w, h), rows = rec["size"][:2], rec.get("rows") or []
    inner = [r for r in rows if abs(abs(r[0]) - w / 2) > 0.2 and abs(abs(r[1]) - h / 2) > 0.2]
    most = max((r[4] for r in inner), default=0)
    return [r for r in inner if r[4] >= 0.6 * most]


def _foot(rec, slab):
    """What solders a slab that stands on the board, or up to 0.1 mm off it, to the laminate: a block inside the slab's middle. Two solids that only
    touch along a face are two bodies."""
    import manifold3d as m3d
    axis, lo, hi, sec = slab
    q, t = _section(sec), rec["size"][2]
    (u0, v0), (u1, v1) = q.min(0), q.max(0)
    box = {"x": (lo, u0, v0, hi, u1, v1), "y": (u0, lo, v0, u1, hi, v1), "z": (u0, v0, lo, u1, v1, hi)}[axis]
    a, b = np.array(box[:3], float), np.array(box[3:], float)
    w = np.array(rec["size"][:2]) / 2 - 0.1
    a[:2], b[:2] = np.maximum(a[:2], -w), np.minimum(b[:2], w)
    if (b[:2] - a[:2] < 0.2).any():
        return []
    if t - 0.02 < a[2] < t + 0.1:
        z = (t - 0.05, a[2] + 0.05)
    elif -0.1 < b[2] < 0.02:
        z = (b[2] - 0.05, 0.05)
    else:
        return []
    mid, d = 0.5 * (a + b), 0.4 * (b - a)
    return [m3d.Manifold.cube((d[0], d[1], z[1] - z[0])).translate((mid[0] - d[0] / 2, mid[1] - d[1] / 2, z[0]))]


def solid_of(rec, headers: bool = False, stand: float | None = None):
    """A record as one manifold: laminate with its holes, parts, ports, and pin headers under it when `headers`, `stand` mm down to their tips."""
    import manifold3d as m3d
    t = rec["size"][2]
    lam = _slab("z", 0.0, t, rec["outline"])
    for c in rec.get("cutouts") or []:
        lam = lam - _slab("z", -1.0, t + 1.0, c)
    for x, y, d in rec["holes"]:
        lam = lam - m3d.Manifold.cylinder(t + 2.0, d / 2, circular_segments=48).translate((x, y, -1.0))
    bodies = [lam]
    for q in rec["parts"]:
        a, b = np.array(q[:3], float), np.array(q[3:6], float)
        if t < a[2] < t + 0.1:                      # models leave a paste's thickness under a part: soldered, it stands on the board
            a[2] = t
        if -0.1 < b[2] < 0.0:
            b[2] = 0.0
        bodies.append(m3d.Manifold.cube(tuple(b - a)).translate(tuple(a)))
    for p in rec["ports"]:
        bodies += [_slab(*s) for s in p["body"]] + [f for s in p["body"] for f in _foot(rec, s)]
    if rec.get("header"):
        if headers or rec["header"]["fitted"]:
            bodies += _header(rec, stand)
    elif headers:
        H = {**HEADER, "pin": stand - HEADER["insulator"]} if stand else HEADER
        for x, y, dx, dy, n, _ in _pin_rows(rec):
            for i in range(n):
                c = (x + dx * i, y + dy * i)
                bodies.append(m3d.Manifold.cube((H["square"], H["square"], H["pin"] + H["insulator"] + t + H["tail"])).translate(
                    (c[0] - H["square"] / 2, c[1] - H["square"] / 2, -H["pin"] - H["insulator"])))
            w = H["wide"]
            bodies.append(m3d.Manifold.cube((abs(dx) * (n - 1) + w, abs(dy) * (n - 1) + w, H["insulator"])).translate(
                (x - w / 2, y - w / 2, -H["insulator"])))
    return m3d.Manifold.batch_boolean([b for b in bodies if b.volume() > 0], m3d.OpType.Add)


def _header(rec, stand=None):
    """A record's own pin header: its insulator on the board's face, its pins through the board and out past it, `stand` mm where the line says how far."""
    import manifold3d as m3d
    h, t, out = {**rec["header"], **({"height": stand} if stand and not rec["header"]["fitted"] else {})}, rec["size"][2], []
    s, w = HEADER["square"], HEADER["wide"]
    span = lambda a, b: (t + a, t + b) if h["face"] == "+z" else (-b, -a)
    for x, y, dx, dy, n in h["rows"]:
        a, b = np.array([x, y]), np.array([x + dx * (n - 1), y + dy * (n - 1)])
        lo, hi = np.minimum(a, b) - w / 2, np.maximum(a, b) + w / 2
        z = span(0.0, h["insulator"])
        out.append(m3d.Manifold.cube((*(hi - lo), z[1] - z[0])).translate((*lo, z[0])))
        z = span(-t - 0.5, h["height"])
        out += [m3d.Manifold.cube((s, s, z[1] - z[0])).translate((x + dx * i - s / 2, y + dy * i - s / 2, z[0])) for i in range(n)]
    return out


def _mates(rec, kind, src, on) -> list:
    """The pin header another board goes onto. Not there when nothing says that its pins are soldered on."""
    h = rec.get("header")
    if rec.get("sockets"):
        q = rec["sockets"]
        z = rec["size"][2] + q["height"]
        pins = [[round(x + dx * i, 3), round(y + dy * i, 3), round(z, 3)] for x, y, dx, dy, n in q["rows"] for i in range(n)]
        return [Mate("sockets", "header", q["face"], np.round(np.mean(pins, axis=0), 3).tolist(), False, pins, None, Figure(q["height"], kind, src))]
    if not h or not on:
        return []
    z = rec["size"][2] + h["insulator"] if h["face"] == "+z" else -h["insulator"]
    pins = [[round(x + dx * i, 3), round(y + dy * i, 3), round(z, 3)] for x, y, dx, dy, n in h["rows"] for i in range(n)]
    how = (rec.get("assumed") or {}).get("header insulator") or f"a 2.54 mm pin header's insulator, {h['insulator']} mm (kicad.py)"
    return [Mate("header", "header", h["face"], np.round(np.mean(pins, axis=0), 3).tolist(), True, pins, [*h["pin1"], round(z, 3)],
                 Figure(h["insulator"], "assumed", how))]


def _estimated_mass(rec, headers):
    """kg: the laminate as kicad.py weighs one (four 35 um copper layers half filled), parts at a moulded package's 2.0 g/cm3, sockets at 1.2."""
    from shapely.geometry import Polygon
    t = rec["size"][2]
    area = Polygon(_section(rec["outline"])).area - sum(math.pi / 4 * d * d for _, _, d in rec["holes"])
    cu = 4 * 0.035
    g = area * ((t - cu) * FR4 + cu * COPPER * 0.5) * 1e-6
    g += sum(float(np.prod(np.array(q[3:6]) - np.array(q[:3]))) for q in rec["parts"]) * 2.0e-3
    g += sum(max(_slab(*s).volume(), 0) for p in rec["ports"] for s in p["body"]) * 1.2e-3
    if headers:
        g += (sum(r[4] for r in rec["header"]["rows"]) if rec.get("header") else sum(r[4] for r in _pin_rows(rec))) * (HEADER["wide"] ** 2 * HEADER["insulator"] * 1.4e-3 + 11.5 * HEADER["square"] ** 2 * 8.5e-3)
    return g * 1e-3


def part_of(board_id: str, line=None) -> Part:
    """A known board as a Part. What the line itself gives (mass, headers) wins over the record."""
    import trimesh

    from .fasteners import METRIC
    rec = boards()[board_id]
    said = " ".join(str(_line(line, k) or "") for k in ("name", "text")) if line is not None else ""
    assumed = rec.get("assumed") or {}
    kind, src = rec["from"], f"{rec['source']} (read {rec['read']})"
    t = rec["size"][2]
    fit = _headers(said)
    own = bool((rec.get("header") or {}).get("fitted"))                        # its maker sells it with its pins on, whatever the line says
    number = next((n for n in (str(_line(line, k) or "").strip().upper() for k in ("mpn", "name")) if n in (*rec["numbers"], *rec.get("headed", ()))), None) if line is not None else None
    told = f"the maker's number {number} is the one {'with headers on' if number in rec.get('headed', ()) else 'without headers'}" if number and rec.get("headed") else None
    if fit is None and told:
        fit = number in rec["headed"]
    sort, stand = _header_kind(said)
    headers = own or (bool(rec.get("fitted")) if fit is None else fit)
    if rec.get("sockets"):                                                     # pin sockets stand on it already, and take the holes
        headers = False
    m = solid_of(rec, headers, stand).to_mesh()
    solid = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    lo, hi = solid.bounds
    F = {"size": Figure(np.round(hi - lo, 2).tolist(), kind, src),
         "board": Figure(rec["size"][:2], kind, src),
         "thickness": Figure(t, "assumed", assumed["thickness"]) if "thickness" in assumed else Figure(t, kind, src),
         "holes": Figure([{"at": h[:2], "drill": h[2]} for h in rec["holes"]], kind, src),
         "above": Figure(round(float(hi[2] - t), 2), kind, src), "below": Figure(round(float(-lo[2]), 2) + 0.0, kind, src)}
    tall = next((v for k, v in assumed.items() if k in ("part heights", "usb-micro-b height", "usb-c height")), None)
    if tall:
        F["above"] = Figure(F["above"].value, "assumed", tall)
    if "hole diameter" in assumed:
        F["holes"] = Figure(F["holes"].value, "assumed", assumed["hole diameter"])
    given = _line(line, "mass") if line is not None else None
    if given:
        F["mass"] = Figure(float(given), "given", "the parts list")
    elif rec.get("mass"):
        F["mass"] = Figure(round(rec["mass"][0] * 1e-3, 6), "datasheet", f"{rec['mass'][1]} (read {rec['read']})")
        if headers:
            F["mass"] = Figure(round(F["mass"].value + _estimated_mass(rec, True) - _estimated_mass(rec, False), 6), "assumed",
                               f"{rec['mass'][0]} g without headers, {rec['mass'][1]}, and the headers' volume")
    else:
        F["mass"] = Figure(round(_estimated_mass(rec, headers), 6), "assumed", "its laminate's and parts' volumes at 1.85 g/cm3 (and copper), 2.0 and 1.2: "
                           "its maker publishes no mass; on 14 of the 15 boards here that have one this reads 0.80 to 1.11 of it, on the other 1.46")
    how = (f"2.54 mm pin headers under the board: {HEADER['insulator']} mm insulator, {round((stand or 8.5) - HEADER['insulator'], 2)} mm pin; the maker's own are not drawn")
    if (rec.get("header") or {}).get("face") == "+z":
        how = how.replace("under", "on top of")
    if rec.get("sockets"):
        F["headers"] = Figure("sockets", kind, src)
        F["header height"] = Figure(rec["sockets"]["height"], kind, src)
    elif own:
        F["headers"] = Figure("fitted", kind, src)
    elif fit is None and rec.get("fitted"):
        F["headers"] = Figure("fitted", "assumed", f"the maker sells it with {rec['fitted']}; {how}")
    elif fit is None:
        F["headers"] = Figure("none", "assumed", "the line does not say pin headers are soldered on; 'with headers' puts them under the board")
    else:
        F["headers"] = Figure("fitted" if fit else "none", "given", f"{told or 'the parts list'}{'; ' + how if fit else ''}")
    if headers:
        F["header height"] = (Figure(rec["header"]["height"], kind, src) if own else Figure(stand, "given", "the parts list") if stand else
                              Figure(HEADER["insulator"] + HEADER["pin"], "assumed", f"how far they stand off the board; {how}"))
    for k in ("watts", "maxTemp"):
        if rec.get(k):
            F[k] = Figure(rec[k][0], "datasheet", rec[k][1])
    if rec.get("version"):
        F["version"] = (Figure(rec["version"], "given", "the parts list") if rec["version"] in _words(said) else
                        Figure(rec["version"], "assumed", f"the line gives no version; this is the {rec['version']} drawing's shape"))
    if rec.get("keepOut"):
        F["keepOut"] = Figure(rec["keepOut"], kind, src)
    mouths, ports = [], []
    for p in rec["ports"]:
        a = assumed.get(f"{p['kind']} height") or (assumed.get("buttons") or assumed.get("part heights") if p["kind"] == "button" else None)
        if p["kind"] in _USE:
            mouths.append(Mouth(id=p["id"], face=p["face"], centre=list(p["at"]), outline=np.round(_section(p["mouth"]), 4).tolist(),
                                connector=None if p["kind"] == "button" else p["kind"], use=_USE[p["kind"]],
                                source=Figure(p["kind"], "assumed", a) if a else Figure(p["kind"], kind, src)))
        if p["kind"] != "button":
            ports.append({"id": p["id"], "at": list(p["at"]), "direction": p["face"]})
    for i, q in enumerate([q for q in rec["parts"] if len(q) > 6 and q[6] == "screen"]):
        up = q[5] > t
        w, h = q[3] - q[0], q[4] - q[1]
        mouths.append(Mouth(id="screen" + (f"-{i + 1}" if i else ""), face="+z" if up else "-z",
                            centre=[round((q[0] + q[3]) / 2, 3), round((q[1] + q[4]) / 2, 3), q[5] if up else q[2]],
                            outline=[[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], use="look",
                            source=Figure("screen", "assumed", f"the whole glass; the lit area inside it is not in {rec['source']}")))
    comp = {}
    screws = [(h, max((k for k in METRIC if float(k[1:]) < h[2] - 0.05), key=lambda k: float(k[1:]), default=None)) for h in rec["holes"]]
    if any(s for _, s in screws):
        comp["mount"] = {"type": "holes", "thickness": t, "holes": [{"at": h[:2], "screw": s, "pad": 0.0, "drill": h[2], "ref": f"H{i + 1}"}
                                                                    for i, (h, s) in enumerate(screws) if s]}
    if ports:
        comp["ports"] = ports
    size = np.round(hi - lo, 2)
    short = []
    if rec.get("measured") and not headers:
        L, W, H, at = rec["measured"]
        F["measured"] = Figure([L, W, H], "datasheet", f"{at} (read {rec['read']}): longest, across, thick, over everything on it")
        ours = (max(size[:2]), min(size[:2]), size[2])
        short = [(n, m, float(q)) for n, m, q in zip(("long", "wide", "thick"), (L, W, H), ours) if m - q > 0.3]
    missing = [{"what": "holes" if k == "holes" else k, "why": v, "ask": "Give the holes' places and size if screws are to go through them."}
               for k, v in (rec.get("says") or {}).items()]
    if sort == "sockets" and headers and not own:
        missing.append({"what": "headers", "why": f"the line says sockets, and they are drawn as pins {stand or 8.5:g} mm long: which side they are on and how tall they are decides the room the board takes",
                        "ask": "Say which side the sockets are on and how tall they are, for example 'sockets on top, 8.5 mm'."})
    missing += [{"what": "a part of the board", "why": v, "ask": "Give its size and height if it stands above the USB socket."} for v in rec.get("missing") or []]
    missing += [{"what": f"{m - q:.1f} mm of how {n} it is", "why": f"its maker measures {m:g} mm over everything and its maker's model is {q:g}: "
                 + ("the leads under the board are not drawn" if n == "thick" else "the USB socket stands further out than drawn, or is measured with its lip"),
                 "ask": "Measure how far " + ("the leads stand out under the board." if n == "thick" else "the USB socket stands past the board's edge.")} for n, m, q in short]
    told = {f.ref for f in F.values()} | {m.source.ref for m in mouths}
    F.update({k: Figure("taken as said", "assumed", v) for k, v in assumed.items() if v not in told})
    return Part(id=board_id, name=str(_line(line, "name") or rec["name"]) if line is not None else rec["name"], kind="dev-board", solid=solid,
                figures=F, mouths=mouths, component=comp, missing=missing, mates=_mates(rec, kind, src, headers))


# ------------------------------------------------------------------ the screws for its holes
_HEADS = re.compile(r"\b(?:button|pan|flat|cap|round|cheese|truss|wafer|countersunk|low[- ]profile|phillips|torx|hex|(?:hex )?socket)[\s-]*(?:head|cap|socket|drive)s?\b", re.I)
_BOARD = re.compile(r"\b(pcbas?|pcbs?|(?:circuit |main ?|mother)?boards?)\b", re.I)
_CASE = set("case housing enclosure shell lid cover back bottom top front base half halves body box seam closure".split())
_PLAIN = set("the and with for into from through mount mounts mounting mounted printed print small large black white steel stainless brass nylon metal plastic part parts unit module "
             "kit set pack type size length long short each alloy oxide zinc plated coated hex drive socket torx degree fully coarse pitch grade class head quantity various low profile screw screws bolt bolts nut nuts washer washers machine thread threaded inch style assembled included layer version".split())


def _nouns(text) -> set:
    """What a line is about: its words of three letters and more, one of several made the same, less those any line may have."""
    return {w[:-1] if w.endswith("s") and not w.endswith("ss") else w for w in re.findall(r"[a-z]{3,}", str(text or "").lower()) if w not in _PLAIN} - _PLAIN


def all_holes(part) -> tuple:
    """(holes, thickness, why one is left out) of a board: every free round hole a screw passes, [{at, drill, screw, pad, ref}], `screw` the largest that passes."""
    from .fasteners import METRIC
    m = part.component.get("mount")
    if isinstance(m, dict) and m.get("type") == "holes":
        return m["holes"], m.get("thickness")
    rows = [h for h in part.value("holes") or [] if "ref" not in h and "why" not in h] if part.kind == "board" else []                # a STEP's, which claim no screw
    size = lambda d: max((k for k in METRIC if float(k[1:]) < d - 0.05), key=lambda k: float(k[1:]), default=None)                      # noqa: E731
    return [{"at": h["at"], "screw": size(h["drill"]), "pad": 0.0, "drill": h["drill"], "ref": f"H{i + 1}"} for i, h in enumerate(rows) if size(h["drill"])], part.value("thickness")


def screws_for(part, lines, own=None, closing=None) -> dict | None:
    """What the list's screws say of a board's holes; None for a board with none.

    {"mount": the brief's entry for screws through them, or None, "how": "given" | "assumed" | None, "why": words, "n": row, "whose": the part that has them, "size", "of"}.
    A hole is where a screw can go, not proof that one goes from there into the housing: the four M2 holes of ESPHome's room sensor are its speaker box's. So the
    list settles it, in this order: a row of screws said to be the board's; one said to be another part's that goes on the board; the row that closes the housing
    (`closing`), when it names the board; a row that says nothing, of the holes' own size and enough for them, which is assumed; and with none of these no screw is drawn.
    own: the board's line; lines: the whole list."""
    from .fasteners import METRIC
    holes, t = all_holes(part)
    nuts = [h for h in part.value("nuts") or [] if h.get("screw")]
    if not holes and not nuts:
        return None
    own_words = _nouns(_line(own, "name")) | {"pcb", "pcba", "board"} if own is not None else {"pcb", "pcba", "board"}
    # each other line by every cell of its row, since the thing's own name is not always in the column read as one; then, less surely, by any word of its name
    rest = [k for k in lines if k is not own and _line(k, "role") in ("place", "printed", "unknown")]
    cells = [(k, c.strip(), _nouns(c) - own_words) for k in rest for c in str(_line(k, "text") or _line(k, "name") or "").split("|")]
    cells = [(k, c, w) for k, c, w in cells if w - _CASE]
    named = [(k, str(_line(k, "name")), (_nouns(_line(k, "name")) - own_words) - _CASE) for k in rest]
    spot, rows = {h["screw"] for h in holes} | {h["screw"] for h in nuts}, []
    for li in lines:
        th, text = _line(li, "thread"), _HEADS.sub(" ", str(_line(li, "text") or _line(li, "name") or ""))
        if _line(li, "role") != "fastener" or not th or not re.search(r"\b(screws?|bolts?)\b", text, re.I) or re.search(r"\bwood\b|\bset screw", text, re.I):
            continue
        size = f"M{float(th[0]):g}"
        fits = [h for h in holes if size in METRIC and float(th[0]) < h["drill"] - 0.05 and METRIC[size][1] > h["drill"] + 0.4]
        words = _nouns(text)
        whose, its = next(((k, c) for k, c, w in cells if w <= words), None) or next(((k, c) for k, c, w in named if w & words), (None, None))
        blank = re.search(r"\bscrews\b", text, re.I) and (_line(li, "quantity") or 1) == 1                                             # "Speaker enclosure screws", and no number
        # says: words that are about something, so the row is not silent: "2 for the adjustable dovetail mount"
        rows.append({"li": li, "says": bool(words - own_words), "n": _line(li, "n"), "size": size, "long": th[1], "fits": fits, "board": bool(_BOARD.search(text) or words & (own_words - _CASE)), "whose": its,
                     "onto": whose is not None and bool(_BOARD.search(f"{text} {_line(whose, 'text') or ''}")), "enough": blank or (_line(li, "quantity") or 1) >= len(fits),
                     "closes": li is closing or bool(re.search(r"\bclos(?:es?|ing|ure)\b", text, re.I)), "nuts": [h for h in nuts if h["screw"] == size]})

    def mount(r, how, why):
        m = {"type": "holes", "thickness": t, "holes": [{**{k: h[k] for k in ("at", "pad", "drill", "ref")}, "screw": r["size"]} for h in r["fits"]]}
        if r["long"] and r["long"] - t >= float(r["size"][1:]):
            m["threadLength"] = round(r["long"] - t, 2)
        return {"mount": m, "how": how, "why": why, "n": r["n"], "whose": None, "size": r["size"], "of": len(r["fits"])}
    said = lambda r: f"row {r['n']}: \"{str(_line(r['li'], 'text') or _line(r['li'], 'name'))[:90]}\""                                  # noqa: E731
    short = lambda r: r["long"] and r["fits"] and r["long"] - t < float(r["size"][1:])                                                    # noqa: E731
    none = {"mount": None, "how": None, "n": None, "whose": None, "size": next(iter(sorted(spot)), None), "of": len(holes)}
    if not holes:
        r = next((r for r in rows if r["closes"] and r["nuts"]), None)
        return {**none, "of": len(nuts), "nuts": True, **({"how": "given", "n": r["n"], "why": said(r) + f"; its {len(nuts)} soldered {r['size']} nuts take them"} if r else
                                                         {"why": f"{len(nuts)} {nuts[0]['screw']} nuts are soldered on it and no screw on the list is said to go in them"})}
    for r in rows:
        if r["board"] and not r["whose"] and not r["closes"] and r["fits"] and r["enough"] and not short(r):
            return mount(r, "given", said(r))
    for r in rows:
        if r["onto"] and r["fits"] and r["size"] in spot:
            return {**none, "how": "assumed", "whose": r["whose"], "n": r["n"], "why": f"{said(r)}, as big as its holes, and the list has the {r['whose']} on the board"}
    for r in rows:
        if r["closes"] and r["fits"] and r["board"] and r["size"] in spot:
            return {**none, "how": "assumed", "whose": "the screws that close the housing", "n": r["n"], "why": said(r)}
    for r in rows:
        if r["fits"] and not r["says"] and not r["whose"] and not r["closes"] and r["enough"] and not short(r) and r["size"] in spot:
            return mount(r, "assumed", f"{said(r)}: the list does not say what they hold; they are the size of its holes and enough for them")
    few = next((r for r in rows if r["fits"] and not r["whose"] and not r["closes"] and (r["board"] or not r["says"] and r["size"] in spot) and (short(r) or not r["enough"])), None)
    return {**none, "why": "the list has no screws for them" + ("" if few is None else f": row {few['n']}'s are {few['long']:g} mm long and the board is {t:g} thick" if short(few) else
                                                               f": row {few['n']} has {_line(few['li'], 'quantity')} for {len(few['fits'])} holes")}


# ------------------------------------------------------------------ a list beside its board
class OnBoard(list):
    """The lines that are on the board, in the list's order, with

    part: the board as a Part; `component` is an enclosure component's `kicad` entry, with what the list settled
    matched: [{"n", "name", "refs"}]; settled: [{"ref", "what", "value", "was", "from"}], each thing the list told that the file did not
    list_only, board_only: references on one side only, {"ref": line name or footprint}
    conflicts: [{"ref", "list", "board"}], a line and a footprint that cannot be the same part: nothing was taken from the line
    not_fitted: references the list says are left off; before, after: {"heights assumed", "masses estimated", "sockets untyped"} counts."""
    part: Part | None = None

    def __init__(self, lines=()):
        super().__init__(lines)
        self.matched, self.settled, self.conflicts, self.not_fitted = [], [], [], []
        self.list_only, self.board_only, self.before, self.after = {}, {}, {}, {}


_REF = re.compile(r"^([A-Za-z_]+)(\d+)$")
_CHIP = re.compile(r"(?<!\d)(01005|0201|0402|0603|0805|1206|1210|1812|2010|2512)(?!\d)")
_DNP = re.compile(r"\b(DNP|DNF|DNI|do not (?:populate|place|fit)|not (?:fitted|populated|placed)|no[- ]?pop)\b", re.I)


# a list of the whole product numbers its own rows (H1 a standoff, W1 a cable), and those numbers can be references on the board too
_LOOSE = re.compile(r"\b(screws?|bolts?|nuts?|standoffs?|spacers?|washers?|foot|feet|fan|heat ?sinks?|cables?|jumper wires?|wires|batter(y|ies)|lipo|li-?po|"
                    r"18650|enclosure|housing|case|tape|magnets?|lens|knobs?|keycaps?|power supply|psu|sticker|filament)\b", re.I)
_SOLDERED = re.compile(r"holder|connector|clip|header|socket|receptacle|terminal|charg|control|driver|monitor|protect|\bic\b|\bsm[dt]\b|jst|\bpads?\b", re.I)


def _refs(line) -> list:
    """A line's references, ranges (R1-R4) spelled out."""
    raw = _line(line, "refs") or []
    if isinstance(raw, str):
        raw = re.split(r"[,;\s]+", raw)
    out = []
    for r in raw:
        r = str(r).strip()
        m = re.match(r"^([A-Za-z_]+)(\d+)\s*(?:-|\u2013|\.\.)\s*([A-Za-z_]*)(\d+)$", r)
        if m and m.group(3) in ("", m.group(1)) and 0 < int(m.group(4)) - int(m.group(2)) < 500:
            out += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
        elif r:
            out.append(r)
    return list(dict.fromkeys(out))


def _board_refs(path) -> dict:
    """{reference: footprint name} of everything on a board, holes and test points too."""
    from .kicad import _all, _props, parse_sexpr
    with open(path, encoding="utf-8", errors="ignore") as f:
        root = parse_sexpr(f.read())
    out = {}
    for fp in _all(root, "footprint") + _all(root, "module"):
        out.setdefault(str(_props(fp).get("Reference", "?")), str(fp[1]))
    return out


def _line_height(line, ref):
    """(mm, where from) a line gives for one part's height, or None: said in words, in its size, or by its package's name."""
    from .kicad import _name_height
    text = " ".join(str(_line(line, k) or "") for k in ("name", "text", "mpn"))
    m = (re.search(r"\b(?:height|H)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*mm\b", text, re.I) or re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*mm\s*(?:H\b|high\b|tall\b|height\b)", text, re.I))
    if m:
        return float(m.group(1)), "the list's words"
    size = _line(line, "size")
    if size and len(size) == 3 and all(size):
        return float(size[2]), "the list's size"
    for w in re.split(r"[\s,;|]+", text):
        if re.search(r"\d[_\-x]|[_\-]", w):
            h, why = _name_height(w)
            if h:
                return float(h), f"package {w}: {why}"
    chip, kind = _CHIP.search(text), {"C": "C", "R": "R", "L": "L", "FB": "L"}.get((_REF.match(ref) or [0, ""])[1])
    if chip and kind and chip.group(1) != "01005":
        code = chip.group(1)
        from .kicad import _CHIP_C, _CHIP_L, _CHIP_R
        h = {"C": _CHIP_C, "R": _CHIP_R, "L": _CHIP_L}[kind].get(code)
        if h:
            return h, f"package {code}: the size's largest thickness"
    return None


def _disagree(line, part_or_name, value=""):
    """Why a line cannot be the footprint its reference names, or None: a chip of another size, a socket of another kind."""
    from .kicad import _connector_type
    text = " ".join(str(_line(line, k) or "") for k in ("name", "text", "mpn"))
    fp = str(part_or_name).split(":")[-1]
    a, b = set(_CHIP.findall(text)), set(_CHIP.findall(re.sub(r"_\d{4}Metric", "", fp)))
    if len(a) == 1 and len(b) == 1 and a != b:
        return next(iter(a)), next(iter(b))
    ka, kb = _connector_type(_line(line, "name"), _line(line, "mpn")), _connector_type(fp)
    if ka and kb and ka != kb:
        return ka, kb
    return None


def on_board(lines, board, known=None, base_dir=None):
    """(on, off): the lines soldered to a board, as an OnBoard, and the rest, for a parts list beside its .kicad_pcb.

    board: the file, or a brief's `kicad` entry ({file, models, ...}), whose own figures win. known: line -> Part or None, for what a part number
    tells (default: partlib's, where it is there). A line's `mass` is one piece's."""
    from .kicad import _connector_type, _kicad_opts, board_manifold, load_board
    if known is None:
        try:
            from .partlib import find as known
        except ImportError:
            known = lambda _line: None
    opts = _kicad_opts({"kicad": board if isinstance(board, dict) else str(board)})
    if base_dir and not os.path.isabs(opts["file"]):
        opts["file"] = os.path.join(base_dir, opts["file"])
    first = load_board({"kicad": opts})
    refs, by = _board_refs(opts["file"]), {p["ref"]: p for p in first["parts"]}
    on, off, taken = OnBoard(), [], {}
    heights, masses, conns = {}, {}, {}
    for line in lines:
        mine = _refs(line)
        hit = [r for r in mine if r in refs]
        if not hit:
            off.append(line)
            on.list_only.update({r: str(_line(line, "name") or "") for r in mine})
            continue
        words = str(_line(line, "name") or "")
        if _LOOSE.search(words) and not _SOLDERED.search(words):
            off.append(line)
            on.conflicts += [{"ref": r, "list": f"{words}: nothing that is soldered, so it is not that part and is still to place", "board": refs[r]}
                             for r in hit if not re.search(r"MountingHole", refs[r])]
            continue
        on.list_only.update({r: words for r in mine if r not in refs})
        on.append(line)
        on.matched.append({"n": _line(line, "n"), "name": _line(line, "name"), "refs": hit})
        if _DNP.search(" ".join(str(_line(line, k) or "") for k in ("name", "text"))):
            on.not_fitted += hit
            continue
        told, asked = None, False
        for r in hit:
            if r in taken:
                on.conflicts.append({"ref": r, "list": f"lines {taken[r]} and {_line(line, 'n')} both have it", "board": refs[r]})
                continue
            taken[r] = _line(line, "n")
            bad = _disagree(line, refs[r])
            if bad:
                on.conflicts.append({"ref": r, "list": bad[0], "board": f"{bad[1]} ({refs[r]})"})
                continue
            p = by.get(r)
            if p is None:
                continue
            needs = p["heightFrom"] == "assumed" or p["massFrom"].startswith("estimate") or (p["family"] == "connector" and not p["connector"]["type"])
            if needs and not asked:
                asked, told = True, known(line)
            fig = told.figures if told is not None else {}
            if p["heightFrom"] == "assumed":
                h = _line_height(line, r)
                if h is None and "size" in fig and fig["size"].kind != "assumed" and len(fig["size"].value) == 3:
                    h = float(fig["size"].value[2]), fig["size"].ref or fig["size"].kind
                if h:
                    heights[r] = h[0]
                    on.settled.append({"ref": r, "what": "height", "value": h[0], "was": p["height"], "from": h[1]})
            if p["massFrom"].startswith("estimate"):
                g = (float(_line(line, "mass")) * 1e3, "the parts list") if _line(line, "mass") else (
                    (fig["mass"].value * 1e3, fig["mass"].ref) if "mass" in fig and fig["mass"].kind != "assumed" else None)
                if g:
                    masses[r] = g[0]
                    on.settled.append({"ref": r, "what": "mass", "value": round(g[0] * 1e-3, 7), "was": p["mass"], "from": g[1]})
            sock = _connector_type(_line(line, "name"), _line(line, "mpn"), _line(line, "text")) if re.match(r"^(J|P|CN|X|K|CON|USB|SD|H)", r) else None
            sock = sock or (told.mouths[0].connector if told is not None and told.mouths else None)
            if sock and not (p.get("connector") or {}).get("type"):
                conns[r] = {"type": sock}
                on.settled.append({"ref": r, "what": "socket", "value": sock, "was": None, "from": "the parts list"})
    bare = re.compile(r"MountingHole|Fiducial|TestPoint|TP[-_]|Jumper|Logo|NetTie|Symbol", re.I)
    on.board_only = {r: f for r, f in refs.items() if r not in taken and r not in on.not_fitted and r in by and not bare.search(f)}
    opts["heights"] = {**heights, **(opts.get("heights") or {})}
    opts["masses"] = {**masses, **(opts.get("masses") or {})}
    opts["connectors"] = {r: {**conns.get(r, {}), **(opts.get("connectors") or {}).get(r, {})} for r in {**conns, **(opts.get("connectors") or {})}}
    opts = {k: v for k, v in opts.items() if v not in ({}, None)}
    after = load_board({"kicad": opts}) if heights or masses or conns else first
    on.before, on.after = _unknowns(first), _unknowns(after)
    on.part = _board_part(after, opts, board_manifold, refs)
    return on, off


def _unknowns(b):
    return {"heights assumed": sum(p["heightFrom"] == "assumed" for p in b["parts"]),
            "masses estimated": sum(p["massFrom"].startswith("estimate") for p in b["parts"]),
            "sockets untyped": sum(p["family"] == "connector" and not p["connector"]["type"] for p in b["parts"])}


# a round hole that is no screw's, by its footprint's name: what a board is lined up by on a machine, in a jig or on a pin
_NO_SCREW = re.compile(r"tool|fiduc|align|locat|dowel|(?<![a-z])peg|(?<![a-z])jig|(?<![a-z])npth(?![a-z])|break|mouse", re.I)


def _holes_of(b, names) -> list:
    """Every drilled hole kicad.py calls a mounting hole: {at, drill, pad, plated, ref, screw, near?, why?}. `screw` is None where no screw goes, and `why` says what
    the hole is instead; near: the part that stands where the screw's head or sleeve would, which kicad.py measures."""
    from .kicad import _inside
    out = []
    for h in b["holes"]:
        on = next((p["ref"] for p in b["parts"] if _inside(np.asarray([h["at"]], float), np.asarray(p["plan"], float))[0]), None)
        why = ("its footprint is " + names[h["ref"]] if _NO_SCREW.search(names.get(h["ref"], "").split(":")[-1]) else f"{on} stands over it" if on else
               None if h["screw"] else f"{h['drill']:g} mm passes no ISO screw")
        near = next((re.search(r"\): (\S+ is [\d.]+ mm from its centre)", w) for w in b["warnings"] if w.startswith(f"{h['ref']} (") and "from its centre" in w), None)
        out.append({k: h[k] for k in ("at", "drill", "pad", "plated", "ref")} | {"screw": None if why else h["screw"]} | ({"why": why} if why else {"near": near[1]} if near else {}))
    return out


def _board_part(b, opts, solid, names=None):
    import trimesh

    from .kicad import ports
    m = solid(b).to_mesh()
    mesh = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    src = os.path.basename(b["file"])
    guess = [p["ref"] for p in b["parts"] if p["heightFrom"] == "assumed"]
    F = {"size": Figure(np.round(np.ptp(mesh.bounds, axis=0), 2).tolist(), "cad", src), "board": Figure(b["size"][:2], "cad", src),
         "thickness": Figure(b["thickness"], "cad", f"{src}, {b['thicknessFrom']}"),
         "mass": Figure(round(b["mass"] + sum(p["mass"] for p in b["parts"]), 6), "assumed",
                        "the laminate and each part's volume at its kind's density (docs/KICAD.md), less those with a mass of their own")}
    if guess:
        F["heights"] = Figure(guess, "assumed", "3 mm each: no model, no Height field, no package known by name, and the list gives none")
    mouths = []
    for p in b["parts"]:
        c = p.get("connector") or {}
        if not c.get("type") or not isinstance(c.get("out"), str):
            continue
        k = "xyz".index(c["out"][1])
        u, v = [i for i in range(3) if i != k]
        P = np.column_stack([np.asarray(p["plan"], float), np.zeros(len(p["plan"]))])
        lo, hi = P.min(0), P.max(0)
        lo[2], hi[2] = p["z"]
        a, z = (hi[u] - lo[u]) / 2, (hi[v] - lo[v]) / 2
        cen = (lo + hi) / 2
        cen[k] = c["mouth"][k]
        mouths.append(Mouth(id=p["ref"], face=c["out"], centre=np.round(cen, 4).tolist(), outline=np.round([[-a, -z], [a, -z], [a, z], [-a, z]], 4).tolist(),
                            connector=c["type"], use="reach" if c["type"] == "microsd" else "plug",
                            source=Figure(c["type"], "assumed", "the footprint's width and height; the shell's own section is not in the board file "
                                                               "(portopenings.outline has the standard's)")))
    # what else a housing needs of it, as kicad.enclosure_components gives it to a brief that names the file itself; here the board is one part, so its heat is one number
    comp, holes = {"kicad": opts}, _holes_of(b, names or {})
    if holes:
        F["holes"] = Figure(holes, "cad", src)
    if any(h["screw"] for h in holes):
        comp["mount"] = {"type": "holes", "thickness": b["thickness"], "holes": [{k: h[k] for k in ("at", "screw", "pad", "drill", "ref")} for h in holes if h["screw"]]}
    out = [p["ref"] for p in b["parts"] if isinstance((p.get("connector") or {}).get("out"), str)]
    if out:
        from .kicad import ports
        comp["ports"] = ports(b, out)
    cu = b["copper"]
    F["conductivity"] = Figure(b["conductivity"], "assumed", f"along the board: {src}'s {cu['layers']} copper layers, {cu['thickness']:g} mm together, {100 * cu['fill']:g}% filled, in FR4 (docs/KICAD.md)")
    warm = [p for p in b["parts"] if p.get("watts")]
    told = opts.get("power") or {}
    if warm:
        F["watts"] = Figure(round(sum(p["watts"] for p in warm), 5), "given" if any(p["ref"] in told for p in warm) else "cad",
                            f"{src}: " + ", ".join(f"{p['ref']} {p['watts']:g}" for p in warm) + " W, spread over the board")
    limit = [(p["maxTemp"], p["ref"]) for p in b["parts"] if p.get("maxTemp") is not None]
    if limit:
        F["maxTemp"] = Figure(float(min(limit)[0]), "cad", f"{src}: {min(limit)[1]}'s, the lowest of its parts'")
    owed = [h for h in b["heatSources"] if h["watts"] is None]
    missing = [] if not owed else [{"what": "watts", "why": f"{src} gives no power for " + ", ".join(f"{h['ref']} ({h['kind']})" for h in owed[:6]) + f"{' and more' if len(owed) > 6 else ''}, which turn power into heat; "
                                    + (f"only {', '.join(p['ref'] for p in warm)} is counted" if warm else "so no heat is checked"), "ask": "How many watts does the whole board give off in use?"}]
    return Part(id=os.path.splitext(src)[0], name=src, kind="pcb", solid=mesh, figures=F, mouths=mouths, component=comp, missing=missing, mates=_board_mates(b, src))


def _board_mates(b, src) -> list:
    """The 2.54 mm headers and sockets another board goes onto or into, by KiCad's own names for them; pin 1 is pad 1."""
    out = []
    for p in b["parts"]:
        m = re.search(r"(PinHeader|PinSocket)_\d+x\d+_P2\.54mm_Vertical", p["footprint"])
        pads = {q["num"]: q["at"] for q in p["pads"] if q["num"].isdigit()}
        if not m or len(pads) < 4:
            continue
        up, male = p["side"] == "top", m.group(1) == "PinHeader"
        face = p["z"][0] if up else p["z"][1]                              # the board's own, which its insulator stands on
        z = face + (1 if up else -1) * (HEADER["insulator"] if male else p["height"])
        pins = {k: [round(q[0], 4), round(q[1], 4), round(z, 4)] for k, q in pads.items()}
        how = f"a 2.54 mm pin header's insulator, {HEADER['insulator']} mm (kicad.py)" if male else f"{p['ref']} stands {p['height']:g} mm ({p['heightFrom']})"
        P = np.array(list(pins.values()))
        out.append(Mate(p["ref"], "header", "+z" if up else "-z", np.round((P.min(axis=0) + P.max(axis=0)) / 2, 4).tolist(), male, list(pins.values()), pins.get("1"),
                        Figure(HEADER["insulator"] if male else p["height"], "assumed" if male or p["heightFrom"] == "assumed" else "cad", f"{src}: {how}")))
    return out
