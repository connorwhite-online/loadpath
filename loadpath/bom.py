"""Read a parts list as a person has it, and sort every line by what it is to a housing.

`read_bom` takes a CSV or TSV, a Markdown table or bullet list, JSON, a KiCad BOM export or plain lines ("2x M2x5 screw")
and gives one `Line` per part, with a role, a reason for it, and the quantity, references, part number, maker, size and
mass from whichever column or words hold them. `resolve` turns the lines to be placed into `partrecord.Part`s.

| role | what it is | placed |
|---|---|---|
| place | takes room of its own inside the housing or in its wall: a battery, a board, a display, a magnet | yes |
| on-board | soldered to a board on the list, or plugged into it: a resistor, a header, a memory card | with its board |
| fastener | screws, nuts, inserts, standoffs | by whatever joins the housing |
| cable | wires and cables | routed, not placed |
| printed | made for this product: covers, frames, brackets, or a file of one | the form replaces it |
| consumable | tape, glue, solder, filament | no |
| tool | used to build it or beside it, never in it: an iron, a wall charger | no |
| unknown | nothing here says; `ask` is the question | no, and it is listed as missing |

How a line is sorted. A reference (R1) or a footprint puts a part on a board, unless it is a thing that only plugs in there
(a display, a cell, a speaker), is held by the wall ("panel-mount"), or has a word where the reference stands ("Enclosure").
A package column's "Module" or "Pouch" is no footprint. A value or a package name as KiCad, Eagle, Altium or EasyEDA write it
(4k7, R-EU_R0603, RESC3216X65N, SOT-23) says the same where there is no reference. Otherwise the last noun of the name's
first phrase says what it is: a "battery charger" is a charger, a "speaker wire" is a wire, a "rocker switch (KCD1, panel
mount)" is a switch. Then the list's own type column, the rest of the name, the notes, and last the heading it stands under.
Under "printed parts" the heading comes first.

What needs no place inside is not asked about: a second product on the same list, a heading that carries a row number, a strap,
rubber feet, a gasket, a flexible circuit. `Line.apart` says what such a line was taken to be and by what (`_set_apart`), and
`resolve` lists each one as assumed.

A part taken as soldered when it is not goes without a word, which is the worst this can do. So where only the rest of the list
says it is (switches beside a bare PCB and the resistors for it), `Line.inferred` has the reason and `resolve` lists it, and a
plug named for a cell that no line lists (`Line.plug`) is asked about. A row that names several things becomes one line for each.

Nothing is dropped. What the list holds besides parts (headings, totals, remarks) is in `Bom.skipped` with the reason, so
every line of the source is in one or the other. Nothing is read by guess: a size with no unit is taken as mm and says so in
`Line.notes`; a mass with no unit is not read at all; a quantity nobody gave is 1 and says so.

Checked on 647 rows of 30 published lists (a pendant, keyboards, robots, handhelds, a drone, KiCad exports), each
sorted by hand before the rules saw it. On the 380 rows of the 22 lists it had not been tuned on, the first run gave the right
role to 344 (90.5%), asked about 10 (2.6%), was wrong on 18 (4.7%) and left 8 (2.1%) out of the list as standing under
another heading; since then a table with quantities is always read, and what those runs got wrong was mended by its cause.
Now it is right on 642 (99.2%).

Then on 19 more (#274), sorted by hand first. On nine of them, 200 rows nobody had tuned on, the first read was right on 191, with
6 parts lost to a board (foot switches on a pin header, a stick and a cable whose "reference" was a word), against 187 and 7 for
the version before; those causes are mended, and all 491 rows of the 19 are right now.

Then on 7 more, written by hand and laid out as people lay out a spreadsheet, each read cold before anything was mended for it: 208 of 273 rows
right, 15 asked about, 28 wrong and 22 lost to a board. That, not the scores above, is what to expect of a list like them. Mending the first four by
their causes did nothing for the next three (72 of 89 before, 71 after). All but one misspelt row of the 273 are right now. Remarks of a long document still come out as parts
now and then. tests/test_bom.py holds the lists whose licence lets them be kept here
(tests/data/bom/SOURCES.md) and what it must get right on them.
"""
from __future__ import annotations

import copy
import csv
import dataclasses
import html
import importlib
import io
import json
import os
import re
from dataclasses import dataclass, field

from .partrecord import Figure, Part

__all__ = ["ROLES", "Line", "Bom", "read_bom", "resolve"]

ROLES = ("place", "on-board", "fastener", "cable", "printed", "consumable", "tool", "unknown")


@dataclass
class Line:
    """One part of the list. The first eleven fields are what every provider may count on."""
    n: int                          # row in the source, counted from 1 as an editor shows it
    name: str                       # as the list has it
    text: str                       # all of the row's words but its links and prices
    quantity: int = 1
    refs: list = field(default_factory=list)
    mpn: str | None = None
    maker: str | None = None
    size: list | None = None        # [mm, mm, mm] in the list's order; a disc is [d, d, h] and `round`
    mass: float | None = None       # kg, each
    file: str | None = None
    raw: dict = field(default_factory=dict)
    role: str = "unknown"
    why: str = ""
    kind: str | None = None         # what it was sorted as: "battery", "usb", "screw", ...
    ask: str | None = None          # the question, where the list does not say what it is
    notes: list = field(default_factory=list)   # [{"what", "value", "from"}] read with something taken for granted
    round: bool = False
    thread: list | None = None      # [mm across, mm long or None]: M2x5 is [2.0, 5.0]
    capacity: float | None = None   # mAh
    section: str | None = None
    optional: bool = False
    choice: str | None = None       # the heading, where the list gives it as one of several ways to build
    fitted: bool = True             # False: the list marks it "do not populate"
    inferred: str | None = None     # what the rest of the list shows, where that and not its own row puts it on a board
    plug: str | None = None         # the thing off the board that this connector is named for: "battery" of J5, "LIPO 3.7V"
    within: int | None = None       # row of the holder these cells sit in
    apart: str | None = None        # why no room is kept for it and nothing is asked: what it was taken to be, and by what

    def note(self, what, value, source):
        self.notes.append({"what": what, "value": value, "from": source})


class Bom(list):
    """The lines, and `skipped`: [(row, text, reason)] of everything in the source that is not a part."""

    def __init__(self, lines=(), skipped=()):
        super().__init__(lines)
        self.skipped = list(skipped)


# ---- numbers and units -------------------------------------------------------------------------------------------------

_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4, "m": 1000.0}
_KG = {"g": 1e-3, "gram": 1e-3, "grams": 1e-3, "kg": 1.0, "oz": 0.028349523125, "lb": 0.45359237, "lbs": 0.45359237, "mg": 1e-6}
_N = r"(\d+(?:[.,]\d+)?|\.\d+)"
_LU = r"(mm|cm|inches|inch|in(?![a-z])|\")?"
_SIDE = r"(?:(?:[LWHTDd]|OD|ID|dia\.?)\s*[:=]?\s*)?"
_DIMS = re.compile(rf"(?<![A-Za-z0-9.])([LWHTDdØΦ]?)\s*{_N}\s*{_LU}\s*([LWHTD]?)\s*x\s*([LWHTDd]?)\s*{_N}\s*{_LU}\s*([LWHTD]?)"
                   rf"(?:\s*x\s*([LWHTDd]?)\s*{_N}\s*{_LU}\s*([LWHTD]?))?(?![\w.]*\d)")
_THREAD = re.compile(r"(?<![A-Za-z0-9.])C?M\s?(\d{1,2}(?:\.\d+)?)(?![\d.]*[A-Za-wyz])((?:\s*x\s*(?:L|OD)?\s*\d+(?:\.\d+)?\s*(?:mm)?(?![\w.]))*)")
_ROUND = re.compile(r"\b(round|circular|disc|disk|diameter|dia|cylind\w*)\b|[ØΦ⌀]", re.I)


def _num(s):
    return float(s.replace(",", "."))


def _plain(s):
    """Times signs, quote marks and dashes in one spelling, so one pattern reads them all."""
    s = re.sub(r"(?<=[\d\s\"mcL])[×✕*](?=\s*[\dLWHTDdO.])", "x", s)
    s = re.sub(r"(?<=\d)\s*X\s*(?=[\d.])", "x", s)
    return s.replace("×", "x").replace("”", '"').replace("″", '"').replace("“", '"').replace("''", '"').replace("µ", "u").replace("μ", "u").replace("–", "-").replace("⌀", "Ø")


def _read_size(text, unit=None):
    return next(_sizes(text, unit), None)


def _sizes(text, unit=None):
    """(size [mm]*3, round, unit said) of each body the words give all three lengths of.

    `unit` is one the column's header states. Two lengths are a body only for a disc: D25.5 x H5.5, or a round part's 20 x 3."""
    t = _THREAD.sub(" ", _plain(text))
    for m in _DIMS.finditer(t):
        a, b, c = m.group(2), m.group(6), m.group(10)
        units = [m.group(3), m.group(7), m.group(11)]
        said = [u for u in units if u]
        lab = [(m.group(i) or m.group(j) or "") for i, j in ((1, 4), (5, 8), (9, 12))]
        last = said[-1] if said else unit
        f = [_MM[u or last or "mm"] for u in units]
        v = [_num(a) * f[0], _num(b) * f[1]] + ([_num(c) * f[2]] if c else [])
        v = [round(x, 4) for x in v]
        if c:
            if lab[0] in ("D", "Ø", "Φ") and lab[2] in ("H", "T", "L") and lab[1] in ("d", ""):
                yield [v[0], v[0], v[2]], True, bool(last)          # a ring: outside, bore, height
            elif last or max(v) <= 1000 and min(v) < 100:           # else pixels, not a body
                yield v, False, bool(last)
        elif lab[0] in ("D", "Ø", "Φ") and lab[1] in ("H", "T", "L", "") or (last and lab == ["", "", ""] and _ROUND.search(text)):
            yield [v[0], v[0], v[1]], True, bool(last)


_PITCH = {1.6: 0.35, 2.0: 0.4, 2.5: 0.45, 3.0: 0.5, 4.0: 0.7, 5.0: 0.8, 6.0: 1.0, 8.0: 1.25, 10.0: 1.5, 12.0: 1.75}     # coarse, ISO 261


def _read_thread(text):
    """([mm, mm or None], note) of the first metric thread."""
    found = list(_THREAD.finditer(_plain(text)))
    if not found:
        return None
    m = max((f for f in found if f.group(1) == found[0].group(1)), key=lambda f: (bool(f.group(2)), -f.start()))
    rest = re.findall(r"(L|OD)?\s*(\d+(?:\.\d+)?)", m.group(2))
    d = float(m.group(1))
    plain = [float(v) for k, v in rest if k != "OD"]
    if plain and plain[0] == _PITCH.get(d):                         # "M5 x 0.8 mm thread", "M3 x 0.5 x 10"
        plain = plain[1:]
    if len(plain) == 1:
        return [d, plain[0]], None
    return [d, None], (f"{m.group(0).strip()}: which is its length and which its outside diameter is not said" if plain else None)


def _read_mass(text, header_unit=None, column=False):
    """(kg, approximate) in the words, or None. In free words only grams and ounces count: "20 kg" there is a servo's pull or a load cell's range."""
    m = re.search(rf"([±~≈]?)\s*(?<![\w.]){_N}\s*(kg|grams?|g|oz|lbs?|mg)(?![\w-])", text, re.I)
    if m and m.group(1) != "±":
        u = m.group(3).lower()
        named = re.search(r"\b(weigh\w*|mass)\b", text, re.I)
        if column or named or u in ("g", "gram", "grams", "oz"):
            return _num(m.group(2)) * _KG[u], m.group(1) in ("~", "≈")
    if column and header_unit in _KG and (m := re.fullmatch(rf"\s*([~≈]?)\s*{_N}\s*", text)):
        return _num(m.group(2)) * _KG[header_unit], bool(m.group(1))
    return None


_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a pair of": 2}
_NOT_COUNT = (r"(?:mm|cm|in|inch|inches|v|a|w|ma|mah|ah|ohms?|k|r|m|pin|pins|pos|position|awg|way|ch|channel|axis|bit|digit|key|mp|mhz|ghz|hz|gb|mb|"
              r"s|cell|kg|g|oz|uf|nf|pf|uh|mil|degree|deg|conductor|segment|port|wire|row|row|layer|x)\b|[\"%°Ω\-/.]")


def _quantity_cell(s):
    """(count, note) of a quantity cell, or (None, note) when it holds none."""
    t = s.strip().strip("*")
    m = re.search(r"(\d+)\s*(?:are\s+)?(?:needed|required|used)", t, re.I)
    if m:
        return int(m.group(1)), (f"{t!r} on the list" if t != m.group(1) else None)
    m = re.fullmatch(r"[~≈]?\s*(\d+)\s*(?:-|–|to|or)\s*(\d+)\b.*", t)
    if m:
        return int(m.group(2)), f"{t!r} on the list: the larger"
    m = re.match(r"([~≈]|about |approx\.? )?\s*(?:x\s*)?(\d+(?:[.,]\d+)?)", t, re.I)
    if not m:
        return None, (f"{t!r} on the list is not a number" if t and t not in "-–?" else None)
    v = _num(m.group(2)) if "," not in m.group(2) else float(m.group(2).replace(",", ""))
    q = max(1, int(v + 0.999)) if v else 0
    rest = t[m.end():].strip(" x.×")
    if m.group(1):
        return q, f"{t!r} on the list is not exact"
    if rest and not re.fullmatch(r"(pcs?|pieces?|ea|each|units?|off|sets?|pairs?)\.?", rest, re.I):
        return q, f"{t!r} on the list"
    if re.match(r"pairs?", rest, re.I):
        return 2 * q, f"{t!r} on the list"
    return q, None


def _quantity_words(name):
    """(count or None, the name without it) from "2x M2x5 screw", "46 key switches", "Magnet x4", "Speaker (2 pcs)"."""
    t = re.sub(r"^\(?optional\)?\s*[,:-]\s*", "", name.strip(), flags=re.I)
    m = re.match(r"\d{1,4}\s*[x×]?\s*(?:-|–|to)\s*(\d{1,4})\s*[x×]\s+(?=\S)", t, re.I)
    if m:
        return int(m.group(1)), t[m.end():].strip()
    m = re.match(r"(\d{1,4})\s*(?:[x×]|pcs\.?|pc\.?|pieces(?: of)?|off|no\.)\s+(?=\S)|(\d{1,4})\s*[x×](?=[A-Za-z(])", t, re.I)
    if m:
        return int(m.group(1) or m.group(2)), t[m.end():].strip()
    m = re.match(rf"(\d{{1,3}})\s+(?!{_NOT_COUNT})(?=\S)", t, re.I)
    if m and not re.match(r"\d+(\.\d+)?\s*[x×]\s*\d", t):
        return int(m.group(1)), t[m.end():].strip()
    m = re.match(r"(one|two|three|four|five|six|seven|eight|nine|ten|a pair of)\s+", t, re.I)
    if m:
        return _WORDS[m.group(1).lower()], t[m.end():].strip()
    m = re.search(r"[\s,;:(\[-]*\b(?:qty|quantity)\.?\s*[:=]?\s*(\d+)\)?\s*$|[\s,(\[]+(\d{1,4})\s*(?:pcs|pieces|off|ea)\.?[)\]]?\s*$", t, re.I)
    if m:
        return int(m.group(1) or m.group(2)), t[:m.start()].strip()
    m = re.search(r"\(\s*[x×]?\s*(\d{1,3})\s*[x×]?\s*\)\s*$|(?<![\dM.])\s[x×]\s?(\d{1,3})\s*$", t)
    if m and not re.search(r"(?:\bM\d+(?:\.\d+)?|\d|mm)\s*$", t[:m.start()]):
        return int(m.group(1) or m.group(2)), t[:m.start()].strip()
    return None, name.strip()


# ---- what the words say a thing is ---------------------------------------------------------------------------------------

# (kind, role, words). The match that ends last in a phrase names the thing; of two that end together, the longer.
def _ways(pattern):
    """The alternatives of a pattern one by one, so that the longest wins and not the first written."""
    out, depth, cur = [], 0, ""
    for c in pattern:
        depth += (c in "([") - (c in ")]")
        if c == "|" and depth == 0:
            out, cur = out + [cur], ""
        else:
            cur += c
    return [re.compile(rf"(?<![A-Za-z0-9])(?:{w})(?![A-Za-z0-9])", re.I) for w in out + [cur]]


# a maker's or a chip's name: it says what a thing is only where no other noun does ("Micro SD card, Raspberry Pi")
_WEAK = re.compile(r"(?i)(?:arduino|raspberry pi|esp32|esp8266|feather|xiao|qt ?py|itsybitsy|seeeduino|teensy|pi pico|pico|usb|type)\b")
_KINDS = [(k, r, w) for k, r, p in (
    # joins the housing or the parts to it
    ("screw", "fastener", r"screws?|bolts?|shcs|bhcs|fhcs|csk|set ?screws?|grub screws?"),
    ("nut", "fastener", r"(?:hex |lock ?|knurled |wing |square )?nuts?"),
    ("insert", "fastener", r"inserts?|(?:heat[- ]?set|threaded|brass|knurled)(?: \w+)? inserts?"),
    ("washer", "fastener", r"washers?|shims?|circlips?|e-?clips?"),
    ("standoff", "fastener", r"stand[- ]?offs?|spacers?|pcb pillars?"),
    ("hardware", "fastener", r"fasteners?"),
    ("pin", "fastener", r"(?:dowel|alignment|locating|guide) ?pins?|dowels?|rivets?|threaded rods?"),
    # runs between parts
    ("cable", "cable", r"cables?|wires?|cords?|leads?|pigtails?|harness(?:es)?|jumpers?|wiring|extension(?:s|(?: cable| lead)s?)?|ffcs?"),
    # used up
    ("tape", "consumable", r"tapes?|velcro|kapton"),
    ("glue", "consumable", r"glues?|adhesives?|epoxy|super ?glue|loctite|thread ?locker|silicone sealant|sealant"),
    ("solder", "consumable", r"solder(?: paste| wire| wick)?|flux(?: pen| paste)?|desoldering (?:braid|wick)|wick"),
    ("sleeve", "consumable", r"heat[- ]?shrink(?: \w+)?|shrink tub(?:e|ing)|(?:zip|cable|wire)[- ]?ties?"),
    ("filament", "consumable", r"filaments?|resin|paints?|sand ?paper|isopropyl(?: alcohol)?|ipa|grease|lubricant|thermal (?:paste|grease)"),
    ("foam", "consumable", r"foam(?: \w+)?|neoprene|poron|(?:thermal|foam|eva|adhesive) ?(?:pads?|sheets?|strips?)|pad (?:strips?|sheets?)|stickers?|labels?|decals?|veneers?"),
    # used to build it, or beside it
    ("tool", "tool", r"tools?|soldering iron|multimeter|screw ?drivers?(?: set)?|(?:flush |wire |side )?cutters?|(?:wire )?(?:strippers?|crimpers?)|(?:hex|nut|precision) drivers?(?: sets?)?|driver (?:sets?|bits?)|pliers?|tweezers?|knife|exacto|x-acto|"
                     r"(?:hex|allen|torx) (?:keys?|wrench)|(?:hex )?allen(?: \w+){0,2} sets?|power ?banks?|hex ?keys?|wrench(?:es)?|spanners?|drill(?: bits?)?|calipers?|equipment|3d printers?|heat gun|tooling|jig"),
    ("programmer", "tool", r"programmers?|debuggers?|st-?link|j-?link|debug probe|logic analy[sz]er|breadboards?"),
    ("charger", "tool", r"chargers?|a[cd][-/ ]dc(?: \w+)? adapt[eo]rs?|power suppl(?:y|ies)|power adapters?|wall (?:adapter|wart|charger)s?|psu|power bricks?"),
    # made for this product
    ("printed", "printed", r"3d[- ]?print(?:s|ed|able)?(?: \w+)?|enclosures?|cases?|casing|housings?|shells?|covers?|lids?|bezels?|frames?|chassis|"
                           r"brackets?|(?<!surface[- ])(?<!panel[- ])(?<!pcb[- ])(?<!edge[- ])(?<!board[- ])mounts?|holders?|plates?|panels?|bases?|caps?|pillars?|stl|diffusers?|rotors?|"
                           r"(?:front|back|top|bottom|left|right|upper|lower|rear)[- ](?:parts?|half|halves|sides?|pieces?)|laser[- ]?cut(?: \w+)?"),
    # takes room of its own
    ("battery", "place", r"batter(?:y|ies)|(?:battery )?cells?|li-?po|li-?ion|lipoly|lithium(?: polymer| ion)?|18650|21700|14500|10440|cr\d{4}|lr44|aaa?|ni-?mh"),
    ("battery-holder", "place", r"(?:batter(?:y|ies)|cell|18650|21700|aaa?|cr\d{4})(?: \w+)? (?:holders?|clips?|box(?:es)?|springs?|sleds?|cases?|trays?|compartments?)"),
    ("display", "place", r"displays?|tablets?|(?:smart)?phones?|(?:am)?oleds?|lcds?|tfts?|e-?paper|e-?ink|(?:touch ?)?screens?|touch ?panels?|(?:lcd|oled|display|tft|e-?ink|e-?paper|epd)(?: \w+)? panels?|led matri(?:x|ces)"),
    ("speaker", "place", r"speakers?|loud ?speakers?|buzzers?|beepers?|exciters?|transducers?|earpiece"),
    ("microphone", "place", r"microphones?|mics?"),
    ("motor", "place", r"motors?|servos?|dynamixels?|steppers?|solenoids?|actuators?|fans?|blowers?|pumps?|tactors?|haptics?|lra|erm|gear ?motors?"),
    ("camera", "place", r"cameras?|lens(?:es)?"),
    ("sensor", "place", r"sensors?|imus?|accelerometers?|gyro(?:scope)?s?|magnetometers?|thermometers?|barometers?|load cells?|gps(?: receiver)?|encoders? modules?|pir"),
    ("board", "place", r"boards?|pcbs?|pcbas?|modules?|break-?outs?(?: boards?)?|dev ?kits?(?: \w\d)?|dev(?:elopment)? boards?|proto-?boards?|perf-?boards?|shields?|hats?|"
                       r"feather ?wings?|arduino(?: \w+)?|raspberry pi(?: \w+){0,2}|sbcs?|single[- ]board computers?|(?:orange|banana|rock|nano) ?pi(?: \w+)?|esp32(?!\S*(?:wroom|wrover|mini-1))(?:-\w+)*|esp8266|"
                       r"nodemcu|feather|xiao|qt ?py(?:[- ]\w+)?|itsybitsy(?: \w+)?|seeeduino(?: \w+)?|teensy(?: [\d.]+)?|(?:pi )?pico(?: w)?|pro micro|"
                       r"nucleo|(?:micro)?controllers?|(?:buck|boost|step[- ](?:up|down)|dc-dc)?(?: \w+)? ?converters?|(?:motor |h-bridge |servo |display )?drivers?|amplifiers?|"
                       r"transceivers?|receivers?|transmitters?|card (?:readers?|modules?)|rf ?id readers?|readers?|hubs?|relays?|pcb sets?"),
    ("switch", "place", r"(?:foot ?)?switch(?:es)?|(?:rocker|toggle|slide|power|key|tact(?:ile)?|limit|micro|dip|push)(?: \w+)? switch(?:es)?|tact(?:ile)?s?"),
    ("button", "place", r"buttons?|(?:push|tact(?:ile)?|momentary)[- ]?buttons?|joysticks?|(?:analog(?:ue)? ?|thumb ?|control )sticks?|d-?pads?|rubber pads?|trackballs?"),
    ("key", "place", r"key ?caps?|key ?switch(?:es)?|cherry mx(?: \w+){0,3}|gateron(?: \w+){0,3}"),
    ("knob", "place", r"knobs?|(?:rotary )?encoders?|potentiometers?|pots?"),
    ("usb", "place", r"(?:micro[- ]?|mini[- ]?)?usb(?:[- ]?type)?(?:[- ]?[abc])?(?: \w+)? (?:receptacles?|ports?|sockets?|connectors?|jacks?|plugs?|breakouts?)|usb[- ]c|type[- ]c"),
    ("jack", "place", r"(?:audio|headphone|dc|barrel|power|3\.5 ?mm)(?: \w+)? (?:jacks?|sockets?)|jacks?"),
    ("adapter", "place", r"adapt[eo]rs?|couplers?|docks?"),
    ("antenna", "place", r"antennas?|antennae"),
    ("magnet", "place", r"magnets?"),
    ("optic", "place", r"led (?:bezels?|holders?|clips?)|light[- ]?(?:pipes?|guides?)"),
    ("filter", "place", r"filters?|mesh(?:es)?|gaskets?|o-?rings?|seals?|grilles?|membranes?"),
    ("foot", "place", r"(?:rubber |foot ?)?feet|foot(?: ?pads?)?|bumpers?|bumpons?"),
    ("mechanism", "place", r"springs?|bearings?|hinges?|latch(?:es)?|wheels?|gears?|pulleys?|belts?|heat ?(?:sinks?|pipes?|spreaders?)|solar (?:panels?|cells?)|bins?"),
    ("fitting", "place", r"(?:luer|barb(?:ed)?|hose|tube|tubing|pneumatic|air)(?: [\w/.\"-]+){0,2} (?:connectors?|adapt[eo]rs?|fittings?|couplers?|locks?)|luer|barbs?"),
    ("pogo", "place", r"pogo ?pins?|charging contacts?|contacts?"),
    ("tag", "place", r"(?:nfc|rfid) tags?"),
    # comes with a board
    ("passive", "on-board", r"resistors?(?: \w+)?|capacitors?|caps? (?:cer|alum|tant|film|elect)\w*|(?:bulk|input|output|filter|mlcc) caps?|passives(?:\W+caps?)?|xtals?|fixed ind|(?:ceramic|electrolytic|tantalum|decoupling|bypass|smd) caps?|cap ceramic|res|inductors?|ferrites?(?: beads?)?|chokes?|"
                            r"thermistors?|varistors?|crystals?|oscillators?|fuses?|diplexers?|baluns?"),
    ("semiconductor", "on-board", r"diodes?|trans (?:npn|pnp)|mosfet [np]-?ch\w*|[np]-?mos|schottky|zeners?|tvs|transistors?|mos ?-?fets?|ics?|chips?|regulators?|ldos?|op-?amps?|eeproms?|(?:nand |nor |spi )?flash|s?rams?|"
                                  r"shift registers?|mcus?|pmics?|socs?|logic|load switch(?:es)?|power management|(?:\w+-)*(?:wroom|wrover|mini-1)(?:-\w+)*|optocouplers?"),
    ("led", "on-board", r"leds?|neopixels?|ws2812\w?"),
    ("connector", "on-board", r"connectors?|headers?|(?:pin|female|male)(?: \w+)? headers?|(?:screw )?terminals?(?: blocks?)?|jst(?:[- ]\w+)?|sockets?|receptacles?|conn|test points?|(?:berg|pin|header)(?: \w+)? strips?|(?:in-?line )?fuse ?holders?|hot-?swap sockets?"),
    ("card", "on-board", r"(?:micro ?)?(?:sd|sdhc|sdxc|tf|sim)(?:hc|xc)?(?: memory)? cards?"),
) for w in _ways(p)]
# a part of these kinds shows or works through the wall, so it is placed when it is bought loose and soldered when the words say so
_EITHER = {"switch", "button", "knob", "usb", "jack", "microphone", "pogo", "sensor", "antenna"}
# only plugged in where the board's list names them: their bodies are not on the board
_LOOSE = {"battery", "display", "speaker", "motor", "camera", "key", "magnet", "mechanism"}
# the usual first letters of a reference, for a row that says nothing else (IEEE 315 and KiCad's own symbols)
_BY_REF = {"R": "passive", "C": "passive", "L": "passive", "FB": "passive", "Y": "passive", "X": "passive", "F": "passive", "U": "semiconductor", "IC": "semiconductor",
           "Q": "semiconductor", "D": "semiconductor", "LED": "led", "SW": "switch", "S": "switch", "BTN": "button", "J": "connector", "P": "connector", "CN": "connector", "MK": "microphone"}
# a reference that names a thing with a body of its own, beside the board or on a plug: DISPLAY301, BT1, LS2, MOTOR401
_BODY_REF = {"BT": "battery", "BAT": "battery", "BATT": "battery", "BATTERY": "battery", "DISP": "display", "DISPLAY": "display", "LCD": "display", "OLED": "display", "TFT": "display", "EPD": "display",
             "MOTOR": "motor", "MOT": "motor", "LS": "speaker", "SPK": "speaker", "SPEAKER": "speaker", "CAM": "camera", "CAMERA": "camera"}
_CHIP_REF = re.compile(r"(?:[RCLDQFY]|FB|RN|TP|RT|RV|ZD|TVS|XTAL)\d+[A-Z]?$")       # never a thing with a body of its own, whatever else its row mentions
# a package column's words for what is on no board, and numbers a list gives to what is on none
_NO_FOOTPRINT = re.compile(r"(?i)\W*(?:modules?|enclosures?|cases?|kits?|cables?|pouch|batter(?:y|ies)|cells?|pcbs?|panels?|wired|loose|off-?board|external|screws?|assembl(?:y|ies)|box(?:ed)?|bags?|packs?|custom|hardware|mechanical|unc|micro ?sd|n/?a|tbd|none|various)?"
                           r"(?:[-_ ][\w/.-]*)?\W*$")
_LOOSE_REF = re.compile(r"(?:PCBA?|CASE|ENCL|BOX|MH|HW|MECH|CBL|CABLE|W|KIT|SCREW|NUT|LID|KNOB)\d*[A-Z]?$")
_ON_PLUG = re.compile(r"connector|\bconn|jst|terminal|header|socket|pin_?header|wire|\bleads?\b|\bpads?\b|_pads|fpc|ffc", re.I)
_ON_BOARD_HOLDER = re.compile(r"holder|retainer|clip|coin|smd|smt|keystone|buzzer", re.I)
_SOLDERED = re.compile(r"(?<![A-Za-z0-9])(smd|smt|tht|thru-?hole|through[- ]hole|dip|pcb|surface[- ]mount)(?![A-Za-z0-9])", re.I)
_ACCESSORY = re.compile(r"\b(watch ?band|rope|paracord|lanyard|necklace|strap|wrist ?band|key ?ring|cord lock)s?\b", re.I)
_CUT = re.compile(r"\s*(?:[,;:(\[+|]|\s-\s|\s/\s|\bwith\b|\bw/|\bfor\b|\bto\b(?!-)|\bfrom\b|\bthat\b|\bwhich\b|\bon\b(?!/)|\bin\b|\binto\b|\bincl\w*\b|\bper\b|\bor\b)\s*", re.I)
_GOES = re.compile(r"\b(?:for|to(?!-)|from|into|onto|used|between|along)\b", re.I)
_COST = re.compile(r"^\W*(?:(?:estimated|est\.?|approx\.?|approximate) )?(?:(?:grand |sub[- ]?|running )?totals?\b|sub-?total|shipping|postage|taxe?s?\b|vat\b|customs|fees?\b|(?:extra |total |unit )?costs?\b|discount)", re.I)
_COST_NAME = re.compile(r"^[^,;:]*\b(?:shipping|postage|tax(?:es)?|customs|import duty)(?: costs?| fees?)?\W*$|^[^,;:]*\bsub-?totals?\b", re.I)
_CHARGE_BOARD = re.compile(r"\b(modules?|boards?|breakouts?|TP40\d\d|TP5\d{3}|MCP738\d\d|BQ2\d{3}\w*|IP5\d{3})\b", re.I)


# a chip part by its value and package, whatever program wrote the name: 10k, 4.7uF/25V, 4k7 0603, C-USC0603, R-EU_0204/7, RESC3216X65N, C_0402_1005Metric, CAP0402, R0805
_VALUE = re.compile(r"(?<![\w.])(?:\d+(?:[.,]\d+)?\s*(?:(?:[mkKM]\s*)?(?:Ω|\u2126|[oO]hms?|OHMS?)|[kKM]|[pnuµmPNU][FfHh]|[kKM]?[Hh][Zz])|\d+[RkKM]\d*|\d+[pnu]\d*)(?![\w.])")
_CHIP_SIZE = r"(?:01005|0201|0402|0603|0805|1008|1206|1210|1806|1808|1812|2010|2512)"
_CHIP_NAME = re.compile(rf"(?<![A-Za-z0-9])(?:(?:[RCL]|CPOL)-(?:EU|USA?)(?![A-Za-z]*[a-z])[\w,./()-]*|(?:[RCL]|FB|RES|CAP|IND|LED|RESC|CAPC|INDC|LEDC|FUSE|FERRITE|DIODE)[-_ ]?{_CHIP_SIZE}(?:_\d{{4}}Metric\w*|\(\d{{4}}(?:-METRIC)?\)\w*|[-_]?[NLM])?(?![\w])"
                        rf"|(?:RES|CAP|IND|LED|DIO)[A-Z]{{1,3}}\d{{4}}[Xx]\d+\w*|(?:RES|CAP|IND)_?\d+(?:[.,]\d+)?[a-zA-Z]+_{_CHIP_SIZE})")
_VALUE_WORD = re.compile(rf"(?:±|\+/-)?\d+(?:[.,]\d+)?\s*(?:%|V(?:DC)?|m?W|m?A|ppm|pF)|\d+/\d+\s*W|[XY][57][RSUV]|NP0|NPO|C0G|(?:smd|smt|tht|thick film|thin film|metal film|chip|metric|r|c|l)(?![A-Za-z])|{_CHIP_SIZE}(?:_\d{{4}}Metric)?", re.I)
# a package only a chip comes in; SMA and SIP are left out, they name other things too
_IC_PACKAGE = re.compile(r"(?<![A-Za-z0-9])(?:SOT|SOD|SOIC|[A-Z]{0,3}SOP|[LTV]{0,2}QFP|[A-Z]{0,3}QFN|[A-Za-z]{0,3}DFN|[A-Z]{0,2}SON|[A-Z]?LGA|[A-Z]{0,2}BGA|WLCSP|CSP|DPAK|SC|TO|DO|DIP|PDIP|DIL|ESOP|HSOP)[-_ ]?\d[\w.-]*(?![A-Za-z0-9])")
# families that are only ever a bare chip in the form they are ordered in; an MPU6050 or a TP4056 may as well be a little board, so they are not here
_BARE_CHIP = re.compile(r"(?<![A-Za-z0-9])(?:SN(?:55|65|75)[A-Z]{2,5}\d{2,4}[A-Z]*D[A-Z]{0,3}|AT(?:mega|tiny|MEGA|TINY)\d+[A-Z]*-[A-Z]{1,4}\d?|(?:SN)?74(?:HCT?|LVC?|AHCT?|AC|LS|LVC\dG)\d+\w*|CD4\d{3}\w*|1N\d{4}\w*|2N\d{4}\w*|BC\d{3}\w?|IRF\w?\d+\w*|AO34\d\d\w?|"
                        r"(?:RC|AC|CC|C|CRCW|GRM|GCM|CGA|TCC)\d{3,4}[A-Z]\w{4,}\S*|CL(?:05|10|21|31|32)[A-Z]\d{3}\w+|ERJ-?\d\w{5,}|SS[1-5]4|BAT54\w?|L78\w+|LM78\w+|AMS1117\S*|AP2112\S*|ULN200\d\w*|NE555\w?|LM358\w?|USBLC6\S*|SK6812\S*|WS2812\S*)(?![A-Za-z0-9])")

# Texas Instruments' ordering numbers end in the package: TPA6132A2RTE, TPS61202DRCR
_ORDERED = re.compile(r"(?<![A-Za-z0-9])(?:TPA|TPS|TLV|TXB|TXS|OPA|INA|DRV|ADS|BQ|LM|LP|PCM)\d{3,5}[A-Z]?\d?(?:DBV|DCK|DDC|DGK|DGN|DRB|DRC|DRL|DRV|DSG|DSK|PWP?|RGE|RHL|RGT|RSE|RTE|RUK|RVC)[RT]?(?![A-Za-z0-9])")


def _chip(text):
    """What makes the words a chip part and nothing else, or None: a value with nothing beside it but its rating and package, or the name a drawing program gives one."""
    m = _CHIP_NAME.search(text)
    if m:
        return m.group(0)
    v = _VALUE.search(text)
    rest = _VALUE_WORD.sub(" ", _VALUE.sub(" ", text)) if v else text
    return v.group(0) if v and not re.search(r"[A-Za-z0-9]", rest) else None


def _head(phrase):
    """The kind a phrase's last noun names, as (kind, role, word), or None."""
    best = None
    for kind, role, pat in _KINDS:
        for m in pat.finditer(phrase):
            key = (not _WEAK.match(m.group(0)) or kind == "usb" and " " in m.group(0), m.end(), m.end() - m.start())
            if best is None or key > best[0]:
                best = (key, kind, role, m.group(0))
    return best and best[1:]


def _phrases(text):
    text = re.sub(r"(?i)\b((?:usb|type)[- ]?(?:\w\b)?|hdmi|displayport|\w*male\)?)\s+to\s+", r"\1-to-", text)      # "USB-C to USB-C cable" is one thing
    return [p for p in _CUT.split(re.sub(r"\bin case\b.*", "", text)) if p and p.strip()]


_AFTER = re.compile(r"(?i)(?:pairs?|sets?|kits?|packs?|assembl(?:y|ies)|assortment|pins?|strips?|rolls?|spools?|reels?|prints?|units?|types?|class|iron|ohms?|tails?|"
                    r"white|black|red|green|blue|yellow|orange|clear|arrays?|grey|gray|silver|gold|optional|comes?|loose|spare|spares|large|small|long|short|mini|micro|nano|"
                    r"left|right|male|female|single|dual|double|round|square|raw|custom|generic|version|series|model|edge|angled|mount(?:ed|ing)?|suitable|used|using|like|prototyping|and|the|each|see|x)")


def _left_over(phrase, word):
    """The word straight after the noun that was found, where it may be the real noun: a "battery slider" is no battery."""
    i = phrase.lower().rfind(word.lower())
    m = re.match(r"\s+([A-Za-z][a-z]{3,})\b", phrase[i + len(word):]) if i >= 0 else None
    return m.group(1) if m and not _AFTER.fullmatch(m.group(1)) else None


def _noun(text):
    """The first phrase that names something, as (kind, role, word), or None."""
    for p in _phrases(text):
        h = _head(p)
        if h:
            return h
    return None


# ---- part numbers, makers, references --------------------------------------------------------------------------------------

_MAKERS = ("Adafruit", "SparkFun", "Seeed Studio", "Seeed", "Waveshare", "Raspberry Pi", "Espressif", "Lolin", "WeMos", "DFRobot", "Pimoroni", "M5Stack", "LilyGO",
           "Bosch", "Molex", "TE Connectivity", "Hirose", "Amphenol", "GCT", "Korean Hroparts", "Omron", "Alps Alpine", "Alps", "C&K", "Panasonic", "Murata", "TDK",
           "Samsung", "LG", "Sony", "Renata", "Varta", "Maxell", "EEMB", "Jauch", "Kailh", "Cherry", "Gateron", "Bourns", "Knowles", "PUI Audio", "CUI", "Same Sky",
           "Precision Microdrives", "Vybronics", "Jinlong", "Bambu Lab", "Pololu", "Arduino", "PJRC", "Nordic", "STMicroelectronics", "Texas Instruments", "Microchip",
           "u-blox", "Quectel", "Sensirion", "Keystone", "Southco", "3M", "Noctua", "Sunon", "NMB", "Tectonic", "Visaton")
_MAKER = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(m) for m in sorted(_MAKERS, key=len, reverse=True)) + r")(?![A-Za-z0-9])")
_NOT_MPN = re.compile(
    r"(?:C?M\d.*|\d+(?:[.,]\d+)?(?:[-/]\d+(?:\.\d+)?)?(?:mm|cm|in|v|a|w|ma|mah|ah|k|r|kr|m|mr|ohms?|awg|p|pin|pcs|f|uf|nf|pf|uh|nh|mh|hz|khz|mhz|ghz|gb|mb|kb|g|kg|x|s|d|u|c|vdc|ppm|rpm|mil|bit|mbit|nit)?"
    r"|\d+[vkmr]\d+[a-z]?|\d+[pnuµ]\d{0,2}|\d+x[a-z]+|(?:\d+(?:\.\d+)?[a-z]*[x/])+\d+(?:\.\d+)?[a-z]*|usb[- ]?(?:type)?[- ]?[abc0-9.]*|v\d.*|rev\.?\d.*|esp32(?:-?[schp]\d\w?)?|esp-?32\w?|esp8266|n\d+r\d+"
    r"|(?:sot|sod|soic|so|sop|tssop|ssop|msop|tqfp|lqfp|qfn|dfn|xtdfn|uson|son|sc|lga|bga|wlcsp|dsbga|dip|pdip|to|smd|x1son|plcc|esop)-?_?\d[\w-]*|i2c|ip\d\d|rs\d{3}|(?:xh|ph|sh|gh|zh|mx|eh)-?\d\.\d+"
    r"|\d+s\d+p|h\d|a\d|\d{1,5}|\d+plcc|\d+-\d+|\d+-(?:pin|pos|position|channel|axis|bit|digit|cell|way|key)s?|3d|x5r|x7r|np0|npo|ntc|n\d\d|cr\d{4}|lr\d\d|[a-z]+\d)", re.I)
_REF = r"(?:SW|LED|FB|BT|TP|JP|CN|IC|MIC|RV|VR|LS|ANT|BZ|MK|HS|TH|[CRLDQUJXYFKT])\d{1,3}"
_REFS_FIRST = re.compile(rf"({_REF}(?:\s*(?:[,&/]|and|-|\s)\s*{_REF})*)\s*[:\s,.-]\s*(?!mini\b)(?=\S)")


def _mpn_words(text, kind=None):
    """The first word that reads as a part number: letters and figures together, not a size, a rating, a thread or a package."""
    for tok in re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9_./+#-]*[A-Za-z0-9])?(?:\([A-Z0-9]{1,4}\))*(?:[+#](?![A-Za-z0-9]))?", text):
        if _CHIP_NAME.match(tok) or _IC_PACKAGE.fullmatch(tok) or re.match(r"(?:DIODE|MOSFET|TRANSISTOR|LED|SWITCH)\w*SO[TD]\d", tok) or re.search(r"_\d+(?:MM|POS|PIN|P)(?:_|$)|^B\d{4}$|^[DLWHT]\d+(?:\.\d+)?$|^[A-Za-z]+_\d$", tok):
            continue                                                # a drawing program's name for a footprint; a thermistor's B value; a length
        if re.fullmatch(r"\d{6,7}", tok) and kind == "battery":
            return tok                                              # a cell's own code
        bare = re.sub(r"^(?:AT(?:tiny|mega|xmega)|nRF|STM)", "AT", tok)                                        # families written in small letters
        digits, letters = sum(c.isdigit() for c in tok), sum(c.isalpha() for c in tok)
        if not digits or len(tok) < 4 or _NOT_MPN.fullmatch(tok.rstrip("+#")) and not re.fullmatch(r"[A-Z]{3,}\d", tok):
            continue
        if letters < 1 and not re.fullmatch(r"\d{5,}-\d{3,}", tok) or sum(c.islower() for c in bare) > (1 if letters > 2 else 0):
            continue
        if digits >= 2 or letters >= 3:
            return tok
    return None


def _read_refs(s):
    """References of a cell: "C3-C5, J1" is C3, C4, C5, J1."""
    out = []
    for tok in re.split(r"[,;\s]+", re.sub(r"\s*[-–]\s*(?=[A-Z]+\d)", "-", s)):
        m = re.fullmatch(r"([A-Za-z_]+)(\d+)-([A-Za-z_]+)(\d+)", tok)
        if m and m.group(1) == m.group(3) and 0 <= int(m.group(4)) - int(m.group(2)) < 500:
            out += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
        elif tok:
            out.append(tok)
    return out


# ---- columns -------------------------------------------------------------------------------------------------------------

_COLUMNS = (
    ("dnp", r"dnp|dnf|do not (?:populate|fit|place).*|populate|exclude.*"),
    ("refs", r"ref(?:s|erences?|des)?|(?:reference )?designators?|reference\(?s?\)?"),
    ("supplier", r"(?:lcsc|digi-?key|mouser|jlcpcb|farnell|arrow|supplier|vendor|order(?:ing)?|distributor|adafruit|store)\b.*|sku|asin|supplier and ref|stock.*"),
    ("mpn", r"mpn|(?:manufacturer|mfr|mfg|maker)[. ]*(?:'?s )?(?:part|p/?n|#|no|number).*|part ?(?:number|no|num|#).*|p/?n|model(?: number| no)?"),
    ("maker", r"manufacturers?|makers?|mfr|mfg|brand|make"),
    ("qty", r"(?:order |total |req(?:uired|'d)? )?(?:qty|qnty|quantity|quantities|count|pcs|pieces|amount)(?: .*)?|(?:#|no\.?|number) (?:needed|required|of).*|needed|how many|units"),
    ("unit", r"unit|uom|unit of measure"),
    ("price", r".*(?:price|cost|usd|eur|gbp|\$|€|£|roughly).*|(?:sub[- ]?)?total"),
    ("link", r"(?:url|link|source|where|buy|purchase|datasheet|image|photo|picture|amazon|aliexpress|shop|example)s?\b.*"),
    ("footprint", r"footprints?|packages?(?:[ /].*)?|pattern|land pattern"),
    ("length", r"length|depth|l"), ("width", r"width|w"), ("height", r"height|thickness|h|t"), ("diameter", r"dia(?:meter)?|ø"),
    ("size", r"(?:overall |body |outer |outline )?(?:sizes?|dimensions?|dims?|envelope|l ?x ?w.*)"),
    ("mass", r"(?:unit |total )?(?:mass|weight).*"),
    ("file", r"(?:file|stl|step|cad|3d|3d model|model|mesh|cad model)(?: ?(?:file|name|path)s?)?|shape"),
    ("material", r"materials?|finish|colou?r"),
    ("type", r"(?:component |part |item )?(?:type|category|class|group|kind|function)"),
    ("id", r"(?:item |part |line )?(?:id|no\.?|number|#|index|pos(?:ition)?\.?)|#|n"),
    ("name", r"items?|components?|part ?names?|(?:component|item|product) names?|names?|parts?|titles?|products?|devices?|things?|screws?|bill of materials|hardware|designation"),
    ("comment", r"comments?|value|val"),
    ("description", r"descriptions?|desc"),
    ("spec", r"spec(?:ification)?s?(?:[ /].*)?|details?|notes?|other notes|remarks?|usage|use|purpose|info.*"),
)
_COLUMNS = [(k, re.compile(p, re.I)) for k, p in _COLUMNS]
_QTY_HEAD = next(p for k, p in _COLUMNS if k == "qty")
_NAME_ORDER = ("name", "description", "comment", "type", "spec", "mpn", "footprint")


def _header(cells):
    """[(role of column, unit in its header)] or None if this row is no header: at least two known names, or one beside
    nothing else, and one of them says what the part is."""
    out = []
    for c in cells:
        t = re.sub(r"[*_`]", " ", c).strip().strip("﻿").strip()
        u = re.search(r"[(\[/]\s*(mm|cm|in|inch|g|kg|oz|grams?|lbs?)\s*[)\]]?\s*$|(?<=[a-z])_(mm|cm|in|g|kg|oz)$|(?<=[a-z]) (mm|g|kg|oz|cm)$", c.strip(), re.I)
        base = re.sub(r"\s*[(\[].*?[)\]]\s*$", "", t).strip().rstrip(":")
        if u:
            base = re.sub(r"[\s/_]+(mm|cm|in|inch|g|kg|oz|grams?|lbs?)$", "", base, flags=re.I).strip()
        base = base.replace("_", " ")
        role = next((k for t in (base, base.rstrip("."), *re.split(r"\s*[/&,]\s*|\s+and\s+|\s+or\s+", base)) for k, p in _COLUMNS if t and p.fullmatch(t)), None)
        out.append((role, next(g for g in u.groups() if g).lower() if u else None))
    named = [r for r, _ in out if r]
    filled = sum(bool(c.strip()) for c in cells)
    if any(r in ("name", "description", "comment", "mpn", "refs", "size", "type") for r in named) and (len(named) >= 2 or filled == 1 == len(named)) \
            and (len(named) * 2 >= filled or len(named) >= 4 and "qty" in named and all(len(c) < 40 for c in cells)):
        return out
    return None


def _looks_like_refs(cells):
    """Whether a column headed "Parts" holds references: most of its cells are short capitals and figures only."""
    cells = [c.strip() for c in cells if c.strip()]
    good = [c for c in cells if re.fullmatch(r"(?:[A-Z][A-Z0-9_$]{0,18})(?:\s*[,;\s-]\s*[A-Z][A-Z0-9_$]{0,18})*", c)]
    return len(cells) >= 1 and len(good) * 10 >= 9 * len(cells) and sum(bool(re.match(_REF, c)) for c in cells) * 2 >= len(cells)


def _strip_marks(s):
    """(words, links) of a Markdown or HTML cell."""
    links = re.findall(r"\]\((\S+?)(?:\s+\"[^\"]*\")?\)", s) + re.findall(r"<(https?://[^>]+)>", s) + re.findall(r"(?<![(<\w])(https?://[^\s|)>]+)", s)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)|<(?:img|br|/?p|/?a|/?b|/?sup|/?sub)\b[^>]*>", " ", s)
    s = re.sub(r"\[([^\]]*)\]\((?:[^()\s]|\([^()]*\))*(?:\s+\"[^\"]*\")?\)", r"\1", s)
    s = re.sub(r"<?https?://[^\s|)>]+>?", " ", s)
    s = re.sub(r"\*\*|__|`|(?<!\w)\*(?=\S)|(?<=\S)\*(?!\w|\d)", "", s)
    s = html.unescape(s).replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip(), links


def _table(rows, section, skipped, header=None):
    """Lines of one table: rows are [(n, cells)], the first its header unless one is given."""
    if header is None:
        skipped.append((rows[0][0], " | ".join(rows[0][1]), "the table's header"))
        header, rows = rows[0][1], rows[1:]
    cols = _header(header) or [(None, None)] * len(header)
    column = lambda j: [r[1][j] if j < len(r[1]) else "" for r in rows]
    if cols[0][0] == "supplier" and not {"name", "description", "comment", "mpn", "refs", "qty"} & {r for r, _ in cols} and rows:
        skipped += [(n, " | ".join(cells), "a table of shops") for n, cells in rows]
        return []
    fixed = []
    for j, (role, unit) in enumerate(cols):
        cells = column(j)
        if role in ("name", "comment", "refs") and _looks_like_refs(cells):
            role = "refs"
        elif role == "qty" and not any(re.search(r"\d", c) for c in cells if c.strip()) and any(c.strip() for c in cells):
            role = None
        elif role == "qty" and any(re.match(r"\s*[$€£]", c) for c in cells):
            role = "price"
        elif role == "file" and not any(re.search(r"\.\w{2,9}\b", c) for c in cells):
            role = "spec"
        elif role == "refs" and header[j].strip().lower() == "part" and not _looks_like_refs(cells):
            role = "name"
        if role == "name" and len(rows) > 1 and all(re.fullmatch(r"\s*\d+\s*", c) for c in cells):
            role = "id"                                             # KiCad's scripts head the row number "Item"
        told = [c.strip().lower() for c in cells if c.strip()]
        if role is None and not (header[j].strip() if j < len(header) else "") and len(told) > 2 and len(set(told)) * 2 <= len(told):
            role = "group"                                          # "Joystick" beside every part of the joystick: whose it is, not what it is
        fixed.append((role, unit))
    if not any(r in _NAME_ORDER for r, _ in fixed):                 # nothing says "item": the first column with words
        for j, (role, unit) in enumerate(fixed):
            if role is None and any(re.search(r"[A-Za-z]{2}", c) for c in column(j)):
                fixed[j] = ("name", unit)
                break
    out = []
    for n, cells in rows:
        shown = [_strip_marks(c) for c in cells]
        words = [w for w, _ in shown]
        if not any(words):
            skipped.append((n, " | ".join(cells), "an empty row"))
            continue
        raw, by, units = {}, {}, {}
        for j, w in enumerate(words):
            head = (header[j].strip().strip("﻿") if j < len(header) else "") or f"column {j + 1}"
            head = head if head not in raw else f"{head} ({j + 1})"
            raw[head] = cells[j].strip()
            role, unit = fixed[j] if j < len(fixed) else (None, None)
            if w:
                by.setdefault(role or "other", []).append(w)
                units.setdefault(role, unit)
        out.append((n, by, units, raw, [u for _, ls in shown for u in ls], section))
    return out


def _from_cells(n, by, units, raw, links, section, qty_column):
    """A Line from a row's cells by column role, or a reason (str) why the row is not a part."""
    get = lambda k: by.get(k, [""])[0]
    na = lambda s: "" if re.fullmatch(r"n/?a|none|null|-+|–|\?|tbd|~", s.strip(), re.I) else s
    keys = [k for k in _NAME_ORDER if na(get(k))]
    if by.get("refs") and na(get("comment")) and (not by.get("name") or _CHIP_NAME.match(get("name"))):       # KiCad's value, or Eagle's beside its device name, C-USC0603
        keys.sort(key=lambda k: k != "comment")                     # the value names it, the description is the symbol's
    name = na(get(keys[0])) if keys else ""
    kept = [k for k in by if k not in ("price", "link", "supplier", "id", "unit")]
    text = " | ".join(w for k in kept for w in by[k] if na(w))
    everything = " ".join(w for v in by.values() for w in v)
    if (name and (_COST.match(name) or _COST_NAME.match(name) and (_noun(_plain(name)) is None or re.fullmatch(r"(?i)[^,;:+&]*\b(?:shipping|postage)\W*", name))) or _COST.match(everything)) and not by.get("refs"):
        return "a cost, not a part"
    if by.keys() <= {"price", "link", "unit"} and not any(v.strip() for k, v in raw.items() if _QTY_HEAD.fullmatch(k.strip())):
        return "a sum, not a part"
    if not re.search(r"[A-Za-z]{2}|[A-Za-z]\d|\d\s*[A-Za-zΩ\u2126]", everything):         # "10k" and "1N4148" are parts
        return Line(n, name, text, raw=raw, section=section) if by.get("qty") else "no words in the row"
    if not name and not text and not by.get("qty"):
        return "no part named in the row"
    line = Line(n, name, text or name, raw=raw, section=section)
    if by.get("refs"):
        line.refs = _read_refs(get("refs"))
    q, note = _quantity_cell(get("qty")) if by.get("qty") else (None, None)
    if q is None and not by.get("qty") or q is None and not note:
        q, rest = _quantity_words(name)
        if q is not None:
            line.name = rest
    if q is None and not by.get("qty") and (many := re.search(r"(?<=\S)\s+[x×]\s?(\d{1,3})\s*$", get("mpn"))):
        q, note = int(many.group(1)), None                          # "Servo | SG90 x4"
        by["mpn"] = [get("mpn")[:many.start()], *by["mpn"][1:]]
    if q is None and line.refs:
        q, note = len(line.refs), None
    if q is None and not by.get("qty") and (many := re.match(r"\s*(\d{1,3})\s*[x×]\s+(?=[A-Za-z])", " ".join(by.get("spec", [])[:1] or by.get("description", [])[:1]))):
        q, note = int(many.group(1)), None                          # "Fasteners | 4x M2 x 16 mm"
    if q is None:
        q, note = 1, note or ("no quantity on the list: read as 1" if qty_column or not by.get("qty") else None)
    elif line.refs and q != len(line.refs) and by.get("qty"):
        note = f"{q} on the list, {len(line.refs)} references"
    if re.fullmatch(r"(?:mm|cm|m|meters?|metres?|in|inch(?:es)?|ft|feet|g|grams?|kg|oz|lbs?|ml|l)\.?", get("unit"), re.I):
        q, note = 1, f"{get('qty')} {get('unit')} on the list is a measure, not a count: read as 1"
    line.quantity = q
    pack = re.search(r"\b(?:pack|set|bag) of (\d+)\b", name, re.I)
    if pack and not note:
        note = f"{pack.group(0)!r} on the list: how many of them are used is not said"
    if note:
        line.note("quantity", q, note)
    mpn = na(get("mpn"))
    line.mpn = mpn or None
    line.maker = na(get("maker")) or None
    line.fitted = not (by.get("dnp") and re.fullmatch(r"1|x|yes|true|dnp|dnf|do not.*|exclude.*", get("dnp"), re.I))
    f = na(get("file"))
    line.file = f or None
    # size: its own column, then length, width and height, then the words
    sides = [get("length"), get("width"), get("height")]
    size = _read_size(get("size"), units.get("size")) if get("size") else None
    if size is None and all(sides) or size is None and get("diameter") and get("height"):
        pick = (("length", "width", "height") if all(sides) else ("diameter", "diameter", "height"))
        got = [re.match(rf"\s*{_N}\s*{_LU}", _plain(get(k))) for k in pick]
        if all(got):
            u = [g.group(2) or units.get(k) for g, k in zip(got, pick)]
            size = [round(_num(g.group(1)) * _MM[x or "mm"], 4) for g, x in zip(got, u)], pick[0] == "diameter", all(u)
    if size is None:
        for w in [name] + [w for k in kept if k not in ("mpn", "refs", "file") for w in by[k]]:
            size = _read_size(w)
            if size:
                break
    _take_size(line, size, get("size") or name)
    m = _read_mass(get("mass"), units.get("mass"), True) if get("mass") else None
    if get("mass") and m is None:
        line.note("mass", None, f"{get('mass')!r} on the list has no unit, so it is not read")
    if not get("mass"):
        m = next((r for r in (_read_mass(w) for k in kept for w in by[k]) if r), None)
    if m:
        kg = m[0]
        if get("mass") and any(re.match(r"total (?:mass|weight)", k, re.I) for k in raw) and q:
            kg /= q
        line.mass = round(kg, 9)
        if m[1]:
            line.note("mass", line.mass, "the list gives it as about")
    line._by = by
    if links:
        line.raw["links"] = links
    return line


def _take_size(line, size, where):
    if not size:
        return
    line.size, line.round = size[0], size[1]
    if (more := [v[0] for v in _sizes(where) if v[0] != size[0]]):
        line.note("size", line.size, f"the first of {len(more) + 1} sizes the list gives, {' or '.join(' x '.join(f'{x:g}' for x in v) for v in [size[0], *more])} mm")
    if not size[2]:
        line.note("size", line.size, f"no unit in {where!r}: read as mm")
    if re.search(r"\b(max(?:imum)?|up to|no (?:greater|larger|bigger))\b", line.text, re.I):
        line.note("size", line.size, "the list gives it as the most it may be")


# ---- sorting ----------------------------------------------------------------------------------------------------------------

def _set(line, role, kind, why, ask=None):
    line.role, line.kind, line.why, line.ask = role, kind, why, ask


def _sort(line, by=None):
    """Give a line its role, kind and reason from its own words and its heading."""
    by = by or {}
    name, section = line.name, line.section or ""
    first = lambda k: by.get(k, [""])[0]
    body = _plain(name)
    if not re.search(r"[A-Za-z]", name + line.text):
        return _set(line, "unknown", None, "the row names nothing", f"row {line.n} has a quantity and no name: what is it?")
    drawn = re.search(r"([\w./ -]+\.(?:stl|step|stp|3mf|obj|kicad_pcb))\b", line.text, re.I)
    if drawn and not line.file:
        line.file = drawn.group(1).strip()
    foot = first("footprint")
    if _NO_FOOTPRINT.match(foot) or not re.search(r"(?i)[\d_:]|axial|radial|smd|smt|tht|dip|through|melf|bga|castell", foot) and " " in foot or len(foot.split()) > 5 and not re.search(r"\d+x\d+|_", foot):
        foot = ""                                                   # "Module", "Pouch", "Enclosure", a remark: no pattern on a board
    label = bool(line.refs) and (not any(re.search(r"[A-Z$_]\d|[+_$]", r) for r in line.refs) or bool(re.match(r"[A-Z]?[a-z]{3,}", line.refs[0])))        # "case", "Speaker (J5)", "Shoulder cables", "STICK": a word in the column for references, which no board prints beside a part
    named = label and _noun(re.sub(r"\(.*", "", first("refs")).replace("_", " ")) or None
    if named and not re.search(r"_|:|-(?:th|smd)", foot, re.I) and " " in foot + " " and (named[1] in ("printed", "cable", "fastener", "tool", "consumable") or named[0] in _LOOSE | {"board"} and not _ON_PLUG.search(foot)):
        foot = ""                                                   # "Enclosure", "Speaker" and a remark about it
    soldered = bool(line.refs or foot) and not (label and (not foot or _ON_PLUG.search(foot) and not re.search(r"(?i)[a-z]{2}-?th[_-]|-?smd", foot)))
    if soldered:
        body = body.replace("_", " ")                               # KiCad's names: USB_C_Receptacle
    noun = _noun(re.sub(r"\.(stl|step|stp|3mf|obj)\b", " ", re.sub(r"(?<=[a-z])_(?=[a-z])", " ", body)))
    where = "its name"
    if noun and noun[1] == "on-board" and not soldered and re.search(r"\s\+\s", body):          # "MCU + display", one part number: what shows or takes room is what it is
        noun = next((h for h in map(_noun, re.split(r"\s\+\s", body)) if h and h[1] == "place"), noun)
    if noun is None or noun[0] == "board" and first("type") and re.fullmatch(r"\W*\w*\W*", body):
        for k in ("type", "description", "comment", "name", "mpn", "spec", "footprint", "other", "material"):
            find = lambda t: _noun(_CUT.split(t)[0] if k == "spec" else _GOES.split(t)[0])       # "for the tablet bracket" is where it goes, not what it is
            got = next((g for g in (find(_plain(w).replace("_", " ")) for w in by.get(k, []) if w != name) if g), None)
            if got:
                noun, where = got, f"its {k}"
                break
    if noun and noun[0] in ("connector", "jack", "usb") and not soldered and (re.match(r"(?:CBL|CABLE|WIRE)(?![A-Za-z])", first("id"), re.I) or re.search(r"(?i)\S\s+to\s+(?:(?:fe)?male\s+)?[\w-]*\s*(?:headers?|connectors?|plugs?)\W*$", body)):
        noun, where = ("cable", "cable", noun[2]), "what it joins" if not re.match(r"(?:CBL|CABLE|WIRE)", first("id"), re.I) else f"its id, {first('id')}"
    if label and not soldered and named and (noun is None or where != "its name"):
        noun, where = named, "its label"
    kind, role, word = noun or (None, None, None)
    if soldered and not line.refs and noun is None and re.fullmatch(r"\W*M\d+(?:\.\d+)?\s*[x×*]\s*\d+(?:\.\d+)?(?:\s*mm)?\W*", _plain(name)):
        return _set(line, "fastener", "screw", f"a metric thread, {name!r}, and no reference")
    if soldered and noun and where == "its name":
        if line.refs and _LOOSE_REF.match(line.refs[0]) or not line.refs and role in ("fastener", "cable", "consumable", "tool") and not re.search(r"(?i)\bsm[dt]\b|solder", line.text):
            soldered = False                                        # CASE1, PCB1: numbered as on a drawing; a nut with a package is still a nut
    # a cell of its own that says how the part is come by settles whether it is made for this product
    alone = [w.strip().lower() for k in by if k not in ("name", "mpn", "refs") for w in by[k]]
    made = next((w for w in alone if re.fullmatch(r"(?:fdm |sla |sls )?(?:3-?d[- ]?print(?:ed|s)?|(?:custom|self|in[- ]house)[- ](?:3-?d[- ]?)?(?:print(?:ed|s)?|made|machined|cut)|laser[- ]?cut|cnc(?:[- ]?(?:milled|machined))?|milled|machined|cut[- ]to[- ]length|inject(?:ion)?[- ]mou?lded)"
                                                  r"|(?:pla|petg|abs|asa|tpu|pa12|pa6|nylon)(?:-[cg]f)?(?:\s*/\s*(?:pla|petg|abs|asa|tpu))*", w)), None)
    bought = any(re.fullmatch(r"cots|stock|off[- ]the[- ]shelf|bought|purchased|buy", w) for w in alone)
    if role not in ("fastener", "tool", "printed", "cable") and (used := next((w for w in by.get("group", []) + by.get("type", []) if re.search(r"(?i)\bconsumables?$", w)), None)):
        return _set(line, "consumable", kind, f"the list calls it a consumable: {used!r}")
    if made and role not in ("consumable", "tool") and not line.refs and not bought:
        return _set(line, "printed", "printed", f"made for this product: {made!r}")
    sold = line.maker and not re.search(r"(?i)\b(?:custom|self|own|home|diy|3-?d|print\w*|jlc\w*|pcbway|xometry|craftcloud|maker|made|various|generic|any|n/?a)\b", line.maker)
    if role == "printed" and not drawn and not soldered and (bought or sold or re.search(r"(?i)\boff[- ]the[- ]shelf\b", line.text)) \
            and not re.search(r"(?i)\b(?:3-?d[- ]?print\w*|laser[- ]?cut|custom)\b", line.text):
        return _set(line, "unknown", None, f"{word!r}, but bought and not made for this product" + (f", from {line.maker}" if sold else ""), f"what is {name!r}, and how big is it if it goes inside?")
    if role in ("place", "on-board") and where == "its name" and not line.refs and not _WEAK.match(word) and not re.search(r"\bpi\b", word, re.I):
        phrase = next((p for p in _phrases(body) if _head(p)), "")
        extra = _left_over(phrase, word)
        if extra:
            return _set(line, "unknown", None, f"it names {word!r} and then {extra!r}, which may be another thing", f"what is {name!r}, and how big is it if it goes inside?")
    if re.fullmatch(r"(?i)\W*(misc(?:ellaneous)?|various|sundr(?:y|ies)|others?|assorted)\W*(?:parts|items|hardware)?\W*", name) or re.match(r"(?i)\W*misc(?:ellaneous)?\W*\([^)]*,", name):
        return _set(line, "unknown", None, "several things under one name", f"what is in {line.text!r}, one line each?")
    thread = _read_thread(line.text)
    if kind == "charger" and re.search(r"charger", word, re.I) and not re.search(r"\bwall\b|\d ?W\b", name):
        if _CHARGE_BOARD.search(line.text) or _mpn_words(body):
            kind, role = "board", "place"
        elif not line.refs:
            return _set(line, "unknown", "charger", "a charger: the list does not say whether it is a board inside or a plug outside",
                        f"is {name!r} a board inside the product, or does the product plug into it?")
    if kind == "filament" and word.lower() == "resin":
        role = "consumable"
    said = f"{where}: {word!r}" if noun else ""
    leaf = section.split(" > ")[-1]
    if re.search(r"\bprint(?:ed|able)? (?:parts?|pieces?|components?|files?|items?)\b|\bto print\b|\b3-?d[- ]?print(?:s|ed|ing)?\W*$|^print(?:s|ed|ing)?\W*$|\bstls?\b", leaf, re.I) \
            and not re.search(r"\bnon-?print", leaf, re.I) and (role not in ("fastener", "consumable", "tool") or kind == "standoff" and not thread) \
            and not (role == "place" and not line.refs and re.search(r"/|&|,|\band\b", leaf)):             # "Mechanical / 3D printing" holds both
        return _set(line, "printed", "printed", f"listed under {section!r}")
    if re.fullmatch(r"\W*(?:(?:required|needed|other) )?tools?(?: (?:needed|required|used|list))?\W*", leaf, re.I) and role not in ("consumable", "fastener"):
        return _set(line, "tool", "tool", f"listed under {section!r}")
    if soldered:
        prefix = re.match(r"[A-Z]+", line.refs[0]).group(0) if line.refs and re.match(r"[A-Z]", line.refs[0]) else ""
        if kind in (None, "connector") and re.search(r"usb|type-c-\d", line.text, re.I) and prefix in ("J", "P", "CN", "X", "USB", ""):
            kind, role = "usb", "on-board"
        elif (noun is None or where != "its name" or kind == "board") and prefix in _BODY_REF and kind != _BODY_REF[prefix]:       # LS1, a "full-range driver"
            kind, role, said = _BODY_REF[prefix], "place", f"its reference, {line.refs[0]}"
        elif noun is None and prefix in _BY_REF:
            kind, role = _BY_REF[prefix], "on-board"
        chip = bool(line.refs) and bool(re.match(r"(?:J|P|CN|X|CON)\d", line.refs[0]) or where != "its name" and re.match(r"(?:U|IC|Q|D|R|C|L)\d", line.refs[0]))
        chip = chip or bool(line.refs and _CHIP_REF.match(line.refs[0])) or kind in ("mechanism", "magnet", "key") and where != "its name"     # a contact "spring loaded" is no spring
        pouch = kind == "battery" and re.search(r"(?i)\bli-?po\b|li-?ion|lithium|pouch|\d ?mAh", line.text)                              # a holder's footprint is for its cell, not the cell's own body
        own = prefix in _BODY_REF or prefix == "M" and kind == "motor"
        plugged = _ON_PLUG.search(foot) or own and re.search(rf"(?<!\d){_CHIP_SIZE}(?!\d)", foot)                            # two pads of a 1206 under LS1 are for its wires
        fixed = plugged and not own or not pouch and _ON_BOARD_HOLDER.search(foot) and not (plugged and own) or re.search(r"jack", foot, re.I)
        if _IC_PACKAGE.search(foot) and prefix not in _BODY_REF:
            return _set(line, "on-board", kind if role in ("place", "on-board") and kind not in _LOOSE else "semiconductor", f"soldered: {line.refs[0] if line.refs else 'it'} has a chip's package, {foot!r}")
        if role != "on-board" and re.search(r"(?i)\boff-board\b", name):
            return _set(line, "place", kind, f"{said}, and its name says it is off the board")
        if kind in _EITHER and re.search(r"(?i)\b(?:panel|chassis|bulkhead)[- ]?mount|\brocker\b", name) and not (foot and re.search(r"_", foot)):
            return _set(line, "place", kind, f"{said}, mounted in the wall; the list only numbers it {line.refs[0] if line.refs else ''}".rstrip())
        bodiless = not foot and bool(line.refs) and where == "its name" and not (kind in ("battery-holder", "board") and re.search(r"(?i)\b(?:pcb|board)\b.*\b(?:bom|parts|components)\b", leaf))           # J1, "1.8 in TFT display", and no footprint anywhere: the display, not its plug
        if (kind in _LOOSE | {"battery-holder"} or role == "place" and kind == "board" and not _WEAK.match(word) and not _IC_PACKAGE.search(line.text)) and bodiless and not _CHIP_REF.match(line.refs[0]) \
                and (kind != "board" or re.search(r"(?i)\b(?:boards?|modules?|break-?outs?|pcbs?)\b", name)):
            return _set(line, "place", kind, f"{said}; the list numbers it {line.refs[0]} and gives no footprint for it")
        if kind in _LOOSE and not chip and not fixed:
            return _set(line, "place", kind, f"{said}; it plugs into the board that lists it" + (f" as {line.refs[0]}" if line.refs else ""))
        if kind in ("switch", "button", "knob", "key", "led") and line.refs and not re.match(r"(?:J|P|CN|X|CON|U|IC|A|M|MOD)\d", line.refs[0]) and re.search(r"(?i)pin_?(?:header|socket)|\bjst|_jst|solder_?wire|wire_?pad|terminal_?block", foot):
            return _set(line, "place", kind, f"{said}; its footprint, {foot.split(':')[-1]!r}, is for a plug or wires, so it is held off the board")
        kept = kind if role in ("place", "on-board") else None
        if kind in ("battery", "display", "speaker", "motor", "camera") and re.match(r"(?:J|P|CN|X|CON)\d", line.refs[0] if line.refs else "") and _ON_PLUG.search(foot):
            line.plug = kind
        return _set(line, "on-board", kept, f"soldered: the list gives it " + (f"reference {line.refs[0]}" if line.refs else "a footprint"))
    if role in ("place", None) and not line.refs and (inside := re.search(r"(?i)\b(?:integrated|built[- ]?in)\b(?: (?:on|in|into|to)\b[^|,;)]*)?", " ".join([name, *by.get("mpn", []), *by.get("maker", [])]))):
        return _set(line, "on-board", kind, f"{inside.group(0).strip()!r}: the list says it is part of another")
    if re.search(r"\b3-?d[- ]?print(ed|s)?\b|\blaser[- ]?cut\b", name, re.I) and role not in ("consumable", "tool", "fastener"):
        return _set(line, "printed", "printed", "its name says it is made for this product")
    if role in ("place", "on-board") and re.match(r"\s*smd\b", body, re.I) or kind in _EITHER and (by_it := _SOLDERED.search(line.text)) and not ("pcb" in alone and by_it.group(0).lower() == "pcb"):
        return _set(line, "on-board", kind, f"{said}, and {_SOLDERED.search(line.text).group(0)!r} says it is soldered")
    if kind == "led" and (re.search(r"(?i)\b(?:strips?|rings?|matri(?:x|ces)|bars?|filaments?)\b", " ".join([name, *by.get("mpn", [])])) or re.search(r"(?i)\b(?:neopixel|led|ws28\d\d\w?)s? (?:strips?|rings?|matri(?:x|ces)|bars?|sticks?)\b", line.text)):
        return _set(line, "place", "led", f"{said}, in a body of its own")
    if kind in ("led", "connector") and (re.search(r"\bCOB\b", line.text) or kind == "led" and re.search(r"(?i)\b(?:light(?:ing|s)?|lamps?|illumination)\b", " ".join([*by.get("type", []), leaf]))):
        return _set(line, "unknown", "led", f"{said}, but the list has it as a light of its own, not as a part of a board", f"is {name!r} soldered to a board of the list, or held by the housing? Its size, if the housing holds it?")
    package = _IC_PACKAGE.search(line.text) or line.mpn and _BARE_CHIP.fullmatch(line.mpn) or _ORDERED.search(line.text)
    if package and (role is None or kind in _EITHER or kind == "board" and re.search(r"driver|converter|amplifier|transceiver|controller|receiver|charger", word, re.I)) \
            and not re.search(r"\b(?:modules?|boards?|break-?outs?|adapters?)\b", line.text, re.I):
        return _set(line, "on-board", kind if kind in _EITHER else "semiconductor", f"its package, {package.group(0)!r}, is a chip's: it is soldered to a board")
    if role is None and (chip := next((c for c in (_chip(w.replace("µ", "u").replace("μ", "u")) for w in [name, *by.get("description", []), *(w for w in by.get("mpn", []) if re.search(rf"Ω|\u2126|(?i:ohm)|[pnuµm]F\b|\b{_CHIP_SIZE}\b", w)), *by.get("other", [])]) if c), None)):
        return _set(line, "on-board", "passive", f"{chip!r} is the value or the package of a chip part")
    if role is None and _BOARD_MAKER.search(name) and (mcu := re.search(r"(?<![A-Za-z0-9])(?:RP20[45]0|RP235\d|STM32\w*|nRF5\d+|SAM[DE]\d+|ESP32\S*)", name)):
        return _set(line, "place", "board", f"{mcu.group(0)!r} by {_BOARD_MAKER.search(name).group(0)}, who sells it on a board")
    if role is None and _BARE_CHIP.search(line.text):
        return _set(line, "on-board", "semiconductor", f"{_BARE_CHIP.search(line.text).group(0)!r} is a bare chip")
    if kind in ("connector", None) and re.search(r"\bAWG\b", line.text):
        return _set(line, "cable", "cable", "a wire gauge (AWG)")
    if _ACCESSORY.search(name) and role is None:
        w = _ACCESSORY.search(name).group(0)
        return _set(line, "unknown", "accessory", f"{w!r}: the list does not say whether the housing holds it",
                    f"does the {w.lower()} go through or onto the housing, and where? Its thickness?")
    if role is None and drawn and re.search(r"\.(stl|3mf|obj|step|stp)$", drawn.group(1), re.I):
        return _set(line, "printed", "printed", f"the line is a file of a part, {line.file}")
    if role is None and thread and (thread[0][1] or re.fullmatch(r"\W*M\s?\d+(?:\.\d+)?\W*", body)):
        return _set(line, "fastener", "screw", f"a metric thread, {thread[0][0]:g} mm, and nothing else named")
    if role is None and re.search(r"\btools?\b", section, re.I) and not re.search("consumable", section, re.I):
        return _set(line, "tool", "tool", f"listed under {section!r}")
    if role is None and re.search(r"fasten|screws|bolts", section, re.I):
        return _set(line, "fastener", None, f"listed under {section!r}")
    if role is None:
        return _set(line, "unknown", None, "nothing in the row says what it is",
                    f"what is {name or line.text!r}, and how big is it if it goes inside?")
    if role == "printed" and drawn is None and re.search(r"\bparts\b\s*$", name, re.I):
        role = "unknown"
    _set(line, role, kind, said)


def _finish(line, by=None):
    """Sort, then read what depends on the kind: thread, part number, maker, capacity."""
    _sort(line, by)
    if line.role == "fastener":
        t = _read_thread(re.sub(r"(?<![\w.])m(?=\d{1,2}(?:\.\d)?\s*[x×]\s*\d)", "M", line.text))
        if t:
            line.thread, line.size = t[0], None
            alone = re.findall(rf"(?<![\w.x-]){_N} ?mm\b(?! ?x)", _THREAD.sub(" ", _plain(line.name)))
            if t[0][1] is None and len(alone) == 1 and line.kind in ("screw", "standoff", "insert") and not t[1]:
                line.thread = [t[0][0], _num(alone[0])]             # "10 mm M2 standoffs"
            line.notes = [k for k in line.notes if k["what"] != "size"]
            if t[1]:
                line.note("thread", line.thread, t[1])
    cap = re.search(r"(\d[\d,.]*)\s*(m?)Ah\b", line.text, re.I)
    if cap:
        line.capacity = float(cap.group(1).replace(",", "")) * (1 if cap.group(2) else 1000)
    by = by or {}
    if line.mpn is None and line.role in ("place", "on-board", "unknown"):
        about = [] if line.kind == "passive" and line.refs else [re.split(r"\.\s|;|\b(?:for|with|across|add|like|near|on|drives?)\b", w)[0] for w in by.get("description", [])]      # what else its words name is another part
        words = [w for k in ("comment", "type") for w in by.get(k, [])] + about + ([re.split(r"[(;]|\.\s", w)[0] for w in by.get("spec", [])[:1]] if line.role == "place" else [])
        for w in (by.get("comment", []) if line.refs else []) + [line.name] + words:     # on a board's list the value names the chip
            line.mpn = _mpn_words(w, line.kind)                     # as written: a times sign's twin is a letter here, C0805X7R
            if line.mpn:
                line.note("mpn", line.mpn, f"read out of {w!r}")
                break
    if line.mpn is None and line.role == "fastener" and not line.refs:
        line.mpn = next((m for w in by.get("comment", []) if (m := _mpn_words(w)) and sum(c.isdigit() for c in m) > 4), None)          # "Harwin R25-1001002"
    if line.maker is None:
        said = [m for m in _MAKER.finditer(re.split(r"\.\s", line.name)[0]) if not re.match(r"[\w\s-]{0,12}\b(compatible|style|type|like|clone)\b", line.name[m.end():])]
        line.maker = said[0].group(1) if said else None
    line.optional = line.optional or bool(re.search(r"\boptional\b", " ".join([line.name, line.text, " ".join(str(v) for v in line.raw.values())]), re.I))
    if re.search(r"\sor\s(?!equivalent|similar|compatible|other|better|newer|more|so\b|later|higher)", line.name, re.I) and line.role == "place":
        line.note("name", line.name, "the list gives more than one to choose from")
    return line


def _together(lines):
    """What only the whole list tells."""
    for above, k in zip(lines, lines[1:]):
        if k.role == "unknown" and re.match(r"(?i)\W*(?:the )?(?:same|ditto|as above)\b(?! \w+ing)", k.name):
            _set(k, above.role, above.kind, f"{k.name!r}: as row {above.n}, {above.name!r}", above.ask)
    loose = [k for k in lines if k.kind in ("passive", "semiconductor") and k.role == "on-board"]
    table = [k for k in lines if getattr(k, "_by", None)]
    if len([k for k in loose if k in table]) >= max(3, len(table) / 4) and not any(k.refs for k in lines):
        for k in table:
            if k.role == "place" and k.kind in _EITHER and not re.search(r"\bpanel\b|\bmount|\brocker\b|\btoggle\b", k.text, re.I) and (k.kind != "antenna" or re.search(r"(?i)\b(?:chip|ceramic|pcb)\b", k.text)):
                k.inferred = "the list also buys the board's resistors and chips, so it is soldered there"
                _set(k, "on-board", k.kind, f"{k.why}; {k.inferred}")
    drawn = [k for k in table if k.refs and k._by.get("footprint")]
    for k in table:
        if k.refs and k.role == "on-board" and k.kind in _EITHER | _LOOSE and not k._by.get("footprint") and not re.match(r"[A-Za-z]+_\w", k.name) and not _CHIP_REF.match(k.refs[0]) and len(drawn) * 5 >= 4 * len([q for q in table if q.refs]):
            _set(k, "place", k.kind, f"{k.refs[0]} is the one with no footprint on a list that gives the others theirs, so it is on no board")      # SW_Rotary_1x4 is a symbol of the drawing, so it may be
    bare = next((k for k in lines if k.role == "place" and k.kind == "board" and _BARE_BOARD.search(k.name) and not _OWN_BOARD.search(k.name)), None)
    chips = [k for k in lines if k.role == "on-board" and k.kind in ("passive", "semiconductor", "led") and not k.refs]
    if bare and not any(k.refs for k in lines if k.role == "on-board"):
        for k in lines:
            if k.role == "unknown" and k.kind is None and len(chips) > 2 and (ic := _CHIP_FAMILY.search(k.name)) and not _OFF_BOARD.search(k.text) and not _BOARD_MAKER.search(k.name):
                k.inferred = f"{ic.group(0)!r} is a chip's number, and the list has the bare board {bare.name!r} on row {bare.n} and {len(chips)} lines of chips to solder to it"
                _set(k, "on-board", "semiconductor", k.inferred)
            through = k.kind in ("switch", "button", "usb", "jack") or k.kind == "knob" and not re.search(r"\bknobs?\b", k.name, re.I) or k.kind == "key" and not re.search(r"\bcaps?\b|keycaps?", k.name, re.I) \
                or k.kind == "speaker" and re.search(r"\bbuzzers?\b", k.name, re.I)
            named = k.kind and re.search(rf"\b{k.kind}", bare.name, re.I) or re.search(r"\btact(?:ile)?\b|hot-?swap", k.text, re.I)             # a "Button PCB"; a tactile switch is made for one
            if k.role == "place" and through and (chips or named) and not k.file and not _OFF_BOARD.search(k.text):
                k.inferred = f"the list has the bare board {bare.name!r} on row {bare.n}" + (f" and {chips[0].name!r} to solder to it" if chips else "") + ", so this is soldered there too"
                _set(k, "on-board", k.kind, f"{k.why}; {k.inferred}")
    # an ID like FST-M3X8 groups the maker's own way
    groups = {}
    for k in lines:
        m = re.match(r"([A-Z]{2,5})-", str(next((v for h, v in k.raw.items() if re.search(r"\b(id|sku|part no|number)\b", h, re.I)), "")))
        if m:
            groups.setdefault(m.group(1), []).append(k)
    for prefix, group in groups.items():
        known = [k.role for k in group if k.role != "unknown"]
        top = max(set(known), key=known.count) if known else None
        if len(known) >= 3 and known.count(top) * 5 >= 4 * len(known):
            for k in group:
                if k.role == "unknown":
                    _set(k, top, None, f"its id starts {prefix}-, and {known.count(top)} of the {len(known)} others that do are {top}")
    # the bare board under an assembled one is the same board
    stem = lambda k: {w for w in re.findall(r"[a-z0-9]+", re.sub(r"\bv?\d+\.\d+\b", " ", k.name.lower())) if w not in ("pcb", "pcba", "board", "bare", "assembled")}
    built = [k for k in lines if re.search(r"\bpcba\b", k.name, re.I)]
    for k in lines:
        if re.search(r"\bpcb\b", k.name, re.I):
            twin = next((b for b in built if stem(b) and stem(b) == stem(k)), None)
            if twin:
                _set(k, "on-board", "board", f"the bare board of the assembly on row {twin.n}")
    # cells go in their holder
    holders = [k for k in lines if k.kind == "battery-holder" and k.role == "place"]
    code = lambda k: set(re.findall(r"\b(?:18650|21700|14500|10440|CR\d{4}|AAA?)\b", k.text, re.I))
    for k in lines:
        if k.kind == "battery" and k.role == "place" and holders and (k.size is None or k.round):
            h = next((h for h in holders if code(h) & code(k)), None)
            if h is None and code(k):
                h = next((h for h in holders if not code(h)), None)
            if h:
                k.within = h.n
    # headings that are one way or another to build it
    opts = [s for s in dict.fromkeys(k.section for k in lines if k.section) if re.search(r"\b(option|variant|version|alternative)\b", s.split(" > ")[-1], re.I)]
    if len(opts) > 1:
        for k in lines:
            k.choice = k.section.split(" > ")[-1] if k.section in opts else None
    _other_sources(lines)
    _set_apart(lines)


_INSTEAD = re.compile(r"(?i)\W*(?:alternat(?:iv)?es?|substitutes?|(?:alternat(?:iv)?e|other|second|backup) (?:parts?|sources?|suppliers?|components?))(?: (?:parts?|sources?|suppliers?|components?))?\W*$")


def _other_sources(lines):
    """Under a heading "Alternatives", a part the list has already is the same part from another shop or maker, not a second one. One the list has nowhere else stays."""
    words = lambda k: {re.sub(r"s$", "", w) for w in re.findall(r"[a-z0-9.]+", k.name.lower())}                    # noqa: E731
    told = lambda k: {w.strip().lower() for w in (getattr(k, "_by", None) or {}).get("description", []) if len(w.split()) > 2}        # noqa: E731
    spare = [k for k in lines if _INSTEAD.fullmatch((k.section or "").split(" > ")[-1])]
    main = [k for k in lines if not any(k is q for q in spare)]
    for k in spare:
        w = words(k)
        twin = next((q for q in main if w and (w <= words(q) or words(q) and words(q) <= w) or told(k) & told(q)), None) or \
            next((q for q in main if k.kind and q.kind == k.kind and (w & words(q) - {"to", "x", "for", "and", "the", "mm"} or k.thread and q.thread and k.thread[0] == q.thread[0])), None)
        if twin and isinstance(lines, Bom):
            lines.skipped.append((k.n, k.text, f"another source for {twin.name!r} on row {twin.n}: it stands under {k.section!r}"))
            lines[:] = [q for q in lines if q is not k]


# numbers of chips that are sold as little boards too, under the same name: only a list that buys a board's other chips settles which
_CHIP_FAMILY = re.compile(r"(?<![A-Za-z0-9])(?:STM32[A-Z]\d{3}\w+|STM8\w+|ATSAM\w+|RP20[45]0|CH32\w+|CH340\w?|CP210\d\S*|FT23\d\w*|nRF5\d{3,4}\S*|(?:TPS|TLV|LP|BQ|TP|MCP|MAX|LTC?|LM|AP|DRV|TXB|TXS|PCA|TCA|ADS|PCM|INA|MP|ME|SY|XC|HT|AT24|W25Q|TMC|CAT|SN|Si|PE)\d{3,}[\w./-]*)")
_BOARD_MAKER = re.compile(r"(?i)\b(?:waveshare|seeed|adafruit|sparkfun|pimoroni|lilygo|wemos|lolin|dfrobot|m5stack|weact)\b")          # they sell boards, not chips
_BARE_BOARD = re.compile(r"\b(?:pcbs?|printed circuit boards?|circuit boards?|mother ?boards?|main ?boards?)\b", re.I)
_OWN_BOARD = re.compile(r"\b(?:modules?|break-?outs?|dev\w*|arduino|esp32\S*|raspberry|pico|teensy|feather|xiao|drivers?|chargers?|proto\w*|perf\w*|assembled|pcba|adapters?|amplifiers?|flex\w*)\b", re.I)
_OFF_BOARD = re.compile(r"\b(?:panel|chassis|bulkhead|threaded|wired|leads?|cables?|extension|rocker|toggle|arcade|modules?|break-?outs?|boards?|waterproof|vandal|illuminated|snap-?in|(?:1[6-9]|2\d|30) ?mm)\b|\bmount(?!\w*\s+on\b)", re.I)
_FLEX = re.compile(r"(?<!rigid[- ])\b(?:fpca?|flex(?:ible)?)[ -](?:printed )?(?:circuit(?: board)?|board|pcba?|v?\d[\d.]*\W*$)", re.I)
_JOINT = re.compile(r"\b(gaskets?|o-?rings?|seals?)\b", re.I)


def _set_apart(lines):
    """What a line's own words, or the lines round it, show to need no place inside. Each takes its evidence from the list, and a part that could
    take room without it stays a question: a bare "charger" is asked about, one with its own board and its own feet is a product."""
    words = lambda k: re.findall(r"[a-z0-9]+", k.name.lower())
    bare = lambda k: k.size is None and k.mass is None and k.file is None and not k.refs
    for k in lines:                                                 # a charger or a dock that has a board and an outside of its own
        own = set(words(k)) if k.kind in ("charger", "adapter") and k.role in ("unknown", "place", "tool") else set()
        its = [q for q in lines if len(own) > 1 and q is not k and own < set(words(q))]
        out = next((q for q in its if q.kind == "foot" or re.search(r"\b(case|housing|enclosure|shell|base|stand)\b", q.name, re.I)), None)
        if out and any(q.kind == "board" for q in its):
            k.apart = f"a second product on this list: rows {', '.join(str(q.n) for q in its)} bear its name, with a board of its own and {out.name!r}"
            for q in its:
                if q.role in ("place", "unknown"):
                    q.apart = f"part of {k.name!r} (row {k.n}), a second product on this list"
    counted = [k for k in lines if (getattr(k, "_by", None) or {}).get("qty")]
    for i, k in enumerate(lines):
        if k.role == "consumable" and re.search(r"\b(veneers?|decals?)\b", k.name, re.I):
            k.apart = "a thin facing stuck on the finished part: no room is kept for it"
        if k.apart or k.role not in ("place", "unknown"):
            continue
        by = getattr(k, "_by", None) or {}
        blank = k.role == "unknown" and k.why != "the row names nothing" and k.kind is None and bare(k) and k.quantity == 1
        if blank and by and not by.get("qty") and len(counted) * 10 >= 9 * (len(lines) - 1) and words(k):
            named = next((q for q in lines if q is not k and any(w.startswith(words(k)[0]) for w in words(q)) and len(words(k)[0]) > 2), None)
            if named:
                k.apart = f"a heading, the product's own name: the one row with no quantity, and row {named.n} is {named.name!r}"
        elif blank and re.search(r"\b(?:parts|components)\W*$", k.name, re.I) and not k.why.startswith("several") and len(lines) - i > 2:
            k.apart = "a heading: it names a group of parts, and the rows under it name them"
        elif i == 0 and k.role == "unknown" and bare(k) and re.match(r"\W*(?:things|parts?|stuff|components?|items?|shopping|bom|list|bill)\b.*\b(?:for|of)\b", k.name, re.I):
            k.apart = "the list's title"
        elif k.kind == "accessory":
            k.apart = "it goes on the outside; the form is used as it is, so nothing is added to hold it and no pull on it is in the loads"
        elif k.kind == "foot":
            k.apart = "stuck on underneath, outside the form: nothing inside makes room for it"
        elif k.kind == "filter" and bare(k) and _JOINT.search(k.name):
            k.apart = "squeezed in a joint; the list gives no size, so no groove or room is kept for it"
        elif k.kind == "board" and bare(k) and _FLEX.search(k.name):
            k.apart = "a flexible circuit: it folds round the other parts as a cable does, so like a cable it is not placed and no room is kept for it"


# ---- the formats --------------------------------------------------------------------------------------------------------------

_NOT_PARTS = re.compile(r"\b(notes?|safety|warnings?|licen[cs]e|instructions?|steps?|assembly guide|overview|features|contents|changelog|"
                        r"credits|links|references|troubleshooting|wiring guide|where to buy)\b", re.I)
# about the list, whatever part of its name it bears: "Component count summary", "What is NOT on this BOM", "Sourcing notes"
_ABOUT_LIST = re.compile(r"\b(?:summary|not (?:on|in|part of|included|bought|ordered|needed)|notes|where to buy|purchasing|suppliers|sourcing|budget|runtime|estimates?|breakdown|total (?:\w+ ){0,2}costs?|costs? (?:summary|roll-?up|overview)|order(?:ing)? checklist)\b", re.I)
_LIST_ITSELF = re.compile(r"\b(?:boms?|bill of materials|parts? list)\b", re.I)
_PARTS_HEAD = re.compile(r"\b(boms?|bill of materials|bill|parts?(?: list)?|components?|materials|hardware|electronics|electrical|"
                         r"mechanical|fasteners|screws|tools|consumables|shopping list|(?:what )?you(?:'| wi)?ll need|requirements|vitamins)\b", re.I)


_VERB = re.compile(r"\b(is|are|was|were|must|should|can|will|you|your|needs?|requires?|does|do not|don't|make sure|please)\b", re.I)


def _is_prose(t):
    """Whether words are a remark and not a part. What stands before a colon or in the first sentence, brackets aside,
    decides: a short noun there is a part, whatever is said about it after."""
    head = re.split(r"\.\s|:\s", re.sub(r"\([^)]*\)", " ", t))[0]
    if len(head.split()) <= 9 and _noun(_plain(head)) and not _VERB.search(head) or _several(t):
        return False
    w = t.split()
    return len(w) > 24 or len(w) > 9 and bool(_VERB.search(t)) \
        and not re.match(r"\d+\s", t)


def _several(name):
    """The things in a line that names several ("toggle switch, 5 mm LED + resistors, push button"): only where three or
    more pieces each name one, and they are not all the same kind."""
    parts, depth, cur = [], 0, ""
    for c in name:
        depth += (c in "([") - (c in ")]")
        if depth <= 0 and c in ",+;&":
            parts, cur = parts + [cur], ""
        else:
            cur += c
    parts = [p.strip() for p in parts + [cur] if p.strip()]
    nouns = [_noun(_plain(p)) for p in parts]
    if len(parts) < 3 or not all(nouns) or len({k[1] for k in nouns}) < 2:
        return None
    return parts


def _plus(name):
    """The things in a name joined by "+" or by "and" with a count of its own ("OLED display + 4 tact switches"), each with a noun and not all
    of one role; None otherwise. "Battery and display connector" is one connector, "LED + resistor" both stay on the board."""
    parts, depth, cur = [], 0, ""
    for c in re.split(r"(\s\+\s*|;\s*|\s(?:&|and)\s+(?=\d+\s*[x×]?\s*[A-Za-z]|a\s)|[()])", name):
        depth += (c == "(") - (c == ")")
        if depth == 0 and c and re.fullmatch(r"\s\+\s*|;\s*|\s(?:&|and)\s+", c):
            parts, cur = parts + [cur], ""
        else:
            cur += c or ""
    parts = [p.strip() for p in parts + [cur] if p.strip()]
    nouns = [_noun(_plain(p)) for p in parts]
    if len(parts) < 2 or not all(nouns) or any(re.search(r"\b(?:with|for|to|w/)\b", p, re.I) for p in parts[:-1]) or len({r for _, r, _ in nouns}) == 1 and nouns[0][1] != "place" or len({k for k, _, _ in nouns}) == 1:
        return None
    return parts


def _words_line(n, t, section, details=(), links=()):
    """A Line from words alone."""
    line = Line(n, t, " | ".join([t, *details]), section=section, raw={"line": t, **({"details": list(details)} if details else {}), **({"links": list(links)} if links else {})})
    m = _REFS_FIRST.match(t)
    if m:
        line.refs = _read_refs(re.sub(r"\band\b|&|/", ",", m.group(1)))
        line.name = t[m.end():].strip()
    q, line.name = _quantity_words(line.name)
    line.name = re.sub(r"^\(?optional\)?[,:]?\s*", "", line.name, flags=re.I)
    if q is None and line.refs:
        q = len(line.refs)
    line.quantity = 1 if q is None else q
    if q is None:
        line.note("quantity", 1, "no quantity on the list: read as 1")
    elif re.match(r"\W*(?:optional\W+)?\d+\s*x?\s*(?:-|–|to)\s*\d+\s*[x×]", t, re.I):
        line.note("quantity", q, f"{t!r} on the list: the larger")
    if re.search(r"\bpack of \d+\b", t, re.I):
        line.notes = [k for k in line.notes if k["what"] != "quantity"]
        line.note("quantity", line.quantity, f"{t!r} on the list: how many of the pack are used is not said")
    pieces = _several(line.name) or _plus(line.name)
    if pieces:
        out = []
        for p in pieces:
            for k in _words_line(n, p, section):
                k.raw = dict(line.raw)
                k.quantity *= line.quantity
                out.append(k)
        return out
    size = _read_size(line.name) or next((s for s in (_read_size(d) for d in details) if s), None)
    _take_size(line, size, t)
    mass = _read_mass(line.text)
    if mass:
        line.mass = round(mass[0], 9)
        if mass[1]:
            line.note("mass", line.mass, "the list gives it as about")
    return [_finish(line)]


def _cells(row):
    """Cells of a Markdown table row; a `|` in a link or code, or after a backslash, is not a border."""
    row = row.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") and not row.endswith("\\|") else row
    return [c.replace("\0", "|").strip() for c in row.replace("\\|", "\0").split("|")]


def _rule_row(s):
    return bool(re.fullmatch(r"\s*\|?\s*(?::?-{2,}:?|:-:?|-:)\s*(\|\s*(?::?-{2,}:?|:-:?|-:)\s*)*\|?\s*", s)) and "|" in s


_PROPERTY = re.compile(r"[\w /.&()-]{0,24}\b(?:manufacturer|number|p/n|sku|asin|dimensions?|size|weight|voltage|current|power|resolution|interface|type|pitch|colou?r|output|input|capacity|length|rating|material|cpu|ram|"
                       r"wi-?fi|bluetooth|price|supplier|temp\w*|refresh|resistance|force|life|time|angle|depth|area|efficiency|certifications?|mounting|idle|peak|standby|protocol|frequency|range|accuracy)\b[^:]{0,20}:\s*\S", re.I)


def _groups(blocks):
    """Runs of bullets under one heading."""
    runs = []
    for b in blocks:
        if b[0] == "bullet" and runs and runs[-1][-1][1] == b[1] and runs[-1] and runs[-1][-1] is prev:
            runs[-1].append(b)
        elif b[0] == "bullet":
            runs.append([b])
        prev = b
    return runs


def _paragraphs(blocks):
    """Runs of two or more rows of words with nothing between them."""
    runs = []
    for b in blocks:
        if b[0] == "line" and runs and runs[-1][-1][2] == b[2] - 1:
            runs[-1].append(b)
        elif b[0] == "line":
            runs.append([b])
    return [r for r in runs if len(r) > 1]


def _read_document(text):
    """Markdown or plain lines: headings, tables, bullets, and lines that stand alone."""
    src = text.splitlines()
    skipped, blocks, heads = [], [], []
    is_bullet = re.compile(r"(\s*)(?:[-*+•]|\d{1,2}[.)])\s+(.*)")
    has = {"table": any(_rule_row(s) for s in src), "bullet": sum(bool(is_bullet.match(s)) for s in src) >= 2}
    fences = [i for i, s in enumerate(src) if s.strip().startswith("```")]
    only_fenced = fences and not any(s.strip() and not s.strip().startswith(("#", "```")) for i, s in enumerate(src) if i < fences[0] or i > fences[-1])
    section = lambda: " > ".join(h for _, h in heads) or None
    skip = lambda i, why: skipped.append((i + 1, src[i].strip(), why))
    i, fenced, bold = 0, False, None
    while i < len(src):
        s = src[i]
        t = s.strip()
        if t.startswith("```"):
            fenced = not fenced
            skip(i, "a code mark")
        elif not t:
            pass
        elif fenced and not only_fenced:
            skip(i, "inside a code block")
        elif re.match(r"#{1,6}\s", t):
            level = len(t) - len(t.lstrip("#"))
            heads = [h for h in heads if h[0] < level] + [(level, _strip_marks(t.strip("# "))[0])]
            skip(i, "a heading")
        elif i + 1 < len(src) and re.fullmatch(r"\s*(={3,}|-{3,})\s*", src[i + 1]) and "|" not in s and not is_bullet.match(s):
            heads = [h for h in heads if h[0] < 2] + [(2 if "-" in src[i + 1] else 1, _strip_marks(t)[0])]
            skip(i, "a heading")
            skip(i + 1, "a rule")
            i += 1
        elif re.fullmatch(r"[-=_*]{3,}", t):
            skip(i, "a rule")
        elif "|" in s and i + 1 < len(src) and _rule_row(src[i + 1]):
            j = i + 2
            while j < len(src) and "|" in src[j] and src[j].strip():
                j += 1
            blocks.append(("table", section(), [(k + 1, _cells(src[k])) for k in [i, *range(i + 2, j)]]))
            skip(i + 1, "a rule")
            i = j - 1
        elif is_bullet.match(s):
            m = is_bullet.match(s)
            j = i + 1
            while j < len(src) and src[j].strip() and not is_bullet.match(src[j]) and "|" not in src[j] and not src[j].strip().startswith(("#", ">", "```", "---", "===")):
                j += 1
            blocks.append(("bullet", section(), i + 1, len(m.group(1).expandtabs(4)), " ".join([m.group(2)] + [x.strip() for x in src[i + 1:j]])))
            for k in range(i + 1, j):
                skip(k, f"goes on from row {i + 1}")
            i = j - 1
        elif s[:1] in " \t" and blocks and blocks[-1][0] == "bullet":
            blocks.append(("bullet", section(), i + 1, max(len(s.expandtabs(4)) - len(s.expandtabs(4).lstrip()), blocks[-1][3] + 1), t))
        elif t.startswith((">", "<!--", "![", "<p", "</", "<img")):
            skip(i, "a remark" if t.startswith(">") else "a picture or a mark")
        elif t.endswith(":") and _quantity_words(_strip_marks(t)[0])[0] is None or re.fullmatch(r"\*\*[^*]+\*\*:?", t):
            heads = [h for h in heads if h[0] < 7] + [(7, _strip_marks(t)[0].rstrip(":"))]
            skip(i, "a heading")
        else:
            blocks.append(("line", section(), i + 1, t))
        i += 1
    for group in _groups(blocks):                                   # "Resolution: 400 x 300", "Part Number: ...": about one part, not parts
        told = [b for b in group if _PROPERTY.match(_strip_marks(b[4])[0])]
        if len(told) >= 3 and len(told) * 2 >= len(group):
            skipped += [(b[2], _strip_marks(b[4])[0], "about one part, not a part") for b in group]
            blocks = [b for b in blocks if b not in group]
    for run in _paragraphs(blocks) if any(b[0] == "table" for b in blocks) else []:        # sentences over several rows, beside a table
        if any(len(b[3].split()) > 8 for b in run) and not any(_quantity_words(_strip_marks(b[3])[0])[0] for b in run):
            skipped += [(b[2], _strip_marks(b[3])[0], "a remark") for b in run]
            blocks = [b for b in blocks if b not in run]
    # where the document has a parts-list heading, only what stands under one is the list
    under = lambda sec: bool(sec) and bool(_PARTS_HEAD.search(sec))
    scoped = any(under(b[1]) and b[0] != "line" for b in blocks) and any(b[1] for b in blocks)
    lines = Bom()
    lines.skipped = skipped
    listed = has["table"] or has["bullet"]
    k = 0
    while k < len(blocks):
        b = blocks[k]
        k += 1
        rows = b[2] if b[0] == "table" else [(b[2], [b[-1]])]
        leaf = (b[1] or "").split(" > ")[-1]
        counted = {"name", "qty"} <= {c for c, _ in _header(rows[0][1]) or []} if b[0] == "table" else _quantity_words(_strip_marks(b[-1])[0])[0] is not None and _noun(_plain(b[-1])) is not None
        path = [h for h in (b[1] or "").split(" > ") if len(h.split()) <= 6]
        over = next((h for h in reversed(path[1:-1] if len(path) > 2 else path[1:]) if _PARTS_HEAD.search(h) or _NOT_PARTS.search(h)), "")      # "Where to buy > USA"
        leaf = path[-1] if path and len(leaf.split()) > 6 else leaf     # a sentence that ends in ":" stands under the heading above it
        aside = _NOT_PARTS.search(leaf) and not _PARTS_HEAD.search(leaf) or leaf.endswith("?") and "need" not in leaf.lower() or not _PARTS_HEAD.search(leaf) and _NOT_PARTS.search(over) and not _PARTS_HEAD.search(over)
        above = next((h for h in reversed((b[1] or "").split(" > ")[1:-1]) if _ABOUT_LIST.search(h) and not _LIST_ITSELF.search(h)), None) if not _PARTS_HEAD.search(leaf) or _ABOUT_LIST.search(leaf) else None
        about = above and not counted or _ABOUT_LIST.search(leaf) and (not _LIST_ITSELF.search(leaf) or re.search(r"\bsummary|\bnot\b", leaf, re.I)) and not counted
        about = about or has["table"] and bool(re.search(r"(?i)\border(?:ing)? checklist\b", leaf))         # the same parts once more, by shop
        why = f"under {above or leaf!r}, which is about the list" if about else "not under the parts list's heading" if scoped and not under(b[1]) and not counted else f"under {leaf!r}" if aside else None
        if why:
            skipped += [(n, " | ".join(c), why) for n, c in rows]
            continue
        if b[0] == "table":
            qty = any(r == "qty" for r, _ in _header(rows[0][1]) or [])
            for row in _table(rows, b[1], skipped):
                _keep(lines, _from_cells(*row, qty), row)
        elif b[0] == "bullet":
            _, sec, n, indent, t = b
            below = []
            while k < len(blocks) and blocks[k][0] == "bullet" and blocks[k][3] > indent:
                below.append(blocks[k])
                k += 1
            words, links = _strip_marks(t)
            q = _quantity_words(words)[0]
            if below and q is None and (any(_quantity_words(_strip_marks(x[4])[0])[0] is not None for x in below) or _noun(_plain(words)) is None):
                skipped.append((n, words, "a heading over the lines below it"))
                blocks[k - len(below):k] = [(x[0], " > ".join(h for h in (sec, words) if h), *x[2:]) for x in below]
                k -= len(below)
                continue
            if _is_prose(words) and q is None and not below:
                skipped.append((n, words, "a remark"))
                continue
            details = [_strip_marks(x[4])[0] for x in below]
            skipped += [(x[2], d, f"about the part on row {n}") for x, d in zip(below, details)]
            _add_words(lines, n, words, sec, details, links)
        else:
            _, sec, n, t = b
            words, links = _strip_marks(t)
            if not words:
                skipped.append((n, t, "a link alone"))
            elif has["table"] and words.endswith(".") and len(words.split()) > 5 and _quantity_words(words)[0] is None:
                skipped.append((n, words, "a remark"))
            elif listed and _quantity_words(words)[0] is None and (len(words.split()) > 8 or _noun(_plain(words)) is None) or _is_prose(words):
                skipped.append((n, words, "a remark"))
            else:
                _add_words(lines, n, words, sec, (), links)
    return lines


def _add_words(lines, n, words, section, details, links):
    if _COST.match(words) and not re.search(r"\bx\b", words):
        lines.skipped.append((n, words, "a cost, not a part"))
    else:
        lines.extend(_words_line(n, words, section, details, links))


def _keep(lines, got, row):
    if isinstance(got, str):
        lines.skipped.append((row[0], " | ".join(str(v) for v in row[3].values()), got))
    elif not got.refs and got.size is None and not got.mpn and (pieces := _plus(got.name)):
        for p in pieces:
            for k in _words_line(got.n, p, got.section):
                k.quantity, k.raw, k.fitted = k.quantity * got.quantity, dict(got.raw), got.fitted
                k.note("quantity", k.quantity, f"row {got.n} names {len(pieces)} things: {got.name!r}")
                lines.append(k)
    else:
        lines.append(_finish(got, got._by if hasattr(got, "_by") else {}))


def _read_delimited(text):
    """A CSV in any of the usual separators, its header wherever it stands (KiCad's scripts write lines above it), or None."""
    best = None
    for sep in (",", ";", "\t", "|"):
        if sep not in text:
            continue
        reader = csv.reader(io.StringIO(text), delimiter=sep, skipinitialspace=True)
        rows, start = [], 1
        try:
            for r in reader:
                rows.append((start, r))
                start = reader.line_num + 1
        except csv.Error:
            continue
        for at, (n, r) in enumerate(rows[:25]):
            h = _header(r)
            if h:
                score = sum(x is not None for x, _ in h)
                if best is None or score > best[0]:
                    best = (score, at, rows)
                break
    if best is None:
        return None
    _, at, rows = best
    out = Bom()
    out.skipped += [(n, ", ".join(r), "above the table's header") for n, r in rows[:at] if any(c.strip() for c in r)]
    header, section, body = rows[at], None, []
    qty = any(r == "qty" for r, _ in _header(header[1]))
    out.skipped.append((header[0], ", ".join(header[1]), "the table's header"))

    def flush():
        for row in _table(body, section, out.skipped, header[1]):
            _keep(out, _from_cells(*row, qty), row)
        body.clear()

    def heads(r):
        """Whether a row is the header of another table: nearly all its cells are names of columns, or most of them with a name and a quantity among them."""
        h, filled = [x for x, _ in _header(r) or [] if x], [c.strip() for c in r if c.strip()]
        return bool(h) and (len(h) >= max(2, len(filled) - 1) or "qty" in h and {"name", "description"} & set(h) and len(h) * 4 >= 3 * len(filled)) and not any(re.fullmatch(r"\d+", c) for c in filled)

    after = rows[at + 1:]
    for i, (n, r) in enumerate(after):
        filled = [c.strip() for c in r if c.strip()]
        words = [c for c in filled if re.search(r"[A-Za-z]{2}", c)]
        above = len(words) == 1 and len(header[1]) > 2 and heads(next((q for _, q in after[i + 1:] if any(c.strip() for c in q)), []))         # "3D printed parts", with a sum beside it
        if not filled:
            if r:
                out.skipped.append((n, "", "an empty row"))
        elif heads(r):
            flush()
            header = (n, r)
            out.skipped.append((n, ", ".join(r), "a table's header"))
        elif above or len(filled) == 1 and len(header[1]) > 2 and (_noun(_plain(filled[0])) is None or filled[0].endswith(":") or re.search(r"(?i)\boptions\W*(?:\(.*\))?\W*$", filled[0])):
            flush()
            section = re.sub(r"\s{2,}.*", "", words[0] if above else filled[0]).rstrip(":")
            out.skipped.append((n, ", ".join(filled), "a heading"))
        else:
            body.append((n, r))
    flush()
    return out


def _read_spaced(text):
    """A list set in columns with spaces, as Eagle's "export partlist" writes it: each column starts where its heading does. None if it is not that."""
    src = text.splitlines()
    for at, s in enumerate(src[:25]):
        starts = [m.start() for m in re.finditer(r"(?<!\S)\S+(?: \S+)*", s)]
        cells = [s[a:b].strip() for a, b in zip(starts, [*starts[1:], None])]
        if len(cells) < 3 or re.search(r"[,;|\t]", s) or not _header(cells):
            continue
        rows = [(i + 1, r) for i, r in enumerate(src[at + 1:], at + 1) if r.strip()]
        if len(rows) < 2 or sum(all(a >= len(r) or r[a - 1] == " " for a in starts[1:]) for _, r in rows) * 10 < 9 * len(rows):
            return None
        out = Bom()
        out.skipped += [(i + 1, r.strip(), "above the table's header") for i, r in enumerate(src[:at]) if r.strip()] + [(at + 1, s.strip(), "the table's header")]
        qty = any(r == "qty" for r, _ in _header(cells))
        for row in _table([(n, [r[a:b].strip() for a, b in zip(starts, [*starts[1:], None])]) for n, r in rows], None, out.skipped, cells):
            _keep(out, _from_cells(*row, qty), row)
        return out
    return None


def _read_headless(text):
    """Rows with no header but one column of whole numbers in every row: names and how many of each. None if it is not that."""
    src = [(i + 1, s) for i, s in enumerate(text.splitlines()) if s.strip()]
    for sep in ("\t", ";", ","):
        rows = [(n, next(csv.reader([s], delimiter=sep, skipinitialspace=True))) for n, s in src]
        w = len(rows[0][1]) if rows else 0
        if w < 2 or len(rows) < 2 or any(len(r) != w for _, r in rows):
            continue
        counts = [j for j in range(w) if all(re.fullmatch(r"\s*\d{1,4}\s*[x×]?\s*", r[j]) for _, r in rows) and [int(re.sub(r"\D", "", r[j])) for _, r in rows] != list(range(1, len(rows) + 1))]
        if len(counts) == 1:
            out, words = Bom(), [j for j in range(w) if j != counts[0]]
            header = ["quantity" if j == counts[0] else "name" if j == words[0] else f"column {j + 1}" for j in range(w)]
            for row in _table(rows, None, out.skipped, header):
                _keep(out, _from_cells(*row, True), row)
            return out
    return None


def _read_objects(data, n0=0):
    """JSON: a list of parts, or an object holding one."""
    out = Bom()
    if isinstance(data, dict):
        rows = next((data[k] for k in data if re.fullmatch(r"(?i)parts|components|bom|items|lines|materials|rows|parts_?list", k) and isinstance(data[k], (list, dict))), None)
        if rows is None and data and all(isinstance(v, (int, float, str)) for v in data.values()) and not any(_header([k]) for k in data):
            rows = [{"name": k, "quantity": v} for k, v in data.items()]
        elif rows is None and data and all(isinstance(v, list) for v in data.values()):
            for head, group in data.items():
                got = _read_objects(group, n0 + len(out))
                for k in got:
                    k.section = head
                    _finish(k, getattr(k, "_by", None))
                out.extend(got)
                out.skipped += got.skipped
            return out
        elif rows is None:
            rows = [data]
        else:
            out.skipped += [(0, k, "not the parts") for k in data if data[k] is not rows]
        if isinstance(rows, dict):
            rows = [{"name": k, **(v if isinstance(v, dict) else {"quantity": v})} for k, v in rows.items()]
        data = rows
    for n, item in enumerate(data, n0 + 1):
        if not isinstance(item, dict):
            out.extend(_words_line(n, str(item), None))
            continue
        flat = {}
        for k, v in item.items():
            k = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", k)
            if isinstance(v, (list, tuple)):
                v = " x ".join(map(str, v)) if all(isinstance(x, (int, float)) for x in v) and re.match("size|dim", k, re.I) else ", ".join(map(str, v))
            elif isinstance(v, dict):
                v = json.dumps(v)
            flat[k] = "" if v is None else str(v)
        row = _table([(n, list(flat.values()))], None, out.skipped, list(flat))
        for r in row:
            _keep(out, _from_cells(*r, any(x == "qty" for x, _ in _header(list(flat)) or [])), r)
            if out and out[-1].n == n:
                out[-1].raw = dict(item)
    return out


def read_bom(source, base_dir=None) -> Bom:
    """Every line of a parts list, sorted. `source`: a file, the list's own text, or its parsed JSON.

    Returns a list of `Line`; `.skipped` has the rest of the source and why each piece is not a part."""
    if isinstance(source, (list, dict)):
        text, data = None, source
    else:
        text, data = str(source), None
        path = os.path.join(base_dir, text) if base_dir and not os.path.isabs(text) else text
        if isinstance(source, os.PathLike) or "\n" not in text and len(text) < 1000 and os.path.isfile(path):
            if re.search(r"\.(xlsx?|ods|pdf|docx?)$", text, re.I):
                raise ValueError(f"{text}: save the parts list as CSV, or paste its rows")
            with open(path, "rb") as f:
                b = f.read()
            for enc in ("utf-16" if b[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "cp1252"):
                try:
                    text = b.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
        elif "\n" not in text and re.fullmatch(r"\S+\.(csv|tsv|json|md|txt|xlsx?)", text.strip(), re.I):
            raise FileNotFoundError(path)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if text.lstrip()[:1] in ("[", "{"):
            try:
                data = json.loads(text)
            except ValueError:
                data = None
    if data is not None:
        lines = _read_objects(data)
    else:
        marked = any(_rule_row(s) for s in text.splitlines()) or bool(re.search(r"^#{1,6} ", text, re.M))
        lines = (None if marked else _read_delimited(text) or _read_spaced(text) or _read_headless(text)) or _read_document(text)
    _together(lines)
    for k in lines:
        k.__dict__.pop("_by", None)
    return lines


# ---- from lines to parts --------------------------------------------------------------------------------------------------------

def _default_providers():
    out = []
    for mod in ("devboards", "partlib"):
        try:
            out.append(importlib.import_module(f".{mod}", __package__).find)
        except ModuleNotFoundError as e:
            if e.name != f"{__package__}.{mod}":
                raise
    return out


def _own(line, base_dir):
    """A Part from what the line itself gives: its file, or its size."""
    slug = re.sub(r"[^a-z0-9]+", "-", (line.kind or line.name).lower()).strip("-") or f"row-{line.n}"
    part = Part(id=slug, name=line.name, kind=line.kind or "part")
    if line.file:
        path = line.file if os.path.isabs(line.file) else os.path.join(base_dir or "", line.file)
        if not os.path.isfile(path):
            part.missing.append({"what": "file", "why": f"{line.file} is not there", "ask": f"where is {line.file}?"})
        elif not re.search(r"\.(stl|obj|ply|off|3mf|step|stp)$", path, re.I):
            part.missing.append({"what": "file", "why": f"{line.file} is not a file of a solid", "ask": f"an STL or STEP of {line.name!r}?"})
        else:
            if path.lower().endswith((".step", ".stp")):
                from .cadimport import load_part
                part.solid = load_part(path, 0.05).mesh
            else:
                from .exterior import load_mesh
                part.solid = load_mesh(path)
            part.figures["size"] = Figure([round(float(v), 3) for v in part.solid.extents], "cad", os.path.basename(path))
    if part.solid is None and line.size:
        if line.round:
            import trimesh
            part.solid = trimesh.creation.cylinder(radius=line.size[0] / 2, height=line.size[2], sections=96)
    return part


def _retold(line):
    """The line with a disc's two lengths written the plain way, "3 x 3 mm" for "D3*H3mm", as the modules that know parts read them."""
    if not (line.round and line.size and line.size[0] == line.size[1]):
        return line
    plain = lambda s: _DIMS.sub(lambda m: f"{line.size[0]:g} x {line.size[2]:g} mm", _plain(s), count=1)
    return dataclasses.replace(line, name=plain(line.name), text=plain(line.text))


def _merge(line, part):
    """What the list itself gives, put beside what a provider knows: the list fills gaps, and a difference is said."""
    said = {k["what"]: k["from"] for k in line.notes}
    diffs = []
    for key, value in (("size", line.size), ("mass", line.mass), ("capacity", line.capacity)):
        if value is None:
            continue
        have = part.value(key)
        if have is None:
            if not (key == "size" and part.solid is not None and "size" in part.figures):
                note = said.get(key)
                part.figures[key] = Figure(value, "assumed", note) if note and ("unit" in note or "first of" in note) else Figure(value, "given", note or f"row {line.n}")
        else:
            a, b = (sorted(have), sorted(value)) if key == "size" else ([have], [value])
            if any(abs(x - y) > 0.05 * max(abs(x), abs(y)) + (0.2 if key == "size" else 0) for x, y in zip(a, b)):
                diffs.append({"what": key, "value": have, "from": f"{part.figures[key].ref or part.figures[key].kind}; the list says {value}"})
    return diffs


def resolve(lines, base_dir=None, providers=None, choose=None) -> dict:
    """The lines to be placed as Parts, one for each piece, and what was taken for granted or is not known.

    providers: functions of a line that answer a Part or None, asked in order (default: devboards.find, partlib.find); then
    the line's own file or size. `choose` is the heading of the way to build it, where the list gives several.

    Returns {"parts", "lines", "assumed": [{"line", "part", "what", "value", "from"}], "missing": [{"line", "part", "what", "why", "ask"}]}."""
    providers = _default_providers() if providers is None else list(providers)
    parts, assumed, missing, ids = [], [], [], {}
    options = list(dict.fromkeys(k.choice for k in lines if getattr(k, "choice", None)))
    if options:
        built = next((o for o in options if choose and choose.lower() in o.lower()), None)
        if choose and built is None:
            raise ValueError(f"choose {choose!r}: the list has {', '.join(options)}")
        if built is None:
            built = options[0]
            assumed.append({"line": None, "part": None, "what": "way to build it", "value": built, "from": f"the first of {len(options)} the list gives"})
            missing.append({"line": None, "part": None, "what": "way to build it", "why": f"the list gives {len(options)}: {'; '.join(options)}", "ask": "which of them is this one?"})
    left = sorted(n for n, words, why in getattr(lines, "skipped", ()) if (why in ("a remark", "not under the parts list's heading") or why.endswith("about the list")) and _noun(_plain(_strip_marks(words)[0])))
    if left:
        assumed.append({"line": left[0], "part": None, "what": "left out", "value": left, "from": "rows that name a part but read as remarks, or stand outside the parts list"})
    soldered = [k for k in lines if k.role == "on-board" and k.fitted]
    boards = 0
    for k in lines:
        if options and k.choice and k.choice != built:
            continue
        row = lambda what, why, ask, part=None: missing.append({"line": k.n, "part": part, "what": what, "why": why, "ask": ask})
        if k.inferred and k.role == "on-board" and k.fitted:
            assumed.append({"line": k.n, "part": None, "what": "soldered", "value": k.name, "from": k.inferred})
        if k.plug and k.fitted and not any(q.role == "place" and q.kind == k.plug for q in lines):
            row(k.plug, f"{k.refs[0]}, {k.name!r}, is read as the plug on the board; no line is the {k.plug} itself", f"which {k.plug} goes on {k.refs[0]}, and how big is it?")
        if k.apart and k.fitted:
            assumed.append({"line": k.n, "part": None, "what": "not placed", "value": k.name, "from": k.apart})
            continue
        if k.role == "unknown":
            row("role", k.why, k.ask or f"what is {k.name!r}?")
        if k.role != "place" or not k.fitted or k.quantity < 1:
            continue
        if k.within is not None:
            assumed.append({"line": k.n, "part": None, "what": "place", "value": f"{k.quantity} in the holder on row {k.within}", "from": "the list has a holder for them"})
            continue
        part = None
        for find in providers:
            part = find(k)
            if part is None and k.round and (part := find(_retold(k))) is not None:
                part.name = k.name
            if part is not None:
                break
        part = _own(k, base_dir) if part is None else part
        for d in _merge(k, part):
            assumed.append({"line": k.n, "part": part.id, **d})
        boards += part.kind in ("board", "dev-board", "pcb")
        asked = {m["what"] for m in part.missing}
        if not part.placeable and not asked & {"size", "file", "part"}:
            two = next((m for m in _DIMS.finditer(_THREAD.sub(" ", _plain(k.text))) if (m.group(3) or m.group(7)) and not m.group(10)), None)
            if two and k.kind in ("magnet", "battery", "speaker", "motor", "foot", "optic"):
                ask = f"is {k.name!r} a disc of that, or what is its third length?"
            else:
                ask = f"how thick is {k.name!r}? Answer {two.group(2)}x{two.group(6)}xTHICKNESS." if two else f"how big is {k.name!r}?"
            why = f"the list gives only {two.group(0).strip()}" if two else "neither the list nor anything here knows this part"
            part.missing.append({"what": "size", "why": why, "ask": ask})
        if "mass" not in part.figures and "mass" not in asked:
            part.missing.append({"what": "mass", "why": next((m["from"] for m in k.notes if m["what"] == "mass" and m["value"] is None), "not on the list"), "ask": f"what does {k.name!r} weigh?"})
        if k.optional:
            assumed.append({"line": k.n, "part": part.id, "what": "fitted", "value": True, "from": "the list calls it optional"})
        for m in k.notes:
            if m["what"] in ("quantity", "name") or m["what"] == "mpn" and part.solid is None and "size" not in part.figures:
                assumed.append({"line": k.n, "part": part.id, **m})
        base = part.id
        for i in range(k.quantity):
            one = part if i == 0 else copy.copy(part)
            if i:
                one.figures, one.mouths, one.component, one.missing = dict(part.figures), list(part.mouths), copy.deepcopy(part.component), list(part.missing)
            ids[base] = ids.get(base, 0) + 1
            one.id = base if ids[base] == 1 else f"{base}-{ids[base]}"
            while one.id in {p.id for p in parts}:
                ids[base] += 1
                one.id = f"{base}-{ids[base]}"
            parts.append(one)
        first = parts[-k.quantity]
        assumed += [{"line": k.n, "part": first.id, **a} for a in first.assumed]
        missing += [{"line": k.n, "part": first.id, **m} for m in first.missing]
    if soldered and not any(re.search(r"\.kicad_pcb$", k.file or "", re.I) for k in lines):
        shows = [k for k in soldered if k.kind in _EITHER | {"led"} - {"sensor", "antenna"}]
        why = f"{len(soldered)} line(s) are soldered to a board" + ("" if boards else " that is not on the list")
        if shows:
            why += f"; where {', '.join(dict.fromkeys((k.refs or [k.name])[0] for k in shows[:6]))} meet the outside depends on it"
        missing.append({"line": soldered[0].n, "part": None, "what": "board", "why": why, "ask": "is there a .kicad_pcb of the board, or a STEP with its parts on, to put on the list?"})
    return {"parts": parts, "lines": list(lines), "assumed": assumed, "missing": missing}
