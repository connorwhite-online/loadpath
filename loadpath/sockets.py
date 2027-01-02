"""What plugs into the empty sockets of a board: a module stood on its pins, or the lead to a part that lies elsewhere.

    part = stand(part, board, lines)                         # a soldered part drawn by its maker, where the board's file has its leads alone
    parts, ends = fill(parts, boards, lines, texts, say)     # boards: {part id: {"file": its .kicad_pcb, "heights": ...} or {"step": its STEP}}

A board file has the sockets and not what goes in them, and a case drawn round the bare board has no room for it. So each connector on the inside is
an end waiting for something (`ends`), and it is settled by the first of these that says what:

1. what the person said of it (`board.J6=HLK-LD2450`, `=20x15x5`, `=none`);
2. a part on the list that it is named for: J1 "SEN66" and the line "SEN66", J3 "BAT" and the list's one cell. That part lies where it lies, and a lead goes to it;
3. a name partlib.py or devboards.py knows, in the socket's value, its line of the list or the 3D models its footprint shows over it (KiCad keeps their names).

What is known by name and has pins that fit is stood on the board by boardstack.py, contact on contact, the socket's end on its header's insulator. Of the
ways round that fit, the one that puts its ground on the board's ground, and no supply on a signal, is right: the board file has the net of each pad and the
maker's sheet the name of each pin. Where none does, or two do, it is a question and not a guess. Anything else that is known is a loose part with a lead.

Not asked about: a socket that shows in the outside (portopenings.py has it), a programming or debug header, a jumper, a test point, an antenna's, and the pins
of a bought development board. All the rest of one board are one question, `board.plugs`, which stops the run only where one of them is a socket or a
header something would stand on: the far end of a cable takes its own place, and is a line of the list if it is there at all. A board that comes as a STEP
has only the names of its connectors, so there it is only ever a cable that is asked about.

Checked on the room multisensor (evals/bom), whose maker's STEP has the modules on: tests/test_sockets.py has how far off each comes out.
"""
from __future__ import annotations

import dataclasses
import os
import re
from types import SimpleNamespace

import numpy as np

from .partrecord import Figure, Mate, Mouth, Part

__all__ = ["fill", "stand", "heights", "soldered", "read_ends"]

LOOSE = ("speaker", "vibration-motor", "motor", "pouch-cell", "coin-cell", "cylindrical-cell", "battery", "display", "sensor", "camera", "fan", "microphone", "board", "antenna", "servo")
SERVICE = re.compile(r"(?i)\b(?:swd|jtag|icsp|isp|pdi|updi|tc20\d\d|tag-?connect|debug|debugger|prog(?:ram(?:ming)?|rammer)?|flash(?:ing)?|uart0?|console|serial|bootloader|jlink|st-?link)\b|(?i:swdio|swclk)")
JUMPER = re.compile(r"(?i)jumper|(?<![a-z])jp\d*(?![a-z])|solder ?bridge|test ?point")
WIRES = re.compile(r"(?i)solder(?:ing)? (?:holes?|pads?)|wire (?:holes?|pads?)|\bawg\b|\bga wire")
SAYS = [(re.compile(p, re.I), kinds) for p, kinds in (                          # what a connector's name says goes on it, by the kinds of part a list can have
    (r"v?batt?(?:ery)?|li-?po|cell|b[+-]", ("pouch-cell", "coin-cell", "cylindrical-cell", "battery")), (r"spk?r?|speaker|ls", ("speaker",)),
    (r"mot(?:or)?|vib(?:ration)?|haptic", ("vibration-motor", "motor")), (r"lcd|oled|disp(?:lay)?|tft|epd|screen", ("display",)), (r"fan", ("fan", "motor")),
    (r"cam(?:era)?", ("camera",)), (r"ant(?:enna)?|rf|u\.?fl", ("antenna",)), (r"mic(?:rophone)?", ("microphone",)))]
GROUND, SUPPLY = re.compile(r"(?i)(?<![a-z])(?:[adp]?gnd\w?|vss|0v)(?![a-z])"), re.compile(r"(?i)(?<![a-z\d])(?:\+?\d+v\d*\w?|vcc|vdd\w*|vin|vbus|vbat\w*|vsys)(?![a-z\d])")
GRID = re.compile(r"(PinHeader|PinSocket)_(\d+)x(\d+)_P(\d+(?:\.\d+)?)mm_(Vertical|Horizontal)?")
STAND = {2.54: 2.5}                                                            # mm a plain pin header's insulator, devboards.HEADER
JOINT = 1.5                                                                    # mm a soldered lead stands out of its hole at most, IPC-A-610 (devboards.HEADER's tail): its wire is bent over from there
SOCKET = {2.54: 8.5}                                                           # mm a plain 2.54 mm header socket, as kicad.py takes one


def _find(name, text="", mpn=""):
    """What this library knows by a name, or None."""
    from . import devboards, partlib
    line = SimpleNamespace(n=0, name=name, text=text or name, mpn=mpn, maker="", refs=[], size=None, mass=None, file=None, kind=None, round=False, raw={})
    for lib in (partlib, devboards):
        p = lib.find(line)
        if p is not None and p.solid is not None and p.kind not in ("socket", "pin-header"):
            return p
    return None


def _own(line):
    """A line's socket as its maker's sheet has it, or None."""
    from .partlib import find
    p = find(line) if getattr(line, "file", None) is None else None
    return p if p is not None and p.kind == "socket" else None


def _pins_of(text):
    """The pin header a line names beside its socket, "(TLW-105-06-T-S)", as its maker's sheet has it: what the module is to have on it. Or None."""
    from .partlib import _index, _sheet
    hit = next(((n, e) for pattern, n, e in _index() if e["kind"] == "pin-header" and pattern.search(text)), None)
    return None if hit is None else _sheet(SimpleNamespace(n=0, name="", text=text, mpn="", maker="", refs=[], size=None, mass=None), *hit).figures["size"]


def _refs(line):
    from .devboards import _refs
    return _refs(line)


def heights(lines) -> dict:
    """{reference: mm} of the sockets the list gives a maker's number for. It goes before the height of a whole footprint family: KiCad's 2.54 mm
    header and its socket share one, 8.5 mm, and a low socket is 5.08. Holes that wires are soldered into have a joint on them and no connector."""
    out = {}
    for line in lines:
        p = _own(line) if _refs(line) else None
        if p is not None:
            out.update({r: p.value("size")[2] for r in _refs(line)})
        elif _refs(line) and WIRES.search(str(getattr(line, "text", "") or "")):
            out.update(dict.fromkeys(_refs(line), JOINT))
        elif _refs(line) and (p := soldered(line)) is not None and "turned" in p.figures:
            out.update(dict.fromkeys(_refs(line), 1.0))          # the circle of its leads, inside its foot: `stand` draws the rest as it is
    return out


def soldered(line):
    """partlib's word on a line that is on a board, for devboards.on_board: what hangs on a connector by its wires is not what is soldered there."""
    from .partlib import find
    p = find(line)
    return None if p is not None and p.kind in LOOSE and any(re.match(r"(?:J|P|CN|CON|X|K|H)\d", r) for r in _refs(line)) else p


def _turn(side):
    """A part standing on z = 0 to the side of the board it is on."""
    return np.eye(3) if side == "top" else np.diag([1.0, -1.0, -1.0])


def stand(part, board, lines) -> Part:
    """The board with its round parts as their makers draw them: the file has the circle of their leads alone (a motion sensor's lens is 22 mm across on a
    5.6 mm footprint), and what stands out is a mouth of the board."""
    import trimesh

    from .kicad import load_board
    from .partlib import circle
    got = {}
    for line in lines:
        p = soldered(line) if _refs(line) else None
        if p is not None and p.solid is not None and "turned" in p.figures:
            got.update({r: p for r in _refs(line)})
    if not got:
        return part
    b, meshes, mouths, said = load_board({"kicad": board}), [], list(part.mouths), []
    for q in b["parts"]:
        p = got.get(q["ref"])
        if p is None:
            continue
        R, plan = _turn(q["side"]), np.asarray(q["plan"], float)
        t = np.array([*(0.5 * (plan.min(axis=0) + plan.max(axis=0))), b["thickness"] if q["side"] == "top" else 0.0])
        m = p.solid.copy()
        m.apply_transform(np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]]))
        meshes.append(m)
        across, z = p.value("turned")                             # its dome comes through the wall, whose outside is level with its foot
        mouths.append(Mouth(q["ref"], "+z" if q["side"] == "top" else "-z", np.round(R @ [0.0, 0.0, z] + t, 4).tolist(), circle(across), use="look", source=p.figures["turned"]))
        said.append(f"{q['ref']} as {p.figures['size'].ref}")
    if not meshes:
        return part
    from .boardstack import _solid
    k = _solid(part)
    for m in meshes:
        k += _solid(SimpleNamespace(solid=m))
    r = k.to_mesh()
    mesh = trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=False)
    size, mass = part.figures["size"], part.figures.get("mass")
    more = {} if mass is None else {"mass": dataclasses.replace(mass, value=round(mass.value + sum(got[q["ref"]].value("mass") for q in b["parts"] if q["ref"] in got), 6))}
    return dataclasses.replace(part, solid=mesh, mouths=mouths, figures={**part.figures, **more, "size": Figure(np.round(np.ptp(mesh.bounds, axis=0), 2).tolist(), size.kind, f"{size.ref}; {'; '.join(said)}")})


def _nets(path) -> dict:
    """{reference: {pad: net}} of a .kicad_pcb."""
    from .kicad import _all, _one, _props, parse_sexpr
    with open(path, encoding="utf-8", errors="ignore") as f:
        root = parse_sexpr(f.read())
    return {str(_props(fp).get("Reference", "?")): {str(p[1]): str((_one(p, "net") or [""])[-1]) for p in _all(fp, "pad")} for fp in _all(root, "footprint") + _all(root, "module")}


def _is(name):
    """"ground", "supply", "signal", or None where a contact is joined to nothing or says nothing."""
    n = str(name or "")
    if not n or n.lower().startswith("unconnected") or re.fullmatch(r"(?i)nc|net-\(.*\)|p[a-k]\d+", n):
        return None
    return "ground" if GROUND.search(n) else "supply" if SUPPLY.search(n) else "signal"


def _contacts(p, grid):
    """{pad: [x, y]} of a header's contacts. The pads of a surface-mounted one stand out to its sides; its contacts are on the grid its name gives."""
    rows, n, pitch = int(grid[2]), int(grid[3]), float(grid[4])
    pads = {q["num"]: np.asarray(q["at"], float) for q in p["pads"] if q["num"].isdigit()}
    if len(pads) != rows * n:
        return None
    a = np.radians(p["angle"])
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])               # the board's axes to the footprint's own
    at = np.array([R @ v for v in pads.values()])
    mid = 0.5 * (at.min(axis=0) + at.max(axis=0))
    along = min((0, 1), key=lambda k: abs(np.ptp(at[:, k]) - (n - 1) * pitch) + 10 * (len(np.unique(np.round(at[:, k], 2))) != n))
    out = np.zeros_like(at)
    out[:, along] = mid[along] + np.round((at[:, along] - mid[along]) / pitch * 2) * pitch / 2
    out[:, 1 - along] = mid[1 - along] + (np.sign(at[:, 1 - along] - mid[1 - along]) * pitch / 2 if rows == 2 else 0.0)
    return {k: (R.T @ v).round(4).tolist() for k, v in zip(pads, out)}


def read_ends(board, lines=()) -> list:
    """Every connector on the inside of a KiCad board: [{ref, says: names in the order they are believed, how: "stands" | "lead" | "wires", side, at, direction,
    contacts, mate, skip: why nobody is asked}]."""
    from .kicad import load_board
    b, nets, out = load_board({"kicad": board}), _nets(board["file"]), []
    of = {r: k for k in lines for r in _refs(k)}
    for p in b["parts"]:
        c = p.get("connector") or {}
        if p["family"] != "connector" or c.get("type"):
            continue
        line, grid = of.get(p["ref"]), GRID.search(p["footprint"])
        own = _own(line) if line is not None else None
        text = " ".join(str(v) for v in (p["value"], p["footprint"], p.get("description", ""), getattr(line, "text", "") or "") if v)
        names = [str(v) for v in (getattr(line, "name", None), p["value"], *[q["model"] for q in p.get("carries") or []]) if v and not re.match(r"(?i)conn|(pin)?(header|socket)|J\d+$|~", str(v))]
        e = {"ref": p["ref"], "says": list(dict.fromkeys(names)), "text": text, "mpn": str(getattr(line, "mpn", "") or ""), "part": p.get("part"), "side": p["side"], "n": getattr(line, "n", None),
             "how": "wires" if WIRES.search(text) else "stands" if grid and grid[5] == "Vertical" or own is not None else "lead",
             "at": c.get("mouth"), "direction": c.get("out"), "contacts": len({q["num"] for q in p["pads"] if q["num"].isdigit()}), "footprint": p["footprint"].split(":")[-1]}
        mine = {k: v for k, v in nets.get(p["ref"], {}).items() if k.isdigit()}
        e["nets"] = [v.strip("/") for v in mine.values() if _is(v) is not None] if len(mine) <= 4 else []
        if m := CABLES.search(text):
            e.update({"kinds": ("display", "camera")} if m["flat"] else {})
        if JUMPER.search(f"{p['ref']} {p['value']} {p['footprint']}"):
            e["skip"] = "a jumper"
        elif SERVICE.search(f"{p['value']} {p.get('description', '')} {p['footprint']}".replace("_", " ")) or sum(bool(SERVICE.search(v.replace("_", " "))) for v in mine.values()) >= 2 and any(
                re.search(r"(?i)swdio|swclk|tms|tck", v) for v in mine.values()):
            e["skip"] = "there to program or to look into the board, and empty in use"
        elif e["how"] == "stands" and e["contacts"] > 1 and grid and (at := _contacts(p, grid)):
            male = grid[1] == "PinHeader" and own is None and not re.search(r"(?i)socket|receptacle|female", text.replace(p["footprint"], ""))
            pitch, up = float(grid[4]), 1 if p["side"] == "top" else -1
            z = (p["z"][0] if up > 0 else p["z"][1]) + up * STAND.get(pitch, 2.0) if male else p["z"][1] if up > 0 else p["z"][0]
            how = f"{p['ref']} stands {p['height']:g} mm" + (f", {own.figures['size'].ref}" if own is not None else f" ({p['heightFrom']})")
            src = Figure(p["height"], "assumed" if male or own is None and p["heightFrom"] == "assumed" else "datasheet" if own is not None else "cad", how)
            A = np.array([[*v, z] for v in at.values()])
            e["mate"] = Mate(p["ref"], "header", "+z" if up > 0 else "-z", np.round(0.5 * (A.min(axis=0) + A.max(axis=0)), 4).tolist(), male, A.round(4).tolist(), source=src,
                             names=[mine.get(k, "") for k in at])
            e["pitch"] = pitch
        out.append(e)
    return out


CABLES = re.compile(r"(?i)(?P<flat>[_-]?(?<![a-z])(?:fpc|ffc)|(?<![a-z])zif(?![a-z])|(?<![a-z])fh\d\d[a-z]*-|(?<!\d)503480-)|(?<![a-z])jst|(?<![a-z])(?:picoblade|qwiic|molex[-_ ]?(?:51|53)\d{3}|(?<!\d)53261|(?<!\d)53398)")


def step_ends(path) -> list:
    """The connectors for a cable that a board's STEP file names ("JST-PH-2-SMT", Molex's 503480 for a flat cable): that they are there and not where, since a
    file gives a name to a shape and its places apart from it."""
    with open(path, encoding="latin-1") as f:
        names = list(dict.fromkeys(re.findall(r"\bPRODUCT\s*\(\s*'((?:[^']|'')*)'", f.read())))
    out = []
    for n in names:
        m = CABLES.search(n)
        if m and not re.search(r"(?i)panel|lcd|oled|tft|screen", n):            # a display's own tail is no connector
            n = re.sub(r"(?i)--3DModel.*|\\X\d?\\[0-9A-F]{2,4}|\\X0\\|[_\s]+$", "", n).strip("_ ")
            if any(e["ref"] == n for e in out):
                continue
            out.append({"ref": n, "says": [n], "text": n, "mpn": "", "part": n, "n": None, "how": "lead", "footprint": n, "contacts": None, **({"kinds": ("display", "camera")} if m["flat"] else {})})
    return out


def _fits(board, e, guest):
    """(pose, why, problem): the one way a module goes onto a socket with its ground on ground; `problem` says why there is none."""
    from .boardstack import poses
    h = e["mate"]
    g = next((m for m in guest.mates if m.kind == "header" and len(m.pins) == len(h.pins)), None)
    if g is None:
        return None, "", f"{guest.name} has no {len(h.pins)} pins that could go in" if guest.mates else f"where the pins of {guest.name} are is not known"
    if h.male:                                                 # pins up from the board: the module has the socket, as high as a plain one
        pitch = e["pitch"]
        if pitch not in SOCKET:
            return None, "", f"how high {guest.name} stands on {pitch:g} mm pins is not known"
        at = [*g.at[:2], -SOCKET[pitch]]
        g = dataclasses.replace(g, male=False, at=at, pins=[[*q[:2], at[2]] for q in g.pins], source=Figure(SOCKET[pitch], "assumed", "a plain 2.54 mm header socket, as kicad.py takes one"))
    elif (pin := _pins_of(e["text"])) is not None:
        g = dataclasses.replace(g, at=[*g.at[:2], -pin.value[2]], pins=[[*q[:2], -pin.value[2]] for q in g.pins], source=Figure(pin.value[2], pin.kind, f"{pin.value[2]:g} mm of insulator on the header the list names for it, {pin.ref}"))
    found, no = poses(dataclasses.replace(board, mates=[h]), dataclasses.replace(guest, mates=[g]))
    right = []
    for q in found:
        P, H = np.asarray(g.pins, float) @ q.turn.T + q.move, np.asarray(h.pins, float)
        over = [(a, h.names[int(np.argmin(np.linalg.norm(H - v, axis=1)))]) for a, v in zip(g.names, P)]
        bad = [f"{a} on {b}" for a, b in over if _is(a) and _is(b) and _is(a) != _is(b)]
        good = [(a, b) for a, b in over if _is(a) == "ground" == _is(b)]
        if good and not bad:
            right.append((q, over))
        else:
            no.append("the other way round puts " + ", ".join(bad[:2]) if bad else "no ground to go by")
    if len(right) != 1:
        return None, "", f"{guest.name} fits {len(found)} ways and its ground tells {'none' if not right else len(right)} of them" if found else (
            f"{guest.name}'s pins do not fit: " + ("; ".join(dict.fromkeys(no)) or "they are not as far apart"))
    q, over = right[0]
    say = ", ".join(f"{a} on {b.strip('/')}" for a, b in over if _is(a) in ("ground", "supply") and _is(b))
    return dataclasses.replace(q, source=Figure(None, q.source.kind, f"{q.source.ref}; {say}")), g, None


def _instead(e, ends, rows) -> dict:
    """{part: its row} on the sockets that have two or more of this one's own signals: a board made to take one of two modules, never both."""
    mine = lambda q: {v for v in (q["mate"].names if q.get("mate") else ()) if _is(v) == "signal"}
    return {r["to"]: r for q in ends if q is not e and len(mine(q) & mine(e)) >= 2 for r in rows if r["ref"] == q["ref"] and r["board"] == e["board"] and r.get("to") not in (None, "none")}


def _with_header(guest, g):
    """The module with the header it plugs in by: the insulator, or the socket, between its board and the other's."""
    import manifold3d as m3

    from .boardstack import _solid
    P = np.asarray(g.pins, float)
    lo, hi = P[:, :2].min(axis=0) - 1.0, P[:, :2].max(axis=0) + 1.0
    box = m3.Manifold.cube([*(hi - lo), abs(g.at[2]) + 0.05]).translate([*lo, g.at[2]])
    k = _solid(guest) + box
    r = k.to_mesh()
    import trimesh
    return dataclasses.replace(guest, solid=trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=False))


def _on_list(e, parts, texts, lines):
    """(part, why) on the list that a connector is named for, or None."""
    loose = [p for p in parts if p.on is None and p.kind not in ("pcb",) and p.id != e["board"]]
    for s in e["says"]:
        w = set(re.findall(r"[a-z0-9]+", s.lower()))
        hit = [p for p in loose if w and len("".join(w)) > 3 and w <= set(re.findall(r"[a-z0-9]+", f"{p.name} {texts.get(p.id, '')}".lower()))]
        if len(hit) == 1:
            return hit[0], f"{e['ref']} is called {s}"
    if e.get("kinds") and len(hit := [p for p in loose if p.kind in e["kinds"]]) == 1:
        return hit[0], f"{e['ref']} takes a flat cable, and it is the one {hit[0].kind} on the list"
    for s in e["says"] + e.get("nets", []):
        for words, kinds in SAYS:
            if re.search(rf"(?<![A-Za-z])(?:{words.pattern})(?![A-Za-z])", s.replace("_", " "), re.I):
                hit = [p for p in loose if p.kind in kinds]
                if len(hit) == 1:
                    return hit[0], f"{e['ref']} is called {s}, and it is the one {hit[0].kind} on the list"
    return None


def _told(text, known) -> dict:
    """{ref: what goes there} of an answer: "none", or "J7=HLK-LD2450; J9=20x15x5"."""
    t = str(text).strip()
    if t.lower() in ("none", "no", "nothing"):
        return dict.fromkeys(known, "none")
    out = {}
    for q in re.split(r"\s*;\s*", t):
        m = re.match(r"([A-Za-z]+\w*)\s*[=:]\s*(.+)$", q)
        if not m or m[1] not in known:
            raise ValueError(f"which socket and what goes there, as {next(iter(known), 'J1')}=20x15x5, one after another with ; between, or none; got {q!r}")
        out[m[1]] = m[2].strip()
    return {**dict.fromkeys(known, "none"), **out}


def _sized(text, name):
    """A plain box as big as the person said, a pin header's insulator under it, or None where the answer is no size."""
    import trimesh
    n = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[x*]\s*(\d+(?:\.\d+)?)\s*[x*]\s*(\d+(?:\.\d+)?)\s*(?:mm)?(?:\s*,\s*(\d+(?:\.\d+)?)\s*g?)?\s*", str(text))
    if not n:
        return None
    s = [float(v) for v in n.groups()[:3]]
    m = trimesh.creation.box(s)
    m.apply_translation([0, 0, s[2] / 2])
    F = {"size": Figure(s, "given")}
    F["mass"] = Figure(float(n[4]) * 1e-3, "given") if n[4] else Figure(round(np.prod(s) * 1e-6, 7), "assumed", "1 g/cm^3 of the size given, a small board with its parts")
    return Part(name, name, "module", m, F)


def fill(parts, boards, lines, texts, say) -> tuple:
    """(parts, ends): every end of every board in `boards` settled as the module's text says, one question a board for the rest.

    texts: {part id: its line's words}; say: product._Say, or anything with its answers, used, take and ask. Each row of `ends` has board, ref, how it joins,
    at and direction in the board's frame, and to: the part there, or "none"; or why it is open."""
    from .boardstack import CLASH, _moved, _solid
    parts, rows = list(parts), []
    for bid, opts in boards.items():
        board = next((p for p in parts if p.id == bid), None)
        if board is None or board.solid is None:
            continue
        ends = step_ends(opts["step"]) if "step" in opts else read_ends(opts, lines)
        for e in ends:
            e["board"] = bid
        live = [e for e in ends if "skip" not in e]
        key, told = f"{bid}.plugs", {}
        if key in say.answers:
            told = _told(say.answers[key], [e["ref"] for e in live])
            say.used.add(key)
        told.update({e["ref"]: str(say.answers[f"{bid}.{e['ref']}"]) for e in live if f"{bid}.{e['ref']}" in say.answers})
        say.used |= {f"{bid}.{e['ref']}" for e in live if f"{bid}.{e['ref']}" in say.answers}
        todo = []
        for e in ends:
            row = {"board": bid, **{k: e[k] for k in ("ref", "how", "at", "direction", "contacts", "side", "footprint", "text") if e.get(k) is not None}, **({"says": e["says"][0]} if e["says"] else {})}
            rows.append(row)
            if "skip" in e:
                row["skip"] = e["skip"]
                continue
            said = told.get(e["ref"])
            if said is not None and said.strip().lower() in ("none", "no", "empty", "nothing"):
                row.update(to="none", **{"from": "the person said"})
                continue
            hit = _on_list(e, [*parts, *getattr(say, "waiting", ())], texts, lines) if said is None else None       # one that waits for its size is on the list all the same
            if hit is not None and not (e.get("mate") and any(m.kind == "header" and len(m.pins) == len(e["mate"].pins) for m in hit[0].mates)):
                row.update(to=hit[0].id, how="wires" if e["how"] == "wires" else "lead", **{"from": hit[1]})
                continue
            guest, by = (hit[0], hit[1]) if hit is not None else (None, "")
            if said is not None:
                guest, by = _sized(said, f"on {e['ref']}") or _find(said), "the person said"
                if guest is None:
                    raise ValueError(f"{bid}.{e['ref']}: {said!r} is not known here; give its size in mm, as 20x15x5, or none")
            for s in e["says"] if guest is None else ():
                if (guest := _find(s)) is not None:
                    by = f"{e['ref']} is called {s}"
                    break
            if guest is None and e["how"] != "stands" and e["mpn"] and (guest := _find(e["mpn"])) is not None:       # holes for wires, and the list's row names what the wires are of
                by = f"row {e['n']} of the list has {e['mpn']} at {e['ref']}"
            if guest is None:
                row["open"] = "nothing says what goes there"
                todo.append((e, row))
                continue
            new = hit is None
            if new:
                guest = dataclasses.replace(guest, id=_id(guest, e, parts), name=guest.name if said is None or "size" not in guest.figures or guest.figures["size"].kind != "given" else f"what is on {e['ref']}")
            if e.get("mate") is None:
                if new:
                    parts.append(dataclasses.replace(guest, figures={**guest.figures, "lead": Figure(f"{bid}.{e['ref']}", "assumed" if said is None else "given", by)}))
                row.update(to=guest.id, **{"from": by})
                if said is None:
                    say.take(f"{bid}.{e['ref']}", f"{board.name}: what is on {e['ref']}", guest.name, f"{by}; it lies where it has room, with a lead to {e['ref']}")
                continue
            if guest.kind == "module":                           # a box by its size: in the middle over the socket, its long side along the row
                h = e["mate"]
                P = np.asarray(h.pins, float)
                long = int(np.argmax(np.ptp(P[:, :2], axis=0)))
                R = _turn(e["side"]) @ (np.eye(3) if (long == 0) == (guest.value("size")[0] >= guest.value("size")[1]) else np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]))
                up = 1.0 if e["side"] == "top" else -1.0
                z = h.at[2] + up * ((SOCKET.get(e["pitch"], 8.5) if h.male else STAND.get(e["pitch"], 2.0)))
                src = Figure(None, "assumed", f"its middle over {e['ref']}, its long side along the row, {abs(z - h.at[2]):g} mm clear of it for the header: only its size was given")
                q = SimpleNamespace(turn=R, move=np.array([*h.at[:2], z]), by=[(e["ref"], "pins")], plugs=[], source=src, how="its size alone is known")
                g = None
            else:
                q, g, problem = _fits(board, e, guest)
                if problem:
                    row["open"] = f"{by}, but {problem}"
                    todo.append((e, row))
                    continue
            body = _with_header(guest, g) if g is not None else guest
            put = _moved(body, q, board)
            put.id, put.missing = guest.id, []
            if new:
                parts.append(put)
            else:
                parts[next(k for k, p in enumerate(parts) if p.id == guest.id)] = put
            # a board made to take one of two has both sockets on the same signals; and two may be drawn into each other by a thickness nobody gives. The case keeps
            # the room of each, which is right for either and for both
            either, into = _instead(e, ends, rows), {}
            for p in parts:
                if p.on == bid and p.id not in (put.id, *either) and (v := (_solid(p) ^ _solid(put)).volume()) > CLASH:
                    into[p.id] = round(v, 1)
            if either:
                row["insteadOf"] = list(either)
            if into:
                row["into"] = into
            row.update(to=put.id, height=q.how, turn=q.turn.astype(int).tolist(), move=np.round(q.move, 3).tolist(), **{"from": f"{by}; {q.source.ref}"})
            if said is None:
                say.take(f"{bid}.{e['ref']}", f"{board.name}: what is on {e['ref']}", guest.name, f"{by}; stood on it: {q.source.ref}" + "".join(f"; {m['why']}" for m in guest.missing if m.get("what") == "part number")
                         + "".join(f"; {r['ref']} has the same signals, so {guest.name} is on instead of {r['to']} and not beside it: room is kept for either" for r in either.values())
                         + "".join(f"; it and {k} are drawn into each other by {v:g} mm^3: if both are on, one of their thicknesses, which nobody gives, is less than was taken" for k, v in into.items()))
        if todo:
            names = "; ".join(f"{e['ref']}{' ' + e['says'][0] if e['says'] and e['says'][0] not in _plain(e) and e['says'][0] != e['ref'] else ''}, {_plain(e)}" + (f" ({row['open']})" if not row["open"].startswith("nothing") else "") for e, row in todo)
            got, v = say.ask(key, f"{board.name}: what plugs into it", ("what stands on a socket" if any(e["how"] == "stands" for e, _ in todo) else "what is at the far end of a cable") + " takes room the case has to have, and the list has nothing for these",
                             f"Is something plugged in on the inside at {names}? For each that is: its name or its size in mm, as {todo[0][0]['ref']}=20x15x5, with ; between; or none",
                             any(e["how"] == "stands" for e, _ in todo), "none", "they stay empty")
            if got == "accepted":
                for _, row in todo:
                    row.pop("open")
                    row.update(to="none", **{"from": "accepted: nothing was said to go there"})
    return parts, rows


def _plain(e):
    """A connector in the words of its footprint: "a 2 x 4 socket, 2 mm"."""
    g = GRID.search(e["footprint"])
    if e["contacts"] is None:
        return "for a flat cable" if "kinds" in e else "for a cable"
    if g:
        return f"{g[2]} x {int(g[3])} {'socket' if g[1] == 'PinSocket' or e.get('mate') and not e['mate'].male else 'header'}, {float(g[4]):g} mm"
    return f"{e['contacts']} contacts, {e.get('part') or e['footprint'][:28]}"


def _id(guest, e, parts):
    base = re.sub(r"[^a-z0-9]+", "-", (guest.name if guest.kind != "module" else f"on {e['ref']}").lower()).strip("-")[:28] or e["ref"].lower()
    out, k = base, 2
    while any(p.id == out for p in parts):
        out, k = f"{base}-{k}", k + 1
    return out
