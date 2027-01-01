"""A form and a plain parts list in; an enclosure brief out, and before anything runs, what was assumed and what is missing.

    loadpath product form.stl parts.csv --use hand --out out/ [--run]

`loadpath enclosure` wants a solid, a mass, a side and an opening for every part (docs/ENCLOSURE.md). A person has a form and a
list. This is the step between: bom.py reads the list and finds the parts (partlib.py, devboards.py, their own CAD or size),
portopenings.py says which part shows in which opening of the form, and what is written here is an ordinary brief that anyone
can read, change and run again (docs/PRODUCT.md).

Nothing is guessed silently. Each figure in the brief has a row in `sources`: where it came from, as a `partrecord.Figure` says
it. One nobody gave or published is in `assumed`, with what it was taken from. What nobody knows is in `missing`, with the question, and a
question that placing or holding a part depends on stops the run, until it is answered (`answers={"board.size": "25.4x38.1x1.6"}`)
or what is offered instead is accepted by name (`accept=["use"]`). There is no way to accept everything unread.

What is asked is what changes where a part goes, whether it holds or whether it reaches its opening. The rest is taken from what is known and listed
in `assumed` under the name it would be answered by, so an answer still goes before it:

- a sheet thinner than the room left each side of a part (interiorfits.side_gap) is not placed: 0.1 mm against 0.2 for a dust filter in PA12;
- a mass is taken at kicad.py's 2 g/cm^3 where neither what holds the part nor the product's total can tell (`_masses`);
- openings that are as many, round and as wide as the list's screws need are theirs, and slots in rows are for air unless a part on the list works through them (`_openings`);
- a line that only its name or the rest of the list puts on a board is taken as soldered there, and all such are one row by name (`_on_name_alone`);
- what the list itself shows to need no room: a second product, a heading, a strap, feet, a gasket, a flexible circuit (bom.py, `Line.apart`).

One question is asked once: for all the openings of one side, and for all of a board's sockets of one kind that have no hole. A part with no size is always asked about.

What this module decides itself, and from what:

- which way up a part goes in, from its ports: of the 24 quarter turns, those that bring every matched mouth to its own opening
  (`turns`). Ports at two known places usually leave one, and one port leaves two (either way up); nothing else is told apart;
- the wall: the least the process makes (dfm_reference), because `enclosure` thickens it where a load asks;
- the loads: `loads.use` (useloads.py) and each plug's own standard (connectors.py), nothing else;
- the split: searched by `enclosure` (`normal: auto`), not chosen here.

Checked on five published products against their makers' own parts: loadpath/evals/bom.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re

import numpy as np

from .partrecord import Figure, Mouth, Part

__all__ = ["make_brief", "describe", "turns"]

SAFETY = 2.0                                # enclosure.py's own, written out so that the brief says it
BARE = 2.4                                  # mm: a board no thicker is its laminate alone (KiCad's stackups run 0.4 to 2.4), and its sockets stand on it
SOCKET_DEEP = {"usb-c": 7.3}                # mm behind its mouth, the common one on top of its board (partlib); a kind not here pushes on the board's edge
NAMED = "named on the list"
FILL = 2.0                                  # g/cm^3, kicad.py's effective density of a moulded package: offered, and used unasked only where `_masses` shows that it cannot matter
SLACK = 0.5                                 # mm two mouths of one part may be off the openings' own spacing and still be the same ports
LOST = 0.02                                 # share of the whole under which the layout itself tells no two masses apart (interiorlayout.Costs.share)
BLIND = ("pouch-cell", "coin-cell", "cylindrical-cell", "battery", "magnet", "vibration-motor")      # never what an opening is for
AIRED = ("speaker", "microphone", "sensor", "motor")                     # what a row of slots may be for: sound, or air (a fan is a motor to bom.py)
SIDES = {"top": "+z", "bottom": "-z", "right": "+x", "left": "-x", "back": "+y", "front": "-y"}
PLAIN = {"usb-c": "USB-C", "usb-a": "USB-A", "usb-micro-b": "micro USB", "hdmi-a": "HDMI", "hdmi-c": "mini HDMI", "hdmi-d": "micro HDMI", "audio-3.5": "3.5 mm audio", "microsd": "microSD"}
NONE = ("none", "leave out", "left out", "no")
ALONE = ("switch", "button", "knob", "key", "antenna", "speaker", "microphone", "display", "camera", "battery", "motor", "sensor", "usb", "jack", "pogo", "magnet", "mechanism", "cable", "led", "connector")      # bom.py's kinds that are as often a part of their own as soldered
SOLDERED = re.compile(r"\b(?:smd|smt|tht|thru-?hole|through[- ]hole|surface[- ]mount|dip-?\d*)\b", re.I)
FIGURES = ("mass", "watts", "maxTemp", "growth", "tolerance", "conductivity")


def _piece(name):
    """A module of the input side, or None where this install has none."""
    try:
        return importlib.import_module("." + name, __package__)
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.{name}":
            raise
        return None


def _providers(lines, base_dir, notes):
    """Who knows a part, in the order they are asked; then the reader falls back on the line's own file or size. A board given as its
    .kicad_pcb is read with the whole list beside it, so that what the list says of a soldered part's height or socket reaches it."""
    from .boardstep import find as board_step
    dev, lib = _piece("devboards"), _piece("partlib")

    def kicad(line):
        f = _get(line, "file")
        if not f or not str(f).lower().endswith(".kicad_pcb") or not hasattr(dev, "on_board") or not os.path.isfile(os.path.join(base_dir or "", f)):
            return None
        rest, opts = [k for k in lines if k is not line], _kicad_file(line, lines, base_dir)
        on, _ = dev.on_board(rest, opts, known=_piece("sockets").soldered)
        notes.extend(f"{line.name}: {c['ref']} is {c['list']} on the list and {c['board']} on the board; the board's was kept" for c in on.conflicts)
        # its solid and its sockets are what is placed; `component.kicad`, the same board read again by enclosure, would be a second one
        part = _piece("sockets").stand(on.part, opts, rest)
        return dataclasses.replace(part, id="board", name=line.name, component={k: v for k, v in part.component.items() if k != "kicad"})
    return [kicad] + [m.find for m in (dev, lib) if m is not None] + [lambda line: board_step(line, base_dir)]


def _kicad_file(line, lines, base_dir) -> dict:
    """A line's .kicad_pcb as kicad.py takes it, with how high the sockets on it stand where the list has their maker's number."""
    return {"file": os.path.abspath(os.path.join(base_dir or "", str(_get(line, "file")))), "heights": _piece("sockets").heights([k for k in lines if k is not line])}


def _plugged(say, parts, rows, lines, base_dir):
    """(parts, every inside connector of a board and what is at it): modules stood on the sockets made for them (sockets.py)."""
    boards, text = {}, {}
    for r, li in zip(rows, lines):
        text.update(dict.fromkeys(r["became"], _get(li, "text") or _get(li, "name", "")))
        if str(_get(li, "file") or "").lower().endswith(".kicad_pcb"):
            boards.update({pid: _kicad_file(li, lines, base_dir) for pid in r["became"] if any(p.id == pid for p in parts)})
        elif str(_get(li, "file") or "").lower().endswith((".step", ".stp")):
            boards.update({p.id: {"step": os.path.join(base_dir or "", _get(li, "file"))} for p in parts if p.id in r["became"] and p.kind in ("board", "pcb")})
    return _piece("sockets").fill(parts, boards, lines, text, say) if boards else (parts, [])


def _slug(text, taken=()):
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:32].strip("-") or "part"
    out, k = s, 2
    while out in taken:
        out, k = f"{s}-{k}", k + 1
    return out


def _get(o, key, default=None):
    return o.get(key, default) if isinstance(o, dict) else getattr(o, key, default)


def _vec(face):
    v = np.zeros(3)
    v["xyz".index(face[-1])] = -1.0 if face[0] == "-" else 1.0
    return v


def _across(face):
    return [k for k in range(3) if k != "xyz".index(face[-1])]


def _other(face):
    return ("+" if face[0] == "-" else "-") + face[-1]


def _mesh(solid):
    """A Part's solid as one closed mesh: a manifold as it is, a mesh of several closed bodies as their union."""
    import manifold3d as m3
    import trimesh
    if not isinstance(solid, m3.Manifold):
        bodies = solid.split(only_watertight=False) if solid.body_count > 1 else [solid]
        ks = [m3.Manifold(m3.Mesh(np.asarray(b.vertices, np.float32), np.asarray(b.faces, np.uint32))) for b in bodies]
        ks = [k for k in ks if k.status() == m3.Error.NoError and k.volume() > 0]
        if not ks:
            return solid
        solid = m3.Manifold.batch_boolean(ks, m3.OpType.Add) if len(ks) > 1 else ks[0]
    r = solid.to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False)


def _prism(face, centre, outline, out, inn):
    """The solid of `outline` ([u, v] about `centre`, across `face`) from `out` mm outside `centre` to `inn` mm inside it."""
    import trimesh
    from shapely.geometry import Polygon
    ax, side = "xyz".index(face[-1]), (-1.0 if face[0] == "-" else 1.0)
    m = trimesh.creation.extrude_polygon(Polygon(np.asarray(outline, float)[:, :2]).buffer(0), out + inn)
    V, (a, b), c = np.asarray(m.vertices), _across(face), np.asarray(centre, float)
    W = np.empty_like(V)
    W[:, a], W[:, b] = V[:, 0] + c[a], V[:, 1] + c[b]
    W[:, ax] = c[ax] + side * (V[:, 2] - inn)
    m = trimesh.Trimesh(W, m.faces, process=False)
    if m.volume < 0:
        m.invert()
    return m


def _size(part):
    if part.solid is not None:
        b = part.solid.bounding_box() if hasattr(part.solid, "bounding_box") and not hasattr(part.solid, "bounds") else None
        return (np.array(b[3:]) - np.array(b[:3])).tolist() if b is not None else np.ptp(part.solid.bounds, axis=0).tolist()
    v = part.value("size")
    return None if v is None else [float(x) for x in v]


def _short(name, n=44):
    """A list's long line as a person would say it: its first words."""
    s = re.sub(r"\s+", " ", str(name)).strip()
    first = re.split(r"\s*[(;,]", s)[0]
    return s if len(s) <= n else first if 5 <= len(first) <= n else s[:n].rsplit(" ", 1)[0].rstrip(" ,;(") + "..."


def _numbers(text, n, what):
    v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(text))] if not isinstance(text, (list, tuple)) else [float(x) for x in text]
    if len(v) not in (n if isinstance(n, tuple) else (n,)):
        raise ValueError(f"{what}: {n if isinstance(n, int) else ' or '.join(map(str, n))} number(s) wanted, got {text!r}")
    return v


def turns(pairs, slack: float = SLACK) -> list:
    """The quarter turns (3x3) that bring every mouth of one rigid part to its own opening. pairs: [(Mouth, opening)], the opening with `face`,
    `centre`, `outline` in the product's frame. A mouth sits somewhere inside its opening: on each axis across it the part's place
    is known to the gap between the two, plus `slack`; turns that leave no place common to all are out."""
    from .placement import rotations
    out = []
    for R in rotations("any"):
        lo, hi, ok = np.full(3, -np.inf), np.full(3, np.inf), True
        for m, o in pairs:
            if not np.allclose(R @ _vec(m.face), _vec(_get(o, "face"))):
                ok = False
                break
            loop = np.zeros((len(m.outline), 3))
            loop[:, _across(m.face)] = np.asarray(m.outline, float)[:, :2]
            c, hole = R @ np.asarray(m.centre, float), np.asarray(_get(o, "outline"), float)[:, :2]
            loop = (loop @ R.T)[:, _across(_get(o, "face"))]
            at = np.asarray(_get(o, "centre"), float)
            for j, k in enumerate(_across(_get(o, "face"))):
                # inside its hole; or, where it is the bigger (a glass behind its window, a board behind a light's hole), over all of it
                a, b = sorted((hole[:, j].min() - loop[:, j].min(), hole[:, j].max() - loop[:, j].max()))
                lo[k], hi[k] = max(lo[k], at[k] - c[k] + a - slack), min(hi[k], at[k] - c[k] + b + slack)
            if len(pairs) == 1:                         # one port tells only which way its long side lies
                s, h = np.ptp(loop, axis=0), np.ptp(hole, axis=0)
                ok = not ((s[0] - s[1]) * (h[0] - h[1]) < 0 and (s > h + 2 * slack).any())
        if ok and (lo <= hi).all():
            out.append(R)
    return out


def _anchor(pairs, rot, cut=()) -> list:
    """`pairs` [(part id, Mouth, opening)] of one rigid part, the one to line it up by first. placement.py puts that mouth on the middle of its opening and
    lets it off by under a grid cell, so it is the one that leaves every other mouth room in its own opening: a socket may sit 0.5 mm off the
    middle of a wide hole where a light in a hole of its own size may not. After that a plug's, which a person pushes on, then the one that leaves
    most room, then the tightest. Never a hole in `cut` while the form has one of its own: it was put where those said."""
    def room(k, R):
        _, m, o = pairs[k]
        a = _across(o["face"])
        t = np.full(3, np.nan)
        t[a] = (np.asarray(o["centre"], float) + _middle(np.asarray(o["outline"], float)[:, :2], a) - R @ (np.asarray(m.centre, float) + _middle(np.asarray(m.outline, float)[:, :2], _across(m.face))))[a]
        least = np.inf
        for j, (_, q, h) in enumerate(pairs):
            if j == k or _said(q) or h["id"] in cut:
                continue
            b = _across(h["face"])
            P = np.zeros((len(q.outline), 3))
            P[:, _across(q.face)] = np.asarray(q.outline, float)[:, :2]
            P = (P @ R.T + R @ np.asarray(q.centre, float) + t - np.asarray(h["centre"], float))[:, b]
            H = np.asarray(h["outline"], float)[:, :2]
            # inside its hole or, where it is the bigger (a glass behind its window), over all of it: what is left at the nearer edge, as `turns` reads it
            left = np.sort([H.max(axis=0) - P.max(axis=0), P.min(axis=0) - H.min(axis=0)], axis=0)[0]
            big = np.ptp(P, axis=0) > np.ptp(H, axis=0)
            left = np.where(big, np.sort([P.max(axis=0) - H.max(axis=0), H.min(axis=0) - P.min(axis=0)], axis=0)[0], left)
            left = left[np.isfinite(left)]                 # along the way this mouth faces, the anchor says nothing
            least = min(least, float(left.min())) if len(left) else least
        return least

    def key(k):
        _, m, o = pairs[k]
        s, h = (np.sort(np.ptp(np.asarray(x, float)[:, :2], axis=0)) for x in (m.outline, o["outline"]))
        left = max((room(k, R) for R in rot), default=0.0)
        return _said(m), o["id"] in cut, left < 0, m.use != "plug", -round(left, 2), float(np.abs(h - s).max())
    return [pairs[k] for k in sorted(range(len(pairs)), key=key)]


def _depth(ms, rot, cut=()):
    """(mm the first mouth of one rigid part stands behind its opening, the opening that says so) where the part's other mouths, read on other sides of the
    form, fix it: a motion sensor in its round hole in the front says how far in the USB-C at the bottom is. None where no other one does."""
    (_, m, o), got = ms[0], []
    ax, out = "xyz".index(o["face"][-1]), 1.0 if o["face"][0] != "-" else -1.0
    if _said(m) or o["id"] in cut:
        return None
    for R in rot:
        lo, hi, who = -np.inf, np.inf, None
        for _, q, h in ms[1:]:
            a = _across(h["face"])
            if ax not in a or _said(q) or h["id"] in cut:
                continue
            j = list(a).index(ax)
            P = np.zeros((len(q.outline), 3))
            P[:, _across(q.face)] = np.asarray(q.outline, float)[:, :2]
            p, H = (P @ R.T + R @ np.asarray(q.centre, float))[:, ax], np.asarray(h["outline"], float)[:, j] + float(h["centre"][ax])
            x, y = sorted((H.min() - p.min(), H.max() - p.max()))             # inside its hole, or over all of it where it is the bigger, as `turns` has it
            who = h["id"] if who is None or y - x < hi - lo else who
            lo, hi = max(lo, x), min(hi, y)
        if who is None:
            return None
        got.append((out * (float(o["centre"][ax]) - float((R @ np.asarray(m.centre, float))[ax]) - 0.5 * (lo + hi)), who))
    return (round(got[0][0], 2) + 0.0, got[0][1]) if got and np.ptp([g for g, _ in got]) < 0.01 else None


def _middle(loop, a):
    """The middle of a loop's own bounds, as a point of the two axes `a` it lies along."""
    c = np.zeros(3)
    c[a] = 0.5 * (loop.min(axis=0) + loop.max(axis=0))
    return c


class _Say:
    """What the report says, kept while the brief is made."""

    def __init__(self, answers, accept):
        self.answers, self.accept, self.used = dict(answers or {}), set(accept or ()), set()
        self.assumed, self.missing, self.sources, self.known, self.waiting = [], [], {}, {}, []         # waiting: parts with no body yet

    def put(self, where, fig: Figure, what=None):
        """Figure `fig` goes into the brief at `where`; an assumed one is listed."""
        self.sources[where] = {"kind": fig.kind, **({"ref": fig.ref} if fig.ref else {})}
        if fig.kind == "assumed":
            row = {"id": where, "what": what or where, "value": fig.value, "from": fig.ref}
            if row not in self.assumed:
                self.assumed.append(row)
        return fig.value

    def take(self, id, what, value, basis) -> bool:
        """Whether `value` is taken for `id` without asking, listed all the same with what it was taken from; False where the person has answered it."""
        if id in self.answers:
            return False
        if id not in self.known:
            self.known[id] = "taken", value
            self.used |= {id} & self.accept
            self.assumed.append({"id": id, "what": what, "value": value, "from": basis})
        return True

    def ask(self, id, what, why, ask, blocks, offer=None, basis=None):
        """The answer given for question `id` as ("given", text), the offer when it was accepted by name as ("accepted", offer), or the
        question goes in `missing` and (None, None). Four magnets are asked about once: a question asked again has the answer it had."""
        if id in self.known:
            return self.known[id]
        self.known[id] = None, None
        if id in self.answers:
            self.used.add(id)
            self.known[id] = "given", self.answers[id]
        elif id in self.accept and offer is not None:
            self.used.add(id)
            self.assumed.append({"id": id, "what": what, "value": offer, "from": basis, "accepted": True})
            self.known[id] = "accepted", offer
        if self.known[id][0]:
            return self.known[id]
        self.missing.append({"id": id, "what": what, "why": why, "ask": ask, "blocks": bool(blocks),
                             **({"offer": offer, "offerFrom": basis} if offer is not None else {})})
        return None, None

    def unused(self):
        return sorted((set(self.answers) | self.accept) - self.used)


def _form(form, base_dir):
    from .exterior import load_mesh
    path = form if os.path.isabs(form) else os.path.join(base_dir or os.getcwd(), form)
    if not os.path.isfile(path):
        raise ValueError(f"no form at {path}")
    if path.lower().endswith((".step", ".stp")):
        from .cadimport import load_part
        return os.path.abspath(path), load_part(path, 0.01).mesh
    return os.path.abspath(path), load_mesh(path)


def _maker(say, material, process):
    """(material, process), each from the person or the library's own first choice."""
    from .dfm_reference import MATERIALS
    if material is None:
        material = say.put("material", Figure("pa12", "assumed", "nobody named one: loadpath enclosure's default"), "material")
    else:
        say.put("material", Figure(material, "given"))
    if process is None:
        kinds = list(MATERIALS.get(material) or {})
        if kinds:
            process = say.put("process", Figure(kinds[0], "assumed", f"nobody named one: the first process dfm_reference lists for {material}"), "process")
        else:
            kind, v = say.ask("process", "process", f"no printing process is known for {material}", f"How is it made ({material})?", True)
            process = say.put("process", Figure(v, "given")) if v else None
    else:
        say.put("process", Figure(process, "given"))
    return material, process


def _wall(say, material, process):
    from .dfm_reference import limits
    kind = process.get("type") if isinstance(process, dict) else process
    lim = limits(kind, material) if kind else None
    if lim:
        return say.put("skin", Figure(float(lim["minWall"]), "datasheet", f"the thinnest wall {kind} makes ({lim['reference']}, read {lim['accessed']}); "
                                                                          "loadpath thickens it where a load asks"))
    got, v = say.ask("wall", "wall", f"no least wall is known for {kind}", "How thick is the wall to be, mm?", True)
    return say.put("skin", Figure(_numbers(v, 1, "wall")[0], "given")) if got else None


def _line_rows(lines):
    return [{"n": _get(li, "n", i + 1), "name": _get(li, "name", ""), "role": _get(li, "role", "unknown"), "why": _get(li, "why", ""),
             "quantity": _get(li, "quantity", 1), "says": _get(li, "text", ""), "round": bool(_get(li, "round", False)), "became": [], **{k: _get(li, k) for k in ("apart", "within", "size") if _get(li, k)}} for i, li in enumerate(lines)]


def _line_of(part, rows):
    """The list's line a part stands for: its name is the line's (partrecord.Part.name), and a line has as many parts as pieces."""
    same = [r for r in rows if r["name"] == part.name]
    return next((r for r in same if len(r["became"]) < max(int(r["quantity"] or 1), 1)), same[0] if same else None)


def _fastened(text) -> str | None:
    """What the list says fastens a part: "taped into the front", "adhesive back", "glued in"; None where it says nothing."""
    t = str(text or "").lower()
    return "glue" if re.search(r"\b(?:glued|bonded|epoxied)\b", t) else "tape" if re.search(r"\b(?:taped|self-adhesive|(?:adhesive|tape|sticky)[ -]back(?:ed|ing)?|stuck|sticks)\b", t) else None


def _turned(p, row) -> None:
    """A cell whose line says it is round (D16 x H6.1) is a disc: a finder that knows cells by their size alone draws it as a block, whose corners a
    round housing has no room for."""
    s = _size(p)
    if not row.get("round") or s is None or p.mouths or abs(s[0] - s[1]) > 0.01 or p.solid is not None and abs(_mesh(p.solid).volume) < 0.98 * np.prod(s):
        return
    import trimesh
    p.solid = trimesh.creation.cylinder(radius=0.5 * s[0], height=s[2], sections=96)
    m = p.figures.get("mass")
    if m is not None and m.kind == "assumed":                 # it was reckoned from the block
        p.figures["mass"] = Figure(round(m.value * np.pi / 4, 9), "assumed", m.ref + "; as a disc, which the list says it is")


_HOUSING = r"(back|bottom|base|underside|lid|top|cover|front|case|housing|enclosure|shell|halves)"


# words of a printed line that is a half of the housing, and of one that goes with it or on it
OWN = {"case", "lid", "base", "body", "cover", "shell", "housing", "enclosure", "front", "back", "top", "bottom"}
APART = {"mounts", "button", "buttons", "key", "keys", "pipe", "ring", "pad", "pads", "mount", "bracket", "speaker", "gasket", "veneer", "keypad", "diffuser"}


def _housing(name) -> bool:
    """Whether a printed line is a half of the housing itself and not a button, a light pipe or a mount that goes with it."""
    w = set(re.sub(r"[\W_]+", " ", str(name).lower()).split())
    return bool(w & OWN) and not w & APART


def _closing_screws(lines) -> tuple:
    """((size, "back" side or None, line) of the machine screws the list says close the housing, or None; the lines of other machine screws). A wood
    screw and a screw for something else are not asked to hold the halves: nothing on the list says where they go."""
    found, other = None, []
    for li in lines:
        t, th = str(_get(li, "text", "") or _get(li, "name", "")).lower(), _get(li, "thread")
        if _get(li, "role") != "fastener" or not th or "screw" not in t or re.search(r"\bwood|\bself[- ]tapping", t):
            continue
        m = re.search(rf"\bthrough the {_HOUSING}\b", t) or re.search(rf"\b(?:closes?|holds?|joins?) (?:the )?{_HOUSING}\b", t) or re.match(rf"\W*{_HOUSING} screws?\b", t)
        if m and found is None:
            found = f"M{float(th[0]):g}", m.group(1), li
        elif not m:
            other.append(li)
    return found, other


def _on_name_alone(lines) -> list:
    """The lines taken as soldered on a board though no reference, footprint or word of theirs says so: bom.py reasoned it from the rest of the list
    (`Line.inferred`), or the row has a name and nothing more. The worst a list's reader can get wrong is here: a part left out of the case without a word."""
    def so(li):
        bare = not _get(li, "refs") and not (_get(li, "_by") or {}).get("footprint") and not SOLDERED.search(_get(li, "text") or "")
        return bool(_get(li, "inferred")) or bare and _get(li, "kind") in ALONE
    rank = lambda li: (_get(li, "kind") in ("led", "connector"), not _get(li, "inferred"))
    return sorted((li for li in lines if _get(li, "role") == "on-board" and _get(li, "fitted", True) and so(li)), key=rank)


def _off_the_board(say, lines) -> None:
    """One row for all of `_on_name_alone`, and its answer, `list.soldered`: the names (or row numbers) of those that are parts of their own, which are then looked up
    or asked about like any other. Any line read as soldered can be named there, a listed one or not."""
    told = say.answers.get("list.soldered")
    names = [str(v) for v in told] if isinstance(told, (list, tuple)) else re.split(r"\s*;\s*", str(told or ""))
    plain = lambda t: re.sub(r"[\W_]+", " ", str(t).lower()).strip()
    if told is not None:
        say.used.add("list.soldered")
        on = [li for li in lines if _get(li, "role") == "on-board"]
        for q in names if str(told).strip().lower() not in NONE else ():
            row = re.fullmatch(r"(?:row )?(\d+)", q.strip())
            hit = [li for li in on if (_get(li, "n") == int(row.group(1)) if row else plain(q) and plain(_get(li, "name")) == plain(q))] \
                or [li for li in on if not row and plain(q) and plain(_get(li, "name")).startswith(plain(q))]
            if len(hit) != 1:
                raise ValueError(f"list.soldered: {q!r} is {'no line' if not hit else 'more than one line, rows ' + ', '.join(str(_get(li, 'n')) for li in hit) + ','} read as soldered on a board; "
                                 "give names or row numbers as the list has them, with ; between them, or none")
            li = hit[0]
            li.role, li.inferred, li.why = "place", None, "a part of its own, as said"
        return
    taken = _on_name_alone(lines)
    if taken:
        say.take("list.soldered", "taken as soldered on a board", "; ".join(_short(_get(li, "name"), 32) for li in taken),
                 "only the name or the rest of the list says so: answer with the names of those that are parts of their own")
        say.assumed[-1]["rows"] = [{"n": _get(li, "n"), "name": _get(li, "name"), "why": _get(li, "inferred") or _get(li, "why", "")} for li in taken]


def _whole_list(say, res):
    """What the reader asks or took for granted about the list as a whole, or about a line rather than a part's figure."""
    bare = [p for p in res.get("parts") or [] if p.kind in ("board", "dev-board", "pcb") and not p.placeable]
    for m in res.get("missing") or []:
        if m.get("what") == "board" and bare:                       # the board is asked about anyway, and its file answers both
            q = next((q for q in bare[0].missing if q.get("ask")), {"what": "size", "why": "the list gives no size", "ask": f"how big is {_short(bare[0].name)!r}?"})
            bare[0].missing.insert(0, {**q, "why": f"{q['why']}; {m['why']}", "ask": f"{q['ask']} Best is its .kicad_pcb, or a STEP with its parts on, on its line of the list"})
        elif m.get("part") is None and m.get("what") not in ("role", None):
            way = "way" in m["what"]
            got, v = say.ask("list.way" if way else f"list.{_slug(m['what'])}", m["what"], m.get("why", ""), m.get("ask", ""), not way and "not on the list" in m.get("why", ""),
                             None if way else "none", None if way else "nothing of it goes inside")
            if got == "given" and not way and str(v).strip().lower() not in NONE:
                raise ValueError(f"list.{_slug(m['what'])}: put it on the list as a line of its own, with its file")
    of, named = {p.id: p for p in res.get("parts") or []}, {_get(li, "n"): _get(li, "name") for li in res.get("lines") or []}
    for a in res.get("assumed") or []:
        p, what = of.get(a.get("part")), str(a.get("what"))
        if what in ("not placed", "soldered"):                      # listed by `_bodies` and by `_off_the_board`, under the name it can be answered by
            continue
        fig = p.figures.get(what) if p is not None else None
        if not (fig is not None and fig.kind == "assumed" or what.startswith("mouth ")):             # those are listed with the part
            say.assumed.append({"id": f"list.{a.get('line') or 'all'}.{_slug(what)}", "what": f"{p.name if p else named.get(a.get('line')) or 'the list'}: {what}", "value": a.get("value"), "from": a.get("from")})


def _masses(say, kept, use, shell):
    """A mass for each part that has none: asked for, unless neither what holds it nor the product as a whole can tell.

    kept: [(part, its question's name, how many)]; shell: kg of the form's own wall. Two tests, both with limits this library already has. Were
    the part solid steel (partlib.STEEL, the most one with no published mass weighs), the hardest it is thrown where it is used, at the goal's
    safety, stays under the 10 N whatever holds it must stand anyway (mounts.SIDE_PUSH). And every mass taken so, together, is under LOST of the whole."""
    from .mounts import _KNOCK_G, SIDE_PUSH
    from .partlib import STEEL
    from .useloads import PLACES, landing_g
    height = PLACES.get(use, max(PLACES.values()))
    g = landing_g(height) if height else _KNOCK_G
    whole, taken, need = shell + sum((p.value("mass") or 0.0) * n for p, _, n in kept), 0.0, []
    for p, q, n in kept:
        if p.value("mass") is None and p.on is None:
            need.append((abs(_mesh(p.solid).volume) if p.solid is not None else float(np.prod(_size(p))), p, q, n))
    for vol, p, q, n in sorted(need, key=lambda r: r[0] * r[3]):
        kg = vol * FILL * 1e-6
        push = vol * STEEL * 1e-6 * 9.81 * g * SAFETY
        share = (taken + kg * n) / (whole + taken + kg * n)
        if f"{q}.mass" not in say.answers and push <= SIDE_PUSH and share <= LOST:
            taken += kg * n
            p.figures["mass"] = Figure(round(kg, 9), "assumed", f"{vol:.3g} mm^3 at {FILL:g} g/cm^3, kicad.py's estimate; not asked, for {'all taken so are' if taken > kg * n else 'it is'} {100 * share:.2f}% of the {1e3 * (whole + taken):.3g} g known so far, under "
                                       f"the {100 * LOST:g}% the layout tells apart (interiorlayout.py), and even as solid steel it would be thrown with {push:.2g} N, under the {SIDE_PUSH:g} N its holder must stand anyway (mounts.py)")
            continue
        told = next((m for m in p.missing if m.get("what") == "mass"), {})
        why = told.get("why") if told.get("why") not in (None, "not on the list") else "the list does not say, and what holds it is made for its weight"
        got, v = say.ask(f"{q}.mass", f"{p.name}: its mass", why, f"What does {_short(p.name)!r} weigh, in grams?", True, float(f"{kg * 1e3:.2g}"),
                         f"grams: its body, {vol:.0f} mm^3, at {FILL:g} g/cm^3 (kicad.py's estimate for a moulded package)")
        if got:
            v = _numbers(v, 1, f"{q}.mass")[0]
            p.figures["mass"] = Figure(round(v * 1e-3, 9), "given") if got == "given" else Figure(round(v * 1e-3, 9), "assumed", f"accepted: {vol:.0f} mm^3 at {FILL:g} g/cm^3")


def _thin(size, kind, material, process) -> str | None:
    """Why no room is kept for a sheet thinner than what is left each side of a part anyway, or None."""
    from .interiorfits import side_gap
    k, room = int(np.argmin(size)), side_gap({"id": "part", "kind": kind}, size, material, process)[0]
    return f"{size[k]:g} mm thick, stuck on: thinner than the {room[k]:g} mm left each side of a part, so no room is kept for it (interiorfits.side_gap)" if size[k] < room[k] else None


def _bodies(say, res, rows, use=None, material=None, process=None, shell=0.0):
    """The parts the list became, each with a body and a mass, or a question for what it lacks."""
    taken, parts, rename = set(), [], {}
    for p in res.get("parts") or []:
        pid = _slug(p.id, taken)
        rename.setdefault(p.id, pid)
        taken.add(pid)
        q = dataclasses.replace(p, id=pid, figures=dict(p.figures), mouths=list(p.mouths), component=dict(p.component), missing=list(p.missing))
        q.on = rename.get(p.on, p.on)
        row = _line_of(p, rows) if p.on is None else None
        if row is not None:
            row["became"].append(pid)
            _turned(q, row)
            how = _fastened(row["says"])
            if how and "held" not in q.component:
                q.component["held"], q.figures["held"] = how, Figure(how, "given", f"row {row['n']}: {row['says'][:80]}")
        parts.append((q, row))
    for row in rows:                                    # a line nobody found a part for is asked about, never dropped
        if (row["role"] in ("place", "unknown") or row.get("apart")) and not row["became"]:
            pid = _slug(row["name"], taken)
            taken.add(pid)
            if row.get("within"):
                row["left"] = f"in the holder on row {row['within']}"
                continue
            basis = row.get("apart") or row.get("size") and _thin(row["size"], "part", material, process)
            if basis and say.take(f"{pid}.size", row["name"], "not placed", basis):
                row["left"] = "not placed"
                continue
            if row.get("size") and str(say.answers.get(f"{pid}.size")).strip().lower() == "yes":              # it does go inside, as big as the list has it
                say.answers[f"{pid}.size"] = row["size"]
            told = next((m for m in res.get("missing") or [] if m.get("n") == row["n"] or m.get("line") in (row["n"], row["name"])), {})
            if row.get("size") and told.get("ask"):
                told = {**told, "ask": f"Does {_short(row['name'])!r}, {' x '.join(f'{v:g}' for v in row['size'])} mm, go inside? yes or none"}
            parts.append((Part(pid, row["name"], "unknown" if row["role"] == "unknown" else "part", missing=[told] if told.get("ask") else []), row))
            row["became"].append(pid)
    out, gone, first, kept = [], set(), {}, []
    for p, row in parts:
        if p.on in gone:
            gone.add(p.id)
            continue
        q = p.id if row is None else first.setdefault(row["n"], p.id)                            # the pieces of one line share its questions
        known = p.placeable
        if not known:
            told = next((m for m in p.missing if m.get("ask")), {})
            ask = told.get("ask") or f"how big is {_short(p.name)!r}?"
            got, v = say.ask(f"{q}.size", f"{p.name}: its size", told.get("why") or (row or {}).get("why") or "the list gives no size and no maker's figure was found",
                             ask[0].upper() + ask[1:], True, "none", "left out of the product")
            if got is None or str(v).strip().lower() in NONE:
                gone.add(p.id)
                if got is None:
                    say.waiting.append(p)
                if row is not None:
                    row["became"].remove(p.id)
                    row["left"] = "waits for its size" if got is None else "left out, as said" if got == "given" else "left out, as accepted"
                continue
            if len(re.findall(r"\d+(?:\.\d+)?", str(v))) not in (3, 4) or re.search(r"\.[a-z]\w+\s*$", str(v), re.I):
                raise ValueError(f"{q}.size: length x width x height in mm, and grams if known, as 40x25x5,12, or none; got {v!r}. A part number or a CAD file goes on the part's own line of the list")
            n = _numbers(v, (3, 4), f"{q}.size")
            p.figures["size"] = Figure(n[:3], "given")
            if len(n) == 4:                                  # "12x12x3, 1.5 g"
                p.figures["mass"] = Figure(round(n[3] * 1e-3, 9), "given")
        elif p.on is None and row is not None and not p.mouths:
            basis = _thin(_size(p), p.kind, material, process)
            if basis:
                if say.take(f"{q}.size", p.name, "not placed", basis) or str(say.ask(f"{q}.size", p.name, "", "", False)[1]).strip().lower() in NONE:
                    gone.add(p.id)
                    row["became"].remove(p.id)
                    row["left"] = "not placed"
                    continue
        if known and p.missing:
            for m in p.missing:
                if m.get("what") not in ("mass", "size", "solid", "body", "file"):
                    got, v = say.ask(f"{q}.{_slug(m.get('what', 'detail'))}", f"{p.name}: {m.get('what')}", m.get("why", ""), m.get("ask", ""), False)
                    if got and m.get("what") in FIGURES:
                        p.figures[m["what"]] = Figure(_numbers(v, 1, p.id)[0], "given")
        kept.append((p, row, q))
    several = {id(p): max(int((row or {}).get("quantity") or 1), 1) if p.on is None and (row is None or len(row["became"]) == 1) else 1 for p, row, _ in kept}
    _masses(say, [(p, q, several[id(p)]) for p, _, q in kept], use, shell)
    for p, row, _ in kept:
        n = several[id(p)]
        if n > 1:
            row["became"] = [f"{p.id}-{k + 1}" for k in range(n)]
            out += [dataclasses.replace(p, id=i) for i in row["became"]]
        else:
            out.append(p)
    return out


def _stacked(say, parts, rows, lines, mesh):
    """(parts, what was put on what): the boards whose lines say they plug onto another one, there (boardstack.py)."""
    lib = _piece("boardstack")
    if lib is None:
        return parts, []
    text = {pid: _get(li, "text") or _get(li, "name", "") for r, li in zip(rows, lines) for pid in r["became"]}
    ask = lambda id, what, why, q, offer, basis: say.ask(id, what, why, q, True, offer, basis)[1]
    return lib.stack(parts, text, np.ptp(mesh.bounds, axis=0), ask)


def _board_screws(say, parts, rows, lines) -> set:
    """The rows whose screws hold a board through its own holes: only screws the list has for it do (devboards.screws_for). With none it is held by its edge, and the
    question says which screws would do; `yes` and `no` go before all of it."""
    lib, used = _piece("devboards"), set()
    of = {pid: li for r, li in zip(rows, lines) for pid in r["became"]}
    closing = (_closing_screws(lines)[0] or (None,) * 3)[2]
    for p in parts:
        got = lib.screws_for(p, lines, of.get(p.id), closing) if lib is not None and p.on is None else None
        if got is None:
            continue
        holes, t = lib.all_holes(p)
        p.component = {k: v for k, v in p.component.items() if k != "mount"}
        if "held" in p.component:                            # the list tapes or glues it
            continue
        id, size, k = f"{p.id}.screws", got["size"], f"{got['of']} x {got['size']}"
        if got.get("nuts"):
            p.figures["nuts"] = Figure(p.value("nuts"), "cad", f"{p.figures['nuts'].ref}; {got['why']}")
            if got["how"] is None:
                say.ask(id, f"{p.name}: screws for its nuts", got["why"], f"What goes in them? A row such as \"{k} screws, through the back into the board's nuts\" closes the housing with them", False)
            continue
        what, mount, ref = f"{p.name}: screws through its holes", got["mount"], Figure(None, "given" if got["how"] == "given" else "code", got["why"])
        whole = mount or {"type": "holes", "thickness": t, "holes": [{q: h[q] for q in ("at", "screw", "pad", "drill", "ref")} for h in holes]}
        taken = got["how"] == "given" and id not in say.answers or got["how"] == "assumed" and say.take(id, what, k if mount else f"none: they are {got['whose']}'s", got["why"])
        if not taken:
            how, v = say.ask(id, what, got["why"] + ("" if mount else ", so it is held by its edge"), f"Screw it down through them, with {k} to buy? yes or no", False, "yes",
                             f"{size} is the largest ISO size through its holes, and the list has none for them")
            mount = whole if how and str(v).strip().lower() not in NONE else None
            ref = Figure(None, "given" if how == "given" else "code", f"{k}, which the list does not have")
        if mount:
            p.component["mount"], p.figures["mount"] = mount, ref
            used |= {got["n"]} if got["mount"] and ref.ref == got["why"] else set()
    return used


def _too_big(say, parts, mesh, skin):
    """Parts no turn fits inside the form's own box, less its walls: said now, not after the layout search."""
    room = np.sort(np.ptp(mesh.bounds, axis=0) - 2 * (skin or 0.0))
    for p in parts:
        s = _size(p)
        if p.on is None and s is not None and (np.sort(s) > room + 2 * (skin or 0.0)).any():
            say.missing.append({"id": f"{p.id}.fit", "what": f"{p.name}: it does not fit", "blocks": True,
                                "why": f"it is {' x '.join(f'{v:.1f}' for v in s)} mm and the form is {' x '.join(f'{v:.1f}' for v in np.ptp(mesh.bounds, axis=0))} mm outside",
                                "ask": "A bigger form, or another part?"})


def _side_name(face):
    return f"{next(k for k, v in SIDES.items() if v == face)} ({face})"


def _across_text(o, n=1):
    """An opening's size as a person measures it: "4.6 mm round", "9.4 x 3.7 mm"."""
    q = np.asarray(o["outline"], float)[:, :2]
    s = np.ptp(q, axis=0)
    text = f"{s.mean():.1f} mm round" if _is_round(o) else f"{s[0]:.1f} x {s[1]:.1f} mm"
    return f"{n} of {text}" if n > 1 else text


def _is_round(o):
    from shapely.geometry import Polygon
    q = np.asarray(o["outline"], float)[:, :2]
    s = np.ptp(q, axis=0)
    return bool(abs(s[0] - s[1]) < 0.05 * s.max() and abs(Polygon(q).area / (0.25 * np.pi * s[0] * s[1]) - 1) < 0.05)


def _screws(lines, g):
    """The list's screws that a group `g` of equal openings on one side is for, or None: round, as many as the line has, at least two, no smaller than the
    screw's own hole and no wider than the way loadpath keeps clear for its head (fasteners.METRIC, `expand_fasteners`)."""
    from .fasteners import METRIC
    d, fits = float(np.ptp(np.asarray(g[0]["outline"], float)[:, :2], axis=0).mean()), []
    for li in lines if len(g) > 1 and _is_round(g[0]) else ():
        t = _get(li, "thread")
        size = f"M{t[0]:g}" if t else None
        if _get(li, "role") == "fastener" and _get(li, "kind") == "screw" and _get(li, "quantity") == len(g) and size in METRIC:
            hole, head = METRIC[size]
            clear = head + 2 * max(1.0, 0.15 * t[0])
            if hole <= d <= clear:
                fits.append((f"the {len(g)} {size} screws", f"as many as there are screws, and as wide as their heads need; {d:.1f} mm lies between the {hole:g} mm hole of an {size} and the {clear:g} mm kept clear for its head (fasteners.py)"))
    return fits[0] if len(fits) == 1 else None


def _shows(say, groups, parts, lines):
    """What shows through each group of openings nothing on the list was matched to: [(group, what was said, or None)]. One question for each side of the
    form; its answer does for every opening of that side but one answered by its own name."""
    may = sorted((p for p in [*parts, *say.waiting] if p.on is None and p.kind not in BLIND), key=lambda p: p.kind not in ("board", "dev-board", "pcb"))
    ids, airy, out, faces, slots = list(dict.fromkeys(p.id for p in may)), [p for p in may if p.kind in AIRED], [], {}, []
    row, air = lambda g: f"{g[0]['id']}.shows", "a hole nothing has to line up with"
    for g in groups:
        o, side = g[0], _side_name(g[0]["face"])
        if o.get("kind") == "grille":
            slots.append(g)
            continue
        took = ("air", "nothing on the list would show: cells, magnets and motors do not") if not may else _screws(lines, g) if o.get("sure") is not False else None
        if took and say.take(row(g), f"{side}: {f'{len(g)} openings' if len(g) > 1 else 'the opening'}, {_across_text(o)}", *took):
            out.append((g, None))
        elif o.get("sure") is False:                            # it may be no opening, or not for a part: said, but it holds nothing up
            out.append((g, say.ask(row(g), side, o.get("why") or "it may not be an opening", f"Does something sit right behind the {_across_text(o)} opening on the {side}? Name it and the side of it that shows, "
                                   f"as {(ids or ['board'])[0]}:top", False, "air", air)[1]))
        else:
            faces.setdefault(o["face"], []).append(g)
    for g in slots:
        if airy and g is slots[0] or row(g) in say.answers:
            on = ", ".join(dict.fromkeys(_side_name(q[0]["face"]) for q in slots))
            out.append((g, say.ask(row(g), f"slots in rows: {on}", "equal slots in a row are for air or sound", f"Does something sit right behind the slots ({on})? Name it and the side of it that shows, as {(airy or may)[0].id}:top" +
                                   (f"; for another side than {_side_name(g[0]['face'])}, answer {', '.join(dict.fromkeys(row(q) for q in slots[1:]))}" if len(slots) > 1 else ""), False, "air", air)[1]))
        else:
            say.take(row(g), f"{_side_name(g[0]['face'])}: slots in rows", "air", "equal slots in a row are for air or sound" + ("" if airy else ", and nothing on the list works through them"))
            out.append((g, None))
    for face, gs in faces.items():
        own = [g for g in gs[1:] if row(g) in say.answers or row(g) in say.accept]
        rest = [g for g in gs if not any(g is q for q in own)]
        out += [(g, say.ask(row(g), "", "", "", True, "air", air)[1]) for g in own]
        at = lambda g: " at " + ", ".join(f"{'xyz'[k]} {g[0]['centre'][k]:.0f}" for k in _across(face)) + f" ({g[0]['id']})" if len(rest) > 1 else ""
        _, v = say.ask(row(gs[0]), f"what shows on the {_side_name(face)}", "it decides where that part sits",
                       f"What is behind the opening{'s' * (sum(map(len, rest)) > 1)} on the {_side_name(face)}, {'; '.join(_across_text(g[0], len(g)) + at(g) for g in rest)}? "
                       f"Name the part ({', '.join(ids)}) and the side of it that shows, as {ids[0]}:top, or air if it is just a hole" +
                       (f". One answer does for all, or answer one by its own name, as {row(rest[1])}" if len(rest) > 1 else ""), True, "air", air)
        out += [(g, v) for g in rest]
    return out


def _round_port(board, material, process) -> tuple:
    """(mm a hole cut for a port stands off it all round, why): what interiorfits.port_rows takes off the room round a port in the finished product, so
    that it still goes in at the worst sizes. Its board goes as far as its seat lets it; the hole's edge, and the port on its board, are out by their own tolerances."""
    from .interiorfits import TOLERANCES, _bias, side_gap, wall_accuracy
    a, src = wall_accuracy(material, process)
    play = max(side_gap({"id": board.id, "kind": board.kind}, _size(board), material, process)[0])
    off = TOLERANCES["board"]["across"]
    gap = play + float(np.hypot(0.5 if a is None else a, off)) + 0.5 * _bias(process)
    return round(gap, 2), (f"{gap:.2f} mm round the port: {play:.2f} its board can move in its seat, and by root sum square the hole's edge ({src if a is not None else '0.5 mm taken: ' + src}) "
                           f"and the port on its board (+-{off:g} mm)")


def _openings(say, parts, form, mesh, notes, lines=(), made=(None, None)):
    """(matched [(part id, Mouth, opening)], openings used, the report's rows)."""
    lib, by = _piece("portopenings"), {p.id: p for p in parts}
    rep = {"matched": [], "proposed": [], "idle": []}
    if lib is None:
        rep["notRead"] = "this install has no portopenings.py: the form's openings were not read"
        return [], [], rep
    read = list(getattr(lib, "read_openings", lambda f: [])(form))
    res = lib.match(parts, form, read or None)
    holes, slots = {}, {}
    for o in read:
        if _get(o, "group"):
            slots.setdefault(_get(o, "group"), []).append({k: _get(o, k) for k in ("face", "centre", "outline")})

    def hole(o):
        # "-x1" would read as a flag on a command line: the ids a person answers by say xmin1
        o = o if isinstance(o, str) else {"id": _get(o, "id") or f"opening-{len(holes) + 1}", **{k: _get(o, k) for k in ("face", "centre", "outline", "group", "sure", "why", "kind")}}
        oid = o if isinstance(o, str) else o["id"]
        key = re.sub(r"^([+-])([xyz])", lambda m: m.group(2) + ("min" if m.group(1) == "-" else "max"), oid).replace(" ", "-")
        return holes[key] if isinstance(o, str) else holes.setdefault(key, {**o, "id": key, **({"slots": slots[o["group"]]} if o.get("group") in slots else {})})

    pairs = []
    for r in res["matched"]:
        p = by[_get(r["part"], "id", r["part"])]
        m = r["mouth"] if isinstance(r["mouth"], Mouth) else next(m for m in p.mouths if m.id == r["mouth"])
        if r.get("sure") is False and "lead" in p.figures:      # a speaker at the end of a board's wires lies anywhere: a hole it only might show in is asked about as before
            res["idle"].append(r["opening"])
            continue
        pairs.append((p.id, m, hole(r["opening"])))
        if r.get("sure") is False:
            notes.append(f"{p.id}: its {m.id} is taken to show in {pairs[-1][2]['id']}, but not for certain: {r.get('why', '')}")
    asked = {}                                              # (part, kind of socket): its question; two of one kind are asked about together
    for r in res["proposed"]:
        p = by[_get(r["part"], "id", r["part"])]
        m = r["mouth"] if isinstance(r["mouth"], Mouth) else next(m for m in p.mouths if m.id == r["mouth"])
        loop = r.get("outline") if r.get("outline") is not None else m.outline
        size = np.ptp(np.asarray(loop, float)[:, :2], axis=0)
        row = {"part": p.id, "mouth": m.id, "use": m.use, "size": np.round(size, 2).tolist(), "outline": np.round(np.asarray(loop, float), 3).tolist()}
        rep["proposed"].append(row)
        at = next((f for f in r.get("faces") or [] if f.get("centre") is not None), None)            # settled by the board's other ports
        there = at and f"{at['face']}@" + ",".join(f"{at['centre'][k]:g}" for k in _across(at["face"]))
        q = f"{p.id}.{m.id}.opening"
        if m.use != "plug" and not there and q not in say.answers:
            say.known[q] = None, None                       # a button or a light on a board often stays inside: listed as proposed, not asked about
            continue
        # a plug that cannot get in is a product that cannot be used
        kind = PLAIN.get(m.connector, m.connector or m.id)
        twin = asked.setdefault((p.id, kind), q)
        if twin != q and q not in say.answers and q not in say.accept:
            got, v = say.known[twin]
            if got is None:                                 # the open question speaks for this one as well
                row_ = next(x for x in say.missing if x["id"] == twin)
                row_["also"] = [*row_.get("also", []), {"id": q, "offer": there or "closed"}]
                say.known[q] = None, None
                continue
            if got == "accepted":
                say.accept.add(q)
            elif str(v).strip().lower() in (*NONE, "closed"):
                say.answers[q] = v
        got, v = say.ask(q, f"{p.name}: an opening for its {m.connector or m.id}", f"{r.get('why') or 'the form has none that fits it'}; it would be {size[0]:.1f} x {size[1]:.1f} mm",
                         f"The form has no hole for the {kind} of {p.id}. Is it left closed in (none), or where is a hole to be cut: a side and a place on it, as {there or '-y@0,3.2'}?", m.use == "plug",
                         there or "closed", "where the board's other ports put it" if there else "no opening: it stays closed in")
        if got and str(v).strip().lower() not in (*NONE, "closed"):
            side = re.match(r"\s*([+-][xyz])\s*(?:@(.*))?$", str(v))
            if not side:
                raise ValueError(f"{p.id}.{m.id}.opening: a side and a place on it, as -y@0,3.2; got {v!r}")
            face = side.group(1)
            mid = mesh.bounds.mean(axis=0)
            a = _across(face)
            if side.group(2):
                mid[a] = _numbers(side.group(2), 2, f"{p.id}.{m.id}.opening")
            board = p
            while board.on in by:
                board = by[board.on]
            free, why = _round_port(board, *made)
            o = _drawn(mesh, face, mid, _wider(loop, free), f"{p.id}-{m.id}")
            holes[o["id"]] = o
            row["cut"] = {"face": face, "centre": o["centre"], "round": free}
            say.put(f"openings.{o['id']}", Figure(None, "given", f"the side and place the person gave; its outline is the port's own, {why}") if side.group(2) else
                    Figure(row["cut"], "assumed", f"the person named the side only: put at its middle, turned as the part has it, {why}"))
            pairs.append((p.id, m, o))
    groups = {}
    for o in (hole(o) for o in res["idle"]):
        groups.setdefault(o.get("group") or (o["face"], *np.round(np.ptp(np.asarray(o["outline"], float)[:, :2], axis=0) / 0.5).tolist()), []).append(o)
    for g, v in _shows(say, list(groups.values()), parts, lines):
        o = g[0]
        rep["idle"].append({"openings": [q["id"] for q in g], "face": o["face"], "size": np.round(np.ptp(np.asarray(o["outline"], float)[:, :2], axis=0), 2).tolist(),
                            "shows": v or say.known.get(f"{o['id']}.shows", (None, None))[1]})
        if v is not None and str(v).strip().lower() not in (*NONE, "air"):
            who = re.match(rf"\s*(.+?)\s*:\s*([+-][xyz]|{'|'.join(SIDES)})\s*(?:@\s*(-?\d+(?:\.\d+)?)\s*(?:mm)?\s*)?$", str(v), re.I)
            if not who or who.group(1) not in by:
                raise ValueError(f"{o['id']}.shows: a part of {sorted(by)} and its side, as board:-y or board:top, and how deep if it is known, as board:top@0.5; got {v!r}")
            p, face = by[who.group(1)], SIDES.get(who.group(2).lower(), who.group(2).lower())
            if who.group(3):
                for q in g:
                    q["recess"] = float(who.group(3))
            pairs += [(p.id, _side(p, face, q["id"]), q) for q in g]
    for k, m in _sockets(say, pairs, by, lines):
        pairs[k] = (pairs[k][0], m, pairs[k][2])
    rep["matched"] = [{"part": p, "mouth": m.id, "opening": o["id"], "face": o["face"]} for p, m, o in pairs]
    return pairs, list(holes.values()), rep


def _drawn(mesh, face, at, loop, oid):
    """An opening on the form's own surface at `at`, seen from outside `face`."""
    d = _vec(face)
    start = np.asarray(at, float) * (1 - np.abs(d)) + d * (np.abs(mesh.bounds).max() + 10)
    hit, _, _ = mesh.ray.intersects_location([start], [-d], multiple_hits=False)
    if not len(hit):
        raise ValueError(f"{oid}: the form has no surface on {face} at {np.round(at, 1).tolist()}")
    return {"id": oid, "face": face, "centre": np.round(hit[0], 3).tolist(), "outline": np.asarray(loop, float)[:, :2].tolist()}


def _wider(loop, d):
    """A loop moved out by `d` mm."""
    from shapely.geometry import Polygon
    return np.asarray(Polygon(np.asarray(loop, float)[:, :2]).buffer(0).buffer(d, quad_segs=6).exterior.coords)[:-1]


def _wall_deep(mesh, holes, skin):
    """(the form with each hole drawn as deep as the wall, [ids], the deepest was): a form is solid, so a hole in it is a pocket with a floor, and
    how deep somebody drew it says only that it goes through the wall. Left deeper, the wall follows the pocket in: a sleeve round every port,
    standing into the room of the board behind it (placement._Rim keeps one that is over 0.5 mm deeper than the wall). What is filled is
    inside the hole, from the wall's depth on; the outside is as given."""
    import manifold3d as m3
    import trimesh
    from shapely.geometry import Point, Polygon
    man = lambda m: m3.Manifold(m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))         # noqa: E731
    fill, ids, most = [], [], 0.0
    for o in holes:
        d, a = _vec(o["face"]), _across(o["face"])
        ax, far = "xyz".index(o["face"][-1]), np.abs(mesh.bounds).max() + 10
        for q in o.get("slots") or [o]:
            loop = Polygon(np.asarray(q["outline"], float)[:, :2]).buffer(0)
            ring, inner = loop.buffer(0.2, join_style=2).exterior, loop.buffer(-0.1)
            if inner.is_empty:
                continue
            at = lambda pts: np.array([np.insert(np.asarray(xy) + np.asarray(q["centre"], float)[a], ax, d[ax] * far) for xy in pts])     # noqa: E731,B023
            level = lambda pts: _first(mesh, at(pts), d)                                                                               # noqa: E731,B023
            rim = level([ring.interpolate(s).coords[0] for s in np.arange(0, ring.length, max(ring.length / 80, 0.2))])
            c = inner.centroid if inner.contains(inner.centroid) else inner.representative_point()
            x0, y0, x1, y1 = inner.bounds
            floor = level([c.coords[0], *(p for p in ((x, y) for x in np.linspace(x0, x1, 5) for y in np.linspace(y0, y1, 5)) if inner.contains(Point(p)))])
            rim, floor = rim[np.isfinite(rim)], floor[np.isfinite(floor)]
            if not len(rim) or not len(floor):
                continue                                                       # a hole right through
            top, low = float(rim.min()) - skin, float(floor.min())             # from the lowest of its rim, so that no wall is left thinner
            if top - low < 0.02 or low < d[ax] * float(np.mean(mesh.bounds[:, ax])):
                continue
            c0 = np.array(q["centre"], float)
            c0[ax] = d[ax] * top
            fill.append(man(_prism(o["face"], c0, np.asarray(loop.buffer(0.05, join_style=2).exterior.coords)[:-1], 0.0, top - low + 0.05)))
            ids += [o["id"]] if o["id"] not in ids else []
            most = max(most, float(rim.max()) - low)
    form = man(mesh)
    if not fill or form.status() != m3.Error.NoError:
        return mesh, [], 0.0
    r = m3.Manifold.batch_boolean([form, *fill], m3.OpType.Add).to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False), ids, most


def _first(mesh, starts, d):
    """How far out along `d` the form's first surface lies under each of `starts`; nan where a ray meets none."""
    out = np.full(len(starts), np.nan)
    hit, ray, _ = mesh.ray.intersects_location(starts, np.tile(-d, (len(starts), 1)), multiple_hits=False)
    out[ray] = np.asarray(hit).reshape(-1, 3) @ d
    return out


def _fills(p, m, o):
    """(the solid, whether its corners had to be rounded) of a part known only by its size that stands in an opening drawn round it (a display in its window: no more
    than SLACK mm free a side), with that opening's corners, since as a plain box it goes in nowhere. None where the opening is not of its size."""
    from shapely.geometry import Polygon
    from shapely.geometry import box as rect
    rot = turns([(m, o)])
    if not rot:
        return None
    ax, a, s = "xyz".index(m.face[-1]), _across(m.face), np.asarray(_size(p), float)
    hole = np.asarray(o["outline"], float)[:, :2]
    P = np.zeros((len(hole), 3))
    P[:, _across(o["face"])] = hole - 0.5 * (hole.max(axis=0) + hole.min(axis=0))
    loop = (P @ rot[0])[:, a]                              # the opening as the part sees it
    free = 0.5 * (np.ptp(loop, axis=0) - s[a])
    if free.min() < 0 or free.max() > SLACK:
        return None
    body = Polygon(loop).buffer(0).buffer(-float(free.min())).intersection(rect(*(-0.5 * s[a]), *(0.5 * s[a])))
    if body.geom_type != "Polygon":
        return None
    c = np.zeros(3)
    c[ax] = 0.5 * s[ax] * (1.0 if m.face[0] == "+" else -1.0)
    return _prism(m.face, c, np.asarray(body.exterior.coords)[:-1], 0.0, float(s[ax])), body.area < 0.999 * s[a].prod()


def _sockets(say, pairs, by, lines) -> list:
    """[(row of pairs, Mouth)] of each socket a part's line names, where the person named the side it is on and one opening there is its size: a board known only by
    its size has that socket, and the plug that goes in pushes on it. Its outline is the standard's (portopenings.outline); where on the side it sits is the
    middle, on top of a bare board, and that is listed as assumed. Where two would do, it is asked."""
    from .connectors import CONNECTORS
    from .kicad import _connector_type
    lib, out = _piece("portopenings"), []
    if not hasattr(lib, "outline"):
        return out
    size = lambda loop: np.sort(np.ptp(np.asarray(loop, float)[:, :2], axis=0))           # noqa: E731
    for p in by.values():
        text = next((str(_get(li, "text", "") or "") for li in lines if _get(li, "name", "") == p.name), "")
        named = dict.fromkeys(k for k in (_connector_type(w) for w in re.split(r"[,;|/()+&]| and ", text)) if k)
        fits = {}
        for kind in named:
            if kind not in CONNECTORS or kind not in lib.connectors() or any(m.connector == kind for m in p.mouths) or any(q == p.id and m.connector == kind for q, m, _ in pairs):
                continue
            s = size(lib.outline(kind)[0])
            # as wide a gap as a hole made for the plug leaves, the one match() allows; a hole the shell does not go into is no port's
            at = [k for k, (q, m, o) in enumerate(pairs) if q == p.id and _said(m) and not _up(p, m.face) and (size(o["outline"]) >= s).all() and (size(o["outline"]) <= s + 2 * lib.FREE["plug"]).all()]
            if at:
                fits[kind] = at
        for kind, at in fits.items():
            rivals = [k for k in fits if k != kind and set(fits[k]) & set(at)]
            if len(at) > 1 or rivals:
                ids = [pairs[k][2]["id"] for k in at]
                got, v = say.ask(f"{p.id}.{kind}.at", f"{p.name}: where its {kind} is", f"{', '.join(ids)} would take it" + (f", and its {', '.join(rivals)} too" if rivals else ""),
                                 f"Which opening is the {PLAIN.get(kind, kind)} of {p.id} in: {', '.join(ids)}, or none?", True, "none", "no plug is taken to push there")
                at = [k for k in at if pairs[k][2]["id"] == str(v).strip()] if got else []
                if got == "given" and not at and str(v).strip().lower() not in NONE:
                    raise ValueError(f"{p.id}.{kind}.at: one of {', '.join(ids)}, or none; got {v!r}")
            out += [(k, _socket(say, p, kind, pairs[k][1], lib.outline(kind))) for k in at]
    return out


def _up(p, face) -> bool:
    """Whether `face` looks along a flat part's thickness: what shows there stands up off it, and how far is not known."""
    return "xyz".index(face[-1]) == int(np.argmin(_size(p)))


def _socket(say, p, kind, side, std) -> Mouth:
    """A named socket's mouth on the side the person gave. On a bare board of known thickness the socket stands on top, and its body is added to the board's."""
    loop, n, k = np.asarray(std[0], float), int(np.argmin(_size(p))), "xyz".index(side.face[-1])
    w, h = np.ptp(loop, axis=0)
    a, c = _across(side.face), np.asarray(side.centre, float).copy()
    lies = loop if a[1] == n else loop[:, ::-1]                       # its wide side along the board
    where = f"the middle of the {side.face} side"
    if p.solid is None and _size(p)[n] <= BARE:
        import trimesh
        half = 0.5 * np.asarray(_size(p), float)
        c[n] = half[n] + h / 2
        where += ", on top of the board"
        if kind in SOCKET_DEEP:
            lo, hi = c.copy(), c.copy()
            lo[a], hi[a] = c[a] + lies.min(axis=0), c[a] + lies.max(axis=0)
            lo[n] -= 0.02                                             # joined to the board, not laid on it
            inward = -1.0 if side.face[0] == "+" else 1.0
            lo[k], hi[k] = sorted((c[k], c[k] + inward * SOCKET_DEEP[kind]))
            p.solid = trimesh.boolean.union([trimesh.creation.box(extents=2 * half), trimesh.creation.box(bounds=[lo, hi])], engine="manifold")
    src = f"the list names it and the {side.face} side shows in an opening it fits; {where}"
    say.assumed.append({"id": f"{p.id}.{kind}", "what": f"{p.name}: its {PLAIN.get(kind, kind)}", "value": f"{w:.2f} x {h:.2f} mm", "from": f"{src}; {std[1].ref}"})
    p.mouths.append(Mouth(kind, side.face, c.tolist(), lies.tolist(), connector=kind, source=Figure([round(w, 3), round(h, 3)], "standard", f"{NAMED}: {src}; {std[1].ref}")))
    return p.mouths[-1]


def _said(m):
    """Whether a mouth is a whole side the person named (`_side`), not a port that was read."""
    return m.source is not None and m.source.ref == "said"


def _side(p, face, mid):
    """A part's whole side as its mouth, where the person says that side shows: something on it does, and where on it is not known."""
    b = np.asarray(_mesh(p.solid).bounds) if p.solid is not None else 0.5 * np.outer([-1, 1], _size(p))
    a, c = _across(face), b.mean(axis=0)
    c["xyz".index(face[-1])] = b[int(face[0] != "-")]["xyz".index(face[-1])]
    h = 0.5 * np.ptp(b, axis=0)[a]
    return Mouth(mid, face, c.tolist(), [[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]], use="look", source=Figure(face, "given", "said"))


def make_brief(form, bom, out_dir, use=None, material=None, process=None, base_dir=None, *, answers=None, accept=(), name=None) -> tuple:
    """(brief, report) of a form (a closed mesh or STEP) and a parts list (whatever bom.read_bom reads). Writes `product.brief.json`,
    `parts/` and `product.json` into `out_dir`. answers: {question id: answer}; accept: question ids whose offer is taken.
    `report["ready"]` is False while a question that blocks is open; the brief then holds what is known so far, or is None."""
    import trimesh

    from .connectors import CONNECTORS
    from .schema import lint
    from .useloads import PLACES

    say = _Say(answers, accept)
    path, mesh = _form(form, base_dir)
    os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "openings"), exist_ok=True)
    name = name or _slug(os.path.splitext(os.path.basename(path))[0])
    if use is None:
        got, use = say.ask("use", "where it is used", "every load follows from it: what it weighs in the hand, whether it falls",
                           f"Where is it used: {', '.join(PLACES)}?", True, "hand", "held and dropped from 1 m, the most any place asks")
        use_from = Figure(use, "given" if got == "given" else "assumed", "accepted, not said: held and dropped from 1 m") if got else None
    else:
        use_from = Figure(use, "given")
    if use is not None and use not in PLACES:
        raise ValueError(f"use {use!r}: one of {', '.join(PLACES)}")
    material, process = _maker(say, material, process)
    skin = _wall(say, material, process)

    lib, notes = _piece("bom"), []
    if lib is None:
        lines, res = [], {"parts": [], "missing": []}
        say.missing.append({"id": "list", "what": "the parts list", "why": "this install has no bom.py", "ask": "Nothing here reads a parts list.", "blocks": True})
    else:
        lines = lib.read_bom(bom, base_dir=base_dir)
        if base_dir is None and isinstance(bom, str) and os.path.isfile(bom):
            base_dir = os.path.dirname(os.path.abspath(bom))
        _off_the_board(say, lines)
        way = {"choose": say.answers["list.way"]} if "list.way" in say.answers else {}
        res = lib.resolve(lines, base_dir=base_dir, providers=_providers(lines, base_dir, notes), **way)
    rows = _line_rows(lines)
    for r in rows:                                           # only the two halves are designed: a button or a holder on the list is said, or a case with open holes reads as finished (#281)
        if r["role"] == "printed" and not _housing(r["says"] or r["name"]):
            r["notDesigned"] = True
    _whole_list(say, res)
    parts = _bodies(say, res, rows, use, material, process, float(mesh.area) * (skin or 0.0) * 1e-6)              # plastic at about 1 g/cm^3, as interiorlayout.Costs
    parts, stacks = _stacked(say, parts, rows, lines, mesh)
    parts, ends = _plugged(say, parts, rows, lines, base_dir)
    screwed = _board_screws(say, parts, rows, lines)
    _too_big(say, parts, mesh, skin)
    pairs, holes, op_rep = _openings(say, parts, path, mesh, notes, lines, (material, process))

    # the brief
    brief = {"name": name, "description": f"Made by loadpath product from {os.path.basename(path)} and a parts list of {len(rows)} lines.",
             "exterior": os.path.relpath(path, out_dir), "skin": skin, "openings": [], "components": [], "split": {"normal": "auto"}, "rest": "-z",
             "loads": {"use": {"place": use}}, "material": material, "process": process, "goal": {"safetyFactor": SAFETY}}
    say.put("exterior", Figure(path, "given"))
    kind = process.get("type") if isinstance(process, dict) else process
    if kind in ("fdm", "milling"):
        # a half made on a bed or in a vice stands on its rim, so its seam lies in one plane; the tilted and stepped ones are not worth the wait
        brief["split"]["search"] = "flat"
    say.put("split", Figure("auto", "code", "searched by loadpath enclosure: the shortest seam every part goes in through"
                            + (f", in one plane, for {kind}: a half stands on its rim while it is made" if "search" in brief["split"] else "")))
    say.put("rest", Figure("-z", "assumed", "nobody said which side is down: the form's -z"), "the side it stands on")
    say.put("goal.safetyFactor", Figure(SAFETY, "code", "loadpath enclosure's default"))
    screws, other = _closing_screws(lines)
    if screws:
        size, word, li = screws
        side = "+z" if word in ("lid", "top", "cover", "front") else "-z"
        brief["split"]["screws"] = {"from": side, "size": size}
        say.put("split.screws", Figure(brief["split"]["screws"], "assumed", f"row {_get(li, 'n')}: \"{_get(li, 'text')}\"; its {word} taken as the form's {side}"), "the screws that close it")
    notes += [f"row {_get(li, 'n')}, {_get(li, 'name')}: the list does not say it closes the housing, so nothing is drawn for it (the brief's split.screws)" for li in other if _get(li, "n") not in screwed]
    if use_from is not None:
        say.put("loads.use.place", use_from, "where it is used")
    if skin and holes and path.lower().endswith((".step", ".stp")):
        notes.append("the form is a STEP: a hole drawn deeper than the wall keeps a sleeve of wall round it")
    elif skin and holes:
        whole, deep, most = _wall_deep(mesh, holes, skin)
        if deep:
            brief["exterior"] = "exterior.stl"
            whole.export(os.path.join(out_dir, "exterior.stl"))
            say.put("exterior", Figure(f"the holes {', '.join(deep)} end {skin:g} mm in, not up to {most:.1f}", "assumed",
                                       "a hole in a solid form goes through the wall, however deep it was drawn; its outside is as given"), "the form")
    for o in holes:
        f = os.path.join("openings", o["id"] + ".stl")
        cut = [_prism(q["face"], q["centre"], q["outline"], 1.0, (skin or 1.0) + 1.0) for q in o.get("slots") or [o]]       # a grille is its slots, not the area they cover
        (cut[0] if len(cut) == 1 else trimesh.util.concatenate(cut)).export(os.path.join(out_dir, f))
        brief["openings"].append({"id": o["id"], "shape": f, "inward": _other(o["face"])})
        say.sources.setdefault(f"openings.{o['id']}", {"kind": "cad", "ref": "read off the form"})
    by, plugs, quiet = {p.id: p for p in parts}, [], []

    def root(pid):
        while by[pid].on in by:
            pid = by[pid].on
        return pid

    flush = set()
    for pid, m, o in pairs:
        body, cut = (_fills(by[pid], m, o) if _said(m) and by[pid].solid is None else None) or (None, False)
        if body is not None:
            flush.add((pid, m.id))
        if cut:
            by[pid].solid = body
            say.assumed.append({"id": f"{pid}.corners", "what": f"{by[pid].name}: its corners", "value": f"as round as {o['id']}'s",
                                "from": "it stands in an opening of its own size, and with square corners it would not go in"})
    comp = {}
    for p in parts:
        c, at = {"id": p.id}, f"components.{p.id}."
        size = p.figures.get("size") or Figure(None, "cad", "its solid")
        if p.solid is not None:
            c["shape"] = os.path.join("parts", p.id + ".stl")
            m = _mesh(p.solid)
            m.export(os.path.join(out_dir, c["shape"]))
            say.put(at + "shape", dataclasses.replace(size, value=np.round(np.ptp(m.bounds, axis=0), 2).tolist()), f"{p.name}: its size")
        else:
            c["size"] = say.put(at + "size", size, f"{p.name}: its size")
            if p.on is not None:
                notes.append(f"{p.id}: sits on {p.on}, where is not known")
        if p.on in by:
            c["installedOn"] = p.on
            say.put(at + "installedOn", p.figures.get("stacked") or Figure(p.on, "given", "the list or the board's own file"))
        else:
            c["place"] = "auto"
        for k in (*FIGURES, "margin"):                       # a figure nobody asked about can be told all the same: board.margin=0.1
            if f"{p.id}.{k}" in say.answers and f"{p.id}.{k}" not in say.used:
                say.used.add(f"{p.id}.{k}")
                p.figures[k] = Figure(round(_numbers(say.answers[f"{p.id}.{k}"], 1, f"{p.id}.{k}")[0] * (1e-3 if k == "mass" else 1.0), 9), "given")
            if k == "growth" and p.kind == "pouch-cell" and p.figures.get(k) is not None and p.figures[k].kind == "assumed":
                # enclosure keeps the same share of its own accord and may give some of it up, saying so, before it refuses the cell; a figure written
                # in the brief is the maker's to it, and never given up (placement.py)
                say.assumed.append({"id": f"{p.id}.{k}", "what": f"{p.name}: {k}", "value": p.value(k), "from": p.figures[k].ref + "; less where the form has no room for all of it"})
                continue
            if isinstance(p.value(k), (int, float)):             # (a cell's three tolerances are interiorfits' own, by its kind)
                c[k] = say.put(at + k, p.figures[k], f"{p.name}: {k}")
        for k, v in p.component.items():
            c[k] = v
            fig = p.figures.get(k)
            say.put(at + k, dataclasses.replace(fig, value=v) if fig else Figure(v, "code", f"what a {p.kind} asks for (its part record)"), f"{p.name}: {k}")
        c.setdefault("kind", p.kind)
        for k, f in p.figures.items():                       # an assumed figure the brief has no field for is still said
            if f.kind == "assumed" and k not in (*FIGURES, "size"):
                say.assumed.append({"id": f"{p.id}.{k}", "what": f"{p.name}: {k}", "value": f.value, "from": f.ref})
        for a in p.assumed:
            if a["what"].startswith("mouth "):
                say.assumed.append({"id": f"{p.id}.{_slug(a['what'])}", "what": f"{p.name}: {a['what']}", "value": a["value"], "from": a["from"]})
        comp[p.id] = c

    groups = {}
    for pid, m, o in pairs:
        groups.setdefault(root(pid), []).append((pid, m, o))
    for r, ms in groups.items():
        rot = turns([(m, o) for _, m, o in ms])
        ms = _anchor(ms, rot, cut={f"{pid}-{m.id}" for pid, m, _ in ms})
        if rot:
            comp[r]["rotate"] = [np.round(q).astype(int).tolist() for q in rot]
            say.put(f"components.{r}.rotate", Figure(None, "cad", f"the {len(rot)} of 24 quarter turns that bring its {len(ms)} port{'s' * (len(ms) > 1)} to the form's openings"))
        else:
            say.missing.append({"id": f"{r}.ports", "what": f"{by[r].name}: its ports and the form's openings", "blocks": True,
                                "why": f"no way of turning it brings {', '.join(m.id for _, m, _ in ms)} to {', '.join(o['id'] for _, _, o in ms)} at once",
                                "ask": "Is this the right board for this form, or does another part show there?"})
        for k, (pid, m, o) in enumerate(ms):
            who = pid
            whole = len(by[pid].mouths) == 1 and by[pid].kind == m.connector
            if k == 0 or (m.use == "plug" and m.connector in CONNECTORS):
                if not whole and by[pid].solid is not None and m.use == "plug":
                    # the port as its own part: what of the board's body stands behind its mouth, so that the plug pushes there, not on the board's middle
                    cut = _lip(by[pid], m)
                    if cut is not None:
                        who = _slug(f"{pid}-{m.id}", comp)
                        f = os.path.join("parts", who + ".stl")
                        cut.export(os.path.join(out_dir, f))
                        comp[who] = {"id": who, "shape": f, "installedOn": pid, "kind": m.connector or m.id}
                        say.put(f"components.{who}.shape", Figure(None, "cad", f"{pid}'s own body behind its {m.id}"))
                        say.put(f"components.{who}.installedOn", Figure(pid, "cad", "part of its body"))
            if k == 0:
                comp[who]["alignTo"] = {"opening": o["id"], "face": m.face, **({"recess": o["recess"]} if _said(m) and "recess" in o else {"recess": 0.0} if (pid, m.id) in flush else {})}
                if _said(m) and "recess" in o:
                    say.put(f"components.{who}.alignTo.recess", Figure(o["recess"], "given", "the person said how deep"))
                elif (pid, m.id) not in flush and (deep := _depth(ms, rot, cut={f"{i}-{q.id}" for i, q, _ in ms})):
                    comp[who]["alignTo"]["recess"] = deep[0]
                    say.put(f"components.{who}.alignTo.recess", Figure(deep[0], "cad", f"its part's other mouth in the middle of {deep[1]} puts it there"))
                say.put(f"components.{who}.alignTo", Figure(f"the middle of its {m.face} side", "assumed",
                                                                    "only the side was said, not where on it" + ("; level with the outside, since the opening is drawn round it" if (pid, m.id) in flush else "")) if _said(m) else
                        Figure(f"its {m.connector}", "given", m.source.ref) if m.source is not None and str(m.source.ref).startswith(NAMED) else
                        Figure(m.face, "cad", "its mouth, and the opening of the form it fits"), f"{by[pid].name}: what sits on the middle of {o['id']}")
            else:
                comp[pid].setdefault("through", [])
                comp[pid]["through"] += [o["id"]] if o["id"] not in comp[pid]["through"] else []
                say.put(f"components.{pid}.through", Figure(None, "cad", "its other mouths, each at an opening of the form"))
            if m.use == "plug" and m.connector in CONNECTORS:
                plugs.append({"component": who, "type": m.connector, **({} if k == 0 else {"out": o["face"]})})
                say.put(f"loads.connector.{who}", Figure(m.connector, "standard", CONNECTORS[m.connector]["source"]))
            elif m.use == "plug":
                quiet.append(m.connector or m.id)
    if quiet:
        notes.append(f"no published plug force for {', '.join(dict.fromkeys(quiet))} (connectors.py), so plugging them in loads nothing here")
    if plugs:
        brief["loads"]["connector"] = plugs[0] if len(plugs) == 1 else plugs
    wires = _piece("listwires")
    if wires is not None and comp:
        if leads := wires.lay(say, comp, ends, parts, rows):
            brief["wires"] = leads
    brief["components"] = list(comp.values())

    ready = not any(m["blocks"] for m in say.missing)
    if not comp:
        if ready:
            say.missing.append({"id": "parts", "what": "the parts", "why": "no line of the list is a part that goes inside", "ask": "What goes inside it?", "blocks": True})
        ready, brief = False, None
    elif use is None or skin is None or process is None:            # not a brief yet
        brief = {k: v for k, v in brief.items() if v is not None and not (k == "loads" and use is None)}
    problems = [x for x in lint(brief, "enclosure") if x["level"] == "error"] if brief is not None and ready else []
    for a in say.assumed:
        if _lesser(a, brief):
            a["lesser"] = True
    report = {"format": "loadpath.product/1", "ready": ready and not problems,
              "form": {"path": path, "size": np.round(np.ptp(mesh.bounds, axis=0), 2).tolist(), "openings": len(holes)},
              "lines": rows, "skipped": [list(x) for x in getattr(lines, "skipped", [])], "parts": [{"id": p.id, "name": p.name, "kind": p.kind, "size": None if _size(p) is None else np.round(_size(p), 2).tolist(),
                                        **({"on": p.on} if p.on else {}), "figures": {k: dataclasses.asdict(f) for k, f in p.figures.items()},
                                        "mouths": [{"id": m.id, "face": m.face, "use": m.use, "connector": m.connector} for m in p.mouths]} for p in parts],
              "stacks": stacks, "ends": ends, "assumed": say.assumed, "missing": say.missing, "openings": op_rep, "sources": say.sources, "notes": notes,
              **({"lint": problems} if problems else {}), **({"brief": "product.brief.json"} if brief is not None else {})}
    if say.unused():
        raise ValueError(f"nothing asked for {', '.join(say.unused())}; the questions are {', '.join(sorted(say.known)) or 'none'}")
    if brief is not None:
        with open(os.path.join(out_dir, "product.brief.json"), "w") as fh:
            json.dump(brief, fh, indent=1, default=float)
    with open(os.path.join(out_dir, "product.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    return brief, report


def _lip(part, m, deep=1.0):
    """The first `deep` mm of a part's body behind its mouth `m`, or None where there is none."""
    import manifold3d as m3
    import trimesh
    q = _prism(m.face, m.centre, m.outline, 0.05, deep)
    a, b = (m3.Manifold(m3.Mesh(np.asarray(x.vertices, np.float32), np.asarray(x.faces, np.uint32))) for x in (_mesh(part.solid), q))
    k = a ^ b
    if k.status() != m3.Error.NoError or k.volume() < 1e-3:
        return None
    r = k.to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False)


def _lesser(a, brief) -> bool:
    """Whether an assumption changes nothing in the brief as it is: how a line was read, what was left off a board's file, a heat limit with no heat in the brief, the
    drawn outline of a socket whose opening was found."""
    what = a["what"].rsplit(": ", 1)[-1]
    return what in ("mpn", "left out") or what.startswith("mouth ") or what == "maxTemp" and not any("watts" in c for c in (brief or {}).get("components", []))


def _brief_ref(text, n=110):
    """A source as it is said on screen: its words without addresses and dates of reading, which product.json keeps."""
    s = re.sub(r"\s*\((?:read|checked) [^()]*\)", "", re.sub(r";?\s*https?://\S+", "", str(text)))
    s = re.sub(r"\s+", " ", s).strip(" ;,:")
    if len(s) > n and 12 <= len(s.split("; ")[0]) <= n:
        return s.split("; ")[0]
    return s if len(s) <= n else re.sub(r"[\s;,:(]+$", "", s[:n].rsplit(" ", 1)[0]) + "..."


def _value(a):
    """An assumed value in the unit a person thinks in."""
    v, what = a["value"], a["what"].rsplit(": ", 1)[-1]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if what in ("mass", "its mass"):
            return f"{v if a.get('accepted') else 1e3 * v:.3g} g"
        return f"{v:.3g}" + {"maxTemp": " C", "growth": " mm", "tolerance": " mm", "margin": " mm"}.get(what, "")
    if isinstance(v, (list, tuple)):
        if len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
            return " x ".join(f"{x:.1f}" for x in v) + " mm"
        return ", ".join(map(str, v[:4])) + (f" and {len(v) - 4} more" if len(v) > 4 else "")
    if isinstance(v, dict):                 # the screws that close it, say: {"from": "-z", "size": "M2"}
        rest = [f"{k} {x}" for k, x in v.items() if k not in ("size", "from")]
        return ", ".join(([_value({"value": v["size"], "what": ""})] if "size" in v else []) + ([f"from the {_side_words(v['from'])}"] if "from" in v else []) + rest)
    return _side_words(v)


def _side_words(v):
    return {"-z": "bottom (-z)"}.get(v, str(v))


def describe(report: dict) -> str:
    """The report as the short plain list a person reads before anything runs: one line for each fact, the questions last. Sources are shortened here and whole in product.json."""
    mm = lambda s: " x ".join(f"{v:.1f}" for v in s)
    some = lambda names, n=3: ", ".join(_short(x, 32) for x in names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")
    out = [f"Form: {os.path.basename(report['form']['path'])}, {mm(report['form']['size'])} mm, {report['form']['openings']} opening{'s' * (report['form']['openings'] != 1)}"]
    says = {"on-board": "on a board, and come with it", "fastener": "fasteners", "cable": "cables", "printed": "what is being designed", "consumable": "used up in assembly", "tool": "tools"}
    placed, quiet, apart, waits = [], {}, 0, 0
    for r in report["lines"]:
        if r["became"]:
            p = next((p for i in r["became"] for p in report["parts"] if p["id"] == i), None) or next((p for p in report["parts"] if p["id"].startswith(r["became"][0])), None)
            kg = p and (p["figures"].get("mass") or {}).get("value")
            ids = r["became"][0] + (f" to {r['became'][-1]}" if len(r["became"]) > 1 else "")
            placed.append(f"  {ids}: {_short(r['name'])}" + (f", {mm(p['size'])} mm" if p and p.get("size") else "") + (f", {1e3 * kg:.3g} g" if kg else ""))
        elif r.get("left", "").startswith("waits"):
            waits += 1
        elif r.get("left") == "not placed":                                     # said with its reason under Assumed
            apart += 1
        else:
            quiet.setdefault(r.get("left") or ("printed too, and not designed here: draw them yourself" if r.get("notDesigned") else says.get(r["role"], "not known")), []).append(r["name"])
    more = [f"; wait for an answer below: {waits}"] * bool(waits) + [f"; need no place, see Assumed: {apart}"] * bool(apart)
    out.append(f"The list, {len(report['lines'])} lines; go inside: {len(placed)}" + "".join(more))
    out += placed
    by, out_ = {}, []
    for e in report.get("ends") or []:
        by.setdefault(e["board"], []).append(e)
    for b, es in by.items():
        on = [f"{e['to']} on {e['ref']}" + (f" (or {', '.join(e['insteadOf'])}, not both)" if e.get("insteadOf") else "") for e in es if e["how"] == "stands" and e.get("to", "none") != "none"]
        lead = [f"{e['ref']} to {e['to']}" for e in es if e["how"] != "stands" and e.get("to", "none") != "none"]
        out_.append("; ".join([f"plugged into {b}: {', '.join(on)}"] * bool(on) + [f"leads from {b}: {', '.join(lead)}"] * bool(lead)))
    out += [f"  {q}" for q in out_ if q]
    out += [f"  {how}: {some(names)}" for how, names in quiet.items()]
    rest = [t for _, t, w in report.get("skipped", []) if t.strip(" |-:") and "header" not in w and w not in ("a heading", "a rule", "a code mark")]
    if rest:
        out.append(f"  rows read as no part: {some(rest)}")
    out += [f"Plugged together: {r['part']} on {r['on']} by {', '.join(a for a, _ in r['by'])}, {r['height']}" for r in report.get("stacks") or [] if r.get("on")]
    op, showing = report["openings"], {}
    for m in op.get("matched", []):
        showing.setdefault((m.get("face", ""), m["part"]), []).append("side you named" if re.match(r"[xyz](min|max)", m["mouth"]) else m["mouth"])
    if op.get("notRead"):
        out.append("Openings: " + op["notRead"])
    shut = {}
    for q in op["proposed"]:
        shut.setdefault((q["part"], mm(q["size"]), f"cut on the {_side_name(q['cut']['face'])}" if q.get("cut") else "no hole in the form, none cut"), []).append(q["mouth"])
    if showing or shut:
        out.append("What shows through the form:")
        out += [f"  {_side_name(face) if face else 'an opening'}: {part}'s {', '.join(dict.fromkeys(ms))}" for (face, part), ms in showing.items()]
        out += [f"  {part}'s {ms[0]}" + (f" and {len(ms) - 1} more like it" if len(ms) > 1 else "") + f", {size} mm: {how}" for (part, size, how), ms in shut.items()]
    main, lesser = {}, 0
    for a in report["assumed"]:
        head, _, what = a["what"].rpartition(": ")
        if a["value"] == "not placed":
            head, what = a["what"], ""
        if a.get("lesser"):
            lesser += 1
        elif not (str(a["from"]).startswith("accepted") and not a.get("accepted")):          # said by the row of what was accepted
            names = main.setdefault((what, _value(a), ("you accepted: " if a.get("accepted") else "") + _brief_ref(a["from"])), {})
            names.setdefault(_short(head, 32), a["id"] if a["id"].endswith((".size", ".shows", ".soldered")) and not a.get("accepted") else None)
    if main or lesser:
        out.append("Assumed; say so where it is wrong:")
        for (what, value, src), names in main.items():
            ids = [i for i in names.values() if i]
            out.append("  " + ", ".join(n for n in names if n) + ": " * any(names) + (f"{what} = " if what else "") + f"{value}, {src}" + (f" [{ids[0]}]" if len(ids) == 1 else ""))
        if lesser:
            out.append(f"  and {lesser} more that change nothing in the brief: `assumed` in product.json, where every source is in full")
    out += list(dict.fromkeys(f"Note: {n}" for n in report["notes"]))
    if report.get("lint"):
        out.append("The brief is not sound: " + "; ".join(f"{x.get('path', '')} {x.get('message', '')}" for x in report["lint"]))
    sized = False
    for head, blocks in (("Would help, but nothing waits for it", False), ("Needed first", True)):
        ms = [m for m in report["missing"] if m["blocks"] is blocks]
        if ms:
            out.append(f"{head}, {len(ms)}:")
        for m in ms:
            v, ask = m.get("offer"), m["ask"].strip()
            other = "left out" if v == "none" else f"{v:g} g, from its volume" if isinstance(v, float) else v if v == "air" else f"{v}, {m['offerFrom']}" if v else ""
            sized |= m["id"].endswith(".size")
            why = "" if blocks and m["id"].endswith((".shows", ".mass")) else f" ({_brief_ref(m['why'], 160)})"           # the question says it already
            out.append(f"  {m['id']}: {ask}{'' if ask[-1] in '.?' else '.'}" + (f" The same for {', '.join(q['id'] + ' (else ' + q['offer'] + ')' for q in m['also'])}." if m.get("also") else "") + why + (f" [else {other}]" if other else ""))
    if not report["ready"] and not report.get("lint"):
        if sized:
            out.append("A size is length x width x height in mm, then grams: --answer ID=40x25x5,12, or ID=none if it is not inside. A part number or a CAD file goes on its line of the list.")
        out.append("Stopped here. Answer with --answer ID=VALUE; --accept ID takes what stands after \"else\" for that one.")
    return "\n".join(out)
