"""
Which electrical connections a product needs, what makes each of them, and whether each lead is fully described.
`interiorstandard.wiring` runs it before plugroom.py lays the leads (docs/WIRES.md, "Every connection said").

**What needs one.** Everything that takes or gives current has to end up joined to everything else that does: a cell, a
motor, a speaker, a display, a second board, a switch that is on no board. So the electrical parts are gathered into sets
that are already joined, and every set that is not joined to the main one (the one with the largest board) lacks a
connection. n parts need n - 1 joins and no more: a net has to be connected, how it branches is the maker's business.

**What a part is** comes from its `kind`, else from a KiCad board or a `connector`, else from the words of its id by the
parts-list reader's own vocabulary (bom.py). A chip, a socket, a button or a light `installedOn` a board is soldered to it
and asks nothing; so is what bears a board's own designator (J2, board-U3). A cell, a motor, a speaker, a display, a camera,
an antenna or a second board `installedOn` one only travels with it, so it is still asked. What cannot be told is asked about
once (`kind` settles it), unless it is put on from outside or is the only part there is.

**What makes one**, any of:

- a wire (`wires`) between the two;
- the part's own contacts, said in one word on the part: `joint: "solder"`, `"plug"` (a header, board to board), `"spring"`
  (a holder's or a pogo pin's contacts), or `{"by": "solder", "to": "board", "lead": 12}` where a tail of its own, mm long,
  bridges the way. `joint: "none"` says the part takes no current: a printed plunger called a button, a cover.

`joint` is a claim and is looked for in the shapes: the two bodies have to stand within REACH of each other, or within the
`lead` that is given. Farther than the lead is a fail, the only thing the boxes round the two prove; farther than REACH
with no lead said is `unmeasured`.

**A lead is described** when both its ends (part and joint, and the plug where the joint is one), its thickness, its length
and its least bend are given. What is left out makes the row `unmeasured` and is named. What `sources` marks as assumed
counts, and the row says it is assumed; so does a least bend nobody gave (wires.py's rule) and an end with no place (it may
leave the part anywhere). What the maker's drawing rules out fails: more wires than the plug has ways, a wire its
contacts do not take, a plug of another family than its socket.

A pass here says that the wiring is all there. Whether it can be laid is plugroom.py's and wires.py's question.

**No lead needed** (`no_lead`) is said of a product only when every part on it was read, none is asked about or off the list,
and all that take current are one set by solder and their own contacts: its row carries `noLead` and says it in words.

Checked against lists written by hand from the makers' documents before this was run, on 12 products (tests/test_wiringneeds.py
holds them): 19 connections. The counts of the first run and of today are in docs/WIRES.md.

Assumed: REACH; that a part which gives off heat (`watts`) takes current; that one connection between two parts carries all they need.
Not read: which signal goes where, power that nothing gives (a product with no cell and no socket), a part that is on
nobody's list. A part on the product's own `partsList` that is not in the product is named.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

__all__ = ["kind_of", "needs", "described", "plain", "sockets", "no_lead", "unplaced", "rows"]

SOURCES = {
    "jst-gh": {"what": "contact SSHL-002T-P0.2: AWG 30 to 26, insulation 0.76 to 1.0 mm; housing GHR-06V-S 7.5 wide",
               "from": "JST eGH, https://www.mouser.com/datasheet/2/564/eGH-3476810.pdf", "read": "2026-12-31"},
}
# mm between the two bodies that a joint with no lead of its own bridges, where the drawing leaves the pins off: a solder tail (IPC-A-610 allows
# 2.5 mm of lead), a 2.54 mm header with its socket (8.5 + 2.5), a compressed battery spring or pogo pin. Assumed, all three.
REACH = {"solder": 2.5, "plug": 11.0, "spring": 5.0}
BY = ("solder", "plug", "spring", "crimp", "hinge", "none")
CELLS = {"battery"}
# travels with the board it is on and is not taken as soldered to it, unless `joint` says so
LOOSE = {"battery", "display", "speaker", "motor", "camera", "antenna", "board"}
ELECTRIC = LOOSE | {"battery-holder", "microphone", "sensor", "switch", "usb", "jack", "pogo", "led", "connector",
                    "semiconductor", "passive", "card", "electronics"}
# the thing itself, or the printed cap over one that is on the board: only the person knows
EITHER = {"button", "key", "knob"}
HOW = {"battery": "its two leads, or `joint: \"spring\"` for a holder's contacts", "motor": "its leads or its flex",
       "speaker": "its two leads", "display": "its flat cable", "camera": "its flat cable", "antenna": "its coax",
       "board": "a cable, or `joint: \"plug\"` for headers that meet", "sensor": "its cable", "switch": "its two leads"}
_KIND = {"pouch-cell": "battery", "coin-cell": "battery", "can-cell": "battery", "can": "battery", "light-pipe": "optic", "plunger": "printed", "cover": "printed",
         "part": None, "port": "connector"}
# words the parts-list reader leaves alone, since on a list they never stand by themselves
_WORDS = {"usbc": "usb", "port": "connector", "amp": "board", "amplifier": "board", "pi": "board", "trigger": "switch"}
_PLUG = ((r"qwiic|stemma", "jst-sh"), (r"jst[-_ ]?ph|\bph[r-]", "jst-ph"), (r"jst[-_ ]?sh|\bsh[r-]", "jst-sh"), (r"jst[-_ ]?gh|\bgh[r-]", "jst-gh"),
         (r"u\.?[-_]?fl(?![a-z])|ipex", "u.fl"), (r"ffc|fpc|fh12|503480", "ffc"))
AWG = {"jst-ph": (24, 32), "jst-sh": (28, 32), "jst-gh": (26, 30)}          # thickest, thinnest: SOURCES here and in plugroom.py


_REF = re.compile(r"(?:^|[-_])[A-Z]{1,3}\d+$")                                # a board's own designator: J2, board-U3


def _words(s):
    return re.sub(r"\d+$", "", re.sub(r"[-_ ]+", " ", str(s))).strip()


def kind_of(c: dict) -> str | None:
    """What a component is, in the parts-list reader's words (bom.py), "electronics" for what only shows that it takes current, None if nothing says."""
    from .bom import _head
    k = str(c.get("kind") or "").strip().lower()
    if _KIND.get(k):
        return _KIND[k]
    if c.get("kicad"):
        return "board"
    for s in filter(None, (k if k != "part" else "", _words(c.get("id", "")))):
        got = _WORDS.get(s) or (_head(s) or (None,))[0]
        if got:
            return got
    if c.get("role") == "switch":
        return "switch"
    if c.get("connector") or c.get("mates"):
        return "connector"
    return "electronics" if c.get("watts") else None


def _joint(c) -> dict | None:
    j = c.get("joint")
    if j is None:
        return None
    j = {"by": j} if isinstance(j, str) else dict(j)
    if j.get("by") not in BY:
        raise ValueError(f"{c.get('id')}: joint {j.get('by')!r} is not one of {', '.join(BY)}")
    return j


def plain(wires, ids=()) -> list[dict]:
    """The wires as plugroom.py reads them: each end's part under `component` ("board.J2" is board's where `ids` has no such part), the least bend
    as one number (the fixed one)."""
    out = []
    for i, w in enumerate(wires or []):
        w = {**w, "id": w.get("id") or f"wire-{i}"}
        for k in ("from", "to"):
            if isinstance(w.get(k), dict) and not w[k].get("component") and (w[k].get("part") or w[k].get("body")):
                w[k] = {**w[k], "component": w[k].get("part") or w[k].get("body")}
            elif isinstance(w.get(k), str) and ids and w[k] not in ids:
                w[k] = w[k].partition(".")[0]
        if isinstance(w.get("minBendRadius"), dict):
            w["minBendRadius"] = w["minBendRadius"].get("static")
        out.append(w)
    return out


def _end(w, k, ids):
    """(part, the end as a dict)"""
    e = w.get(k)
    if isinstance(e, dict):
        return e.get("component") or e.get("part") or e.get("body"), e
    return (e if e in ids or not isinstance(e, str) else e.partition(".")[0]), {}


def _count(cab):
    if isinstance(cab, str):
        m = re.match(r"(?:ffc)-(\d+)", cab)
        return int(m.group(1)) if m else 1 if cab.startswith(("awg", "coax")) else None
    if not isinstance(cab, dict):
        return None
    return cab.get("conductors") or cab.get("wires") or (1 if cab.get("type") in ("wire", "coax") else None)


def _awg(cab):
    if isinstance(cab, str):
        m = re.match(r"awg(\d+)", cab)
        return float(m.group(1)) if m else None
    return cab.get("awg") if isinstance(cab, dict) else None


def _family(name):
    return next((f for q, f in _PLUG if re.search(q, str(name).lower())), None)


def described(w: dict, components: dict, socket: dict | None = None) -> dict:
    """{"missing": [...], "assumed": [...], "wrong": [...]} of one lead (see above). `socket`: {part: the name of the socket's family}."""
    missing, assumed, wrong = [], [], []
    src = {k: str(v) for k, v in (w.get("sources") or {}).items()}
    cab = w.get("cable")
    for k in ("from", "to"):
        n, e = _end(w, k, components)
        c = components.get(n)
        if c is None:
            missing.append(f"what is at its `{k}` end" + (f" ({n} is no part of the product)" if n else ""))
            continue
        if e.get("at") is None or e.get("direction") is None:
            assumed.append(f"it may leave {n} anywhere")
        by = e.get("joint")
        if by is None:
            missing.append(f"how it is joined to {n} (`joint`)")
            continue
        if by not in BY[:-1]:
            wrong.append(f"{by} is no joint")
        if by != "plug":
            continue
        name = e.get("plug") or c.get("connector") or (c.get("mates") or {}).get("family")
        if name is None:
            missing.append(f"which plug it has at {n} (`plug`)")
            continue
        fam, has = _family(name), _family((socket or {}).get(n) or "")
        if fam and has and fam != has:
            wrong.append(f"a {name} plug does not go into {n}, which is {socket[n]}")
        m, ways = re.search(r"[-x](\d+)(?:x[\d.]+)?$", str(name)), _count(cab)
        if fam and m and ways and ways > int(m.group(1)):
            wrong.append(f"{ways} wires in a {name} plug, which has {m.group(1)}")
        g = _awg(cab)
        if g and fam in AWG and not AWG[fam][0] <= g <= AWG[fam][1]:
            wrong.append(f"AWG {g:g} wire in a {fam} contact, which takes AWG {AWG[fam][1]} to {AWG[fam][0]}")
    if cab is None and w.get("diameter") is None:
        missing.append("its thickness (`cable`)")
    if w.get("length") is None:
        missing.append("its length")
    if w.get("minBendRadius") is None and not (isinstance(cab, dict) and cab.get("minBendRadius") is not None):
        assumed.append("its least bend is wires.py's rule")
    assumed += [k for k, v in src.items() if re.match(r"\W*assumed", v, re.I)]
    return {"missing": missing, "assumed": assumed, "wrong": wrong}


class _Sets:
    def __init__(self, ids):
        self.up = {i: i for i in ids}

    def of(self, i):
        while self.up[i] != i:
            i = self.up[i]
        return i

    def join(self, a, b):
        self.up[self.of(a)] = self.of(b)


def needs(components: list, wires=(), gap=None, size=None) -> dict:
    """What has to be joined and is not. components, wires: as in a product file. gap(a, b): (at least, about) mm between two bodies, None where
    there are no shapes. size(i): mm^3, to tell the main board.

    {"parts": {id: kind}, "ask": [ids nobody can name], "on": {id: the board it is soldered to}, "joined": [{part, to, wire | by, ...}],
     "missing": [{parts, kinds, to, how}], "wrong": [...], "unsure": [...]}"""
    by_id = {c["id"]: c for c in components}
    kinds, ask, on = {}, [], {}
    for i, c in by_id.items():
        j, k = _joint(c), kind_of(c)
        if j and j["by"] == "none" and k not in CELLS:
            continue
        if j and j["by"] != "none" or k in ELECTRIC:
            kinds[i] = k if k in ELECTRIC else "electronics"
        elif (k is None or k in EITHER) and not c.get("external") and c.get("role") != "seat":
            ask.append(i)
    # on a board and not loose: soldered there
    for i, c in by_id.items():
        p = c.get("installedOn")
        if p in kinds and _joint(c) is None and (i in kinds and kinds[i] not in LOOSE or _REF.search(i)):
            on[i] = p
            if i in ask:
                ask.remove(i)
    s, joined, wrong, unsure = _Sets(by_id), [], [], []
    for i, p in on.items():
        s.join(i, p)
    for w in wires or ():
        a, b = _end(w, "from", by_id)[0], _end(w, "to", by_id)[0]
        for i in (a, b):                                    # what has a lead takes current, whatever it is called
            if i in by_id and i not in on:
                kinds.setdefault(i, "electronics")
                if i in ask:
                    ask.remove(i)
        if a in by_id and b in by_id and a != b:
            s.join(a, b)
            joined.append({"part": a, "to": b, "wire": w.get("id")})
    vol = size or (lambda i: float(by_id[i].get("mass") or 0))
    boards = sorted((i for i in kinds if kinds[i] in ("board", "electronics") and i not in on), key=lambda i: (kinds[i] == "board", vol(i)), reverse=True)
    for i in list(kinds):
        j = _joint(by_id[i])
        if j is None or j["by"] == "none":
            continue
        to = j.get("to") or (by_id[i].get("installedOn") if by_id[i].get("installedOn") in kinds else None)
        if to is None:
            near = [q for q in boards if q != i]
            to = min(near, key=lambda q: gap(i, q)[1]) if near and gap else next(iter(near), None)
        if to not in by_id:
            unsure.append({"part": i, "why": f"it is joined by {j['by']} to {to or 'nothing the product names'}: say what with `joint: {{\"by\", \"to\"}}`"})
            continue
        s.join(i, to)
        rec = {"part": i, "to": to, "by": j["by"], **({"lead": float(j["lead"])} if j.get("lead") is not None else {})}
        if gap is not None:
            least, about = gap(i, to)
            rec["gap"] = about
            if "lead" in rec and least > rec["lead"]:
                wrong.append({**rec, "why": f"{to} is at least {least:.1f} mm away and its own lead is {rec['lead']:g} long"})
                continue
            if "lead" not in rec and about > REACH.get(j["by"], REACH["solder"]):
                unsure.append({**rec, "why": f"{to} is {about:.1f} mm away and nothing is drawn or said that bridges it: give `joint` its `lead`, mm, or a wire"})
                continue
        joined.append(rec)
    sets: dict = {}
    for i in kinds:
        sets.setdefault(s.of(i), []).append(i)
    missing = []
    if len(sets) > 1:
        rank = lambda ids: (any(kinds[i] == "board" for i in ids), any(i in boards for i in ids), max(vol(i) for i in ids))      # noqa: E731
        main = max(sets, key=lambda r: rank(sets[r]))
        hub = max(sets[main], key=lambda i: (i in boards and kinds[i] == "board", i in boards, vol(i)))
        for r, ids in sets.items():
            if r != main:
                own = [i for i in ids if i not in on] or ids
                missing.append({"parts": own, "kinds": [kinds[i] for i in own], "to": hub, "how": HOW.get(kinds[own[0]], "a wire")})
    return {"parts": kinds, "ask": ask, "on": on, "joined": joined, "missing": missing, "wrong": wrong, "unsure": unsure}


def no_lead(components: list, n: dict) -> str | None:
    """In words, that the product needs no lead: every component read, and those that take current (`needs`'s answer `n`) one set already.
    None wherever a part cannot be told, a join is lacking or unsure, or a cell feeds nothing."""
    unread = [c["id"] for c in components if kind_of(c) in (None, *EITHER) and _joint(c) is None and c["id"] not in n["on"]
              and c["id"] not in n["parts"] and c.get("role") != "seat"]              # also what is put on from outside, which `ask` leaves alone
    if not components or unread or n["ask"] or n["missing"] or n["wrong"] or n["unsure"] or any("wire" in q for q in n["joined"]):
        return None
    if n["parts"] and all(k in CELLS for k in n["parts"].values()):
        return None
    own = [i for i in n["parts"] if i not in n["on"]]
    if not own:
        return f"none of the {len(components)} parts takes current, so no lead is needed"
    said = {q["part"]: f"{q['part']} joined to {q['to']} by its own {q['by']}" for q in n["joined"]}
    how = [f"{i} soldered to {p}" for i, p in n["on"].items()] + list(said.values())
    return f"no lead is needed: {' and '.join(i for i in own if i not in said)} takes current" + (f", with {', '.join(how)}" if how else ", and nothing else does")


def sockets(base) -> list[dict]:
    """The sockets of the KiCad boards an enclosure folder holds: [{id, ref, name, side}] (`cad/kicad/<board>.json`, kicad.py)."""
    out = []
    for f in sorted(glob.glob(os.path.join(base, "cad", "kicad", "*.json"))) if base else []:
        with open(f) as fh:
            b = json.load(fh)
        bid = os.path.splitext(os.path.basename(f))[0]
        out += [{"id": f"{bid}-{p['ref']}", "ref": p["ref"], "name": str(p.get("footprint", "")).split(":")[-1], "side": p.get("side"),
                 "outside": bool((p.get("connector") or {}).get("type"))} for p in b.get("parts") or [] if p.get("connector")]
    return out


def unplaced(lines, components) -> list[dict]:
    """What a parts list (bom.read_bom's lines) holds that takes current and has no component: [{name, kind}]. By count of its kind, since a list's names are not ids."""
    have: dict = {}
    for c in components:
        k = kind_of(c)
        have[k] = have.get(k, 0) + 1
    out = []
    for q in lines:
        if (k := q.kind) not in LOOSE or q.role not in ("place", "on-board"):
            continue
        left = int(q.quantity or 1) - have.get(k, 0)
        have[k] = max(0, -left)
        if left > 0:
            out.append({"name": q.name, "kind": k})
    return out


def _gap(r):
    """gap(a, b) for `needs`: (at least, about) mm between two bodies. The boxes round them prove the first; points on both give the second."""
    from scipy.spatial import cKDTree
    import trimesh
    tree, pts, got = {}, {}, {}

    def cloud(i):
        if i not in pts:
            m = r.comps[i].mesh
            pts[i] = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 20000, seed=1)[0]])
            tree[i] = cKDTree(pts[i])
        return pts[i]

    def gap(a, b):
        if (a, b) not in got:
            A, B = r.comps[a].mesh.bounds, r.comps[b].mesh.bounds
            least = float(np.linalg.norm(np.maximum(0, np.maximum(A[0] - B[1], B[0] - A[1]))))
            cloud(b)
            got[a, b] = least, max(least, float(tree[b].query(cloud(a))[0].min()))
        return got[a, b]
    return gap


def rows(r) -> list[dict]:
    """The rows of `wiring` that say whether the product's connections are all there."""
    from .interior import _row
    comps = [b.d for b in r.comps.values()]
    wires = plain(r.p.get("wires"), r.comps)
    n = needs(comps, wires, _gap(r), lambda i: abs(float(r.comps[i].mesh.volume)))
    row = lambda who, verdict, why, **more: _row(f"{who}: connected", None, verdict, why, unit=None, part=who, **more)      # noqa: E731
    out, by_id, free = [], {c["id"]: c for c in comps}, sockets(r.base)
    used = {e for w in wires for e in (_end(w, "from", by_id)[0], _end(w, "to", by_id)[0])}
    free = [q for q in free if q["id"] not in used and not q["outside"] and not (by_id.get(q["id"]) or {}).get("alignTo")]
    name = {**{b.id: b.d.get("connector") for b in r.comps.values() if b.d.get("connector")}, **{q["id"]: q["name"] for q in sockets(r.base)}}
    for w in wires:
        d = described(w, by_id, name)
        why = "; ".join(d["wrong"]) or (f"not said: {'; '.join(d['missing'])}" if d["missing"] else "both ends, joints, thickness, length and bend are said")
        out.append(_row(f"{w['id']}: described", None, "fail" if d["wrong"] else "unmeasured" if d["missing"] else "pass", why, unit=None,
                        fix="a lead and plug that go together", **({"assumed": "; ".join(d["assumed"])} if d["assumed"] else {})))
    for q in n["joined"]:
        if "wire" in q:
            out.append(row(q["part"], "pass", f"{q['wire']} joins it to {q['to']}"))
        else:
            tail = f", a {q['lead']:g} mm lead of its own over {q['gap']:.1f} mm" if "lead" in q else f", {q['gap']:.1f} mm from it" if q["gap"] > 0.05 else ""
            out.append(row(q["part"], "pass", f"joined to {q['to']} by its own {q['by']}{tail}"))
    out += [row(q["part"], "fail", q["why"], fix="a longer lead, or the part nearer") for q in n["wrong"]]
    out += [row(q["part"], "unmeasured", q["why"]) for q in n["unsure"]]
    for q in n["missing"]:
        fits = [f"{s['id']} ({s['name']})" for s in free if _family(s["name"]) or "battery" in q["kinds"] and re.search("jst|molex", s["name"], re.I)]
        out.append(row(", ".join(q["parts"]), "unmeasured", f"nothing said joins it to {q['to']}: say {q['how']} (`wires`), or `joint` if its own contacts do"
                       + (f". Free on the board: {', '.join(fits)}" if fits else "")))
    alone = [*n["ask"], *(i for i in n["parts"] if i not in n["on"])]
    if len(alone) > 1:                                      # one part alone has nothing to be joined to
        out += [row(i, "unmeasured", "whether it takes current is not known: say its `kind`, or `joint` (\"none\" if it takes none)") for i in n["ask"]]
    none = no_lead(comps, n)
    if not out:
        out = [row("wires", "pass", none or (f"only {alone[0]} takes current, and what is soldered to it" if alone else "nothing here takes current"))]
    if r.p.get("partsList"):
        from .bom import read_bom
        f = r.p["partsList"]
        f = os.path.join(r.base, f) if isinstance(f, str) and r.base and not os.path.isabs(f) else f
        out += [_row(f"{q['name'][:60]}: connected", None, "unmeasured", "on the parts list, and neither it nor its leads are in the product", unit=None)
                for q in unplaced(read_bom(f), comps)]
    if none and all(q["verdict"] == "pass" for q in out):
        out[0].update(noLead=none)
    return out
