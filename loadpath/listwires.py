"""The leads of a product that starts from a parts list, written into its brief as `wires` and `joint` (docs/WIRES.md, "Every connection said").

    wires = lay(say, comp, ends, parts, rows)      # comp: {id: its component}, given `ports` and `joint` where they are known

What joins what comes from three places, in this order:

1. the board's own sockets and wire holes (`ends`, sockets.py): each says what goes there, where it is on the board and how many contacts it has;
2. what a display brings: a flat cable of its own, which plugs in with no cable of the product's, so it is its `joint`;
3. what wiringneeds.py finds joined to nothing after that. A cell, a motor and a speaker each have two leads, so theirs is a pair to the board.

A cable line of the list ("SEN66 cable", "battery lead 60 mm") is the lead of the part it names, and gives its gauge and length where it says them; so does
the part's own line ("32AWG, leads 6 mm"). A gauge nobody gives is the thickest the plug's contacts or the board's holes take, which is the most room it can ask
for, else AWG 28 as interiorstandard.py takes it; both are listed as assumed. Where a lead leaves its part, how it is joined and how long it is are never
made up: what is not known is one question for each lead, `PART.lead`, that stops nothing, and the finished product's `wiring` stays undecided until it is said.
A part with no board in the product to go to is left to that measure."""
from __future__ import annotations

import re

import numpy as np

from .partrecord import Figure
from .plugroom import SOURCES
from .wiringneeds import AWG, _family, kind_of, needs

__all__ = ["lay"]

PAIR = ("battery", "motor", "speaker")                                         # two leads each
FLAT = ("display", "camera")
SPARE = 28                                                                     # AWG, interiorstandard._wires
GAUGE = re.compile(r"(?i)(?<![\d.])(\d\d)\s*-?\s*(?:awg|ga\b|gauge)|awg\s*-?\s*(\d\d)")
LONG = re.compile(r"(?i)(?:\b(?:wires?|leads?|cable|pigtail)\b[\s:,a-z]{0,12}?|线长\s*)(\d+(?:\.\d+)?)\s*mm|(\d+(?:\.\d+)?)\s*mm\s+(?:long\s+)?(?:wires?|leads?|cable|pigtail)\b")
SIDE = re.compile(r"([+-][xyz])(?:\s*@\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?))?")
PLUG = re.compile(r"(?i)\b(?:jst-?[a-z]+|ffc|fpc|u\.fl|qwiic|[a-z]+[a-z\d.]*)(?:-\d+(?:x[\d.]+)?)")

COMMON = set("the and for with one all set kit pcb board module cable cables wire wires lead leads front back top bottom side small long held case lid cover inside".split())


def _gauge(text):
    m = GAUGE.search(str(text))
    return int(m[1] or m[2]) if m else None


def _long(text):
    m = LONG.search(str(text))
    return float(m[1] or m[2]) if m else None


def _words(s):
    return {w for w in re.findall(r"[a-z\d]+", str(s).lower()) if len(w) > 2}


def _told(v, id):
    """{"length", "joint", "plug", "at": (side, place or None)} out of "40, plug jst-gh-6, -x@0,3.2"."""
    text, out = str(v), {}
    if m := SIDE.search(text):
        out["at"], text = (m[1], None if m[2] is None else (float(m[2]), float(m[3]))), text[:m.start()] + text[m.end():]
    if m := PLUG.search(text):
        out.update(joint="plug", plug=m[0].lower())
        text = text[:m.start()] + text[m.end():]
    if m := re.search(r"(?i)\b(solder|crimp|spring|plug)", text):
        out["joint"] = out.get("joint") or m[1].lower()
    if m := re.search(r"\d+(?:\.\d+)?", text):
        out["length"] = float(m[0])
    if not out:
        raise ValueError(f"{id}: a length in mm, solder or a plug's name, and the side it leaves by, as 40, jst-ph-2, -x@0,3.2; got {v!r}")
    return out


def _port(p, side, place):
    """Where a lead leaves part `p`, in its own frame: a side, and the place on it or its middle."""
    b = np.asarray(p.solid.bounds, float) if hasattr(p.solid, "bounds") else None
    if b is None or b.shape != (2, 3):
        if p.solid is not None:
            from .product import _mesh
            b = np.asarray(_mesh(p.solid).bounds)
        else:
            b = 0.5 * np.outer([-1, 1], p.value("size"))
    k, at = "xyz".index(side[1]), b.mean(axis=0)
    if place is not None:
        at[[i for i in range(3) if i != k]] = place
    at[k] = b[int(side[0] == "+"), k]
    return np.round(at, 3).tolist()


def _cable_line(pid, p, rows, used):
    """The list's cable line that names this part: a whole word of the part's name that no other word of cables is."""
    mine = _words(p.name) - COMMON
    hit = [r for r in rows if r["role"] == "cable" and r["n"] not in used and mine & _words(f"{r['name']} {r.get('says')}")]
    return hit[0] if len(hit) == 1 else None


def lay(say, comp, ends, parts, rows) -> list:
    """The brief's `wires`. say: product._Say."""
    by, out, used = {p.id: p for p in parts}, [], set()
    text = lambda pid: next((f"{r['name']} {r.get('says')}" for r in rows if pid in r["became"]), by[pid].name)                      # noqa: E731
    todo = [(e["to"], e["board"], e) for e in ends if e.get("to", "none") in comp and e["to"] in by and e["board"] in comp and e["how"] != "stands"]
    given = {p for p, _, _ in todo}
    for q in needs(list(comp.values()), [{"from": {"component": a}, "to": {"component": b}} for a, b, _ in todo])["missing"]:
        if q["to"] in by and kind_of(comp[q["to"]]) == "board":
            todo += [(i, q["to"], None) for i, k in zip(q["parts"], q["kinds"]) if i in by and i not in given and k in (*PAIR, *FLAT)]
    for pid, board, e in todo:
        p, kind, where = by[pid], kind_of(comp[pid]), f"{by[board].name}'s {e['ref']}" if e else by[board].name
        name, ways = str((e or {}).get("footprint") or (e or {}).get("ref") or ""), (e or {}).get("contacts")
        fam = _family(name) or ("ffc" if re.search(r"(?i)zif|503480", name) else None)
        id, what = f"{pid}.lead", f"{p.name}: its lead to {where}"
        why = (e["from"] if e else f"nothing else joins it to {by[board].name}")
        if kind in FLAT:                                     # its own flat cable
            j = {"by": "plug", "to": board, "source": f"its own flat cable; {why}"}
            got, v = say.ask(id, what, f"{why}; how long its own flat cable is decides how far off it may lie", f"How long is the flat cable of {pid}, mm?", False)
            if got:
                j["lead"] = _told(v, id).get("length")
            comp[pid]["joint"] = {k: q for k, q in j.items() if q is not None}
            say.put(f"components.{pid}.joint", Figure(None, "given" if got else "code", j["source"]), what)
            continue
        line = _cable_line(pid, p, rows, used)
        said, src = f"{line['name']} {line.get('says')}" if line else text(pid), {}
        n = ways or (2 if kind in PAIR else None)
        a = {"component": pid, **({"joint": "solder"} if kind in PAIR and not line else {})}
        b = {"component": board}
        if e:
            plug = f"{fam}-{ways}" if fam and ways else fam
            b.update({"joint": "solder"} if e["how"] == "wires" else {"joint": "plug", **({"plug": plug} if plug else {})})
            src["to"] = why
        awg, most = _gauge(said), _gauge(e.get("text", "")) if e else None
        if awg:
            src["cable"] = f"row {line['n']} of the list" if line else "its line of the list"
        elif most:
            awg, src["cable"] = most, f"assumed: the thickest its holes take, {e['ref']} on the list"
        elif fam in AWG:
            awg, src["cable"] = AWG[fam][0], f"assumed: the thickest its plug's contacts take ({SOURCES[fam]['from'] if fam in SOURCES else 'wiringneeds.py'})"
        else:
            awg, src["cable"] = SPARE, f"assumed: AWG {SPARE}, as loadpath takes a lead nobody gives"
        if n is None:                                        # a lead of unknown many wires has no thickness
            say.ask(id, what, f"{why}, and nothing says how many wires it has", f"What joins {pid} to {board}? A row of the list for the cable, with its wires and gauge, says it", False)
            continue
        w = {"id": f"{pid}-lead", "cable": {"type": "bundle", "wires": n, "awg": awg, "insulation": "pvc"}, "sources": src}
        if length := _long(said):
            w["length"], src["length"] = length, f"row {line['n']} of the list" if line else "its line of the list"
        open_ = ([] if length else ["how long it is"]) + [f"how it is joined to {i}" for i, q in ((pid, a), (board, b)) if "joint" not in q] + [f"where it leaves {pid}"]
        offer = next((i for i, q in ((pid, a), (board, b)) if "joint" not in q), None)
        got, v = say.ask(id, what, f"{why}; not said: {', '.join(open_)}", f"How long is the lead of {pid} to {board}, mm" + (f", how is it joined to {offer} (solder, or its plug, as jst-ph-2)" if offer else "")
                         + f", and which side of {pid} does it leave by? As 40, {'solder, ' if offer else ''}-x@0,3.2; any of them helps", False)
        if got:
            t = _told(v, id)
            if "length" in t:
                w["length"], src["length"] = t["length"], "the person said"
            if "joint" in t and offer:
                q = a if offer == pid else b
                q.update({k: t[k] for k in ("joint", "plug") if k in t})
            if "at" in t:
                side, place = t["at"]
                comp[pid].setdefault("ports", []).append({"id": "lead", "at": _port(p, side, place), "direction": side, **{k: a[k] for k in ("joint", "plug") if k in a}})
                a = f"{pid}.lead"
                src["from.at"] = "the person said" if place is not None else "assumed: the middle of the side the person named"
        if e and e.get("at") is not None and e.get("direction") is not None:
            ports = comp[board].setdefault("ports", [])
            port = next((q for q in ports if q["id"] == e["ref"]), None)       # the board's file may have given it already (#278)
            if port is None:
                ports.append(port := {"id": e["ref"], "at": [round(float(x), 3) for x in e["at"]], "direction": e["direction"]})
            port.update({k: b[k] for k in ("joint", "plug") if k in b})
            b, src["to.at"] = f"{board}.{e['ref']}", "the board's own file"
        w.update({"from": a, "to": b})
        out.append(w)
        if line:
            used.add(line["n"])
            line["wire"] = w["id"]
        say.put(f"wires.{w['id']}", Figure(f"{n} x AWG {awg}", "assumed" if src["cable"].startswith("assumed") else "given", f"{why}; its thickness: {src['cable']}"), what)
    return out
