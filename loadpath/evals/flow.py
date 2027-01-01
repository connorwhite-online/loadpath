"""One run from a maker's outside and the maker's own parts list to a closed, wired, scored product, and where the steps do not join.

    python -m loadpath.evals.flow OUT [NAME ...] [--run] [--truth DIR] [--hand] [--again]

Every step is the command a person types (`loadpath product`, `loadpath enclosure`, the body score), in the order a person types them, on
what the step before wrote. No file is edited between steps. A question `loadpath product` stops at is answered from the maker's documents
(`evals/bom/answers.json`), else its own offer is taken by name; both are counted. Without `--run` the product is planned only (minutes);
with it the halves are designed and the body scored (an hour or more, up to 14 GB, one product at a time). `--hand` plans the same product from the
hand-written brief of `evals/interiors` beside it. `--again` reads what is already in OUT and runs only what is missing.

| step | done when |
|---|---|
| list | every line has a role or was asked about |
| parts | every part to place got a body |
| openings | every opening of the form was given to something, or said to be air |
| brief | nothing needed is missing and the brief is sound |
| boards | every board came from a file or a record that has its outline, holes and heat |
| wiring | everything that takes or gives current has a lead, a plug or a board it is soldered to |
| placement | `loadpath enclosure` placed every part, each with the room its worst sizes need |
| holding | every part, by its own arithmetic, stays put every way |
| closing | the halves go together and stay together |
| design | both halves were delivered (`--run`) |
| score | every gate of `evals.bodies` passes (`--run`) |

A step that is not done is written with what it `lacked`: one row for each thing a person would have to add or mend by hand, with the area it belongs
to. Those rows are the hand fixes. A run `reached` the last step before the first that is not done; later steps still run where they can, so one run
shows every join that breaks and not only the first. What a step cannot tell is a row too, never a pass.

The wiring row knows only what kinds of part take current (POWERED), until loadpath says it itself (issue 265). Products: PRODUCTS, those of evals/bom whose parts the
list can be held against. Never the held-out ones.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

PRODUCTS = ("neardap", "tinywatch", "omi", "multisensor")
STEPS = ("list", "parts", "openings", "brief", "boards", "wiring", "placement", "holding", "closing", "design", "score")
AREAS = ("parts list", "boards and wiring", "placement", "interiors", "surfaces")
# what takes or gives current, by the kind the list's reader gives a part; a board's own sockets and soldered parts come with it
POWERED = ("battery", "cell", "display", "speaker", "microphone", "motor", "camera", "sensor", "board", "pcb", "switch", "antenna", "pogo", "contact", "led")
OWN = {"case", "lid", "base", "body", "cover", "shell", "housing", "enclosure", "front", "back", "top", "bottom"}       # words of a printed line that is the housing itself
APART = {"mounts", "button", "buttons", "key", "keys", "pipe", "ring", "pad", "pads", "mount", "bracket", "speaker", "gasket", "veneer", "keypad", "diffuser"}
SEAM = ("halves", "seam", "the lip", "snap", "cover", "screws")


def _json(path):
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _call(args: list, log: str, minutes: float) -> dict:
    """One loadpath command as its own process, its two outputs kept beside it."""
    t = time.time()
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log + ".out", "w") as so, open(log + ".err", "w") as se:
        try:
            code = subprocess.run([sys.executable, "-m", *args], stdout=so, stderr=se, timeout=60 * minutes).returncode
        except subprocess.TimeoutExpired:
            code = None
    return {"command": "python -m " + " ".join(args), "exit": code, "seconds": round(time.time() - t, 1)}


def _why(call: dict, log: str) -> str:
    """Why a command left nothing behind: stopped from outside, which says nothing of the product, or its own last words."""
    if call["exit"] is None:
        return "not read: over its time limit"
    if call["exit"] < 0 or call["exit"] == 137:
        return f"not read: stopped by signal {-call['exit'] if call['exit'] < 0 else 9}" + (", as a box out of memory does" if call["exit"] in (-9, 137) else "")
    return _last(log)


def _last(log: str) -> str:
    """What a command that failed said last."""
    for f in (log + ".out", log + ".err"):
        if os.path.isfile(f):
            with open(f) as fh:
                s = fh.read().strip().splitlines()
            if s:
                return s[-1][:400]
    return "no output"


def lack(area: str, what: str) -> dict:
    """One thing a person would have to do by hand."""
    assert area in AREAS, area
    return {"area": area, "what": what}


def ask(c: dict, out: str) -> tuple[dict | None, dict]:
    """(product.json, how it went) of `loadpath product`, run again with each answer until it asks nothing it can be told."""
    g, knows = c["answer"]["given"], c["answer"]["said"]
    said, took, first, runs = {}, [], None, []
    while True:
        args = ["loadpath", "product", c["form"], c["list"], "--out", out, *[x for k in ("use", "material", "process") for x in (f"--{k}", g[k])],
                *[x for k, v in said.items() for x in ("--answer", f"{k}={v}")], *[x for k in took for x in ("--accept", k)]]
        runs.append(_call(args, os.path.join(out, "log", "product"), 30))
        rep = _json(os.path.join(out, "product.json"))
        if rep is None or runs[-1]["exit"] not in (0, 2):
            return None, {**runs[-1], "error": _last(os.path.join(out, "log", "product"))}
        first = first or rep["missing"]
        new = {m["id"]: knows[m["id"]] for m in rep["missing"] if m["id"] in knows and m["id"] not in said}
        more = [m["id"] for m in rep["missing"] if m["blocks"] and "offer" in m and m["id"] not in knows and m["id"] not in took]
        if not new and not more:
            return rep, {**runs[-1], "runs": len(runs), "seconds": round(sum(r["seconds"] for r in runs), 1), "asked": sum(m["blocks"] for m in first), "fromMaker": said, "offersTaken": took}
        said.update(new)
        took += more


def _housing(name: str) -> bool:
    """Whether a printed line is a half of the housing itself and not a button, a light pipe or a mount that goes with it."""
    w = set("".join(c if c.isalnum() else " " for c in name.lower()).split())
    return bool(w & OWN) and not w & APART


def read_list(rep: dict, asked: dict) -> dict:
    """Steps list, parts, openings and brief, from what `loadpath product` wrote."""
    lines, placed = rep["lines"], {p["id"]: p for p in rep["parts"]}
    s = {"list": {"handedOn": {"lines": len(lines), **{r: sum(x["role"] == r for x in lines) for r in sorted({x["role"] for x in lines})}}, "lacked": []}}
    # what the list says and the brief does not: neither the closing nor the wiring ever hears of it
    for x in lines:
        n = f"row {x['n']}, {x.get('quantity') or 1:g} x {x['name']}"
        if x["role"] == "fastener":
            if not (rep["sources"].get("split.screws") or {}).get("ref", "").startswith(f"row {x['n']}:"):
                s["list"]["lacked"].append(lack("parts list", f"{n}: a fastener on the list does not reach the brief"))
        elif x["role"] == "cable":
            s["list"]["lacked"].append(lack("parts list", f"{n}: a cable on the list does not reach the brief; nothing lays it"))
        elif x["role"] == "printed" and not _housing(x.get("says") or x["name"]):
            s["list"]["lacked"].append(lack("interiors", f"{n}: a printed part that is not a half of the housing; nothing designs it"))
    gone = [x for x in lines if x["role"] == "place" and not x["became"] and x.get("left") != "not placed" and not x.get("within")]      # "not placed": known to need no room
    s["parts"] = {"handedOn": {"parts": [{k: p.get(k) for k in ("id", "kind", "size")} for p in rep["parts"]]},
                  "lacked": [lack("parts list", f"{x['name']}: {x.get('left') or 'no body'}, so the product has none") for x in gone]}
    op = rep["openings"]
    taken = [k for k in asked.get("offersTaken", []) if k.endswith(".shows")]
    s["openings"] = {"handedOn": {"read": rep["form"]["openings"], "given": len({m["opening"] for m in op["matched"]}), "air": taken},
                     "lacked": [lack("parts list", f"{p['part']}'s {p['mouth']} shows nowhere: no opening of the form fits it") for p in op["proposed"] if p["use"] == "plug" and not p.get("cut")]}
    for m in op["matched"]:                                # a plug's force goes in only through a mouth somebody read
        if (placed.get(m["part"]) or {}).get("kind") in ("board", "dev-board", "pcb") and not next((q["connector"] for q in placed[m["part"]]["mouths"] if q["id"] == m["mouth"]), None):
            s["openings"].setdefault("plain", []).append(f"{m['opening']}: {m['part']}'s whole side, no port known there")
    s["brief"] = {"handedOn": {"brief": rep.get("brief"), "assumed": len(rep["assumed"]), "asked": asked.get("asked"), "fromMaker": len(asked.get("fromMaker", {})), "offersTaken": len(asked.get("offersTaken", []))},
                  "lacked": [lack("parts list", f"{m['id']}: {m['ask']}") for m in rep["missing"] if m["blocks"]] + [lack("parts list", f"{x.get('path', '')} {x.get('message', '')}") for x in rep.get("lint", [])]}
    return s


def _holes(path: str) -> int | None:
    """Screw holes in a board's own .kicad_pcb; None where the board came as something else, which nothing reads holes from."""
    if not path.endswith(".kicad_pcb") or not os.path.isfile(path):
        return None
    from ..kicad import load_board
    return sum(bool(h["screw"]) for h in load_board({"kicad": {"file": path}})["holes"])


def read_boards(rep: dict, brief: dict, base: str) -> dict:
    """Steps boards and wiring: what the brief has of each board and of each lead."""
    comp = {c["id"]: c for c in brief["components"]}
    s = {"boards": {"handedOn": {}, "lacked": []}, "wiring": {"handedOn": {"wires": len(brief.get("wires") or [])}, "lacked": []}}
    for p in rep["parts"]:
        if p["kind"] not in ("board", "dev-board", "pcb") or p.get("on"):
            continue
        c, src = comp[p["id"]], ((rep["sources"].get(f"components.{p['id']}.shape") or rep["sources"].get(f"components.{p['id']}.size") or {}))
        has = {"body": "its own" if "shape" in c and src.get("kind") not in ("given", "assumed") else "a plain box", "from": src.get("ref") or src.get("kind"), "ports": sum(m["connector"] is not None for m in p["mouths"]),
               "watts": c.get("watts"), "screwed": bool((c.get("mount") or {}) == "holes" or isinstance(c.get("mount"), dict) and c["mount"].get("type") == "holes" or c.get("kicad"))}
        holes = _holes(os.path.join(base, str(src.get("ref"))))
        if holes is not None:
            has["holes"] = holes
            if holes and not has["screwed"]:
                s["boards"]["lacked"].append(lack("boards and wiring", f"{p['id']}: its file has {holes} screw holes and the brief does not say so, so nothing is screwed there"))
        s["boards"]["handedOn"][p["id"]] = has
        bare = "shape" not in c or src.get("kind") in ("given", "assumed")      # known by its size: at most a socket the list names was put on it
        if bare:
            s["boards"]["lacked"].append(lack("boards and wiring", f"{p['id']}: a plain box: none of its parts, its holes or the sockets nobody named are on it"))
        if not has["ports"]:
            s["boards"]["lacked"].append(lack("boards and wiring", f"{p['id']}: no socket of it is known, so no plug pushes on it and its port is lined up by a whole side"))
        if c.get("watts") is None:
            s["boards"]["lacked"].append(lack("boards and wiring", f"{p['id']}: nothing says what heat it gives off, so no heat is checked"))
    joined = {e.get("component") if isinstance(e, dict) else str(e).split(".")[0] for w in brief.get("wires") or [] for e in (w.get("from"), w.get("to"))}
    power = [p for p in rep["parts"] if not p.get("on") and any(k in p["kind"] for k in POWERED)]
    if len(power) > 1:                                     # one board alone is joined to nothing
        for p in power:
            if p["id"] not in joined and p["kind"] not in ("board", "dev-board", "pcb"):
                s["wiring"]["lacked"].append(lack("boards and wiring", f"{p['id']} ({p['kind']}): no lead, plug or contact joins it to anything"))
    if len(power) == 1 and not s["wiring"]["lacked"] and power[0]["kind"] not in ("board", "dev-board", "pcb"):
        s["wiring"]["lacked"].append(lack("boards and wiring", f"{power[0]['id']} ({power[0]['kind']}): nothing in the product to join it to"))
    return s


def read_plan(enc: dict | None, call: dict, log: str) -> dict:
    """Steps placement, holding and closing, from enclosure.json."""
    if enc is None:
        return {"placement": {"handedOn": {}, "lacked": [lack("placement", _why(call, log))]}}
    pl, sp = enc["placement"], enc.get("split") or {}
    s = {"placement": {"handedOn": {"placed": list(pl["components"])}, "lacked": [lack("placement", f"{k} not placed: {v.get('reason')}") for k, v in pl["blocked"].items()]
                       + [lack("placement", f"{t['part']}: {t['room']} mm of room along {t['axis']} and {t['need']} needed, so some of the cases made will not take it") for t in pl.get("tooTight") or []]},
         "holding": {"handedOn": {}, "lacked": []}, "closing": {"handedOn": {"cut": sp.get("cut"), "snaps": {k: (sp.get("snaps") or {}).get(k) for k in ("count", "strain", "strainWorst", "allowable")}, "screws": len(sp.get("screws") or [])}, "lacked": []}}
    for w in (enc.get("holds") or {}).get("why") or []:
        if w.split(": ")[0] in pl["blocked"]:              # a part that is not in is the placement's row already
            continue
        seam = any(k in w.lower() for k in SEAM)
        s["closing" if seam else "holding"]["lacked"].append(lack("interiors", w))
    s["holding"]["warnings"] = enc.get("warnings") or []
    return s


def read_body(checks: dict | None, body: dict | None, call: dict, log: str) -> dict:
    """Steps design and score, from checks.json and the body score."""
    s = {"design": {"handedOn": {k: (v or {}).get("part") for k, v in ((checks or {}).get("parts") or {}).items()}, "lacked": []}}
    for k, v in ((checks or {}).get("parts") or {}).items():
        if (v or {}).get("error") or not (v or {}).get("part"):
            s["design"]["lacked"].append(lack("interiors", f"the {k} was not delivered: {(v or {}).get('error') or 'no part'}"))
    if not (checks or {}).get("parts"):
        s["design"]["lacked"].append(lack("interiors", _why(call, log)))
    if body is None:
        return s
    where = {"ragged": "surfaces", "joints": "surfaces", "surface": "surfaces", "drawn": "surfaces", "inside": "interiors", "strength": "interiors", "wiring": "boards and wiring"}
    s["score"] = {"handedOn": {"gates": {k: g["verdict"] for k, g in body["gates"].items()}, "first": body.get("first")}, "lacked": []}
    for k, g in body["gates"].items():
        for w in (*g["fails"], *(f"unmeasured: {u}" for u in g["unmeasured"])):
            s["score"]["lacked"].append(lack(where[k], f"{k}: {w}"))
    if not body["gates"]:
        s["score"]["lacked"].append(lack("interiors", body.get("why") or "nothing to score"))
    return s


def reached(steps: dict) -> str | None:
    """The last step done with nothing lacking, before the first that is not."""
    at = None
    for k in STEPS:
        if k not in steps or steps[k]["lacked"]:
            break
        at = k
    return at


def furthest(steps: dict) -> str | None:
    """The last step that left the next one something to work on."""
    return next((k for k in reversed(STEPS) if k in steps and steps[k]["handedOn"]), None)


def flow(name: str, out: str, run: bool = False, truth: str | None = None, hand: bool = False, again: bool = False, minutes: float = 240.0) -> dict:
    """One product through every step. Writes OUT/name/flow.json."""
    from . import bom
    out = os.path.join(os.path.abspath(out), name)
    c = bom.case(name, out, truth and os.path.join(os.path.abspath(truth), name))
    made, enc = os.path.join(out, "product"), os.path.join(out, "product", "enclosure")
    rep, asked = ask(c, made)
    row = {"format": "loadpath.flow/1", "product": name, "run": run, "commands": [asked.pop("command")], "asked": asked, "steps": {}}
    if rep is None:
        row["steps"]["list"] = {"handedOn": {}, "lacked": [lack("parts list", asked["error"])]}
        return _keep(row, out)
    row["steps"].update(read_list(rep, asked))
    brief = _json(os.path.join(made, "product.brief.json"))
    if brief is None or not rep["ready"]:
        return _keep(row, out)
    row["steps"].update(read_boards(rep, brief, os.path.dirname(c["list"])))
    log, ends = os.path.join(made, "log", "enclosure"), os.path.join(enc, "checks.json" if run else "enclosure.json")
    old = _json(os.path.join(out, "flow.json")) or {}
    if again and os.path.isfile(ends):                     # OUT holds this run already
        call = next((q for q in (old.get("calls") or [])), {"command": "", "exit": 0, "seconds": None})
    else:
        call = _call(["loadpath", "enclosure", os.path.join(made, "product.brief.json"), "--out", enc, *(["--run"] if run else [])], log, minutes)
    row["calls"] = [call]
    row["commands"].append(call["command"])
    row["steps"].update(read_plan(_json(os.path.join(enc, "enclosure.json")), call, log))
    if run:
        from . import bodies
        checks, body = _json(os.path.join(enc, "checks.json")), None
        if checks:
            body = bodies.score(enc)
            row["commands"].append(f"python -m loadpath.evals.bodies {enc}")
            row["body"] = bodies.table([body])
        row["steps"].update(read_body(checks, body, call, log))
    if hand:
        p = bom.plan(os.path.join(c["truth"], name + ".brief.json"), os.path.join(out, "hand"))
        row["hand"] = {k: p.get(k) for k in ("ok", "why", "placed", "blocked", "holds", "seconds")}
    return _keep(row, out)


def _keep(row: dict, out: str) -> dict:
    row["reached"], row["furthest"] = reached(row["steps"]), furthest(row["steps"])
    row["handFixes"] = sum(len(s["lacked"]) for s in row["steps"].values())
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "flow.json"), "w") as fh:
        json.dump(row, fh, indent=1, default=float)
    return row


def table(rows: list) -> str:
    """Every product a row, then each thing it lacked by the step that did not hand it on."""
    last = [k for k in STEPS if any(k in r["steps"] for r in rows)]
    cell = lambda r, k: "-" if k not in r["steps"] else "ok" if not r["steps"][k]["lacked"] else str(len(r["steps"][k]["lacked"]))          # noqa: E731
    done = sum(r["reached"] == STEPS[-1] for r in rows)
    out = [f"{done} of {len(rows)} products finished in one run. A number is how many things a step did not hand on: the hand fixes.", "",
           "| product | reached | questions: maker's documents / offers taken | " + " | ".join(last) + " | hand fixes | s |", "|" + " --- |" * (len(last) + 5)]
    for r in rows:
        a = r.get("asked") or {}
        out.append(f"| {r['product']} | {r['reached'] or 'nothing'} | {len(a.get('fromMaker', {}))} / {len(a.get('offersTaken', []))} | " + " | ".join(cell(r, k) for k in last)
                   + f" | {r['handFixes']} | {sum(q['seconds'] or 0 for q in (a if 'seconds' in a else {'seconds': 0}, *r.get('calls', []))):.0f} |")
    for r in rows:
        out += ["", f"{r['product']}:"] + [f"- {k}, {x['area']}: {x['what']}" for k in STEPS for x in (r["steps"].get(k) or {"lacked": []})["lacked"]]
        if r.get("hand"):
            h = r["hand"]
            out.append(f"- beside it, the hand-written brief: {len(h['placed'] or [])} placed, {len(h['blocked'] or {})} not; holds: {json.dumps(h['holds'])[:300]}" if h["ok"] else f"- beside it, the hand-written brief: {h['why']}")
        if r.get("body"):
            out += ["", r["body"]]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loadpath.evals.flow", description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("names", nargs="*", help=", ".join(PRODUCTS))
    ap.add_argument("--run", action="store_true", help="design each product and score its body: an hour or more each, up to 14 GB")
    ap.add_argument("--truth", help="folder of folders `loadpath.evals.interiors` wrote (default: fetch and write them, minutes)")
    ap.add_argument("--hand", action="store_true", help="plan each product's hand-written brief beside it")
    ap.add_argument("--again", action="store_true", help="read what OUT holds already, run only what is missing")
    ap.add_argument("--minutes", type=float, default=240.0, help="how long one `loadpath enclosure` may take")
    a = ap.parse_args(argv)
    rows = []
    for n in a.names or PRODUCTS:
        if n not in PRODUCTS:
            ap.error(f"{n}: one of {', '.join(PRODUCTS)}")
        try:
            rows.append(flow(n, a.out, a.run, a.truth, a.hand, a.again, a.minutes))
        except Exception as exc:  # noqa: BLE001 - one product's failure is its row, not the end of the table
            import traceback
            traceback.print_exc()
            rows.append(_keep({"product": n, "steps": {"list": {"handedOn": {}, "lacked": [lack("parts list", f"{type(exc).__name__}: {exc}")]}}}, os.path.join(a.out, n)))
        print(f"{n}: reached {rows[-1]['reached']}, {rows[-1]['handFixes']} hand fixes", file=sys.stderr, flush=True)
    print(table(rows))
    return 0 if all(r["reached"] == STEPS[-1] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
