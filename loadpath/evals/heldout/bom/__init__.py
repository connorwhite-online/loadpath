"""Parts lists nobody tuned on: `loadpath product` on five published products it has never met. `python -m loadpath.evals.heldout.bom OUT [NAME ...] [--plan]`.

**Do not read `answers.json`, `products.py` or `RESULTS.md` if you work on the library.** They say what each line and opening is, and where each run went wrong. The
README of this folder's parent has the scores and the kinds of failure with counts; that is what the library's authors get. See its rules: nothing here is tuned on,
no case is edited to pass, a new case is added beside the old ones and its first run is recorded before anything is changed for it.

Scored by `loadpath.evals.bom.score`, the same columns as its five products, twice:

| run | what `make_brief` gets |
|---|---|
| alone | the form and the list, nothing answered |
| answered | each question that stops it answered from the key's `facts`, by rule (`reply`), never by hand: what the maker's documents say, else its offer, as in loadpath/evals/bom |

The answer key was written before anything of loadpath read these lists; what was changed in this folder since the first run is in RESULTS.md. No file of a maker's is in this repo; `sources.json` pins each by address, commit and sha256.
"""
from __future__ import annotations

import json
import os
import re
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRODUCTS = ("watch", "keys", "token", "puck", "puck-b", "pad")


def key(name: str) -> dict:
    with open(os.path.join(HERE, "answers.json"), encoding="utf-8") as fh:
        return json.load(fh)[name]


def write(name: str, out: str) -> str:
    """The product's form, the maker's openings and parts, and the list, into out/NAME (a `truth` folder as loadpath.evals.bom reads it)."""
    from . import products
    meshes, openings, text = products.BUILD[name]()
    d = os.path.join(os.path.abspath(out), name)
    os.makedirs(d, exist_ok=True)
    for k, m in meshes.items():
        m.export(os.path.join(d, k + ".stl"))
    with open(os.path.join(d, name + ".brief.json"), "w") as fh:                  # what the scorer reads of a hand-written brief: the openings
        json.dump({"openings": [{**o, "shape": o["id"] + ".stl"} for o in openings]}, fh, indent=1)
    with open(os.path.join(d, key(name)["list"]), "w", encoding="utf-8") as fh:
        fh.write(text)
    return d


def case(name: str, out: str, truth: str) -> dict:
    """As loadpath.evals.bom.case: the form, the list and the files the list names, in `out`."""
    from . import products
    a = key(name)
    os.makedirs(out, exist_ok=True)
    form, lst = os.path.join(out, name + ".stl"), os.path.join(out, a["list"])
    shutil.copy(os.path.join(truth, "exterior.stl"), form)
    shutil.copy(os.path.join(truth, a["list"]), lst)
    for f, sid in a["files"].items():
        shutil.copy(products.path(sid), os.path.join(out, f))
    return {"name": name, "form": form, "list": lst, "truth": truth, "answer": a}


def _line(c: dict, name: str, among) -> str | None:
    """The key's word for the list row a part's name comes from: the row that has all the name's words, then the word that is in the row."""
    from ...bom import _is, _rows, _words
    row = next((t for t in _rows(c["list"]) if _words(name) and _words(name) <= _words(t)), "")
    return next((w for w in among if _is({"has": w}, row)), None)


def reply(m: dict, c: dict, report: dict) -> str | None:
    """What a person with the maker's documents says to question `m`, or None: take the offer. By rule, from the key alone."""
    import trimesh
    a, what = c["answer"], m["what"]
    row = {p["id"]: p["name"] for p in report["parts"]}
    of_line = {i: r["name"] for r in report["lines"] for i in r["became"]}
    part, _, last = m["id"].rpartition(".")
    head = part.split(".")[0]
    if last in ("size", "mass"):
        f = a["facts"].get(_line(c, row.get(head) or what.rsplit(":", 1)[0], a["facts"]) or "", {})
        if last == "size" and "size" in f:
            return f["size"] + (f", {f['mass']} g" if "mass" in f else "")
        return f.get(last)
    with open(os.path.join(c["truth"], c["name"] + ".brief.json")) as fh:
        mouths = {o["id"]: (o["inward"], trimesh.load(os.path.join(c["truth"], o["shape"]), force="mesh").bounds) for o in json.load(fh)["openings"]}
    face = lambda inward: {"+": "-", "-": "+"}[inward[0]] + inward[1]
    if last == "shows":
        q = re.search(r"([\d.]+) x ([\d.]+) mm on ([+-][xyz]) at ([-\d.]+), ([-\d.]+), ([-\d.]+)", what)
        if not q:
            return None
        flat = [i for i in range(3) if i != "xyz".index(q[3][1])]
        half, p = 0.5 * np.array([float(q[1]), float(q[2])]) + 0.5, np.array([float(v) for v in q.groups()[3:]])[flat]
        here = {tuple(a["side"][i]) for i, (inward, b) in mouths.items() if i in a["side"] and face(inward) == q[3] and np.all(np.abs(b.mean(axis=0)[flat] - p) < half)}
        if len(here) != 1:                                      # nothing of the key's, or a group of holes that different parts show in: no one answer is true
            return None
        w, side = here.pop()
        got = next((x for x in row if _line(c, of_line.get(x, row[x]), [w])), None)
        return got and f"{got}:{side}"
    if last == "opening":                                      # a connector the form has no hole for where it came to lie
        w = _line(c, of_line.get(head, row.get(head, "")), a["facts"])
        ports, mouth = a["facts"].get(w or "", {}).get("mouths", {}), part.split(".")[1]
        i = ports.get(mouth) or next((i for word, i in ports.items() if word in mouth.lower() or word in what.lower().rpartition("opening for its")[2]), None)
        if i:
            inward, b = mouths[i]
            u = b.mean(axis=0)[[k for k in range(3) if k != "xyz".index(inward[1])]]
            return f"{face(inward)}@{u[0]:.3f},{u[1]:.3f}"
        return "none"
    return None


def run(name: str, out: str, truth: str | None = None, planned: bool = False) -> dict:
    """One product: {alone, answered}, each `evals.bom.score`'s row with minutes and the answers given."""
    import time

    from ....product import make_brief
    from ...bom import places, plan, score
    out = os.path.join(os.path.abspath(out), name)
    c = case(name, out, os.path.join(os.path.abspath(truth), name) if truth else write(name, os.path.join(out, "maker")))
    given, t = c["answer"]["given"], time.time()
    c["out"] = os.path.join(out, "alone")
    brief, first = make_brief(c["form"], c["list"], c["out"], base_dir=out, name=name, **given)
    alone = {**score(c, brief, first), "seconds": round(time.time() - t)}
    asked, accept, said, t = first, set(), {}, time.time()
    for _ in range(12):                                        # an answer can raise the next question
        new = {}
        for m in asked["missing"]:
            if m["id"] not in said and m["id"] not in accept and (r := reply(m, c, asked)) is not None:
                new[m["id"]] = r
        more = {m["id"] for m in asked["missing"] if m["blocks"] and "offer" in m and m["id"] not in new and m["id"] not in said} - accept
        if not new and not more:
            break
        said.update(new)
        accept |= more if not new else set()                   # an offer is taken only when nothing more can be said: a part a size brings in may be what shows there
        c["out"] = os.path.join(out, "answered")
        brief, asked = make_brief(c["form"], c["list"], c["out"], base_dir=out, name=name, answers=said, accept=sorted(accept), **given)
    s = {**score(c, brief, asked), "said": said, "accepted": sorted(accept), "seconds": round(time.time() - t), "questions": alone["questions"], "stillOpen": [m["id"] for m in asked["missing"] if m["blocks"]]}
    if planned and s["lint"]:
        s["plan"] = plan(os.path.join(c["out"], "product.brief.json"), os.path.join(out, "plan"))
        s["plan"]["offPlaceMm"] = places(c, s["stands"], s["plan"])
    return {"alone": alone, "answered": s}
