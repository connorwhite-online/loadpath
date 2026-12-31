"""A form and the maker's own plain parts list, against what the maker built: `python -m loadpath.evals.bom OUT [NAME ...]`.

Five published products (`loadpath.evals.interiors` has their housings and parts). What goes in is the form, which is the outside alone,
and the list a person would have: `lists/`, the maker's own published file or the table in their own documents, never our
hand-written brief. `answers.json` says for each where the list is from, what each line is (read by hand, 2026-12-31) and which opening which line shows in.
What comes out of `loadpath.product` is scored, and nothing in this folder reaches it.

| column | what is counted |
|---|---|
| lines | lines whose role is right; a line that is missing from the report counts as wrong |
| parts | lines that are a part inside the product and got a body |
| size error | mm, per axis, smallest to largest extent, of each such part against the maker's CAD (its own frame is the maker's business) |
| mouths | the maker's openings a part shows in, matched to the right line |
| questions | what stops the run until it is answered, and how many more would only help |
| assumed | figures nobody published, and `unsaid`: figures in the brief that the report gives no source for, or calls assumed and does not list |
| lint, plan | whether the brief, with every offer accepted by name, is sound, and whether `loadpath enclosure` plans it (`plan`: placed, held, warnings) |

Not in it: whether the finished part is any good (`--run`), and how a person words a list by hand.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRODUCTS = ("tinywatch", "multisensor", "omi", "ubo", "neardap")


def answers() -> dict:
    with open(os.path.join(HERE, "answers.json"), encoding="utf-8") as fh:
        return json.load(fh)


def case(name: str, out: str, truth: str | None = None) -> dict:
    """The product's form, list and the files the list names, copied to `out`; what the maker built stays in `truth` (a folder
    `loadpath.evals.interiors` wrote; made here when not given)."""
    from ..truth import fetch
    a = answers()[name]
    os.makedirs(out, exist_ok=True)
    if truth is None:
        from ..interiors import write
        truth = os.path.dirname(write(name, os.path.join(out, "maker")))
    form, bom = os.path.join(out, name + ".stl"), os.path.join(out, a["list"])
    shutil.copy(os.path.join(truth, "exterior.stl"), form)
    shutil.copy(os.path.join(HERE, "lists", a["list"]), bom)
    pinned = {s["id"]: s for s in fetch.load_manifest()["sources"]}
    for f, src in a.get("files", {}).items():
        shutil.copy(fetch.fetch(pinned[src] if isinstance(src, str) else src)[0], os.path.join(out, f))
    return {"name": name, "form": form, "list": bom, "truth": truth, "answer": a}


def extents(truth: str, ids: list) -> list:
    """The smallest to largest extent of the maker's parts `ids` together, as the hand-written brief has them."""
    import trimesh
    b = np.array([trimesh.load(os.path.join(truth, i + ".stl"), force="mesh").bounds for i in ids])
    return np.sort(b[:, 1].max(axis=0) - b[:, 0].min(axis=0)).tolist()


def _is(row, line) -> bool:
    return row["has"].lower() in line.lower()


def score(c: dict, brief: dict | None, report: dict) -> dict:
    """The table's row for one product. `report` is product.make_brief's; `c` is `case`'s."""
    import trimesh
    a, by = c["answer"], {p["id"]: p for p in report["parts"]}
    roles, seen, wrong = a["lines"], set(), []
    parts, sizes = [], {}
    listed = _rows(c["list"])
    text = {i: t for i, t in enumerate(listed)}
    got = {}
    for r in report["lines"]:                                  # the report's line to the list's own row, by its words
        i = next((i for i, t in text.items() if i not in seen and (r["name"] or "").strip() and _words(r["name"]) <= _words(t)), None)
        if i is not None:
            seen.add(i)
            got[i] = r
    right = 0
    for i, t in text.items():
        want = next((w for w in roles if _is(w, t)), {"role": a["rest"]})
        r = got.get(i)
        role = [want["role"]] if isinstance(want["role"], str) else want["role"]
        ok = r is not None and r["role"] in role
        right += ok
        if not ok:
            wrong.append({"line": t[:80], "role": r and r["role"], "want": role})
        if want["role"] == "place" or want.get("is"):
            have = [by[k] for k in (r or {}).get("became", []) if k in by]
            have += [p for p in report["parts"] if p.get("on") in {h["id"] for h in have}]
            parts.append({"line": t[:60], "found": bool(have)})
            if have and have[0].get("size") and (want.get("is") or want.get("size")):
                w = np.sort(want["size"]) if want.get("size") else np.asarray(extents(c["truth"], want["is"][:1] if want.get("each") else want["is"]))
                sizes[have[0]["id"]] = {"offMm": np.round(np.sort(have[0]["size"]) - w, 2).tolist(), "maker": np.round(w, 2).tolist()}
            got[i] = {**(r or {}), "ids": [h["id"] for h in have]}
    # the maker's openings, each a solid through the wall: the one of ours that sits in it
    mouths = {}
    ours = {}
    if brief:
        for o in brief["openings"]:
            m = trimesh.load(os.path.join(c["out"], o["shape"]), force="mesh")
            ours[o["id"]] = (o["inward"], m.bounds)
    with open(os.path.join(c["truth"], c["name"] + ".brief.json")) as fh:
        hand = json.load(fh)
    root = {k["id"]: k.get("installedOn", k["id"]) for k in (brief or {}).get("components", [])}
    for o in hand["openings"]:
        if o["id"] not in a["openings"]:
            continue
        b = trimesh.load(os.path.join(c["truth"], o["shape"]), force="mesh").bounds
        k = "xyz".index(o["inward"][1])
        flat = [q for q in range(3) if q != k]
        same = [i for i, (inw, q) in ours.items() if inw == o["inward"] and np.abs(q.mean(axis=0) - b.mean(axis=0))[flat].max() < 1.0]
        ids = {x for i, t in text.items() if any(_is({"has": h}, t) for h in a["openings"][o["id"]]) for x in got.get(i, {}).get("ids", [])}
        who = {k_["id"] for k_ in (brief or {}).get("components", []) if set(same) & {(k_.get("alignTo") or {}).get("opening"), *k_.get("through", [])}}
        mouths[o["id"]] = {"read": bool(same), "right": bool(who & ids or {root[w] for w in who} & ids)}
    off = [abs(v) for s in sizes.values() for v in s["offMm"]]
    return {"lines": [right, len(listed)], "parts": [sum(p["found"] for p in parts), len(parts)], "sizes": sizes, "worstMm": round(max(off), 2) if off else None,
            "mouths": [sum(m["right"] for m in mouths.values()), len(mouths)], "openingsRead": [sum(m["read"] for m in mouths.values()), len(mouths)],
            "questions": [sum(m["blocks"] for m in report["missing"]), sum(not m["blocks"] for m in report["missing"])],
            "assumed": len(report["assumed"]), "unsaid": unsaid(brief, report), "wrong": wrong, "notFound": [p["line"] for p in parts if not p["found"]],
            "mouth": mouths, "lint": bool(brief) and report["ready"]}


def unsaid(brief: dict | None, report: dict) -> list:
    """Every value in the brief that the report gives no source for, or calls assumed without listing it. Read off the brief, not off what product.py thinks it wrote."""
    if not brief:
        return []
    src, listed = report["sources"], {a["id"] for a in report["assumed"]}
    want = [k for k in brief if k not in ("name", "description", "components", "openings", "loads", "goal")]
    want += [f"goal.{k}" for k in brief.get("goal", {})] + ["loads.use." + k for k in (brief.get("loads", {}).get("use") or {})]
    plugs = brief.get("loads", {}).get("connector") or []
    want += [f"loads.connector.{p['component']}" for p in (plugs if isinstance(plugs, list) else [plugs])]
    want += [f"loads.{k}" for k in brief.get("loads", {}) if k not in ("use", "connector")]
    want += [f"openings.{o['id']}" for o in brief["openings"]]
    want += [f"components.{c['id']}.{k}" for c in brief["components"] for k in c if k not in ("id", "place", "kind")]
    return [w for w in want if w not in src or src[w]["kind"] == "assumed" and w not in listed]


def _words(t) -> set:
    return set("".join(ch.lower() if ch.isalnum() else " " for ch in str(t)).split())


def _rows(path: str) -> list:
    """The list's own rows as text, read here on its own: the count a reader is held to."""
    import csv
    with open(path, encoding="utf-8-sig", newline="") as fh:
        if path.endswith(".md"):
            rows = [ln.strip().strip("|").replace("|", " ") for ln in fh if ln.startswith("|") and set(ln.strip()) - set("|-: ")]
        else:
            rows = [" ".join(r) for r in csv.reader(fh)]
    return [" ".join(r.split()) for r in rows[1:]]


def run(name: str, out: str, truth: str | None = None) -> dict:
    """One product: the brief as it comes, then again with every offer accepted by name. The score is of the second; the questions are the first's."""
    from ...product import make_brief
    out = os.path.join(os.path.abspath(out), name)
    c = case(name, out, truth and os.path.join(os.path.abspath(truth), name))
    given = c["answer"]["given"]
    c["out"] = os.path.join(out, "first")
    brief, first = make_brief(c["form"], c["list"], c["out"], base_dir=out, name=name, **given)
    asked, accept = first, set()
    while True:                                                # what is accepted can raise the next question
        more = {m["id"] for m in asked["missing"] if "offer" in m} - accept
        if not more:
            break
        accept |= more
        c["out"] = os.path.join(out, "accepted")
        brief, asked = make_brief(c["form"], c["list"], c["out"], base_dir=out, name=name, accept=sorted(accept), **given)
    s = score(c, brief, asked)
    s["questions"] = [sum(m["blocks"] for m in first["missing"]), sum(not m["blocks"] for m in first["missing"])]
    s["brief"] = os.path.join(c["out"], "product.brief.json") if brief else None
    s["stillOpen"] = [m["id"] for m in asked["missing"] if m["blocks"]]
    return s


def table(rows: dict) -> str:
    """The score of every product as a Markdown table."""
    out = ["| product | lines | parts | worst size error, mm | mouths | questions (stop / help) | assumed | unsaid | sound brief |", "|---|---|---|---|---|---|---|---|---|"]
    of = lambda v: f"{v[0]} of {v[1]}"
    for n, s in rows.items():
        if "error" in s:
            out.append(f"| {n} | error: {s['error']} | | | | | | | |")
            continue
        out.append(f"| {n} | {of(s['lines'])} | {of(s['parts'])} | {'-' if s['worstMm'] is None else s['worstMm']} | {of(s['mouths'])} | "
                   f"{s['questions'][0]} / {s['questions'][1]} | {s['assumed']} | {len(s['unsaid'])} | {'yes' if s['lint'] else 'no'} |")
    return "\n".join(out)
