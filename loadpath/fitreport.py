"""The `fit` block of `interior.json`: six questions asked of every part (docs/FIT.md).

A measure's row answers a question when it carries `fit` (in, seats, held, linesUp, room, closes), `part`, and `case`: `worst` when it was
read at the limits of the tolerances, `drawn` when only as drawn, `declared` when it repeats what the product file says. `tag` gives
the older measures' rows these three; a newer check sets them itself. The answer is `fail` if any row fails, `undecided` if any could not be read
or none was read better than as drawn or declared, `marginal` if any row warns (it is known, and some of the products made will not
fit; the row gives the `share` where it can), else `pass`: a drawn size that fits is not yet a promise.

`n/a` is an answer only where the question cannot apply: a part that no opening or mate is named for has nothing to line up with,
one without a connector needs no plug's room, and only a housing part can close.
"""
from __future__ import annotations

QUESTIONS = ("in", "seats", "held", "linesUp", "room", "closes")
_NEEDS = {"in": "a way in read at the worst sizes", "closes": "a closing read at the worst sizes, with its fastening found in the solids",
          "room": "the plug that mates with it (`mates`) and its way on", "linesUp": "an opening that can be read",
          "seats": "a reading of its seat", "held": "a reading of its stops"}


def tag(measure: dict, printed, ids) -> None:
    """`fit`, `part` and `case` on the rows of the measures that came before them."""
    by = sorted(ids, key=len, reverse=True)
    for r in measure["rows"]:
        if "fit" in r:
            continue
        s, m = str(r["subject"] or ""), measure["id"]
        part = next((i for i in by if s == i or s.startswith((i + " ", i + ":"))), None)
        if part is None or r["verdict"] == "info":
            continue
        q, case = {"holding": ("held", "worst"), "clearance": ("seats", "worst"), "openings": ("linesUp", "worst"),
                   "seams": ("closes", "drawn"), "assembly": ("in", "drawn")}.get(m, (None, None))
        if s.endswith("stays shut"):
            q, case = "closes", "declared" if part in printed else "drawn"
        elif s.endswith("plug reach"):
            q = "room"
        if q:
            r.update(fit=q, part=part, case=case)


def _seat_of(way: dict, seams: list):
    """The answer to a made part's way in that is nowhere tighter than its own seat: what the closing read of that seat at the worst sizes,
    against each part the way names, along the same axis. None where one was not read: then the way is known only as drawn."""
    room, order = way.get("room") or {}, ("fail", "unmeasured", "warn", "pass")
    got = [next((r for r in seams if r.get("along") == room.get("along") and {r["part"], r.get("with")} == {way["part"], o}), None)
           for o in room.get("by", ())]
    return {**way, "case": "worst", "verdict": min((r["verdict"] for r in got), key=order.index)} if got and all(got) else None


def _hole_of(row: dict, seats: list):
    """The answer of a part that stands out of its own opening (a button), which is its seat: what `clearance` read at the worst sizes
    along the two axes across it. None where either was not read: then the hole is known only as drawn."""
    got = [next((r for r in seats if r["part"] == row["part"] and r["subject"] == f"{row['part']} along {a}"), None) for a in row["across"]]
    return {**row, "case": "worst", "verdict": "fail" if any(r["verdict"] == "fail" for r in got) else
            "warn" if any(r["verdict"] == "warn" for r in got) else "pass"} if all(got) else None


def block(measures, printed, groups, components) -> dict:
    """The `fit` block, from tagged rows. `groups`: the components that move on their own; `components`: id -> its product entry."""
    rows: dict = {}
    seams = [r for m in measures for r in m["rows"] if r.get("fit") == "closes" and r.get("along") and r.get("case") == "worst"]
    seats = [r for m in measures for r in m["rows"] if r.get("fit") == "seats" and r.get("case") == "worst" and r["verdict"] != "unmeasured"]
    for m in measures:
        for r in m["rows"]:
            if r.get("fit"):
                if r["fit"] == "in" and r.get("case") == "drawn" and r["verdict"] == "pass":
                    r = _seat_of(r, seams) or r
                if r.get("across") and r["verdict"] == "pass":
                    r = _hole_of(r, seats) or r
                for i in {r["part"], r.get("with", r["part"])}:             # two parts that close on each other: both have the answer
                    rows.setdefault((i, r["fit"]), []).append(r)
    parts, needs = {}, []
    for i in [*printed, *components]:
        d = components.get(i) or {}
        ask = {"in": i in groups or len(printed) > 1 and i in printed, "seats": i in groups or len(printed) > 1 and i in printed, "held": i in groups,
               "linesUp": bool((d.get("alignTo") or {}).get("opening")), "room": bool(d.get("mates") or d.get("connector")),
               "closes": len(printed) > 1 and i in printed}
        parts[i] = {}
        for q in QUESTIONS:
            got = rows.get((i, q), [])
            v = [r["verdict"] for r in got]
            if "fail" in v:
                a = "fail"
            elif not got:
                a = "undecided" if ask[q] else "n/a"
            else:
                a = "undecided" if "unmeasured" in v or not any(r.get("case") == "worst" for r in got) else \
                    "marginal" if "warn" in v else "pass"
            parts[i][q] = a
            if a == "undecided":
                why = next((r["why"] for r in got if r["verdict"] == "unmeasured"), None)
                needs.append(f"{i}: {q}: {why or _NEEDS[q]}")
    # the part everything else goes into has no way in of its own: the others' rows are its answer
    if len(printed) > 1:
        still = [i for i in printed if (i, "in") not in rows]
        for i in still:
            parts[i]["in"] = "n/a"
            needs = [n for n in needs if not n.startswith(f"{i}: in:")]
    every = [a for p in parts.values() for a in p.values()]
    return {"verdict": next((a for a in ("fail", "undecided", "marginal") if a in every), "pass"), "parts": parts, "needs": needs}
