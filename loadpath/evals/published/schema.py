"""The shape of a published-measurement dataset, one JSON file per source.

A dataset lives at loadpath/evals/published/<category>/<id>.json; the category
(structural, flow, heat, rf, fatigue, ...) is a package whose models.py holds

    MODELS = {"<model name>": function(dataset, specimen) -> {quantity: predicted number}}

`python -m loadpath.evals.published.run <category>` runs every dataset in it.
To add a category: the folder, an empty __init__.py, models.py, the JSON files.

    {
     "id": "same-as-the-file-name",
     "family": "notched strength",          one physical question; families are what the runner counts
     "title": "...",
     "source": {"cite": "authors, title, journal, year", "url": "https://...", "doi": "10....",
                "licence": "CC BY 4.0",     or what the page says; numbers are quoted, files are not copied
                "opened": "2026-12-31"},    the day someone read these numbers in the source itself
     "model": "notched-plate",              a key of the category's MODELS
     "assumed": ["..."],                    everything the source does not state and the model needed, [] if nothing
     "notUsed": ["..."],                    optional: rows of the source left out, and why
     "common": {...},                       optional: whatever the model reads for every specimen
     "specimens": [
       {"id": "...",
        "role": "test",                     "calibration" if any constant loadpath uses was set on this row
        ...                                 what the model reads for this one
        "measured": {
          "failureLoad": {"value": 2820, "unit": "N",
                          "errs": "low",    the safe side for the prediction: "low" (a strength, a buckling load),
                                            "high" (a temperature, a deflection), or "none" (a modulus, a frequency)
                          "n": 9, "sd": 60, "min": .., "max": ..,     optional, as the source gives them
                          "from": "Table 3"}}}]}     table, or "Fig. 7, read off the plot"

A test that gives a bound and not a value (a run-out: life at least N) says so with "bound": "atLeast" or "atMost" in the
measured entry. Its row reports whether the prediction is consistent with the bound ("holds") and stays out of the
ratios. A specimen (or a whole dataset, at the top level) with "unmatched": "why" is recorded and not run: a source
loadpath cannot predict yet stays visible without failing the run.

A model may return more quantities than were measured (they are kept in the
results) but must return every measured one, or raise.
"""
from __future__ import annotations

import datetime
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROLES = ("test", "calibration")
ERRS = ("low", "high", "none")
BOUNDS = ("atLeast", "atMost")
_QUANTITY = {"value", "unit", "errs", "bound", "n", "sd", "min", "max", "from", "note"}


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def problems(d: dict, name: str | None = None) -> list[str]:
    """What is wrong with a dataset, [] when it is well formed. `name` is the file's stem."""
    out = []
    for key in ("id", "family", "title", "model"):
        if not isinstance(d.get(key), str) or not d[key].strip():
            out.append(f"{key}: a non-empty string is required")
    if name is not None and d.get("id") != name:
        out.append(f"id {d.get('id')!r} is not the file's name {name!r}")
    src = d.get("source") or {}
    for key in ("cite", "url", "licence", "opened"):
        if not isinstance(src.get(key), str) or not src[key].strip():
            out.append(f"source.{key}: a non-empty string is required")
    if not str(src.get("url", "")).startswith("https://"):
        out.append("source.url: an https address where the numbers can be read")
    try:
        datetime.date.fromisoformat(str(src.get("opened")))
    except ValueError:
        out.append("source.opened: the date (YYYY-MM-DD) the source itself was read")
    if not isinstance(d.get("assumed"), list):
        out.append("assumed: a list of what the source does not state ([] if nothing)")
    for who, x in [("the dataset", d)] + [(f"specimen {s.get('id')!r}", s) for s in d.get("specimens") or []]:
        if "unmatched" in x and not (isinstance(x["unmatched"], str) and x["unmatched"].strip()):
            out.append(f"{who}: unmatched says why, in words")
    rows = d.get("specimens")
    if not isinstance(rows, list) or not rows:
        return out + ["specimens: at least one is required"]
    ids = [s.get("id") for s in rows]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        out.append("specimens: every id must be a unique string")
    for s in rows:
        at = f"specimen {s.get('id')!r}"
        if s.get("role") not in ROLES:
            out.append(f"{at}: role must be one of {ROLES}")
        got = s.get("measured")
        if not isinstance(got, dict) or not got:
            out.append(f"{at}: measured is required")
            continue
        for q, m in got.items():
            if not _number(m.get("value")) or m["value"] == 0:
                out.append(f"{at}: measured.{q}.value must be a number other than 0 (the result is a ratio to it)")
            if not m.get("unit") or not m.get("from"):
                out.append(f"{at}: measured.{q} needs its unit and `from` (the table or figure)")
            if m.get("errs") not in ERRS:
                out.append(f"{at}: measured.{q}.errs must be one of {ERRS}")
            if "bound" in m and m["bound"] not in BOUNDS:
                out.append(f"{at}: measured.{q}.bound must be one of {BOUNDS}")
            extra = set(m) - _QUANTITY
            if extra:
                out.append(f"{at}: measured.{q} has unknown keys {sorted(extra)}")
    return out


def categories() -> list[str]:
    return sorted(p.parent.name for p in ROOT.glob("*/models.py"))


def paths(category: str) -> list[Path]:
    return sorted((ROOT / category).glob("*.json"))


def load(path) -> dict:
    """A dataset from its file; ValueError listing everything wrong with it."""
    path = Path(path)
    d = json.loads(path.read_text())
    bad = problems(d, path.stem)
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    return d
