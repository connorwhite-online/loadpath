"""Predict published physical tests and print each against its measurement.

    python -m loadpath.evals.published.run [category ...]     # structural, flow, ...; default: all
        [--only TEXT]     datasets or specimens whose id contains TEXT ("dataset/specimen")
        [--jobs N]        specimens at once (default 2)
        [--out DIR]       write DIR/<category>/<dataset>.json (the committed readings: results/)
        [--list]          what is there, without running it

schema.py says what a dataset is. The runner fits nothing and hides nothing: a
row's number is predicted / measured, "unsafe" marks one on the wrong side of
the measurement (a strength read high, a temperature read low), and a row used
to set a constant of loadpath's is marked "calibration" and left out of the
summary. Exit code: specimens that failed to run (a bad match is a result, not
a failure).
"""
from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import schema


def model_of(category: str, name: str):
    models = importlib.import_module(f"{__package__}.{category}.models").MODELS
    if name not in models:
        raise ValueError(f"{category} has no model {name!r}; it has {sorted(models)}")
    return models[name]


def compare(specimen: dict, predicted: dict) -> list[dict]:
    """One row per measured quantity: the prediction, its ratio to the measurement and which side it errs on."""
    rows = []
    for q, m in specimen["measured"].items():
        if q not in predicted:
            raise ValueError(f"{specimen['id']}: the model returned {sorted(predicted)}, not the measured {q!r}")
        p = float(predicted[q])
        ratio = p / m["value"]
        unsafe = (ratio > 1 and m["errs"] == "low") or (ratio < 1 and m["errs"] == "high")
        rows.append({"specimen": specimen["id"], "role": specimen["role"], "quantity": q, "unit": m["unit"],
                     "measured": m["value"], "predicted": round(p, 4 - _digits(p)), "ratio": round(ratio, 3),
                     "unsafe": bool(unsafe)})
        if "bound" in m:
            rows[-1].update({"bound": m["bound"], "holds": bool(ratio >= 1 if m["bound"] == "atLeast" else ratio <= 1),
                             "unsafe": False if m["bound"] == {"low": "atLeast", "high": "atMost"}.get(m["errs"])
                             else bool(unsafe)})
        if m.get("min") is not None and m.get("max") is not None:
            rows[-1]["insideScatter"] = bool(m["min"] <= p <= m["max"])
    return rows


def _digits(v: float) -> int:
    from math import floor, log10
    return floor(log10(abs(v))) + 1 if v else 0


def run_specimen(category: str, path: str, sid: str) -> dict:
    d = schema.load(path)
    s = next(x for x in d["specimens"] if x["id"] == sid)
    why = s.get("unmatched") or d.get("unmatched")
    if why:
        return {"rows": [], "unmatched": f"{sid}: {why}", "seconds": 0.0}
    t0 = time.time()
    try:
        got = model_of(category, d["model"])(d, s)
        return {"rows": compare(s, got), "seconds": round(time.time() - t0, 1),
                "detail": {k: v for k, v in got.items() if k not in s["measured"]}}
    except Exception as exc:  # one specimen that cannot run is reported, the rest go on
        return {"rows": [], "error": f"{sid}: {type(exc).__name__}: {exc}", "seconds": round(time.time() - t0, 1)}


def summary(rows: list[dict]) -> list[dict]:
    """Per measured quantity over the test rows: how many, median, lowest and highest ratio, how many unsafe."""
    out = []
    for q in dict.fromkeys(r["quantity"] for r in rows):
        r = [x for x in rows if x["quantity"] == q and x["role"] == "test" and "bound" not in x]
        if r:
            v = [x["ratio"] for x in r]
            out.append({"quantity": q, "tests": len(v), "median": round(statistics.median(v), 3), "lowest": min(v),
                        "highest": max(v), "unsafe": sum(x["unsafe"] for x in r)})
    return out


def _picked(categories, only):
    for c in categories:
        for p in schema.paths(c):
            d = schema.load(p)
            ids = [s["id"] for s in d["specimens"] if not only or only in f"{d['id']}/{s['id']}"]
            if ids:
                yield c, p, d, ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loadpath.evals.published.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("category", nargs="*")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    known = schema.categories()
    unknown = [c for c in args.category if c not in known]
    if unknown:
        ap.error(f"no category {unknown}; there are {known}")
    work = list(_picked(args.category or known, args.only))
    if args.list:
        for c, _, d, ids in work:
            print(f"{c}/{d['id']}: {d['family']}, {len(ids)} specimens. {d['source']['cite']}")
        return 0
    if not work:
        print("nothing matches")
        return 2
    failed, families = 0, set()
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        waiting = [(c, d, [pool.submit(run_specimen, c, str(p), i) for i in ids]) for c, p, d, ids in work]
        for c, d, futures in waiting:
            got = [f.result() for f in futures]
            rows = [r for g in got for r in g["rows"]]
            errors = [g["error"] for g in got if "error" in g]
            failed += len(errors)
            print(f"\n{c}/{d['id']} ({d['family']})\n  {d['source']['cite']}")
            for r in rows:
                note = "  calibration" if r["role"] == "calibration" else "  UNSAFE" if r["unsafe"] else ""
                if "bound" in r:
                    note += f"  ({r['bound']}: {'holds' if r['holds'] else 'not reached'})"
                print(f"  {r['specimen']:28s} {r['quantity']:18s} measured {r['measured']:>9g}  predicted "
                      f"{r['predicted']:>9g} {r['unit']:4s} {r['ratio']:.2f}x{note}")
            unmatched = [g["unmatched"] for g in got if "unmatched" in g]
            for u in unmatched:
                print(f"  unmatched {u}")
            for e in errors:
                print(f"  FAILED {e}")
            summ = summary(rows)
            for s in summ:
                print(f"  -> {s['quantity']}: {s['tests']} tests, predicted / measured median {s['median']:.2f}, "
                      f"{s['lowest']:.2f} to {s['highest']:.2f}, {s['unsafe']} unsafe")
            if summ:
                families.add((c, d["family"]))
            if args.out:
                f = Path(args.out) / c / f"{d['id']}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"dataset": d["id"], "summary": summ, "rows": rows, "errors": errors,
                                         "unmatched": unmatched,
                                         "detail": {i: g.get("detail") for i, g in
                                                    zip([s["id"] for s in d["specimens"]
                                                         if not args.only or args.only in f"{d['id']}/{s['id']}"], got)
                                                    if g.get("detail")}},
                                        indent=1) + "\n")
            sys.stdout.flush()
    print(f"\n{len(families)} families, {len(work)} datasets, {failed} specimens failed to run")
    return min(failed, 100)


if __name__ == "__main__":
    sys.exit(main())
