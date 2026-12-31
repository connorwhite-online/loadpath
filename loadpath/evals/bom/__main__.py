"""`python -m loadpath.evals.bom OUT [NAME ...] [--truth DIR]`: score the input side on published products; plans nothing."""
import argparse
import json
import os

from . import PRODUCTS, run, table

ap = argparse.ArgumentParser(prog="python -m loadpath.evals.bom")
ap.add_argument("out")
ap.add_argument("names", nargs="*", default=[])
ap.add_argument("--truth", help="folder of folders `loadpath.evals.interiors` wrote (default: fetch and write them, minutes)")
a = ap.parse_args()
rows = {}
for n in a.names or PRODUCTS:
    try:
        rows[n] = run(n, a.out, a.truth)
    except Exception as exc:  # noqa: BLE001 - one product's failure is its row, not the end of the table
        rows[n] = {"error": f"{type(exc).__name__}: {exc}"}
with open(os.path.join(a.out, "score.json"), "w") as fh:
    json.dump(rows, fh, indent=1, default=float)
print(table(rows))
