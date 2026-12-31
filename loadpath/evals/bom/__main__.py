"""`python -m loadpath.evals.bom OUT [NAME ...] [--truth DIR] [--plan]`: score the input side on published products. `--plan` also has `loadpath enclosure` plan each brief: minutes and gigabytes each, one at a time."""
import argparse
import json
import os

from . import PRODUCTS, run, table

ap = argparse.ArgumentParser(prog="python -m loadpath.evals.bom")
ap.add_argument("out")
ap.add_argument("names", nargs="*", default=[])
ap.add_argument("--truth", help="folder of folders `loadpath.evals.interiors` wrote (default: fetch and write them, minutes)")
ap.add_argument("--plan", action="store_true", help="plan each sound brief with loadpath enclosure")
a = ap.parse_args()
rows = {}
for n in a.names or PRODUCTS:
    try:
        rows[n] = run(n, a.out, a.truth, a.plan)
    except Exception as exc:  # noqa: BLE001 - one product's failure is its row, not the end of the table
        rows[n] = {"error": f"{type(exc).__name__}: {exc}"}
with open(os.path.join(a.out, "score.json"), "w") as fh:
    json.dump(rows, fh, indent=1, default=float)
print(table(rows))
