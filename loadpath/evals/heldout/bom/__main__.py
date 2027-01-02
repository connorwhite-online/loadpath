"""`python -m loadpath.evals.heldout.bom OUT [NAME ...] [--truth DIR] [--write-only] [--plan]`: every product in a process of its own, so its minutes and peak memory are its own. `--plan` also
has `loadpath enclosure` plan each sound brief (minutes and gigabytes each)."""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

from . import PRODUCTS, run, write
from ...bom import table

ap = argparse.ArgumentParser(prog="python -m loadpath.evals.heldout.bom")
ap.add_argument("out")
ap.add_argument("names", nargs="*", default=[])
ap.add_argument("--truth", help="folder --write-only wrote")
ap.add_argument("--write-only", action="store_true", help="write the forms, openings, parts and lists, and run nothing")
ap.add_argument("--plan", action="store_true")
ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if a.write_only:
    for n in a.names or PRODUCTS:
        print(write(n, a.out))
    sys.exit(0)
if a.one:
    n = a.names[0]
    t = time.time()
    try:
        r = run(n, a.out, a.truth, a.plan)
    except Exception as exc:  # noqa: BLE001 - one product's failure is its row, not the end of the table
        import traceback
        traceback.print_exc()
        r = {k: {"error": f"{type(exc).__name__}: {exc}"} for k in ("alone", "answered")}
    r["minutes"], r["gb"] = round((time.time() - t) / 60, 1), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1)
    with open(os.path.join(a.out, n + ".score.json"), "w") as fh:
        json.dump(r, fh, indent=1, default=float)
    sys.exit(0)
rows = {}
for n in a.names or PRODUCTS:
    code = subprocess.run([sys.executable, "-m", "loadpath.evals.heldout.bom", a.out, n, "--one", *(["--truth", a.truth] if a.truth else []), *(["--plan"] if a.plan else [])]).returncode
    path = os.path.join(a.out, n + ".score.json")
    if code or not os.path.isfile(path):
        rows[n] = {k: {"error": f"the process ended with {code}"} for k in ("alone", "answered")}
        continue
    with open(path) as fh:
        rows[n] = json.load(fh)
with open(os.path.join(a.out, "score.json"), "w") as fh:
    json.dump(rows, fh, indent=1)
for k in ("alone", "answered"):
    print(f"\n{k}\n\n" + table({n: r[k] for n, r in rows.items()}))
print("\n" + "\n".join(f"{n}: {r.get('minutes')} min, {r.get('gb')} GB (without the plan's own process)" for n, r in rows.items()))
