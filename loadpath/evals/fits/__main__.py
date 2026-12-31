"""python -m loadpath.evals.fits [NAME ...] [--mechanisms] [--products PRODUCT.json ...] [--out FILE.json]"""
import argparse
import json

from . import RESULTS, alarms, mechanisms, run

a = argparse.ArgumentParser(prog="python -m loadpath.evals.fits", description=__doc__)
a.add_argument("names", nargs="*", help="assemblies and faults to run (default: all)")
a.add_argument("--products", nargs="*", default=[], help="makers' product files to read for false alarms")
a.add_argument("--mechanisms", action="store_true", help="the published mechanisms too (some 5 minutes)")
a.add_argument("--out", help="write the result here")
o = a.parse_args()
if o.mechanisms:
    mechanisms()


def say(r):
    if "result" in r:
        print(f"{r['result']:10} {r['question']:8} {r['name']}" + (f"  (#{r['issue']})" if r["issue"] and r["result"] != "caught" else ""), flush=True)
    else:
        print(f"{'FALSE ALARM' if r['falseAlarms'] else 'good':10} {r['name']} {'; '.join(r['falseAlarms'])}"
              + (f"  undecided: {'; '.join(r['undecided'])}" if r["undecided"] else ""), flush=True)


res = run(o.names, say) if o.names or not o.products else {}
if res:
    print(f"\n{'question':9}" + "".join(f"{q:>11}" for q in RESULTS))
    for q, n in [*res["table"].items(), ("all", [sum(n[i] for n in res["table"].values()) for i in range(4)])]:
        print(f"{q:9}" + "".join(f"{v:11}" for v in n))
res["products"] = []
for p in o.products:
    r = alarms(p)
    res["products"].append(r)
    print(f"{r['name']}: {len(r['alarms'])} failing rows, {r['undecided']} of {r['answers']} answers undecided")
    for w in r["alarms"]:
        print(f"  {w['part']} {w['question']}: {w['why']}")
if o.out:
    with open(o.out, "w") as fh:
        json.dump(res, fh, indent=1)
