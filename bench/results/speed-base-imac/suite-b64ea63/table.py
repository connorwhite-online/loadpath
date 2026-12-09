import glob, json, os, re, sys
out = sys.argv[1]
solvers = {}
rows = ["| case | state | total s | pass | slowest solve_many (solver, dofs, rhs, iters, s) | max iters | >60 s | flags |",
        "|---|---|---|---|---|---|---|---|"]
detail = []
for info in sorted(glob.glob(out + "/*/info")):
    C = os.path.dirname(info); c = os.path.basename(C); txt = open(info).read()
    start = int(re.search(r"start \S+ epoch (\d+)", txt).group(1))
    end = re.search(r"end \S+ epoch (\d+) exit (\d+)", txt)
    import time
    total = (int(end.group(1)) if end else int(time.time())) - start
    state = "running" if not end else "stopped (memory)" if os.path.exists(C + "/abort") else "done" if os.path.exists(C + "/scorecard.json") else f"died exit {end.group(2)}"
    passed = "-"
    if os.path.exists(C + "/scorecard.json"):
        r = json.load(open(C + "/scorecard.json"))[0]
        if r.get("seconds") and total - r["seconds"] > 600: total = round(r["seconds"])   # the exit hang is not case time
        passed = "skipped" if r.get("skipped") else "yes" if r.get("pass") else "NO"
    cls, ev = {}, []
    if os.path.exists(C + "/run.log.events"):
        for line in open(C + "/run.log.events"):
            try: e = json.loads(line)
            except ValueError: continue
            if e.get("ev") == "end" and e.get("fn") in ("solve_many", "solve") and "dofs" in e:
                ev.append(e)
    def kind(e):   # the wrapper names all three solve_many alike; tell them apart by their notes
        return "mg" if "cells" in e and e["fn"] == "solve_many" else "fem/amg" if "iters" in e else "direct" if e["fn"] == "solve_many" else "accel-backsolve"
    ev = [e for e in ev if kind(e) != "accel-backsolve"]
    def desc(e): return f"{kind(e)}, {e['dofs']}, {e.get('rhs', 1)}, {e.get('iters', '-')}, {e['took']}"
    slow = max(ev, key=lambda e: e["took"], default=None)
    iters = [e["iters"] for e in ev if e.get("iters")]
    over = [e for e in ev if e["took"] > 60]
    bad = [e for e in ev if (e.get("iters") or 0) > 300 or e["took"] > 100]
    flag = f"**{len(bad)}** (>300 it: {sum((e.get('iters') or 0) > 300 for e in bad)}, >100 s: {sum(e['took'] > 100 for e in bad)})" if bad else ""
    rows.append(f"| {c} | {state} | {total} | {passed} | {desc(slow) if slow else '-'} | {max(iters, default='-')} | {len(over)} | {flag} |")
    mg = [e.get("iters") or 0 for e in ev if kind(e) == "mg"]
    top = sorted(ev, key=lambda e: -e["took"])[:5]
    detail.append(f"\n### {c}\n{len(ev)} solves, {sum(e['took'] for e in ev):.0f} s in them (summed over processes). mg solve_many: {len(mg)} calls"
                  + (f", iters min/median/max {min(mg)}/{sorted(mg)[len(mg)//2]}/{max(mg)}, per call: {mg}" if mg else "")
                  + "\nTop (solver, dofs, rhs, iters, s):\n" + "".join(f"- {desc(e)}\n" for e in top)
                  + "".join(f"- over 60 s: {desc(e)}\n" for e in over))
open(out + "/table.md", "w").write("\n".join(rows) + "\n" + "".join(detail))
print("\n".join(rows))
