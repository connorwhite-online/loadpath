"""Group the confirm step's stack samples by innermost loadpath frame, and total the timing notes."""
import collections, json, re, sys

log = sys.argv[1]
ev = [json.loads(l) for l in open(log + ".events")]
main_pid = next(e["pid"] for e in ev if e["ev"] == "armed")
armed = next(e["s"] for e in ev if e["ev"] == "armed")
lines = [json.loads(l) for l in open(log) if l.startswith('{"stage"')]
# the confirm: the _verify_part call(s) with the large max_cells
conf = [e for e in ev if e.get("fn") == "_verify_part" and e.get("pid") == main_pid and (e.get("max_cells") or 0) >= 150000]
start = min(e["s"] for e in conf if e.get("ev") == "start")
ends = [e["s"] for e in conf if e.get("ev") == "end"]
end = max(ends) if ends else armed + 45 * open(log + ".stacks").read().count("Timeout (")
print(f"confirm verify_part: {start:.0f} -> {end:.0f} s = {end - start:.0f} s ({'done' if ends else 'still running'})")
for e in conf:
    print("  ", {k: v for k, v in e.items() if k not in ("pid", "thread", "fn")})

dumps = re.split(r"^Timeout \([^)]*\)!\n", open(log + ".stacks").read(), flags=re.M)[1:]
inner = collections.Counter(); chain = collections.Counter(); leaf = collections.Counter(); n = 0
for i, d in enumerate(dumps):
    t = armed + 45 * (i + 1)
    if not start <= t <= end:
        continue
    n += 1
    for block in re.split(r"\n(?=(?:Current thread|Thread) 0x)", d.strip()):
        fr = re.findall(r'File "([^"]+)", line (\d+) in (\S+)', block)
        if not fr or not any("profile_run.py" in f for f, _, _ in fr):
            continue   # the main thread is the one the wrapper started
        lp = [(f.split("/loadpath/loadpath/")[1], ln, fn) for f, ln, fn in fr if "/loadpath/loadpath/" in f]
        if lp:
            f, ln, fn = lp[0]
            inner[f"{f}:{ln} {fn}"] += 1
            chain[" < ".join(f"{fn}:{ln}" for _, ln, fn in lp[:6])] += 1
        leaf[f"{fr[0][0].split('site-packages/')[-1].split('/loadpath/loadpath/')[-1]}:{fr[0][1]} {fr[0][2]}"] += 1
print(f"\n{n} main-thread samples in the confirm")
for title, c in (("innermost loadpath frame", inner), ("loadpath call chain (inner first)", chain), ("leaf frame", leaf)):
    print("\n" + title)
    for k, v in c.most_common(12):
        print(f"  {100 * v / max(n, 1):5.1f}%  {v:3d}  {k}")

print("\ntiming notes inside the confirm (inclusive; threads can overlap, wrappers nest)")
agg = collections.defaultdict(lambda: [0, 0.0, set(), []])
for e in ev:
    if e.get("ev") == "end" and e.get("pid") == main_pid and start <= e["s"] - e["took"] + 0.02 and e["s"] <= end + 0.02:
        a = agg[e["fn"]]; a[0] += 1; a[1] += e["took"]; a[2].add(e.get("dofs")); a[3].append(e)
for fn, (c, tot, dofs, es) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    print(f"  {fn:18s} calls {c:4d}  total {tot:8.1f} s")
    for e in sorted(es, key=lambda e: -e["took"])[:6]:
        if e["took"] > 5:
            print("       ", {k: v for k, v in e.items() if k not in ("pid", "fn", "ev")})
open_calls = collections.defaultdict(list)
for e in ev:
    k = (e["pid"], e["thread"], e.get("fn"))
    if e.get("ev") == "start": open_calls[k].append(e)
    elif e.get("ev") == "end" and open_calls[k]: open_calls[k].pop()
left = [x for v in open_calls.values() for x in v if x["s"] >= start]
if left:
    print("\nstill running:", [{k: v for k, v in x.items() if k not in ("pid", "ev")} for x in left])
