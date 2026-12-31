"""The coverage table of the shared benchmark set: `python -m loadpath.evals.truth.coverage [--write]`.

Every manifest source carries `industry`, `process` (what its makers print or cut it by, empty when not stated) and
`physics` (what it can test). The table lists, per industry, its sources and the cases that load or grade them;
the gaps are the entries of INDUSTRIES, PROCESSES and PHYSICS that no source carries. --write puts the table between the
markers in docs/BENCHMARK-MODELS.md (tests/test_truth_evals.py checks it is current), so agents pick a case by the
cell they want to cover and find the gaps by the empty ones. Case ids are exactly those of `run --list`."""
import json
import os
import sys

HERE = os.path.dirname(__file__)
DOC = os.path.join(HERE, "..", "..", "..", "docs", "BENCHMARK-MODELS.md")
START, END = "<!-- coverage:start -->", "<!-- coverage:end -->"

# What a general design library should meet; an entry with no source is a gap.
INDUSTRIES = ["robotics", "consumer-electronics", "electronics", "imaging", "machine-tools", "aerospace-uav",
              "industrial-machining", "lab-instruments", "medical", "mobility", "home-objects", "energy",
              "furniture-architecture", "sports-outdoor", "marine", "agriculture", "heat-and-fluid", "toys-instruments",
              "wearables"]
PROCESSES = ["fdm", "sls-mjf", "cnc-machining", "sheet-metal", "injection-moulding", "casting", "metal-am"]
PHYSICS = ["strength", "stiffness", "buckling", "thermal", "flow", "fit", "surfacing", "enclosure", "mechanism", "impact",
           "fatigue", "vibration", "gdt"]


def load():
    return json.load(open(os.path.join(HERE, "manifest.json")))


def table(m=None):
    m = m or load()
    by_src = {}
    for c in m["cases"]:
        by_src.setdefault(c.get("source"), []).append(c["id"])
    rows = ["| industry | sources | cases that load or grade them | processes | physics |", "|---|---|---|---|---|"]
    seen = {"industry": set(), "process": set(), "physics": set()}
    for ind in INDUSTRIES + sorted({s.get("industry") for s in m["sources"]} - set(INDUSTRIES) - {None}):
        ss = [s for s in m["sources"] if s.get("industry") == ind]
        if not ss:
            rows.append(f"| {ind} |  |  |  |  |")
            continue
        seen["industry"].add(ind)
        procs = sorted({p for s in ss for p in s.get("process", [])})
        phys = sorted({p for s in ss for p in s.get("physics", [])})
        seen["process"].update(procs)
        seen["physics"].update(phys)
        cases = sorted({c for s in ss for c in by_src.get(s["id"], [])})
        rows.append(f"| {ind} | {len(ss)} | {', '.join(cases)} | {', '.join(procs)} | {', '.join(phys)} |")
    gaps = {k: [x for x in v if x not in seen[k2]] for k, v, k2 in
            (("industries", INDUSTRIES, "industry"), ("processes", PROCESSES, "process"), ("physics", PHYSICS, "physics"))}
    out = rows + ["", "Gaps (no source carries them): " + "; ".join(f"{k}: {', '.join(v) or 'none'}" for k, v in gaps.items())]
    return "\n".join(out)


def block(m=None):
    return f"{START}\n{table(m)}\n{END}"


def current(doc_text, m=None):
    i, j = doc_text.find(START), doc_text.find(END)
    return i >= 0 and j > i and doc_text[i:j + len(END)] == block(m)


def write():
    t = open(DOC).read()
    i, j = t.find(START), t.find(END)
    new = block()
    t = t[:i] + new + t[j + len(END):] if i >= 0 and j > i else t.rstrip("\n") + "\n\n## Coverage\n\n" + new + "\n"
    open(DOC, "w").write(t)


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    print(table())
