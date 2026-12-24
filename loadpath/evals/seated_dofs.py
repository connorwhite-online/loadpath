"""How many dofs does a seated tet check need? One delivered part and its study, the tet cross-check at several memory
budgets (LOADPATH_TET_MEMORY sets the element size: `crosscheck.fit_size`), each in a process of its own, one JSON line
per budget: elements, nodes, the safety factor and peak stress per case, seconds, and which path solved the seats
(factor or CG, from the `seated tet check` line the solver prints).

    python -m loadpath.evals.seated_dofs STUDY.json PART.stl GB [GB ...]   |   ... --sizes MM [MM ...]

The contact band is held at the study's default for every budget, so the peak is read over the same material at each
size. Assumption: the finest budget is the reference; a size is "enough" when its safety factor is within 2% of it."""
import json
import os
import subprocess
import sys


def _one(study_path, part, band, size=None):
    import resource

    import trimesh

    # the solve may not take the machine with it: a finer size than the runner holds is reported as a MemoryError
    cap = float(os.environ.get("SEATED_LIMIT_GB", 11)) * 1e9
    resource.setrlimit(resource.RLIMIT_AS, (int(cap), int(cap)))
    from ..crosscheck import crosscheck
    from ..spec import study_from_dict

    raw = json.load(open(study_path))
    study = study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(study_path)))
    mesh = trimesh.load(part, force="mesh")
    r = crosscheck(study, mesh, size=size, contact_band=band, adaptive=os.environ.get("SEATED_ADAPTIVE") == "1")
    print("RESULT " + json.dumps({
        "elements": r["elements"], "nodes": r["nodes"], "dofs": 3 * r["nodes"], "elementSize": r["elementSize"],
        "safetyFactor": r["safetyFactor"], "seconds": round(r["seconds"], 1),
        "cases": [{"name": c["name"], "peakStress": c["peakStress"], "deflection": c.get("deflection"), "peakAt": c.get("peakAt"),
                   **{k: c.get(k) for k in ("safetyFactor", "interlayerStress", "interlayerAt", "interlayerSafetyFactor")}} for c in r["cases"]],
        "stressRadius": r.get("stressRadius"), "stressReading": r.get("stressReading"), "contactBand": r.get("contactBand"),
        "timings": r.get("timings")}))


def main(study_path, part, *budgets):
    if budgets and budgets[0] == "--one":
        return _one(study_path, part, float(budgets[1]), float(budgets[2]) if len(budgets) > 2 else None)
    from ..crosscheck import element_size
    from ..spec import study_from_dict

    raw = json.load(open(study_path))
    study = study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(study_path)))
    band = 2.0 * element_size(study)
    sizes = None
    if budgets and budgets[0] == "--asizes":     # the same, fine only round the coarse pass's hot spots (crosscheck adaptive)
        os.environ["SEATED_ADAPTIVE"] = "1"
        budgets = ("--sizes", *budgets[1:])
    if budgets and budgets[0] == "--sizes":      # element sizes in mm, memory left open: how far does the answer move?
        sizes, budgets = budgets[1:], ["14"] * len(budgets[1:])
    for k, gb in enumerate(budgets):
        env = dict(os.environ, LOADPATH_TET_MEMORY=str(gb), LOADPATH_TET_PREFETCH="0")
        try:
            p = subprocess.run([sys.executable, "-m", "loadpath.evals.seated_dofs", study_path, part, "--one", str(band)] + ([sizes[k]] if sizes else []),
                               env=env, capture_output=True, text=True, timeout=float(os.environ.get("SEATED_TIMEOUT", 5400)))
        except subprocess.TimeoutExpired:
            print(json.dumps({"budgetGB": float(gb), "askedSizeMm": float(sizes[k]) if sizes else None, "error": "timed out"}), flush=True)
            continue
        seated = [ln for ln in p.stderr.splitlines() if "seated tet check" in ln]
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        out = {"budgetGB": float(gb), **({"askedSizeMm": float(sizes[k])} if sizes else {}), "seated": seated[:3], "error": None if line else p.stderr[-400:]}
        if line:
            out.update(json.loads(line[7:]))
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
