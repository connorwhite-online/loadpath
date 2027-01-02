"""v35 exchanger design + solve, all from hx-config.json (env HX_CONFIG). Run through py/hx_run.sh. Writes the designed part and fluid spaces and each fluid's solved velocity field
(hx-flow-<fluid>.npz) plus the solve report. PROVISIONAL until 246 is merged: a full solve (pitch 0.5) waits for that."""
import json, os, sys, time
import numpy as np
from loadpath.heatx import design_heat_exchanger, heat_exchanger_from_spec
from loadpath.flow import exchanger_flow
import loadpath
print("solver from", loadpath.__file__, flush=True)
CFG = json.load(open(os.environ.get("HX_CONFIG", "hx-config.json")))
out, pitch, steps = CFG["solveDir"], float(CFG["pitch"]), int(CFG["maxSteps"])
os.makedirs(out, exist_ok=True)
spec = json.load(open(CFG["spec"]))
hx = heat_exchanger_from_spec(spec)
# hx.json carries no duty: ASSUMED for the picture, water at 3 L/min each side (the rated duty of the design is not set)
DUTY = {n: dict(CFG["duty"]) for n in hx.names}
print("fluids", hx.names, flush=True)
t = time.time()
design = design_heat_exchanger(hx, fluid_meshes=True)
mesh, report, spaces = design
mesh.export(f"{out}/hx-part.stl")
for n, m in spaces.items():
    m.export(f"{out}/hx-{n}.stl")
json.dump(report, open(f"{out}/hx-report.json", "w"), default=lambda o: np.asarray(o).tolist())
print("designed", round(time.time() - t), "s", flush=True)
for fluid in hx.names:
    if os.path.exists(f"{out}/hx-flow-{fluid}.npz"): print(fluid, "already solved"); continue
    t = time.time()
    res = exchanger_flow(hx, fluid, DUTY, design=design, pitch=pitch, fields=True, develop=1.5, tol=3e-2,
                         max_steps=steps, verbose=True)
    f = res.pop("fields"); res.pop("_coreBins", None)
    np.savez_compressed(f"{out}/hx-flow-{fluid}.npz", **{k: np.asarray(v) for k, v in f.items()})
    json.dump(res, open(f"{out}/hx-solve-{fluid}.json", "w"), indent=1, default=lambda o: np.asarray(o).tolist())
    print(fluid, "done", round(time.time() - t), "s", {k: res.get(k) for k in ("converged", "reScale", "mach", "maxMach", "voxels", "steps")}, flush=True)
