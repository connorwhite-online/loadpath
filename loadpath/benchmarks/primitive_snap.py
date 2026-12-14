"""Snap the generated remote's flat deck and three Porsche windows.

Run from a checkout with OPENBLAS_NUM_THREADS=1 python -m
loadpath.benchmarks.primitive_snap porsche.glb out. Uses the pinned Carrera
and the windows from bench/porsche.py. Each input is a freeform quintic
fit to the even stations. Check the independent odd cell centres after
STEP readback. The movement limit is relative to the fitted surface,
not to the noisy source. The two internal seams are artificial cuts.
The sharp rim of the remote is outside the test, never blended.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .. import classa, primitive_snap, step, stepedit, surfacing as S
from . import generated


def _inputs(glb):
    from bench.porsche import panels
    from ..panel import _heights

    mesh, settings = generated.generate("remote", seed=0)
    # The four centres of the 8 mm corner fillets in remote_sdf.
    xy = np.stack(np.meshgrid(np.linspace(-62, 62, 65), np.linspace(-14, 14, 65), indexing="ij"), -1)
    z = _heights(mesh, xy.reshape(-1, 2)).reshape(xy.shape[:2])
    yield "remote", np.dstack((xy, z)), settings["lumps"]
    for name, grid in panels(glb):
        if name != "hood":
            yield name, grid, .25


def _cut(s, a, b, c=0., d=1.):
    g = s.geom.Copy()
    g.Segment(a, b, c, d)
    return S.Surface.from_geom(g)


def _inspect(path, patches, grid, remote):
    shape = S.sew(patches) if len(patches) > 1 else patches[0].face()
    with stepedit._quiet():
        saved = step.write_step(shape, str(path), pcurves=True, decimals=None, verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise ValueError(f"invalid STEP: {path}")
    back = saved["readBackShape"]
    q = classa.check(back, samples=36, grid=36, detail=True, crease_deg=180.)
    faces = classa._topology(back)[0]
    order = stepedit._face_map([p.face() for p in patches], faces)
    if order is None or q["counts"]["graded"] != len(patches)-1 or q["counts"]["openEdges"] != 2*len(patches)+2:
        raise ValueError(f"lost a panel or join: {path}")
    t = np.arange(1, 65, 2)/64
    cuts = [0., 1.] if len(patches) == 1 else [0., .25, .75, 1.]
    rows = []
    for i, a, b in zip(order, cuts, cuts[1:]):
        p, _ = stepedit.to_surface(faces[i], nurbs=True)
        rows.append(p((t[(a < t) & (t < b)] - a)/(b-a), t))
    xyz = np.vstack(rows)
    errors = np.linalg.norm(xyz - grid[1::2, 1::2], axis=2)
    result = dict(grade=q["class"], joins=q["counts"]["graded"], testRmsMm=float(np.sqrt(np.mean(errors**2))),
                  testMaxMm=float(errors.max()))
    if remote:
        result["truthRmsMm"] = float(np.sqrt(np.mean(generated.remote_sdf(xyz.reshape(-1, 3))**2)))
        p = xyz.reshape(-1, 3)
        result["planeRmsMm"] = float(np.linalg.svd(p - p.mean(0), compute_uv=False)[-1] / np.sqrt(len(p)))
    if q["edges"]:
        result["worst"] = {key: max(e[key] for e in q["edges"]) for key in ("G0", "G1", "G2", "combKink")}
    return result


def benchmark(glb, out, tolerance=.5):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, grid, rms in _inputs(glb):
        s = S.fit_panel(grid[::2, ::2], rms, poles=(8, 8), degree=5)
        def inspect(label, patches):
            return _inspect(out / f"{name}-{label}.step", patches, grid, name == "remote")

        row = rows[name] = dict(fitRmsLimitMm=rms, before=inspect("source", [s]))
        whole = primitive_snap.snap(s, tolerance)
        row["whole"] = dict(kind=whole["kind"], trials=whole["trials"])
        if whole["ok"]:
            row["whole"].update(boundMm=whole["boundMm"], after=inspect("whole", [whole["surface"]]))
        left, mid, right = _cut(s, 0., .25), _cut(s, .25, .75), _cut(s, .75, 1.)
        snap = primitive_snap.snap(mid, tolerance, [("u0", left, "u1"), ("u1", right, "u0")])
        row["strip"] = dict(kind=snap["kind"], trials=snap["trials"])
        if snap["ok"]:
            a, b = snap["neighbours"]
            row["strip"].update(boundMm=snap["boundMm"], neighbourBoundsMm=snap["neighbourBoundsMm"],
                                after=inspect("strip", [a, snap["surface"], b]))
        if name.startswith("door"):
            # Check every existing knot cell independently. A local fit
            # alone is insufficient to claim a replacement for the door.
            u, v = s.breaks("u"), s.breaks("v")
            cells = {(i, j): _cut(s, a, b, c, d) for i, (a, b) in enumerate(zip(u, u[1:]))
                     for j, (c, d) in enumerate(zip(v, v[1:]))}
            row["cells"] = []
            for (i, j), cell in cells.items():
                trial = primitive_snap.snap(cell, tolerance)
                if trial["ok"]:
                    adj = [("u0", (i-1, j), "u1"), ("u1", (i+1, j), "u0"),
                           ("v0", (i, j-1), "v1"), ("v1", (i, j+1), "v0")]
                    joined = primitive_snap.snap(cell, tolerance, [(a, cells[k], b) for a, k, b in adj if k in cells])
                    row["cells"].append(dict(cell=[i, j], kind=trial["kind"], boundMm=trial["boundMm"],
                                             withNeighbours=joined["kind"]))
    report = dict(toleranceMm=tolerance, panels=rows)
    (out / "snap.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("out")
    parser.add_argument("--tolerance", type=float, default=.5)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.glb, args.out, args.tolerance), indent=2))
