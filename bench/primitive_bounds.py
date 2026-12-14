"""Fit and snap the generated remote top, Carrera sides and roof.

OPENBLAS_NUM_THREADS=1 python bench/primitive_bounds.py porsche.glb results/

The 0.5 mm limit is the allowed edit to the fitted skin. Report deviations
from the noisy mesh separately, including the misses outside that band. The
remote is the central bicubic top face packed directly from fairfit. Its
two internal cuts test G2 on the same face without touching the sharp rim.
The separate regular-grid test and Porsche cases withhold cell centres.
The fairfit cases compare to fresh source rays and the clean analytic SDF.
Use the Carrera roof from loadpath.benchmarks.porsche and the doors from
bench/porsche.py. All STEP coordinates use local right-handed frames in mm.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from loadpath import classa, fairfit, panel, sparsecage, step, stepedit, subd, surfaceedit, surfacing as S
from loadpath.benchmarks import generated


def remote():
    mesh, info = generated.generate("remote", "typical", seed=0, pitch=.5)
    sym = [dict(kind="mirror", point=p, normal=n) for p, n in info["mirrors"]]
    cage = sparsecage.sparse_cage(mesh, info["lumps"], symmetry=sym)
    cage, _, _ = fairfit.fair_fit(cage, mesh, sigma=info["lumps"], symmetry=sym)
    h = subd.Hierarchy(cage)
    patches = subd.pack(h, cage.V, *subd.patches(h, cage.V))
    # Choose the packed regular spline closest to the top centre.
    anchor = mesh.bounds.mean(axis=0)
    anchor[2] = mesh.bounds[1, 2]
    faces = [S.Surface(p[1]) for p in patches if p[0] == "bspline"]
    top = min(faces, key=lambda s: np.linalg.norm(s(.5, .5) - anchor))
    xy = _sample([top], 32)[:, :, :2].reshape(-1, 2)
    probes = np.column_stack((xy, panel._ray_heights(mesh, xy))).reshape(32, 32, 3)
    # A separate scan, inside the corner tangencies from generated.remote_sdf.
    xy = np.stack(np.meshgrid(np.linspace(-62, 62, 65), np.linspace(-14, 14, 65),
                              indexing="ij"), axis=-1).reshape(-1, 2)
    grid = np.column_stack((xy, panel._heights(mesh, xy))).reshape(65, 65, 3)
    return top, probes, grid, info["lumps"]


def _split(s):
    """Exact restriction of the fitted face, preserving both neighbours."""
    strip = []
    for a, b in ((0., .25), (.25, .75), (.75, 1.)):
        geom = s.geom.Copy()
        geom.Segment(a, b, 0., 1.)
        strip.append(S.Surface.from_geom(geom))
    np.testing.assert_allclose(_sample(strip, 32), _sample([s], 32), atol=1e-10, rtol=0)
    return strip


def _sample(surfaces, n):
    """One or three spans covering the window. Return every cell centre."""
    widths = [n] if len(surfaces) == 1 else [n//4, n//2, n//4]
    v = (np.arange(n) + .5) / n
    return np.concatenate([s((np.arange(m) + .5) / m, v) for s, m in zip(surfaces, widths)])


def _stats(d, tol):
    return dict(rmsMm=float(np.sqrt(np.mean(d**2))), peakMm=float(np.max(d)),
                overTolerance=int(np.count_nonzero(d > tol)), count=d.size)


def _inspect(path, surfaces, source, tol, is_remote):
    """Reopen STEP, verify the same joins, then audit the cell centres."""
    with stepedit._quiet():
        S.write_step(S.sew(surfaces), path, full_precision=True)
    shape = step.read_step(str(path))
    if not step.shape_valid(shape):
        raise ValueError(f"invalid STEP {path}")
    q = classa.check(shape, target="A+", grid=36, samples=72, crease_deg=180., detail=True)
    if q["counts"]["faces"] != len(surfaces) or q["counts"]["graded"] != len(surfaces) - 1:
        raise ValueError(f"lost a face or join in {path}")
    gaps = {k: max((e[k] for e in q["edges"]), default=0.) for k in ("G0", "G1", "G2")}
    if any(value > surfaceedit.default_tolerances()[key.lower()] for key, value in gaps.items()):
        raise ValueError(f"STEP lost G2 in {path}, measured {gaps}")
    faces = classa._topology(shape)[0]
    patches = [stepedit.to_surface(f, nurbs=True)[0] for f in faces]
    # Sewing can reorder the faces. Restore the pre-export order by centre.
    centres = np.array([s(.5, .5)[0, 0] for s in surfaces])
    patches.sort(key=lambda s: int(np.linalg.norm(centres - s(.5, .5)[0, 0], axis=1).argmin()))
    points = _sample(patches, 32)
    np.testing.assert_allclose(points, _sample(surfaces, 32), atol=1e-8, rtol=0)
    err = np.linalg.norm(points - source, axis=2)
    report = dict(step=path.name, grade=q["class"], graded=len(q["edges"]), maxJoin=gaps,
                  sourceAtCentres=_stats(err, tol))
    if is_remote:
        report["cleanSdfAtCentres"] = _stats(np.abs(generated.remote_sdf(points.reshape(-1, 3))), tol)
        # Include the outer boundary where a crowned top can drop away.
        p = patches[len(patches)//2].grid(129, 129)[2].reshape(-1, 3)
        report["targetCleanSdf"] = _stats(np.abs(generated.remote_sdf(p)), tol)
        p -= p.mean(axis=0)
        report["targetFlatnessPeakToValleyMm"] = float(np.ptp(p @ np.linalg.svd(p, full_matrices=False)[2][-1]))
    return report, patches


def compare(name, panels, probes, out, tol):
    from loadpath.primitive_snap import snap

    target = panels[len(panels)//2]
    neighbours = []
    if len(panels) == 3:
        neighbours = [("u0", panels[0], "u1"), ("u1", panels[2], "u0")]
    is_remote = name.startswith("remote")
    before, reference = _inspect(out / f"{name}-before.step", panels, probes, tol, is_remote)
    t, cpu = perf_counter(), process_time()
    trial = snap(target, tol, neighbours=neighbours, samples=33)
    result = dict(before=before, seconds=perf_counter() - t, cpuSeconds=process_time() - cpu,
                  accepted=trial["ok"], primitive=trial["kind"], reason=None if trial["ok"] else "no valid primitive fits the movement budget",
                  candidates=[dict(kind=r["kind"], maxDeviation=r["maxMm"], rmsDeviation=r["rmsMm"],
                                   upperMm=r.get("boundMm"), reason=r.get("reason")) for r in trial["trials"]])
    if not trial["ok"]:
        return result
    changed = [trial["surface"]]
    if neighbours:
        left, right = trial["neighbours"]
        changed = [left, trial["surface"], right]
    after, fitted = _inspect(out / f"{name}-after.step", changed, probes, tol, is_remote)
    movement = _stats(np.linalg.norm(_sample(fitted, 128) - _sample(reference, 128), axis=2), tol)
    if movement["overTolerance"]:
        raise ValueError(f"{name} exceeded the movement limit on the denser readback")
    result.update(after=after, movement=movement, targetBoundMm=trial["boundMm"],
                  neighbourBoundsMm=trial["neighbourBoundsMm"])
    return result


def run(glb, out, tol=.5):
    if __package__:
        from .porsche_reflection import six_faces
    else:
        from porsche_reflection import six_faces
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    top, probes, scan, noise = remote()
    cases = dict(remote=compare("remote", [top], probes, out, tol),
                 remoteStrip=compare("remote-strip", _split(top), probes, out, tol))
    _, rows = S.fit_panel_grid(scan[::2, ::2], noise, u_seams=[8, 24])
    cases["remote-grid"] = compare("remote-grid", [row[0] for row in rows], scan[1::2, 1::2], out, tol)
    cases["remote-grid"]["fitBudgetMm"] = noise
    grids = six_faces(glb, network=True)
    for name in ("door-X", "door+X", "roof"):
        grid = grids[name]
        surface, _ = S.fit_panel_grid(grid[::2, ::2], .25)
        cases[name] = compare(name, [surface], grid[1::2, 1::2], out, tol)
        cases[name]["fitBudgetMm"] = .25
    report = dict(editToleranceMm=tol, cases=cases)
    (out / "snap.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.glb, args.out)
