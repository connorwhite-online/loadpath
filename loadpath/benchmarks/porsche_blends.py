"""Test exact inner patches on the pinned Carrera roof and both doors.

python -m loadpath.benchmarks.porsche_blends porsche.glb out

Read the paint again on each candidate's own chart. Write the best local
trial as a separate STEP for inspection even when the highlight test
rejects it. A local fit has an artificial rectangular rim. This experiment
does not replace a complete door or sew it into a vehicle body.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from .. import classa, reflection, meshprimitive, snapblend, stepedit, surfacing as S
from ..exterior import _up_matrix
from .porsche import panels


def paint_windows(path):
    """Central roof and both side windows, Z up in mm."""
    grids = {"roof": panels(path, 65)["roof"]}
    scene = trimesh.load_scene(path, process=False, skip_materials=True)
    transform, key = scene.graph["boot.008_0"]
    paint = scene.geometry[key].apply_transform(transform).apply_scale(1000)
    mesh = paint.copy().apply_transform(_up_matrix("+y"))
    paint.merge_vertices(merge_tex=True, merge_norm=True)
    comp = trimesh.graph.connected_component_labels(paint.face_adjacency, len(paint.faces))
    yz = np.stack(np.meshgrid(np.linspace(-250, 100, 65), np.linspace(-150, 550, 65), indexing='ij'), -1)
    for side, sign in [('left', -1.), ('right', 1.)]:
        origin = np.zeros((65**2, 3))
        origin[:, 1:] = yz.reshape(-1, 2)
        origin[:, 0] = paint.bounds[int(sign > 0), 0]
        rays = np.zeros_like(origin)
        rays[:, 0] = -sign
        hits, ids, faces = paint.ray.intersects_location(origin, rays, multiple_hits=False)
        if len(ids) != len(origin) or len(np.unique(comp[faces])) != 1:
            raise ValueError(f"{side} window crosses a panel gap")
        grids[side] = trimesh.transform_points(hits[np.argsort(ids)], _up_matrix("+y")).reshape(65, 65, 3)
    return grids, mesh


def _errors(delta):
    d = np.linalg.norm(delta, axis=-1)
    return dict(samples=d.size, rmsMm=float(np.sqrt(np.mean(d**2))), p99Mm=float(np.percentile(d, 99)),
                peakMm=float(d.max()), withinHalfMm=float(np.mean(d <= .5)))


def _views(grid):
    a, b = (grid[-1]-grid[0]).mean(0), (grid[:, -1]-grid[:, 0]).mean(0)
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    u = a / np.linalg.norm(a)
    v = np.cross(n, u)
    return [(n, u), (n, v)]


def _sample_chart(mesh, grid, support, t):
    """Cast parallel rays in the original panel's depth direction."""
    xyz = support(t, t)
    axis = np.argmin(np.ptp(grid.reshape(-1, 3), axis=0))
    coords = [i for i in range(3) if i != axis]
    bounds = grid.reshape(-1, 3)[:, coords]
    if np.any((xyz[..., coords] < bounds.min(0)) | (xyz[..., coords] > bounds.max(0))):
        raise ValueError("rectangle extends outside the original paint window")
    ray = np.zeros((t.size**2, 3))
    sign = np.sign(grid[len(grid)//2, len(grid)//2, axis] - mesh.bounds[:, axis].mean())
    ray[:, axis] = -sign
    origin = xyz.reshape(-1, 3).copy()
    origin[:, axis] = mesh.bounds[int(sign > 0), axis]
    hits, ids, _ = mesh.ray.intersects_location(origin, ray, multiple_hits=False)
    if len(ids) != len(origin):
        raise ValueError("missing chart samples")
    return hits[np.argsort(ids)].reshape(xyz.shape)


def _trial(grid, mesh, h, tol):
    g = grid[::2, ::2]
    mid = len(g)//2
    region = g[mid-h:mid+h+1, mid-h:mid+h+1]
    row = dict(intervals=2*h, candidates=[])
    t = np.linspace(0., 1., 65)
    views = _views(region)
    # Leave 3/8 of each span on either side for a C2 transition. Choose
    # the primitive by its blended field, never by held-out accuracy.
    cuts = (.375, .625)
    best = None
    for kind in meshprimitive.KINDS:
        snap = meshprimitive.fit_primitive(region, tol, kinds=[kind], diagnostics=row["candidates"])
        if snap is None:
            continue
        candidate = row["candidates"][-1]
        try:
            uv = snap.uv(region).reshape(-1, 2)
            target = snap.surface(uv.min(0), uv.max(0))
            measured = _sample_chart(mesh, grid, target, t)
            source = S.fit_panel(measured[::2, ::2], tol/2, (6, 6), degree=5)
            target = snapblend.place_target(source, target, u=cuts, v=cuts)
            whole, patches, bound = snapblend.reblend(source, target, u=cuts, v=cuts, tolerance=tol)
        except ValueError as e:
            candidate.update(rejected=str(e))
            continue
        train = _errors((whole(t, t) - measured)[::2, ::2])
        if train["peakMm"] > tol:
            candidate.update(rejected="outside source band on training grid")
            continue
        field = reflection.measure_panel(whole, views=views)
        candidate.update(fieldRms=field["fieldRms"], movementBoundMm=bound)
        if best is None or field["fieldRms"] < row["fieldAfter"]["fieldRms"]:
            before = reflection.measure_panel(source, views=views)
            row.update(kind=kind, movementBoundMm=bound, fieldBefore=before, fieldAfter=field,
                       before=_errors((source(t, t) - measured)[::2, ::2]), after=train)
            best = source, whole, patches, measured, target
    return row, best


def _verify_snap(path, result):
    _, whole, patches, measured, target = result
    faces = sum(patches, [])
    with stepedit._quiet():
        S.write_step(S.sew(faces), path, full_precision=True)
    model = stepedit.Model.read(path)
    order = stepedit._face_map([p.face() for p in faces], model.faces)
    q = classa.check(model.shape, grid=72, samples=65, detail=True)
    if order is None or q["counts"]["graded"] != 12 or q["counts"]["singularFaces"]:
        raise RuntimeError("lost a blended face or seam during STEP exchange")
    read = [stepedit.to_surface(model.faces[i], nurbs=True)[0] for i in order]
    # Map the nine normalized charts back onto the common 65 x 65 grid.
    t = np.linspace(0., 1., 65)
    local = [np.linspace(0., 1., width+1)[:end] for width, end in ((24, -1), (16, -1), (24, None))]
    sample = np.vstack([np.hstack([read[3*i+j](u, v) for j, v in enumerate(local)]) for i, u in enumerate(local)])
    np.testing.assert_allclose(sample, whole(t, t), atol=1e-7, rtol=0)
    np.testing.assert_allclose(sample[24:41, 24:41], target(t[24:41], t[24:41]), atol=1e-7, rtol=0)
    return dict(grade=q["class"], joins=q["counts"]["graded"],
                wiggles=sum(bool(f["wiggle"]) for f in q["faceMetrics"]),
                peakG2=max(e["G2"] for e in q["edges"]),
                held=_errors((sample-measured)[1::2, 1::2]))


def _snap(grid, mesh, name, out):
    trials = []
    # Search concentric regions at the original sample pitch. Require
    # at least six intervals to check the fitted quintic in each direction.
    for h in range(16, 2, -1):
        row, result = _trial(grid, mesh, h, .5)
        trials.append(row)
        if result is not None:
            row["readback"] = _verify_snap(out / f"{name}-blend.step", result)
            check = row["readback"]
            row["recommend"] = bool(check["grade"] in ("A", "A+") and check["held"]["peakMm"] <= .5
                                    and row["fieldAfter"]["fieldRms"] <= row["fieldBefore"]["fieldRms"])
            return trials, result[:2]
    return trials, None


def _sheet(pairs, path, titles):
    """Use the same camera, lighting axis and phase for each pair."""
    import matplotlib.pyplot as plt
    from .. import raster, surfacequality

    fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 3.65*len(pairs)), squeeze=False, facecolor="#101821")
    for row, (label, pair) in enumerate(pairs.items()):
        points = pair[0].poles
        (n, u), (_, v) = _views(points)
        cam = raster.Camera(direction=n, up=u, width=900, height=490)
        cam.fit(points)
        for i, face in enumerate(pair):
            image = surfacequality.zebra_surface(face, cam, stripes=96, axis=v, spline_normals=True,
                                                 background=(16, 24, 33))
            ax = axes[row, i]
            ax.imshow(image)
            ax.set_axis_off()
            ax.set_title(f"{label.replace('_', ' ').title()}   /   {titles[i]}", color="#cee7ef", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=146)
    plt.close(fig)


def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    grids, mesh = paint_windows(path)
    results, blends = {}, {}
    for name, grid in grids.items():
        start = perf_counter()
        trials, blend = _snap(grid, mesh, name, out)
        results[name] = dict(trials=trials, seconds=perf_counter()-start)
        if blend:
            blends[name] = blend
        print(name, trials[-1].get("kind"), trials[-1].get("recommend", False), flush=True)
    (out/"report.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if blends:
        _sheet(blends, out/"blends.png", ("Local quintic", "Primitive trial with G2 transitions"))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.glb, args.out)
