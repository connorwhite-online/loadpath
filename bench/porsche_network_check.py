"""Fresh GLB rays against exported four-patch Porsche STEP networks.

python bench/porsche_network_check.py porsche.glb before/ after/ > check.json
python bench/porsche_network_check.py porsche.glb --bounded before/ after/
python bench/porsche_network_check.py porsche.glb --bounded both/

By default each directory contains *-joint.step. With --bounded, compare
the first directory's *-joint.step to *-bounded.step in the last directory.

Reuse only the benchmark's panel windows. Draw uniform projected positions,
not surface-area samples. Report both error at matching XY and distance to
the nearest of the four bounded STEP surfaces. All lengths are millimetres.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from loadpath import classa, step
from loadpath.benchmarks.porsche import _WINDOWS


def sample(scene, node, width, front, rear, rng, count):
    transform, key = scene.graph[node]
    mesh = scene.geometry[key]
    xy = rng.uniform([-width, front], [width, rear], size=(count, 2))
    origins = np.column_stack((xy, np.full(count, mesh.bounds[1, 2] + mesh.scale)))
    hits, rays, _ = mesh.ray.intersects_location(origins, np.broadcast_to([0., 0., -1.], origins.shape),
                                                  multiple_hits=False)
    if len(np.unique(rays)) != count:
        raise ValueError(f"{node}: missing GLB samples")

    def world(points):
        # glTF metres, Y up. Preserve each node's own offset and scale.
        return trimesh.transform_points(points, transform)[:, [0, 2, 1]] * [1000, -1000, 1000]

    bounds = world([[-width, front, 0], [width, rear, 0]])[:, :2]
    return world(hits[np.argsort(rays)]), bounds


def errors(path, points, bounds):
    from OCP.BRepTools import BRepTools

    faces = classa._topology(step.read_step(str(path)))[0]
    if len(faces) != 4:
        raise ValueError(f"{path}: expected four faces")
    fixed = np.full(len(points), np.inf)
    patches = []
    for face in faces:
        surface = classa._face_eval(face)
        uv = np.array(BRepTools.UVBounds_s(face)).reshape(2, 2).T
        lo, hi = surface.derivs(uv, order=0)[0, 0][:, :2]
        extent = (bounds[1] - bounds[0]) / 2
        corner = np.rint((lo - bounds[0]) / extent)
        expected = bounds[0] + (corner + np.arange(2)[:, None]) * extent
        if not np.allclose([lo, hi], expected, atol=1e-6, rtol=0):
            raise ValueError(f"{path}: patch origin, orientation or size differs from the GLB")
        scale = (uv[1] - uv[0]) / (hi - lo)
        inside = ((points[:, :2] >= lo) & (points[:, :2] <= hi)).all(axis=1)
        p = points[inside]
        q = surface.derivs(uv[0] + (p[:, :2] - lo) * scale, order=0)[0, 0]
        if not np.allclose(p[:, :2], q[:, :2], atol=1e-6, rtol=0):
            raise ValueError(f"{path}: expected a height field over GLB coordinates")
        fixed[inside] = np.minimum(fixed[inside], np.linalg.norm(p - q, axis=1))
        patches.append((surface, uv[0], scale, lo, hi))
    if not np.isfinite(fixed).all():
        raise ValueError(f"{path}: STEP does not cover the GLB window")

    nearest = fixed.copy()
    for surface, origin, scale, lo, hi in patches:
        # Another patch can win near a seam. Its projected rectangle
        # gives a lower bound on the distance, even for a loose face.
        start = np.clip(points[:, :2], lo, hi)
        ids = np.flatnonzero(np.linalg.norm(start - points[:, :2], axis=1) <= nearest)
        xy = start[ids]
        # For a shallow height field z=f(x,y), a closest point satisfies
        # xy = clip(p.xy - (f - p.z) grad f). Stop each ray separately,
        # using this projected residual even when taking a faster step.
        for _ in range(50):
            p = points[ids]
            d = surface.derivs(origin + (xy - lo) * scale, order=1)
            q = d[0, 0]
            grad = np.column_stack((d[1, 0][:, 2], d[0, 1][:, 2])) * scale
            dz = q[:, 2:] - p[:, 2:]
            update = np.clip(p[:, :2] - dz * grad, lo, hi)
            done = (np.abs(update - xy) < 1e-7).all(axis=1)
            finished = ids[done]
            distance = np.linalg.norm(p[done] - q[done], axis=1)
            nearest[finished] = np.minimum(nearest[finished], distance)
            if done.all():
                break
            # Project p onto the local tangent plane (Gauss-Newton).
            # Outside the rectangle keep the clipped fixed-point step,
            # since clipping an oblique projection can slide along a seam.
            height = dz + (grad * (p[:, :2] - xy)).sum(axis=1, keepdims=True)
            trial = p[:, :2] - grad * height / (1 + (grad * grad).sum(axis=1, keepdims=True))
            inside = ((trial >= lo) & (trial <= hi)).all(axis=1)
            update[inside] = trial[inside]
            ids, xy = ids[~done], update[~done]
        else:
            raise ValueError(f"{path}: closest-point iteration failed")
    return {"sameXY": stats(fixed, points), "nearest": stats(nearest, points)}


def stats(error, points):
    return dict(rmsMm=float(np.sqrt(np.mean(error**2))), p95Mm=float(np.percentile(error, 95)),
                p99Mm=float(np.percentile(error, 99)), maxMm=float(error.max()),
                fractionOverHalfMm=float(np.mean(error > .5)), worstSourceXYZmm=points[error.argmax()].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--bounded", action="store_true", help="compare joint and bounded STEP networks")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17329)
    args = parser.parse_args()
    if args.bounded:
        if len(args.directories) > 2:
            parser.error("--bounded takes one or two directories")
        fits = {"joint": (args.directories[0], "joint"), "bounded": (args.directories[-1], "bounded")}
    else:
        fits = {str(folder): (folder, "joint") for folder in args.directories}
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if hashlib.sha256(args.glb.read_bytes()).hexdigest() != "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa":
        parser.error("expected the pinned PlayCanvas Carrera GLB")
    rng = np.random.default_rng(args.seed)
    scene = trimesh.load_scene(args.glb, process=False, skip_materials=True)
    results = {}
    for name, *window in _WINDOWS:
        points, bounds = sample(scene, *window, rng, args.samples)
        results[name] = {"boundsXYmm": bounds.tolist(), "fits": {
            key: errors(folder / f"{name}-{mode}.step", points, bounds)
            for key, (folder, mode) in fits.items()}}
    print(json.dumps(dict(seed=args.seed, samplesPerPanel=args.samples, panels=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
