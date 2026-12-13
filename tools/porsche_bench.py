"""Compare open panel fits on the PlayCanvas Porsche by Karol Miklas (CC BY-SA 4.0).
Run with the surface extra and OPENBLAS_NUM_THREADS=1. Input from
https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

The rectangles are in the asset's Y-up world frame, converted to mm. The roof
includes the break near the windscreen. The grade covers each face alone.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import trimesh

from loadpath import classa, surfacing


def paint(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa":
        raise ValueError("expected the pinned Porsche GLB from the module docstring")
    import DracoPy  # noqa: F401  fail before loading zero-filled accessors without the decoder
    scene = trimesh.load_scene(path, skip_materials=True)
    parts = []
    # All seven primitives using the exterior paint material, excluding glass and trim.
    for node in ("boot.008", "boot.005", "boot.002", "boot.001", "Plane.004", "Plane.003", "Plane.002"):
        matrix, key = scene.graph[node + "_0"]
        parts.append(scene.geometry[key].copy().apply_transform(matrix))
    return trimesh.util.concatenate(parts).apply_scale(1000)


def sample(mesh, half_width, start, end):
    x, z = np.meshgrid(np.linspace(-15 - half_width, -15 + half_width, 81),
                       np.linspace(start, end, 81), indexing="ij")
    origins = np.column_stack([x.ravel(), np.full(x.size, 1000), z.ravel()])
    hit, i, _ = mesh.ray.intersects_location(origins, np.tile([0, -1, 0], (x.size, 1)), multiple_hits=False)
    if len(i) != x.size:
        raise ValueError("incomplete panel sample")
    return hit[np.argsort(i)].reshape(81, 81, 3)


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def zebra(surface, path):
    """Orthographic +Y view, stripe pitch 4 degrees, same light for all fits."""
    from PIL import Image
    from scipy.ndimage import zoom

    X = surface.grid(301, 301)[2]
    n = np.cross(np.gradient(X, axis=1, edge_order=2), np.gradient(X, axis=0, edge_order=2))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    r = 2 * n[:, :, 1:2] * n - [0, 1, 0]
    angle = np.arctan2(r[:, :, 0] * 0.5 + r[:, :, 2] * np.cos(np.pi / 6), r[:, :, 1])
    width = 1000
    height = round(width * np.ptp(X[:, :, 0]) / np.ptp(X[:, :, 2]))
    phase = zoom(angle, (2 * height / len(X), 2 * width / len(X))) * 360 / 4
    stripes = Image.fromarray(np.where(np.cos(phase) > 0, 240, 16).astype(np.uint8))
    stripes.resize((width, height), Image.Resampling.LANCZOS).save(path)


def compare(X, prefix):
    train = X[::2, ::2]
    baseline = surfacing.fit_surface(train, poles=(12, 12), degree=5)
    tol = rms(baseline.grid(41, 41)[2] - train)
    fits = {"before": lambda: surfacing.fit_surface(train, poles=(12, 12), degree=5),
            "after": lambda: surfacing.fit_panel(train, tol, degree=5)}
    surfaces = {key: fit() for key, fit in fits.items()}
    times = {key: [] for key in fits}
    for trial in range(20):
        for key in (list(fits) if trial % 2 else list(reversed(fits))):
            start, cpu = perf_counter(), process_time()
            s = fits[key]()
            times[key].append((perf_counter() - start, process_time() - cpu))
            surfaces[key] = s
    report = {}
    for key, s in surfaces.items():
        path = str(prefix) + "_" + key + ".step"
        zebra(s, Path(path).with_suffix(".png"))
        surfacing.write_step([s.face()], path)
        check = classa.check_file(path, grid=36, detail=True)
        face = check["faceMetrics"][0]
        delta = s.grid(81, 81)[2][1::2, 1::2] - X[1::2, 1::2]
        wall, cpu = np.median(times[key], axis=0) * 1000
        report[key] = dict(grade=check["class"], cvEnergy=face["cvEnergy"], extrema=face["extrema"],
                           trainRmsMm=rms(s.grid(41, 41)[2] - train), testRmsMm=rms(delta),
                           testMaxMm=float(np.linalg.norm(delta, axis=-1).max()), medianMs=wall, cpuMs=cpu)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mesh = paint(args.glb)
    results = {name: compare(sample(mesh, *bounds), args.out / name)
               for name, bounds in [("roof", (440, -750, 150)), ("hood", (410, 1060, 1810))]}
    data = json.dumps(results, indent=2, allow_nan=False)
    (args.out / "benchmark.json").write_text(data + "\n")
    print(data)
