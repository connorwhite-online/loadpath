"""Compare open patches at matched RMS on the PlayCanvas Porsche 911 Carrera 4S.

Install loadpath[surface] and run with the GLB path and an output directory.
Source https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb
The four rectangles lie inside panels. They do not test panel joins.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import struct
import time

import DracoPy
import numpy as np

from loadpath import classa, surfacing as S


# Primitive indices and rectangular windows in the asset's local Z-up frame.
WINDOWS = {
    "hood": ([39, 42, 43], -.65, .65, -3., -1.6),
    "roof": ([25, 39, 42, 43], -.6, .6, 0., 1.45),
    "windshield": ([1], -.75, .75, -1.15, -.48),
    "rear_glass": ([0], -.6, .6, 1.85, 2.55),
}


def samples(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa":
        raise ValueError("The panel windows require the pinned GLB in this script's docstring")
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:end])
    data = raw[end + 8:]
    triangles = {}
    for idx in set(i for ids, *_ in WINDOWS.values() for i in ids):
        primitive = doc["meshes"][idx]["primitives"][0]
        view = doc["bufferViews"][primitive["extensions"]["KHR_draco_mesh_compression"]["bufferView"]]
        start = view.get("byteOffset", 0)
        mesh = DracoPy.decode(data[start:start + view["byteLength"]])
        node = next(j for j, v in enumerate(doc["nodes"]) if v.get("mesh") == idx)
        parent = next(v for v in doc["nodes"] if node in v.get("children", []))
        triangles[idx] = mesh.points.astype(float)[mesh.faces] + parent.get("translation", [0, 0, 0])
    mm = doc["nodes"][0]["scale"][0] * 1000
    return {name: mm * _grid(np.concatenate([triangles[i] for i in ids]), *bounds)
            for name, (ids, *bounds) in WINDOWS.items()}


def _grid(tri, xmin, xmax, ymin, ymax):
    """Topmost vertical intersection. Visit just the grid points under each triangle's bounds."""
    x, y = np.linspace(xmin, xmax, 97), np.linspace(ymin, ymax, 97)
    z = np.full((len(x), len(y)), -np.inf)
    a, b, c = tri.transpose(1, 0, 2)
    d, e = b - a, c - a
    det = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    left, bottom, _ = tri.min(1).T
    right, top, _ = tri.max(1).T
    ix, jx = x.searchsorted(left), x.searchsorted(right, side="right")
    iy, jy = y.searchsorted(bottom), y.searchsorted(top, side="right")
    for k in np.flatnonzero((ix < jx) & (iy < jy) & (det != 0)):
        rows, cols = slice(ix[k], jx[k]), slice(iy[k], jy[k])
        u, v = x[rows, None] - a[k, 0], y[None, cols] - a[k, 1]
        s = (u * e[k, 1] - v * e[k, 0]) / det[k]
        t = (v * d[k, 0] - u * d[k, 1]) / det[k]
        h = np.where((s >= 0) & (t >= 0) & (s + t <= 1), a[k, 2] + s*d[k, 2] + t*e[k, 2], -np.inf)
        z[rows, cols] = np.maximum(z[rows, cols], h)
    if not np.isfinite(z).all():
        raise ValueError("Panel window contains uncovered samples")
    return np.stack([*np.meshgrid(x, y, indexing="ij"), z], axis=-1)


def compare(grids, out):
    out.mkdir(exist_ok=True)
    rows = []
    for panel, dense in grids.items():
        train = dense[::2, ::2]
        unseen = np.ones(dense.shape[:2], bool)
        unseen[::2, ::2] = False
        baseline = S.fit_surface(train)
        error = baseline.grid(*train.shape[:2])[2] - train
        budget = float(np.sqrt(np.mean(np.sum(error**2, axis=2))))
        fits = {"before": partial(S.fit_surface, train),
                "after": partial(S.fit_panel, train, budget, poles=(16, 16))}
        surfaces = {method: fit() for method, fit in fits.items()}
        times = {method: [] for method in fits}
        for _ in range(7):
            for method, fit in fits.items():
                t = time.perf_counter()
                surfaces[method] = fit()
                times[method].append(1000 * (time.perf_counter() - t))
        for method, s in surfaces.items():
            path = out / f"{panel}-{method}.step"
            S.write_step(s, path)
            q = classa.check_file(path, grid=36, detail=True)
            face = q["faceMetrics"][0]
            d = np.linalg.norm(s.grid(*dense.shape[:2])[2] - dense, axis=2)
            train_rms = float(np.mean(d[~unseen]**2)**0.5)
            row = dict(panel=panel, method=method, fitRMS=train_rms, testRMS=float(np.mean(d[unseen]**2)**0.5),
                       testMax=float(d[unseen].max()), cvEnergy=face["cvEnergy"], extrema=face["extrema"],
                       grade=q["class"], medianFitMs=float(np.median(times[method])))
            rows.append(row)
            print(row, flush=True)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare(samples(args.model), args.out)
