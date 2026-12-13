"""Repeat the Carrera panel evaluation in docs/RESURFACE.md.

Pass the pinned GLB as a local file. A wider hood crop is a negative
control: a single faired panel should not follow the wipers.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from loadpath import classa, step
from loadpath.__main__ import _surface_stdout
from loadpath.panel import panel_step

WINDOWS = {"roof": (-440, 410, -680, 80), "hood": (-365, 335, 1020, 1850),
           "hood-wipers": (-365, 335, 920, 1850)}
SHA256 = "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa"


def zebra(mesh, path, window):
    """Left: first-hit triangle normals. Right: analytic STEP normals.
    Same +Y orthographic camera, diagonal strip lights, 7.5 degree pitch.
    """
    from PIL import Image

    def stripes(n):
        x, y, z = n.T
        angle = np.arctan2(2*y*(.8*x + .6*z), 2*y*y - 1)
        return np.where(np.sin(48*angle + .5) > 0, 240, 20).astype(np.uint8)

    face = classa._topology(step.read_step(str(path)))[0][0]
    surface = classa._face_eval(face)
    x0, x1, z0, z1 = window
    # One pixel per millimetre. The panel's U follows Z and V follows X.
    w, h = x1 - x0, z1 - z0
    rows = []
    for block in np.array_split(np.arange(h), 32):
        u, v = np.meshgrid((block + .5)/h, (np.arange(w) + .5)/w, indexing="ij")
        uv = np.column_stack((u.ravel(), v.ravel()))
        origin = np.column_stack((x0 + w*uv[:, 1], np.full(len(uv), mesh.bounds[1, 1] + mesh.scale),
                                  z0 + h*uv[:, 0]))
        ids = mesh.ray.intersects_first(origin, np.broadcast_to([0., -1., 0.], origin.shape))
        if (ids < 0).any():
            raise ValueError("missing source rays")
        D = surface.derivs(uv)
        n = np.cross(D[1, 0], D[0, 1])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        rows.append(np.hstack([stripes(a).reshape(-1, w) for a in (mesh.face_normals[ids], n)]))
    Image.fromarray(np.vstack(rows)).save(path.with_suffix(".png"))


def main():
    import trimesh

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SHA256:
        p.error("expected the PlayCanvas Carrera GLB linked in docs/RESURFACE.md")
    args.out.mkdir(parents=True, exist_ok=True)

    def run(name):
        with _surface_stdout():
            return panel_step(args.source, args.out / (name + ".step"), view="+y", scale=1000,
                              window=WINDOWS[name], tolerance=.5)

    run("roof")  # warm imports, kernel and file cache
    results = {name: [] for name in WINDOWS}
    for _ in range(3):
        for name in WINDOWS:
            results[name].append(run(name))
    (args.out / "porsche-benchmark.json").write_text(json.dumps(results, indent=2, default=float))
    mesh = trimesh.load(args.source, force="mesh", process=False, skip_materials=True)
    mesh.apply_scale(1000)
    for name, runs in results.items():
        r = runs[0]
        print(name, "pass" if r["ok"] else "fail", r["fit"]["poles"], r["validation"],
              "median seconds", round(median(t["seconds"] for t in runs), 3))
        if name != "hood-wipers":
            zebra(mesh, args.out / (name + ".step"), WINDOWS[name])
    return int(any(r["ok"] != (name != "hood-wipers") for name, runs in results.items() for r in runs))


if __name__ == "__main__":
    raise SystemExit(main())
