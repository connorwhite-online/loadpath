"""Sample four panel interiors from PlayCanvas's Porsche 911 Carrera 4S.

Source (requires DracoPy and a trimesh version with Draco support):
https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

These are measurements of the triangulated skin, not a reference CAD model.
The windows below are in mesh-local coordinates, inside the panel seams.
Sample paint and glass separately so the clear coat, trim and shadow plane
cannot obscure them. Use the scene's transforms and glTF metres for scale.
"""
import numpy as np

from ..exterior import _up_matrix


# Panel, scene node, transverse half-width, front and rear limits.
_WINDOWS = (
    ("roof", "boot.008_0", 0.80, 0.00, 1.25),
    ("hood", "boot.008_0", 0.70, -3.20, -1.60),
    ("windshield", "windshield_0", 0.85, -1.20, -0.40),
    ("rear_glass", "window_rear_0", 0.75, 1.80, 2.60),
)


def panels(path, n=33):
    """Return each panel as an (n, n, 3) grid in mm, across then along, z up."""
    import trimesh
    from trimesh.ray.ray_triangle import RayMeshIntersector

    scene = trimesh.load_scene(path, process=False, skip_materials=True)
    result = {}
    for name, node, width, front, rear in _WINDOWS:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        x, y = np.meshgrid(np.linspace(-width, width, n), np.linspace(front, rear, n), indexing="ij")
        origins = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, mesh.bounds[1, 2] + mesh.scale)))
        # Use the same double-precision intersection even when Embree is installed.
        hits, rays, _ = RayMeshIntersector(mesh).intersects_location(
            origins, np.tile([0., 0., -1.], (x.size, 1)), multiple_hits=False)
        if len(rays) != x.size:
            raise ValueError(f"{name}: {x.size - len(rays)} of {x.size} rays missed the panel")
        points = np.empty_like(origins)
        points[rays] = trimesh.transform_points(hits, _up_matrix("+y") @ transform)
        result[name] = points.reshape(n, n, 3) * 1000
    return result


def _median_ms(fn, repeats=7):
    from time import perf_counter
    result = fn()  # warm caches first
    times = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        times.append(perf_counter() - start)
    return result, float(np.median(times) * 1000)


def benchmark(path, out, rms=0.25):
    """Compare the freeform default, equal-RMS fairing and a user budget."""
    import json
    from pathlib import Path
    from .. import classa, freeform, surfacing as S
    from ..step import read_step

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results, surfaces = {}, {}
    for name, grid in panels(path).items():
        train = grid[::2, ::2]
        test = np.ones(grid.shape[:2], bool)
        test[::2, ::2] = False
        results[name], surfaces[name] = {}, {}
        baseline = freeform._surface({"points": train})
        matched = np.linalg.norm(baseline.grid(*train.shape[:2])[2] - train) / np.sqrt((~test).sum())
        for mode, fit in (
            ("default", lambda: freeform._surface({"points": train})),
            ("matched", lambda: S.fit_panel(train, matched)),
            ("budget", lambda: S.fit_panel(train, rms)),
        ):
            s, fit_ms = _median_ms(fit)
            surfaces[name][mode] = s
            d = np.linalg.norm(s.grid(*grid.shape[:2])[2] - grid, axis=2)
            step = out / f"{name}-{mode}.step"
            S.write_step(s, step)
            shape = read_step(step)
            rep, check_ms = _median_ms(lambda: classa.check(shape, grid=36, detail=True))
            face, = rep["faceMetrics"]
            results[name][mode] = dict(
                fitMs=fit_ms, checkMs=check_ms, trainRms=float(np.sqrt(np.mean(d[~test] ** 2))),
                testRms=float(np.sqrt(np.mean(d[test] ** 2))), testMax=float(d[test].max()),
                cvEnergy=float(face["cvEnergy"]), extrema=int(face["extrema"]),
                pass36=rep["pass"], pass12=classa.check(shape)["pass"])
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    _sheet(surfaces, results, out / "zebra.png", rms)
    return results


def _sheet(surfaces, results, path, rms):
    import matplotlib.pyplot as plt
    import trimesh
    from ..raster import Camera
    from ..surfacequality import zebra_image

    fig, axes = plt.subplots(len(surfaces), 3, figsize=(14, 14), facecolor="#e4ebef")
    for row, (name, fits) in enumerate(surfaces.items()):
        # Same regular tessellation and camera for all three fits. No
        # additional normal smoothing that might hide the fitted ripple.
        n = 161
        i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()[:, None]
        faces = np.vstack([i + [0, n, n + 1], i + [0, n + 1, 1]])
        cam = Camera(direction=[0, 0, -1], width=720, height=460)
        for col, (mode, s) in enumerate(fits.items()):
            mesh = trimesh.Trimesh(s.grid(n, n)[2].reshape(-1, 3), faces, process=False)
            img = zebra_image(mesh, cam, stripes=64, axis=[1, .35, 0], smooth=0, background=(228, 235, 239))
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_axis_off()
            f = results[name][mode]
            label = "extremum" if f["extrema"] == 1 else "extrema"
            ax.set_title(f"{name.replace('_', ' ').title()}    /    {f['extrema']} {label}    /    "
                         f"{f['testRms']:.3f} mm", fontsize=11, color="#203746")
    for col, label in enumerate(("Freeform default", "Matched RMS", f"{rms:g} mm RMS budget")):
        fig.text((col + .5) / 3, .92, label, fontsize=16, ha="center", weight="bold", color="#203746")
    fig.suptitle("Porsche 911 Carrera 4S    /    Panel interiors", fontsize=22, color="#203746")
    fig.text(.5, .025, "64 strip lights    /    Worst section on a 36 × 36 STEP check    /    "
             "RMS on 800 withheld samples per panel", ha="center", fontsize=12, color="#315b70")
    fig.subplots_adjust(left=.01, right=.99, bottom=.05, top=.88, wspace=.03, hspace=.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--out", default="porsche-check")
    parser.add_argument("--rms", type=float, default=.25)
    args = parser.parse_args()
    benchmark(args.glb, args.out, args.rms)
