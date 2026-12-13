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


def benchmark(path, out, rms=0.25, *, joins=False):
    """Compare the freeform default, equal-RMS fairing and a user budget."""
    import json
    from pathlib import Path
    from .. import classa, freeform, surfacing as S
    from ..step import read_step

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results, surfaces = {}, {}
    grids = panels(path)
    for name, grid in grids.items():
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
    if joins:
        _joined_panels(grids, out, rms)
    return results


def _sheet(surfaces, results, path, rms):
    import matplotlib.pyplot as plt
    from ..raster import Camera
    from ..surfacequality import zebra_surface

    fig, axes = plt.subplots(len(surfaces), 3, figsize=(14, 14), facecolor="#e4ebef")
    for row, (name, fits) in enumerate(surfaces.items()):
        cam = Camera(direction=[0, 0, -1], width=720, height=460)
        for col, (mode, s) in enumerate(fits.items()):
            img = zebra_surface(s, cam, stripes=64, axis=[1, .35, 0], background=(228, 235, 239))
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


def _joined_panels(grids, out, rms):
    """Compare G2 and C3 on the same two independently fitted cubic
    halves, then raise the degree at fixed pole count for C3. The split
    is a test joint within the panel, not a vehicle part line.
    """
    import json
    from .. import classa, step, stepedit, surfaceedit, surfacing

    results, pairs = {}, {}
    for name, grid in grids.items():
        mid = len(grid) // 2
        halves = (grid[:mid + 1], grid[mid:])

        def fit(degree):
            return [[surfacing.fit_panel(h[::2, ::2], rms, poles=(mid // 2 + 1, 12), degree=degree)]
                    for h in halves]

        fitted = {d: _median_ms(lambda: fit(d)) for d in (3, 5)}
        results[name], pairs[name] = {}, {}
        for mode, continuity, degree in (("G2", "G2", 3), ("C3", "C3", 3), ("C3-quintic", "C3", 5)):
            fits, fit_ms = fitted[degree]
            match, ms = _median_ms(lambda: surfaceedit.match_all(fits, continuity))
            shape = surfacing.sew([row[0] for row in match["surfaces"]])
            path = out / f"{name}-{mode}.step"
            with stepedit._quiet():
                surfacing.write_step(shape, path)
            back = step.read_step(path)
            report = classa.check(back, target="A+", samples=64, grid=36, detail=True)
            if not match["ok"] or report["counts"]["graded"] != 1 or report["counts"]["openEdges"] != 6:
                raise RuntimeError(f"{path}: expected one matched seam and six outer edges")
            edge, = report["edges"]
            pair = [stepedit.to_surface(f, nurbs=True)[0] for f in classa._topology(back)[0]]
            pair.sort(key=lambda s: s.poles[:, :, 0].mean())
            pairs[name][mode] = pair
            # Keep the split row once. As on the single face, withhold
            # every other row and column, including points on the join.
            left, right = [s.grid(*h.shape[:2])[2] for s, h in zip(pair, halves)]
            d = np.linalg.norm(np.concatenate([left[:-1], right]) - grid, axis=2)
            test = np.ones_like(d, dtype=bool)
            test[::2, ::2] = False
            results[name][mode] = dict(
                degree=degree, fitPairMs=fit_ms, joinMs=ms, grade=report["class"], maxMove=match["moved"]["max"],
                meanCvEnergy=float(np.mean([f["cvEnergy"] for f in report["faceMetrics"]])),
                testRms=float(np.sqrt(np.mean(d[test] ** 2))), testMax=float(d[test].max()),
                **{key: edge[key] for key in ("G0", "G1", "G2", "G3", "stripeKink", "combKink")})
    (out / "joins.json").write_text(json.dumps(results, indent=2) + "\n")
    _join_sheet(pairs, results, out / "joins.png")


def _join_sheet(pairs, results, path):
    """Top view and the normal curvature of the central transverse section.
    A comb slope break can be hard to see in the reflections alone.
    """
    import matplotlib.pyplot as plt
    from ..raster import Camera
    from ..surfacequality import zebra_surface

    labels = ("Cubic G2", "Cubic C3", "Quintic C3")
    colors = ("#bc521a", "#536bae", "#067568")
    fig, axes = plt.subplots(len(pairs), 4, figsize=(20, 13), facecolor="#eef3f5")
    fig.suptitle("Porsche 911 Carrera 4S    /    Joins across the panel centre", fontsize=21, color="#203746")
    for row, (name, modes) in enumerate(pairs.items()):
        cam = Camera(direction="top", width=720, height=420)
        cam.fit(np.concatenate([s.poles for pair in modes.values() for s in pair]))
        ax = axes[row, -1]
        ax.set_facecolor("white")
        ax.axvline(0, color="#9daab4", lw=1, ls=":")
        for col, (mode, pair) in enumerate(modes.items()):
            left, right = [zebra_surface(s, cam, stripes=64, axis=[1, .35, 0]) for s in pair]
            tile = axes[row, col]
            tile.imshow(np.minimum(left, right))
            tile.set_axis_off()
            r = results[name][mode]
            tile.set_title(f"{name.replace('_', ' ').title()}    /    {r['grade']}    /    "
                           f"{r['testRms']:.3f} mm", color="#203746", fontsize=12)
            for index, s in enumerate(pair):
                t = np.linspace(0, 1, 301)
                du = s.derivative(t, .5, du=1)[:, 0]
                normal = np.cross(du, s.derivative(t, .5, dv=1)[:, 0])
                normal /= np.linalg.norm(normal, axis=1, keepdims=True)
                k = (normal * s.derivative(t, .5, du=2)[:, 0]).sum(1) / (du * du).sum(1)
                x = s(t, .5)[:, 0, 0]
                ax.plot(x - x[-1 if index == 0 else 0], 1000 * k, lw=2, color=colors[col])
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=9, colors="#315b70")
        kink = max(results[name][m]['combKink'] for m in ('C3', 'C3-quintic'))
        label = "< 0.0001°" if kink < .0001 else f"{kink:.4f}°"
        ax.set_title(f"Worst comb kink    /    {results[name]['G2']['combKink']:.2f}° → {label}",
                     fontsize=12, color="#203746")
    for col, (label, color) in enumerate(zip((*labels, "Normal curvature  (1/m)"), (*colors, "#203746"))):
        fig.text((col + .5) / 4, .92, label, fontsize=16, ha="center", weight="bold", color=color)
    fig.text(.5, .022, "Two fitted halves    /    Reopened STEP grade and withheld RMS    /    "
             "Centre section, distance from the join in mm", ha="center", fontsize=12, color="#315b70")
    fig.subplots_adjust(left=.025, right=.975, bottom=.065, top=.87, wspace=.16, hspace=.41)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--out", default="porsche-check")
    parser.add_argument("--rms", type=float, default=.25)
    parser.add_argument("--joins", action="store_true", help="compare cubic G2, cubic C3 and quintic C3 joins of independently fitted halves")
    args = parser.parse_args()
    benchmark(args.glb, args.out, args.rms, joins=args.joins)
