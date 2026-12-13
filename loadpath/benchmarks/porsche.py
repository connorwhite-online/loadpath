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


def _edge_probes(mesh, lo, hi, resolution):
    """Clip unique mesh edges to the local XY window and sample both ends and the span."""
    vertices = np.asarray(mesh.vertices)
    edges = np.asarray(mesh.edges)
    # Reject edges wholly outside any slab before sorting or dividing.
    x, y = vertices[edges, :2].transpose(1, 0, 2)
    keep = ((np.maximum(x, y) >= lo) & (np.minimum(x, y) <= hi)).all(axis=1)
    a, b = vertices[np.unique(np.sort(edges[keep], axis=1), axis=0)].transpose(1, 0, 2)
    delta = b[:, :2] - a[:, :2]
    # Parallel edges that survived overlap the slab for their entire length.
    left = np.zeros(len(a))
    right = np.ones(len(a))
    for axis in (0, 1):
        moving = delta[:, axis] != 0
        origin = a[moving, axis]
        t = (np.array([lo[axis], hi[axis]])[:, None] - origin) / delta[moving, axis]
        left[moving] = np.maximum(left[moving], t.min(axis=0))
        right[moving] = np.minimum(right[moving], t.max(axis=0))

    hit = left <= right
    length = np.linalg.norm(delta[hit] / (hi - lo), axis=1) * (right[hit] - left[hit])
    count = np.maximum(1, np.ceil(length * resolution).astype(int))
    edge = np.repeat(np.flatnonzero(hit), count + 1)
    start = np.cumsum(count + 1) - count - 1
    f = (np.arange(len(edge)) - np.repeat(start, count + 1)) / np.repeat(count, count + 1)
    # Affine combinations preserve the original endpoints for exact deduplication.
    t = ((1 - f) * left[edge] + f * right[edge])[:, None]
    points = (1 - t) * a[edge] + t * b[edge]
    points[:, :2] = np.clip(points[:, :2], lo, hi)  # roundoff at the window rim
    return np.unique(points, axis=0)


def _sample_panels(path, n, guards):
    import trimesh
    from ..panel import _heights

    scene = trimesh.load_scene(path, process=False, skip_materials=True)
    grids, probes = {}, {}
    for name, node, width, front, rear in _WINDOWS:
        transform, key = scene.graph[node]
        world = _up_matrix("+y") @ transform
        mesh = scene.geometry[key]
        lo, hi = np.array([-width, front]), np.array([width, rear])
        xy = np.stack(np.meshgrid(*np.linspace(lo, hi, n).T, indexing="ij"), axis=-1).reshape(-1, 2)
        hits = np.column_stack((xy, _heights(mesh, xy)))
        grids[name] = trimesh.transform_points(hits, world).reshape(n, n, 3) * 1000
        if guards:
            points = _edge_probes(mesh, lo, hi, (n - 1) // 2)
            uv = (points[:, :2] - lo) / (hi - lo)
            probes[name] = np.column_stack((uv, trimesh.transform_points(points, world) * 1000))
    return grids, probes


def panels(path, n=33):
    """Return each panel as an (n, n, 3) grid in mm, across then along, z up."""
    return _sample_panels(path, n, False)[0]


def guarded_panels(path, n=65):
    """Return grids and (u, v, x, y, z) edge probes by panel. XYZ in mm, z up.

    Each clipped triangle edge is sampled at most one training interval
    apart in normalized XY. Training uses every other row and column.
    """
    if n < 3 or n % 2 == 0:
        raise ValueError("guarded panels need an odd grid size of at least three")
    return _sample_panels(path, n, True)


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
    from ..surfacequality import zebra_surfaces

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
            tile = axes[row, col]
            tile.imshow(zebra_surfaces(pair, cam, stripes=64, axis=[1, .35, 0]))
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


def _join_metrics(patches, grid):
    """Compare corresponding parameters before sewing. Independent faces
    need not meet, so the STEP reader cannot infer their shared edges."""
    t = np.linspace(0, 1, 201)

    def sample(s, u, v):
        n = np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1)).reshape(-1, 3)
        return s(u, v).reshape(-1, 3), n / np.linalg.norm(n, axis=1, keepdims=True)

    edges = []
    for i in range(2):
        edges.append((sample(patches[0][i], 1, t), sample(patches[1][i], 0, t)))
        edges.append((sample(patches[i][0], t, 1), sample(patches[i][1], t, 0)))
    gap = max(np.linalg.norm(p - q, axis=1).max() for (p, _), (q, _) in edges)
    tilt = max(np.arctan2(np.linalg.norm(np.cross(n, m), axis=1), (n*m).sum(axis=1)).max()
               for (_, n), (_, m) in edges)
    # Cell centres are absent from both training sets and lie off every seam.
    n = (len(grid) - 1) // 4
    mid = (np.arange(n) + .5) / n
    predicted = np.vstack([np.hstack([s(mid, mid) for s in row]) for row in patches])
    d = np.linalg.norm(predicted - grid[1::2, 1::2], axis=2)
    return dict(gapMm=float(gap), tiltDeg=float(np.degrees(tilt)), testSamples=d.size,
                testRmsMm=float(np.sqrt(np.mean(d**2))), testMaxMm=float(d.max()))


def _join_zebra(patches, grid):
    """Orthographic +Z, 4° pitch. Sample each patch's own normal field,
    without blending the two normals on either side of a join."""
    from PIL import Image

    x, y = np.ptp(grid[:, :, :2], axis=(0, 1))
    w, h = np.rint(400 * np.array([x, y]) / max(x, y)).astype(int)
    u, v = [(np.arange(2*n) + .5) / (2*n) for n in (w, h)]
    light = np.radians(35)

    def stripes(s):
        n = np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        r = 2 * n[:, :, 2:3] * n - [0, 0, 1]
        angle = np.arctan2(r[:, :, 0]*np.sin(light) + r[:, :, 1]*np.cos(light), r[:, :, 2])
        return np.where(np.cos(90*angle) > 0, 240, 16).astype(np.uint8)

    pixels = np.vstack([np.hstack([stripes(s) for s in row]) for row in patches]).T
    return Image.fromarray(pixels).resize((2*w, 2*h), Image.Resampling.LANCZOS)


def benchmark_network(path, out, rms=0.25, *, peak=None, edge_peak=None):
    """Fit each panel as four independent or four jointly constrained faces.
    Same local net sizes. Independent fits each have their own RMS budget,
    joint fits spend one budget over all samples including each seam once.
    With peak, compare two joint fits with and without a pointwise limit.
    With edge_peak, 'joint' is the peak-limited grid fit and 'bounded'
    constrains grid and mesh edges at the tighter working limit. Extra
    samples constrain the peak without changing the grid's RMS weight.
    """
    import json
    from pathlib import Path
    from time import perf_counter, process_time
    from .. import classa, surfacing as S

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    if edge_peak is not None:
        if peak is None or not 0 < edge_peak <= peak:
            raise ValueError("edge_peak requires a grid peak and must be positive and no larger")
        grids, probes = guarded_panels(path)
    else:
        grids = panels(path, n=65)
    for name, grid in grids.items():
        train = grid[::2, ::2]
        half = len(train) // 2

        def independent():
            return None, [[S.fit_panel(train[i:i+half+1, j:j+half+1], rms, poles=(8, 8), degree=5)
                           for j in (0, half)] for i in (0, half)]

        def joint():
            return S.fit_panel_grid(train, rms, u_seams=[half], v_seams=[half])

        def bounded():
            return S.fit_panel_grid(train, rms, u_seams=[half], v_seams=[half],
                                    max_deviation=peak, peak_method="project")

        methods = ({"independent": independent, "joint": joint} if peak is None
                   else {"joint": joint, "bounded": bounded})
        if edge_peak is not None:
            def guarded():
                return S.fit_panel_grid(train, rms, u_seams=[half], v_seams=[half],
                                        max_deviation=edge_peak, peak_method="project", peak_samples=probes[name])
            methods = {"joint": bounded, "bounded": guarded}
        fitted = {key: fn() for key, fn in methods.items()}
        times = {key: [] for key in methods}
        for trial in range(10):
            for key in (methods if trial % 2 else reversed(methods)):
                start, cpu = perf_counter(), process_time()
                fitted[key] = methods[key]()
                times[key].append((perf_counter() - start, process_time() - cpu))
        results[name] = {}
        for key, (whole, patches) in fitted.items():
            stats = results[name][key] = _join_metrics(patches, grid)
            wall, cpu = np.median(times[key], axis=0) * 1000
            stats.update(medianFitMs=float(wall), medianCpuMs=float(cpu))
            faces = sum(patches, [])
            file = out / f"{name}-{key}.step"
            S.write_step(S.sew(faces) if whole else faces, file)
            _join_zebra(patches, grid).save(file.with_suffix(".png"))
            if whole:
                stats["fit"] = whole.fit
                # Grading only the pieces can split a ripple across faces.
                stats["wholeGrade"] = classa.check(whole, target="A+", grid=36)["class"]
                q = classa.check_file(file, target="A+", samples=36, grid=36, detail=True)
                counts = q["counts"]
                if (counts["faces"], counts["graded"], counts["openEdges"], counts["singularFaces"]) != (4, 4, 8, 0):
                    raise RuntimeError(f"{name}: lost a patch or a join on readback: {counts}")
                stats.update(stepGrade=q["class"], gradedEdges=counts["graded"],
                             worstStep={k: max(e[k] for e in q["edges"])
                                        for k in ("G0", "G1", "G2", "G3", "stripeKink", "combKink")})
                if edge_peak is not None:
                    stats["wholeGrade72"] = classa.check(whole, target="A+", grid=72)["class"]
                    stats["stepGrade72"] = classa.check_file(file, target="A+", samples=72, grid=72)["class"]
    report = "network.json" if peak is None else "bounded.json"
    (out / report).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--out", default="porsche-check")
    parser.add_argument("--rms", type=float, default=.25)
    parser.add_argument("--peak", type=float, help="with --network, compare joint fits with and without this sample limit in mm")
    parser.add_argument("--edge-peak", type=float, help="compare --peak to a grid and mesh edge limit in mm")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joins", action="store_true", help="compare cubic G2, cubic C3 and quintic C3 joins of independently fitted halves")
    mode.add_argument("--network", action="store_true", help="compare 2 x 2 patch networks on each panel")
    args = parser.parse_args()
    if args.edge_peak is not None and args.peak is None:
        parser.error("--edge-peak requires --peak")
    if args.network:
        benchmark_network(args.glb, args.out, args.rms, peak=args.peak, edge_peak=args.edge_peak)
    elif args.peak is not None:
        parser.error("--peak requires --network")
    else:
        benchmark(args.glb, args.out, args.rms, joins=args.joins)
