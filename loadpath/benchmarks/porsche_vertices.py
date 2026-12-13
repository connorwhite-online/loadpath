"""Compare two quintic fits of the same open panels, in millimetres.

python -m loadpath.benchmarks.porsche_vertices porsche.glb out
Reference: https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Grade the full support rectangle after STEP import. Neither the source's
folded returns nor continuity to adjacent panels is part of this check.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from .. import classa, surfacing as S
from ..exterior import _weld
from .porsche import _median_ms


def panels(scene):
    names = {"boot.008_0": "roof", "windshield_0": "windshield", "window_rear_0": "rear"}
    for mesh in scene.dump():
        name = mesh.metadata.get("name")
        if name not in names:
            continue
        m = _weld(mesh)
        if name == "boot.008_0":
            # The highest connected paint component, in the scene's Y-up frame.
            m = max(m.split(only_watertight=False, repair=False), key=lambda part: part.centroid[1])
        # Stop at the same 10 degree creases as classa.check.
        adj = m.face_adjacency[m.face_adjacency_angles < np.deg2rad(10)]
        ids = max(trimesh.graph.connected_components(adj), key=lambda ix: m.area_faces[ix].sum())
        yield names[name], m.vertices[np.unique(m.faces[ids])] * 1000


def baseline(points):
    # Use the same principal plane, degree, net and energy as fit_scattered_panel.
    centre = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - centre, full_matrices=False)
    axes[2] = np.cross(axes[0], axes[1])
    frame = axes[[0, 2, 1]]
    p = (points - centre) @ frame.T
    x, y, z = p.T
    patch = S.fair_patch((x.min(), x.max()), (z.min(), z.max()), p,
                         poles=(10, 10), degree=5, energy="jerk")
    result = S.Surface(patch.poles @ frame + centre, 5, 5)
    err = patch.height(x, z) - y
    result.fit = dict(rmsDeviation=float(np.sqrt(np.mean(err**2))), maxDeviation=float(np.abs(err).max()))
    return result


def _stripes(path, frame):
    """Reflect parallel strip lights in the reopened quintic, viewed
    square to its sample plane. Use exact tangents, no mesh smoothing."""
    from ..step import read_step

    face, = classa._topology(read_step(path))[0]
    ev = classa._face_eval(face)
    u = np.linspace(ev.umin, ev.umax, 1200)
    v = np.linspace(ev.vmin, ev.vmax, 600)
    U, V = ev._Bu(u), ev._Bv(v)

    def grid(a, b):
        return np.stack([a @ c @ b.T for c in ev.A.transpose(2, 0, 1)], axis=-1)

    n = np.cross(grid(ev._Bu(u, 1), V), grid(U, ev._Bv(v, 1)))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    a, b, d = frame
    reflected = 2 * (n @ d)[..., None] * n - d
    angle = np.arctan2(reflected @ (.65*a + .76*b), reflected @ d)
    return np.tanh(5 * np.sin(80 * angle)).T


def zebra_sheet(out, samples, rows):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.spatial import Delaunay

    fig, axes = plt.subplots(3, 2, figsize=(14, 13), facecolor="#0b111b")
    fig.subplots_adjust(left=.04, right=.96, top=.86, bottom=.08, hspace=.44, wspace=.08)
    fig.text(.04, .95, "911 Carrera 4S   /   Panel reflections", fontsize=24, color="#edf8ff", weight="bold")
    fig.text(.04, .917, "Reopened STEP    /    10 × 10 quintic control net    /    36 × 36 inspection grid"
             "    /    Identical lighting per pair", color="#9eb8cb", fontsize=13)
    cmap = LinearSegmentedColormap.from_list("ice", ["#122438", "#77b2c6", "#f1fcff"])
    for ax, row in zip(axes.flat, rows):
        name, method = row["panel"], row["method"]
        p = samples[name]
        a, b, _ = np.linalg.svd(p - p.mean(0), full_matrices=False)[2]
        stripes = _stripes(out / f"{name}-{method}.step", (a, b, np.cross(a, b)))
        xy = p @ np.stack([a, b]).T
        w, h = np.ptp(xy, axis=0)
        y, x = np.mgrid[0:h:600j, 0:w:1200j]
        inside = Delaunay(xy - xy.min(0)).find_simplex(np.stack([x, y], axis=-1)) >= 0
        ax.imshow(stripes, cmap=cmap, extent=[0, w, 0, h], origin="lower", interpolation="lanczos",
                  alpha=np.where(inside, 1., .32))
        ax.axis("off")
        title = "Rear glass" if name == "rear" else name.title()
        label = "Pinned" if method == "baseline" else "Faired"
        grade = "Fail" if row["grade"] == "none" else row["grade"]
        ax.set_title(f"{title}   /   {label}", color="white", fontsize=14, pad=10)
        ax.text(.5, -.1, f"{grade}   ·   {row['rmsMm']:.2f} mm RMS", transform=ax.transAxes, ha="center",
                color="#85dbde" if grade != "Fail" else "#f4bd91", fontsize=12)
    fig.text(.04, .025, "Grades cover the entire support rectangle. Dim areas lie outside the sample hull."
             " RMS measures height error at source vertices.", fontsize=11, color="#9eb8cb")
    fig.savefig(out / "zebra.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rms", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--zebra", action="store_true", help="render both fits using the render extra")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    scene = trimesh.load_scene(args.source, process=False, skip_materials=True)
    samples = dict(panels(scene))
    if len(samples) != 3:
        raise ValueError("expected the Porsche roof and both windows")
    report = dict(meshes=len(scene.geometry), triangles=sum(len(m.faces) for m in scene.geometry.values()),
                  intakeMs=round((perf_counter()-start)*1000, 2), repeats=args.repeats,
                  grid=36, budgetMm=args.rms, fits=[])
    for name, points in samples.items():
        for method, fn in [("baseline", baseline), ("fair", lambda p: S.fit_scattered_panel(p, args.rms))]:
            surface, fit = _median_ms(lambda: fn(points), args.repeats)
            path = args.out / f"{name}-{method}.step"
            S.write_step(surface, path)
            grade, check = _median_ms(lambda: classa.check_file(path, grid=36, detail=True), args.repeats)
            face, = grade["faceMetrics"]
            row = dict(panel=name, method=method, points=len(points), grade=grade["class"],
                       rmsMm=surface.fit["rmsDeviation"], maxMm=surface.fit["maxDeviation"], extrema=face["extrema"],
                       cvEnergy=face["cvEnergy"], fitMs=round(fit, 3), readCheckMs=round(check, 3))
            print(row, flush=True)
            report["fits"].append(row)
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")

    if args.zebra:
        zebra_sheet(args.out, samples, report["fits"])


if __name__ == "__main__":
    main()
