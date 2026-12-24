"""The Dream Recorder's delivered part against the designer's exterior: six matching views (shaded and zebra stripes at
the same camera), close-ups of each grille opening, and the distance between the two outside surfaces.

    python -m loadpath.evals.truth.dream_compare <inputs dir> <enclosure --out dir> <pictures dir>

Assumptions: the reference is the sealed exterior `exterior-with-mouth.stl` the builder wrote (what the delivered
skin was cut from); distance is measured between dense surface samples (KD tree, the sample spacing is its floor and
is printed; exact point-to-triangle distance when libigl is installed), over all reference samples, openings included (their rims show as the largest values); the delivered part is
`_delivered` of the first design folder with a report.json."""
import glob
import json
import os
import sys

import numpy as np


def _spacing(mesh, n):
    return float(np.sqrt(mesh.area / n))


def main(inputs, out_dir, pictures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    from scipy.spatial import cKDTree

    from ...enclosure import _delivered
    from ...raster import Camera, render, shade_image
    from ...surfacequality import zebra_image

    os.makedirs(pictures, exist_ok=True)
    ref = trimesh.load(os.path.join(inputs, "exterior-with-mouth.stl"), force="mesh")
    reports = sorted(glob.glob(os.path.join(out_dir, "**", "report.json"), recursive=True))
    if not reports:
        sys.exit("no design folder with a report.json under " + out_dir)
    design = os.path.dirname(reports[0])
    name = os.path.basename(glob.glob(os.path.join(design, "*.study.json"))[0]).split(".study")[0] if glob.glob(os.path.join(design, "*.study.json")) else ""
    path, rep = _delivered(design, name)
    part = trimesh.load(path, force="mesh")
    print("delivered", path, len(part.faces), "triangles")

    # distance between the outside surfaces
    n = 400_000
    pr, _ = trimesh.sample.sample_surface(ref, n, seed=0)
    try:
        import igl
        sq, _, _ = igl.point_mesh_squared_distance(pr, np.asarray(part.vertices, float), np.asarray(part.faces, np.int32))
        d, floor = np.sqrt(sq), 0.0
    except ImportError:
        pp, _ = trimesh.sample.sample_surface(part, 2 * n, seed=1)
        d, floor = cKDTree(pp).query(pr)[0], _spacing(part, 2 * n)
    stats = {"samples": n, "floorMm": round(floor, 3),
             "meanMm": round(float(d.mean()), 3), "p99Mm": round(float(np.percentile(d, 99)), 3),
             "p999Mm": round(float(np.percentile(d, 99.9)), 3), "maxMm": round(float(d.max()), 3),
             "over0.5mm": round(float((d > 0.5).mean()), 4), "over1mm": round(float((d > 1.0).mean()), 4)}
    mp = os.path.join(inputs, "mouth.stl")
    if os.path.exists(mp):         # the declared front opening is open on purpose: report the rest of the skin apart from it
        lo, hi = trimesh.load(mp, force="mesh").bounds
        inside = np.all((pr > lo) & (pr < hi), axis=1)
        o = d[~inside]
        stats["outsideMouth"] = {"meanMm": round(float(o.mean()), 3), "p99Mm": round(float(np.percentile(o, 99)), 3),
                                 "maxMm": round(float(o.max()), 3), "over0.5mm": round(float((o > 0.5).mean()), 4)}
    worst = pr[np.argsort(d)[-5:]].round(1).tolist()
    stats["worstPoints"] = worst
    print(json.dumps(stats))
    json.dump(stats, open(os.path.join(pictures, "deviation.json"), "w"), indent=1)

    span = float(np.linalg.norm(np.ptp(ref.bounds, axis=0)))
    mid = ref.bounds.mean(0)

    def sheet(file, cams, title):
        fig, ax = plt.subplots(len(cams), 4, figsize=(16, 4 * len(cams)))
        ax = np.atleast_2d(ax)
        for row, (label, cam) in zip(ax, cams):
            for a, (m, kind) in zip(row, ((ref, "shaded"), (part, "shaded"), (ref, "zebra"), (part, "zebra"))):
                img = shade_image(render(m, cam)) if kind == "shaded" else zebra_image(m, cam, 14)
                a.imshow(img)
                a.set_title(f"{label}: {'original' if m is ref else 'delivered'} {kind}", fontsize=9)
                a.set_axis_off()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(os.path.join(pictures, file), dpi=80)
        plt.close(fig)

    for view in ("front", "back", "left", "right", "top", "bottom"):
        cam = Camera(direction=view, width=500, height=500)
        cam.fit(ref.vertices)
        sheet(f"view-{view}.png", [(view, cam)], f"{view}: original exterior vs delivered part, same camera")

    cams = []
    for i, f in enumerate(sorted(glob.glob(os.path.join(inputs, "opening-*.stl")))):
        o = trimesh.load(f, force="mesh")
        c, r = o.bounds.mean(0), 0.9 * float(np.ptp(o.bounds, axis=0).max()) + 6
        for view in ("back", "top"):
            fwd, up = {"back": ((0, -1, 0), (0, 0, 1)), "top": ((0, 0, -1), (0, 1, 0))}[view]
            cams.append((f"opening {i} {view}", Camera(position=c - 4 * span * np.asarray(fwd, float), look_at=c, up=up,
                                                      ortho=2 * r, width=500, height=500)))
    if cams:
        sheet("openings.png", cams, "grille openings: original vs delivered")


if __name__ == "__main__":
    main(*sys.argv[1:4])
