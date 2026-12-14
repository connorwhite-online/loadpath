"""Reproduce the complete remote cap edit on a seed-0 typical scan.

    python bench/primitive_panels.py --out /tmp/cap

The requested 120 x 34 mm window stays inside the top footprint, but
includes some of the reconstructed roundover. Fit STEP ray hits, test
cell centres and both directions against the independent clean remote.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from loadpath import classa, panel, stepedit as X
from loadpath.benchmarks import generated
from loadpath.benchmarks.resurface_bench import _samples, _stats
from loadpath.primitivecap import snap_planar_cap
from loadpath.resurface import _nearest, resurface


def _top(shape, xy):
    """First hits on the exact trimmed STEP, independent of render resolution."""
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.Precision import Precision
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

    ray = IntCurvesFace_ShapeIntersector()
    ray.Load(shape, Precision.Confusion_s())
    z0 = generated.FORMS["remote"]["bounds"][1][2]
    down = gp_Dir(0, 0, -1)
    z = []
    for x, y in xy:
        ray.PerformNearest(gp_Lin(gp_Pnt(x, y, z0), down), 0., z0)
        if not ray.IsDone() or not ray.NbPnt():
            raise ValueError("uncovered top sample")
        z.append(ray.Pnt(1).Z())
    return np.column_stack((xy, z))


def _zebra(model):
    """Rasterize trimmed triangles and evaluate analytic normals at the
    interpolated UV positions on the reopened STEP surfaces."""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location
    from loadpath import raster, surfacequality as Q

    BRepMesh_IncrementalMesh(model.shape, .005, False, .05, False)
    points, uv, faces, ids = [], [], [], []
    for i, face in enumerate(model.faces):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        offset = len(points)
        for j in range(1, tri.NbNodes() + 1):
            points.append(tri.Node(j).Transformed(loc.Transformation()).Coord())
            uv.append(tri.UVNode(j).Coord())
        faces.extend(np.array([tri.Triangle(j).Get() for j in range(1, tri.NbTriangles()+1)]) + offset - 1)
        ids.extend([i] * tri.NbTriangles())
    mesh = trimesh.Trimesh(points, faces, process=False)
    camera = raster.Camera(position=(0, -62, 202), look_at=(0, 0, 12), lens=44, width=2400, height=828)
    view = raster.render(mesh, camera)
    mask = view["mask"]
    indices = np.asarray(ids)[view["owner"][mask]]
    params = Q._pixel_interp(mesh, view, np.asarray(uv))[mask]
    normal = np.empty((len(params), 3))
    for i in np.unique(indices):
        ev = classa._face_eval(model.face(i))
        rows = np.flatnonzero(indices == i)
        for start in range(0, len(rows), 8192):
            ix = rows[start:start+8192]
            d = ev.derivs(params[ix], order=1)
            normal[ix] = np.cross(d[1, 0], d[0, 1])
    image = Q._zebra_pixels(normal, mask, camera, 48, [1., .6, 0.], [245, 245, 244])
    return mesh, image


def _measure(model, truth, holdout, noisy):
    mesh, image = _zebra(model)
    # Same bidirectional area sampling as resurface_bench, accelerated by
    # _nearest for the large new plane. No fitting or selection on these.
    d = np.concatenate([_nearest(a, _samples(b, 20000))[1] for a, b in ((truth, mesh), (mesh, truth))])
    xyz = _top(model.shape, holdout)
    metrics = classa.check(model.shape, samples=73, grid=73, crease_deg=180)
    return {"faces": len(model.faces), "solids": model.solids, "open": model.open,
            "grade": metrics["class"], "counts": metrics["counts"],
            "topTruth": _stats(np.abs(generated.remote_sdf(xyz))),
            "topNoisy": _stats(np.abs(xyz[:, 2] - noisy)),
            "wholeTruth": _stats(d)}, image


def main():
    from PIL import Image, ImageDraw, ImageFont
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--remote-step", type=Path, help="reuse the typical seed-0 baseline STEP")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scan, _ = generated.generate("remote", level="typical", seed=0, pitch=.5)
    src, dst = args.remote_step or args.out / "remote.step", args.out / "remote-plane.step"
    results = {}
    if args.remote_step is None:
        t = perf_counter()
        with X._quiet():
            resurface(scan, out=src)
        results["resurfaceSeconds"] = perf_counter() - t
    x, y = np.linspace(-60, 60, 97), np.linspace(-17, 17, 33)
    t = perf_counter()
    before = X.Model.read(src)
    samples = _top(before.shape, panel._grid(x, y))
    seed = min(range(len(before.faces)), key=lambda i: np.linalg.norm(X._signature(before.face(i)) - samples.mean(0)))
    results["sampleSeconds"] = perf_counter() - t
    t = perf_counter()
    results["edit"] = snap_planar_cap(src, dst, seed=seed, samples=samples, tolerance=.5)
    results["editSeconds"] = perf_counter() - t
    holdout = panel._grid((x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2)
    truth = generated.truth("remote")
    noisy = panel._heights(scan, holdout)
    sheet = Image.new("RGB", (1200, 828), (245, 245, 244))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for offset, model, tag in ((0, before, "before"), (414, X.Model.read(dst), "after")):
        results[tag], image = _measure(model, truth, holdout, noisy)
        sheet.paste(Image.fromarray(image).resize((1200, 414), Image.Resampling.LANCZOS), (0, offset))
        label = "Reconstructed STEP" if tag == "before" else "Planar cap with G2 shoulders"
        draw.text((72, offset+10), label, fill="#202a37", font=font)
        rms = results[tag]["topTruth"]["rms"]
        draw.text((1128, offset+10), f"Top RMS   {1000*rms:.1f} µm", fill="#202a37", font=font, anchor="ra")
    sheet.save(args.out / "remote-zebra.png")
    report = json.dumps(results, indent=2, allow_nan=False)
    (args.out / "remote-results.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
