"""Fit painted panel interiors of Karol Miklas's Porsche 911 Carrera 4S (CC BY-SA 4.0).

Install loadpath[surface], download the pinned GLB, then run:
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_paint porsche.glb
https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Distances are to unseen cell-centre hits on the tessellation, not original
CAD. Each STEP face is graded for comb wiggles only, with no joins.
Times are for fitting alone. The first fit clears the basis cache. The
warm time is the median of eleven more fits with the same layout.
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import classa, surfacequality, surfacing as S
from ..step import read_step


def patches(path):
    """Cast onto the paint, excluding the separate clear coat and ground.
    World coordinates in mm, +Z forward. Each window lies within one panel."""
    import trimesh
    scene = trimesh.load_scene(path, process=False, skip_materials=True)
    transform, key = scene.graph["boot.008_0"]
    paint = scene.geometry[key].apply_transform(transform).apply_scale(1000)
    paint.merge_vertices(merge_tex=True, merge_norm=True)
    component = trimesh.graph.connected_component_labels(paint.face_adjacency, len(paint.faces))
    for name, axis, span, depth in [
        ("roof", 1, (-415, 385), (-700, 100)),
        ("hood", 1, (-365, 335), (1030, 1730)),
        ("side", 0, (-250, 100), (-150, 550)),
    ]:
        # Interleave 33 training stations and 32 held-out midpoints per axis.
        uv = np.linspace([span[0], depth[0]], [span[1], depth[1]], 65)
        origin = np.zeros((65, 65, 3))
        origin[..., 1-axis], origin[..., 2] = np.meshgrid(*uv.T, indexing="ij")
        origin[..., axis] = paint.bounds[axis, axis]
        rays = np.zeros_like(origin)
        rays[..., axis] = -1 if axis else 1
        hits, ids, faces = paint.ray.intersects_location(
            origin.reshape(-1, 3), rays.reshape(-1, 3), multiple_hits=False)
        if len(ids) != 65**2 or len(np.unique(component[faces])) != 1:
            raise ValueError(f"{name} window crosses a panel gap")
        grid = hits[np.argsort(ids)].reshape(origin.shape)
        yield name, grid[::2, ::2], grid[1::2, 1::2].reshape(-1, 3)


def measure(train, test, path, **options):
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt

    elapsed = []
    S._BASIS_CACHE.clear()
    for _ in range(12):
        start = time.perf_counter()
        surface = S.fit_surface(train, poles=(16, 16), **options)
        elapsed.append(time.perf_counter() - start)
    S.write_step(surface, path)
    shape = read_step(path)
    report = classa.check(shape, detail=True)
    dense = classa.check(shape, grid=36)
    face, = surfacequality._faces(shape)
    geom = BRep_Tool.Surface_s(face)
    projector = GeomAPI_ProjectPointOnSurf()
    projector.Init(geom, *geom.Bounds())
    distances = []
    for point in test:
        projector.Perform(gp_Pnt(*point))
        distances.append(projector.LowerDistance())
    rms = np.sqrt(np.mean(np.square(distances)))
    return (f"{1000*elapsed[0]:8.2f} {1000*np.median(elapsed[1:]):8.2f} {rms:9.4f} {max(distances):9.4f} "
            f"{report['faceMetrics'][0]['cvEnergy']:10.4g} {report['class']:>5} {dense['class']:>6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--out", type=Path, help="keep the six STEP faces here")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    S._occ()  # exclude importing the CAD kernel from the first timing
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for panel, train, test in patches(args.glb):
            for label, options in [("default", {}), ("jerk", dict(degree=5, energy="jerk", rms_tolerance=0.1))]:
                metrics = measure(train, test, (args.out or Path(tmp)) / f"{panel}-{label}.step", **options)
                rows.append(f"{panel:6} {label:7} {metrics}")
    print("panel  fit      cold_ms  warm_ms    rms_mm    max_mm   cvEnergy class  dense")
    print(*rows, sep="\n")
