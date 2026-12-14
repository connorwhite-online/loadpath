"""Reflection polish after fair_fit on the public CarConcept at one-tenth scale.

python -m loadpath.benchmarks.concept_highlights CarConcept.glb results/

Input from Khronos glTF-Sample-Assets, Models/CarConcept/glTF-Binary,
Darmstadt Graphics Group and Eric Chadwick, CC BY 4.0. Regenerate the
envelope and record its size. Historical envelope and cage counts can
differ. Compare identical starting cages, then remeasure the six largest
trimmed faces of the first STEP solid on *each* readback.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from loadpath import (classa, envelope, fairfit, reflection, raster, resurface, sparsecage,
                      step, stepedit, subd, surfacequality, surfacing)
from loadpath.families import surface_families
from loadpath.featurelines import feature_lines, edge_kind
from loadpath.symmetry import find_symmetries


def fit_base(mesh, tolerance):
    m = resurface.canonical(mesh)
    syms = find_symmetries(m)
    sigma = min((s.noise for s in syms), default=None)
    floor = subd.pick_tolerance(noise=subd.noise(m))[0]
    lines = feature_lines(resurface._coarse(m, sigma, floor), noise=sigma, symmetry=syms or None)
    span = sparsecage.shortest_span(float(np.median(m.edges_unique_length)), tolerance)
    for line in lines:
        line.kind = edge_kind(line.radius, line.angle, tolerance, span)
    families = surface_families(m, noise=sigma, lines=lines or None, symmetry=syms or None)
    options = dict(symmetry=syms or None, lines=lines or None, families=families)
    start = perf_counter()
    cage = sparsecage.sparse_cage(m, tolerance, sigma=sigma, **options)
    cage_s = perf_counter() - start
    start = perf_counter()
    fitted, _, _ = fairfit.fair_fit(cage, m, sigma, **options)
    return m, fitted, families, lines, dict(cageSeconds=cage_s, fairfitSeconds=perf_counter()-start,
                                            lines=len(lines), sigma=sigma, quads=len(cage.Q))


def _primary(faces):
    ids = np.argsort([-surfacing._area(f) for f in faces])[:6]
    if len(ids) < 6:
        raise ValueError("expected six primary faces")
    return ids, np.array([stepedit._signature(faces[i]) for i in ids])


def _sheet(meshes, output):
    import matplotlib.pyplot as plt

    camera = raster.Camera(direction=[-.7, -.43, -1], up=[0, 1, 0], width=840, height=500)
    camera.fit(np.vstack([mesh.vertices for mesh in meshes.values()]))
    fig, axes = plt.subplots(1, len(meshes), figsize=(16, 3.6), layout="constrained")
    for ax, (name, mesh) in zip(axes, meshes.items()):
        ax.imshow(surfacequality.zebra_image(mesh, camera, stripes=18, smooth=0))
        ax.set_title(name)
        ax.set_axis_off()
    fig.savefig(output / "zebra.png", dpi=160)
    plt.close(fig)


def assess(m, cage, families, lines, settings, output):
    results, meshes = {}, {}
    views = [(v, a) for v in np.eye(3) for a in np.eye(3) if not v @ a]
    for name in ("fairfit", "field", "balanced"):
        fitted, fit = cage, None
        if name != "fairfit":
            fitted, fit = reflection.polish(cage, m, band=.5, balance=name == "balanced")
        shape, _, free, valid, _ = resurface._brep(fitted, settings["tolerance"], mesh=m,
                                                   families=families, lines=lines)
        if free or not valid:
            raise ValueError(f"{name}: invalid or open result")
        path = str(output / (name + ".step"))
        with stepedit._quiet():
            saved = step.write_step(shape, path, verify=True, keep_readback=True, decimals=None)
        read = saved["readBackShape"]
        faces = stepedit.Model.read(path).faces
        ids, centres = _primary(faces)
        if name == "fairfit":
            reference = centres
        # Reject an ambiguous or changed assignment rather than comparing
        # arbitrary STEP face indices after sewing.
        d = np.linalg.norm(reference[:, None] - centres[None, :], axis=-1)
        match = d.argmin(axis=1)
        if not np.array_equal(d.argmin(axis=0)[match], np.arange(6)):
            raise ValueError("primary faces could not be matched")
        measures = [dict(face=int(i), **reflection.measure_face(faces[i], views=views, grid=128))
                    for i in ids[match]]
        summary = {k: float(np.sqrt(np.average([row[k]**2 for row in measures],
                                              weights=[row["area"] for row in measures])))
                   for k in ("fieldRms", "spacingRms", "directionRms")}
        quality = classa.check(read, grid=36, detail=True)
        mesh, _ = subd.tessellate(read, deflection=.028)
        meshes[name] = mesh
        results[name] = dict(fit=fit, faces=len(faces), primary=measures, pooled=summary,
                             deviation=resurface.deviation(mesh, m), grade=quality["class"],
                             wiggles=[int(f["face"]) for f in quality["faceMetrics"] if f["wiggle"]])
        print(name, summary, results[name]["deviation"], flush=True)
    (output / "report.json").write_text(json.dumps(dict(settings=settings, results=results), indent=2) + "\n")
    _sheet(meshes, output)


def run(path, output):
    output.mkdir(parents=True, exist_ok=True)
    source = trimesh.load_scene(path, skip_materials=True, process=False).to_geometry().apply_scale(100)
    source.merge_vertices(merge_tex=True, merge_norm=True)
    skin, _ = envelope.envelope_mesh(source.vertices, source.faces)
    tolerance = .28
    print("envelope triangles", len(skin.faces), flush=True)
    m, cage, families, lines, settings = fit_base(skin, tolerance)
    settings.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), triangles=len(skin.faces),
                    tolerance=tolerance)
    print(settings, flush=True)
    assess(m, cage, families, lines, settings, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.glb, args.output)
