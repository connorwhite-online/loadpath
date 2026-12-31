"""Rebuild the line layout comparison without saved networks (#150).

python -m loadpath.benchmarks.layout_extrema [--car CarConcept.glb]
Use the CC BY 4.0 Khronos sample credited in concept_highlights. The car
test measures the regions that lay, including the same holes in both fits.
The bench uses the three generated forms. No original CAD is needed.
"""
import argparse
import json

import numpy as np
import trimesh

from .. import curvenet, envelope, linenet, resurface, subd, subdlayout
from . import concept_highlights, generated


def compare(name, mesh, cage, layout, grid, network=None):
    """Same samples and boundaries in both fits, one extrema count per face."""
    regions = None
    for choice in (None, grid):
        options = dict(source=mesh.vertices, extrema_grid=choice)
        if network is None:
            faces, rep = subdlayout.lay_on(cage, layout, .28, **options)
        else:
            faces, rep = subdlayout.lay_network(cage, network, .28, **options)
        ids = [r.get("region", i) for i, r in enumerate(rep["rectangles"])]
        if regions is not None and ids != regions:
            raise ValueError("the two fits did not cover the same regions")
        regions = ids
        counts = [subdlayout._face_extrema(*f[1:4], grid) for f in faces]
        print(json.dumps(dict(case=name, compareMaps=choice is not None, grid=grid,
                              regions=ids, extrema=counts, mean=float(np.mean(counts)),
                              median=float(np.median(counts)), folded=rep["folded"],
                              excessMiss=rep["toFine"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--car")
    parser.add_argument("--grid", type=int, default=36)
    args = parser.parse_args()
    for name in ("mouse", "bottle", "remote"):
        mesh, fitted, *_ = concept_highlights.fit_base(generated.generate(name)[0], .28)
        cage = subd.Cage(fitted.V, fitted.Q)
        compare(name, mesh, cage, cage, args.grid)
    if args.car:
        source = trimesh.load_scene(args.car, skip_materials=True, process=False).to_geometry().apply_scale(100)
        source.merge_vertices(merge_tex=True, merge_norm=True)
        mesh = resurface.canonical(envelope.envelope_mesh(source.vertices, source.faces)[0])
        # Section band from RESURFACE.md, fitting tolerance from concept_highlights.
        lines, _ = curvenet.character_lines(mesh, .14)
        net, labels, _ = linenet.build(mesh, lines)
        network = linenet.to_json(net, labels)
        cage, _ = subd.fit_cage(subd.quad_cage(mesh, 2000), mesh, settle=.28 / 50)
        compare("CarConcept", mesh, subd.Cage(cage.V, cage.Q), None, args.grid, network)


if __name__ == "__main__":
    main()
