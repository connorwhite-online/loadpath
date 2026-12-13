"""Time STL to STEP, then inspect the written file against the original triangles
and optional CAD. By default all files share a millimetre frame.
Reference options apply to the independent audit only, never to the fit.
Only the production resurface_file call counts toward the end-to-end time.
An "ok" run produced a STEP. Its validity, shape and surface grades are separate.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from loadpath import classa, exterior, reference, resurface, subd
from loadpath.stepedit import Model


def _mesh(model, chord):
    mesh, ids = subd.tessellate(model.shape, deflection=chord)
    if len(np.unique(ids)) != len(model.faces):
        raise RuntimeError("incomplete STEP tessellation in product benchmark")
    # Each patch owns a copy of its boundary vertices. OCCT also
    # emits zero-area triangles at a collapsed pole. Once welded, a
    # repeated vertex creates a spurious self-edge (two per quadrant).
    # Drop only those triangles. Never patch a hole in a benchmark.
    mesh.merge_vertices()
    keep = (mesh.faces != np.roll(mesh.faces, 1, axis=1)).all(axis=1)
    if len(np.unique(ids[keep])) != len(model.faces):
        raise RuntimeError("a STEP face collapsed during vertex merging")
    mesh.update_faces(keep)
    return mesh


def _features(mesh):
    genus = components = None
    if mesh.is_watertight:
        genus, components = subd._genus(len(mesh.vertices), mesh.faces, mesh.euler_number)
    return dict(triangles=len(mesh.faces), boundsMm=mesh.bounds.tolist(),
                watertight=bool(mesh.is_watertight), genus=genus, components=components)


def _largest_body(cad):
    """Topology of the largest solid in a reference assembly directly from
    its B-rep. Each trimmed face contributes 1 minus its inner wires.
    Count a seam once and discard degenerate edges at collapsed poles.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
    from loadpath.step import read_step, shape_valid

    solids = []
    it = TopExp_Explorer(read_step(str(cad)), TopAbs_SOLID)
    while it.More():
        solid = it.Current()
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        solids.append((props.Mass(), solid))
        it.Next()
    volume, body = max(solids, key=lambda pair: pair[0])
    if not shape_valid(body) or Model(body).open:
        raise ValueError("invalid largest CAD body")

    def count(kind):
        items = ShapeMap()
        TopExp.MapShapes_s(body, kind, items)
        if kind == TopAbs_EDGE:
            return sum(not BRep_Tool.Degenerated_s(TopoDS.Edge(items.FindKey(i))) for i in range(1, items.Size()+1))
        return items.Size()

    chi = count(TopAbs_VERTEX) - count(TopAbs_EDGE) + 2*count(TopAbs_FACE) - count(TopAbs_WIRE)
    shells = count(TopAbs_SHELL)
    if chi % 2 or chi > 2*shells:
        raise ValueError("invalid Euler characteristic of CAD reference")
    return dict(basis="largest CAD solid, topology only", assemblySolids=len(solids), volumeMm3=volume,
                components=shells, genus=shells - chi//2, watertight=True)


def _inspect(source, step, cad, report, *, shift=None, largest=False):
    # Grade the B-rep before tessellation changes OCCT's bounding box.
    model = Model.read(step)
    dense = classa.check(model.shape, samples=36, grid=36)
    chord = report["inspection"]["deflection"]
    result = _mesh(model, chord)
    original = exterior._from_source(source)[0]  # before any decimation, seal or repair
    features = dict(source=_features(original), step=_features(result),
                    silhouette=reference.score_mesh(result, original))
    accuracy = dict(sourceToStep=resurface.deviation(original, result),
                    stepToSource=resurface.deviation(result, original))
    if largest:
        features["reference"] = _largest_body(cad)
    elif cad is not None:
        truth = _mesh(Model.read(cad), chord) if isinstance(cad, Path) else cad
        if shift is not None:
            truth = truth.copy().apply_translation(shift)
        features["reference"] = _features(truth)
        if shift is not None:
            features["reference"]["translationMm"] = list(shift)
        # Expose an STL/CAD mismatch separately from reconstruction error.
        accuracy.update(sourceToReference=resurface.deviation(original, truth),
                        referenceToStep=resurface.deviation(truth, result),
                        stepToReference=resurface.deviation(result, truth))
    return dict(dense=dense, accuracy=accuracy, features=features)


def run(source, out, cad=None, **audit):
    out.mkdir(parents=True, exist_ok=True)
    step = out / "sample.step"
    summary = dict(status="rejected", error=None, stages=None, valid=None, freeEdges=None,
                   faces=None, inspection=None, quality=None, shapeGate=None, seal=None,
                   dense=None, accuracy=None, features=None)
    start = perf_counter()
    try:
        report = resurface.resurface_file(source, step, progress=print)
    except resurface.SealLost as exc:
        summary.update(error=str(exc), seal=exc.report, shapeGate=exc.report["gate"])
    except ValueError as exc:
        # Older releases report torn cages directly without a typed exception.
        # Keep these geometric refusals distinct from unexpected exceptions.
        from loadpath import sparsecage
        known = ("seal: nothing is enclosed at any probe", "quad cage has a hole of ",
                 "cage is not closed and manifold:", "cage faces are not consistently oriented",
                 "quad cage has a folded doublet", "Instant Meshes extracted no faces")
        if not (isinstance(exc, getattr(sparsecage, "LayoutRejected", ())) or str(exc).startswith(known)):
            raise
        summary.update(error=str(exc))
    else:
        summary["layout"] = {k: report["cage"][k] for k in
                             ("route", "handles", "layoutRetries", "fallback", "converged", "quads")
                             if k in report["cage"]}
        summary.update(status="ok", **{k: report[k] for k in (
            "stages", "valid", "freeEdges", "faces", "inspection", "quality", "shapeGate", "seal", "patches")})
    summary["seconds"] = perf_counter() - start
    if summary["status"] == "ok":
        summary.update(_inspect(source, step, cad, report, **audit))
    summary["auditSeconds"] = perf_counter() - start - summary["seconds"]
    encoded = json.dumps(summary, indent=2, allow_nan=False, default=lambda value: value.tolist())
    (out / "summary.json").write_text(encoded + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_stl", type=Path, nargs="?")
    parser.add_argument("--bottle-seed", type=int)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--reference", type=Path)
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument("--reference-translation", nargs=3, type=float, metavar=("X", "Y", "Z"))
    audit.add_argument("--largest-solid-topology", action="store_true")
    args = parser.parse_args()
    if (args.reference_translation or args.largest_solid_topology) and not args.reference:
        parser.error("reference options require --reference")
    if args.bottle_seed is not None:
        from loadpath.benchmarks.generated import generate, truth
        if args.input_stl or args.reference:
            parser.error("generated cases supply their own source and reference")
        source, _ = generate("bottle", seed=args.bottle_seed)
        run(source, args.output_dir, truth("bottle", pitch=0.5))
    elif args.input_stl:
        run(args.input_stl, args.output_dir, args.reference, shift=args.reference_translation, largest=args.largest_solid_topology)
    else:
        parser.error("provide an STL file or --bottle-seed")
