"""Run PYTHONPATH=. python bench/remote_snap.py output_directory.

The remote uses the generated typical seed-0 fixture at 1 mm pitch. A
single-process benchmark captures resurface's fitted cage at export so
we can rebuild the same closed solid without changing reconstruction.
The top test uses the highest layer of controls as its planar seed. The
0.5 mm edit bound applies to the fairfit cage. Audit both
the original shape gate and distance to synthetic truth after STEP.

Only the central face is rendered, cropped inside its trims. Distance
to the known synthetic top and fitted-plane departures are separate.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image

from loadpath import classa, families, resurface
from loadpath import step, stepedit, subd, surfaceedit, surfacequality, surfacing
from loadpath.benchmarks import generated
from loadpath.primitiveblend import plane_support
from loadpath.raster import Camera


def _stats(error):
    return dict(peak=float(np.max(error)), rms=float(np.sqrt(np.mean(error**2))))


def _check(path):
    model = stepedit.Model.read(str(path))
    shape = model.shape
    if not step.shape_valid(shape) or model.solids != 1 or model.open != 0:
        raise RuntimeError(f"{path} failed STEP topology or validity")
    rows, _ = classa.edge_metrics(shape, samples=64)
    if not rows:
        raise RuntimeError(f"{path} missing joins")
    worst = {key: float(max(r[key] for r in rows)) for key in ("G0", "G1", "G2")}
    if not surfaceedit._within(worst, 2, surfaceedit.default_tolerances()):
        raise RuntimeError(f"{path} failed G2")
    grade = classa.check(shape, target="A")
    if not grade["pass"]:
        raise RuntimeError(f"{path} failed grade A")
    return model, dict(faces=len(model.faces), joins=len(rows), worst=worst,
                       grade=grade["class"], grade_pass=grade["pass"])


def _render(surfaces, camera, path, stripes):
    image = surfacequality.zebra_surfaces(surfaces, camera, stripes=stripes, spline_normals=True)
    Image.fromarray(image).save(path)


def _top(model, out):
    from OCP.BRep import BRep_Tool
    patches = [surfacing.Surface.from_geom(BRep_Tool.Surface_s(f)) for f in model.faces]
    # Identify the middle upper patch by its mid-point, independent of face numbering.
    centre = min(patches, key=lambda s: np.linalg.norm(s([.5], [.5])[0, 0] - [0, 0, 16]))
    t = np.linspace(.15, .85, 65)  # clear the trimmed corners
    xyz = centre(t, t).reshape(-1, 3)
    plane = families.fit_plane(xyz)
    camera = Camera(position=(0, 0, 160), direction="top", fov=31, width=1000, height=152)
    _render([centre], camera, out, 360)
    return dict(crown=_stats(np.linalg.norm(plane.closest(xyz) - xyz, axis=1)),
                truth=_stats(abs(generated.remote_sdf(xyz))))


def _remote(out):
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.Precision import Precision

    source, _ = generated.generate("remote", level="typical", seed=0, pitch=1.)
    before, after = (out / f"remote-{label}.step" for label in ("before", "after"))
    with patch.object(resurface, "_brep", wraps=resurface._brep) as capture:
        fit = resurface.resurface(source, out=str(before), layout=False)
    (cage, tol), kwargs = capture.call_args
    start = perf_counter()
    z = cage.V[:, 2]
    proposal = plane_support(cage, z >= z.max() - .5, .5)
    if proposal is None:
        raise RuntimeError("no supported plane in the edit band")
    snapped, plane = proposal
    proposal_ms = 1000 * (perf_counter() - start)
    shape, _, free, valid, _ = resurface._brep(snapped, tol, **kwargs)
    if free or not valid:
        raise RuntimeError("snap did not produce a closed valid solid")
    step.write_step(shape, str(after), verify=True, decimals=None)
    rebuild_s = perf_counter() - start
    # Replay the same area-weighted draws as the original STEP gate.
    samples, buried = resurface.source_samples(resurface.canonical(source))
    report = dict(original_seconds=fit["seconds"], proposal_ms=proposal_ms,
                  edit_through_write_seconds=rebuild_s,
                  affected_controls=int(np.count_nonzero((cage.V != snapped.V).any(axis=1))),
                  control_motion=_stats(np.linalg.norm(cage.V - snapped.V, axis=1)))
    for label, path in (("before", before), ("after", after)):
        model, result = _check(path)
        mesh, ids = subd.tessellate(model.shape, deflection=tol / 10)
        if len(np.unique(ids)) != len(model.faces):
            raise RuntimeError("incomplete tessellation")
        result["shape"] = resurface.shape_gate(mesh, samples, fit["sigma"], tol, buried)
        result["top"] = _top(model, out / f"remote-{label}.png")
        points = trimesh.sample.sample_surface(mesh, 40000, seed=0)[0]
        result["body_sdf"] = _stats(abs(generated.remote_sdf(points)))
        departures = []
        for face in model.faces:
            poles = surfacing.Surface.from_geom(BRep_Tool.Surface_s(face)).poles.reshape(-1, 3)
            departures.append(np.max(np.linalg.norm(plane.closest(poles) - poles, axis=1)))
        result["coplanar_patches"] = int(np.count_nonzero(np.array(departures) <= Precision.Confusion_s()))
        if not result["shape"]["pass"]:
            raise RuntimeError("snap failed shape gate")
        report[label] = result
    if any(report["after"][key] != report["before"][key] for key in ("faces", "joins")):
        raise RuntimeError("STEP topology changed")
    if not report["after"]["grade_pass"]:
        raise RuntimeError("edited solid did not pass grade A")
    if not report["after"]["coplanar_patches"]:
        raise RuntimeError("no planar face survived STEP export")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = _remote(args.output)
    data = json.dumps(report, indent=2, default=lambda x: x.item())
    (args.output / "remote.json").write_text(data + "\n")
    print(data)
