"""Snap the generated remote's false crown and inspect its neighbouring rolls.

python -m loadpath.benchmarks.remote_snap out --zebra
Uses the ordinary resurface STEP as the input to this opt-in edit.
The +Z direction is given. Only the error measurement uses the clean form.
Checks the reopened files, including the original four shoulder ripples.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import classa, resurface, snapblend, step, stepedit, subd
from . import generated


def _deck(model, indices, normal):
    """Peak-to-valley height at stations on the actual trimmed faces."""
    from OCP.BRepTools import BRepTools

    heights = []
    for i in indices:
        face = model.faces[i]
        a, b, c, d = BRepTools.UVBounds_s(face)
        uv = np.stack(np.meshgrid(np.linspace(a, b, 72), np.linspace(c, d, 72)), axis=-1).reshape(-1, 2)
        uv = uv[classa._inside(face, uv)]
        if not len(uv):
            raise ValueError("no deck samples inside trim")
        points = classa._face_eval(face).derivs(uv, order=0)[0, 0]
        heights.append(points @ normal)
    return float(np.ptp(np.concatenate(heights)))


def _measure(model, deck, neighbours, normal, source):
    import trimesh

    if not step.shape_valid(model.shape) or model.open or model.solids != 1:
        raise ValueError("expected one valid closed STEP solid")
    rows, info = classa.edge_metrics(model.shape, samples=36)
    seams = [r for r in rows if neighbours.intersection(r["faces"])]
    faces = classa.face_metrics(model.shape, 72, info=info)
    ripples = [r["face"] for r in faces if r["wiggle"]]
    mesh, ids = subd.tessellate(model.shape, deflection=.005)
    if len(np.unique(ids)) != len(model.faces):
        raise ValueError("lost a face while tessellating")
    # Sample physical area on each closed body. The remote field is an
    # approximate distance in the lower blend, so label this a residual.
    points, selected = trimesh.sample.sample_surface(mesh, 40000, seed=0)
    signed = generated.remote_sdf(points)
    roof = np.isin(ids[selected], list(deck))

    def rms(x):
        return float(np.sqrt(np.mean(x*x)))

    result = dict(valid=True, solids=model.solids, openEdges=model.open, faces=len(model.faces),
                  deckFaces=sorted(deck), neighbours=sorted(neighbours), sampleCount=len(points),
                  crownMm=_deck(model, deck, normal), truthFieldRmsMm=rms(signed),
                  deckTruthFieldRmsMm=rms(signed[roof]), deckSamples=int(roof.sum()),
                  sourceRmsMm=rms(resurface._nearest(source, points)[1]), seams=len(seams),
                  maxima={k: max(r[k] for r in seams) for k in ("G0", "G1", "G2", "stripeKink", "combKink")},
                  wiggles=ripples, shoulderWiggles=sorted(neighbours.intersection(ripples)))
    return result, mesh


def _render(out, images):
    """Same perspective and light phase on the two tessellated solid bodies."""
    from PIL import Image, ImageDraw, ImageFont
    from .. import raster, surfacequality

    camera = raster.Camera(position=(25, -90, 230), look_at=(0, 0, 8), up=(0, 1, 0),
                           fov=36, width=2000, height=820)
    sheet = Image.new("RGB", (1600, 1500), "#101921")
    label = ImageFont.truetype("DejaVuSans.ttf", 27)
    draw = ImageDraw.Draw(sheet)
    for j, (title, mesh, data) in enumerate(images):
        array = surfacequality.zebra_image(mesh, camera, stripes=96, axis=(1., .4, 0.),
                                           smooth=0, background=(16, 25, 33))
        sheet.paste(Image.fromarray(array).resize((1600, 656), Image.Resampling.LANCZOS), (0, 750*j+72))
        draw.text((54, 750*j+30), title, font=label, fill="#deedf6")
        draw.text((1546, 750*j+30), f"{data['faces']} faces   /   {data['crownMm']:.4f} mm crown",
                  font=label, fill="#8de6dc", anchor="ra")
    sheet.save(out / "remote-zebra.png")


def run(out, tolerance=.5, seed=0, zebra=False, *, before=None):
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_Plane

    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    source, _ = generated.generate("remote", seed=seed)
    fit_time = None
    if before is None:
        before = out / "before.step"
        fit = resurface.resurface(source, out=before)
        fit_time = fit["seconds"]
    original = stepedit.Model.read(str(before))
    start = perf_counter()
    solid, report = snapblend.snap_deck(original.shape, [0, 0, 1], tolerance=tolerance)
    edit_time = perf_counter() - start
    wrote = step.write_step(solid, str(out / "after.step"), verify=True, decimals=None, keep_readback=True)
    new = stepedit.Model(wrote["readBackShape"])
    elapsed = perf_counter() - start
    plane, = [i for i, f in enumerate(new.faces) if isinstance(BRep_Tool.Surface_s(f), Geom_Plane)]
    neighbours = {j for *_, pair in new.edges_of(plane) for j in pair if j != plane}
    if len(neighbours) != len(report["neighbours"]):
        raise ValueError("lost a deck neighbour")
    normal = report["normal"]
    a, mesh_a = _measure(original, set(report["deck"]), set(report["neighbours"]), normal, source)
    b, mesh_b = _measure(new, {plane}, neighbours, normal, source)
    if zebra:
        _render(out, [("Original fair fit", mesh_a, a), ("Plane and reblended shoulders", mesh_b, b)])
    result = dict(form="remote", level="typical", seed=seed, toleranceMm=tolerance, fitSeconds=fit_time,
                  editSeconds=edit_time, editAndReadbackSeconds=elapsed, edit=report, before=a, after=b)
    (out / "remote.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tolerance", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--zebra", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
