"""Repair twelve real C2 spline joins per Porsche crop in a STEP round trip.

Fit one cubic to each panel, then expose four existing knot lines as STEP
edges by exact knot insertion. The cuts create unequal parameter widths
without adding noise or changing the surface. Compare matching in unit
intervals with recovering the original chart from boundary derivatives.
The joins are internal test cuts, not production part lines.
"""
import json
from pathlib import Path

import numpy as np

from .porsche import _median_ms, panels
from .. import classa, stepedit, surfacing


# Original eight knot spans in each direction. Each cut is an interior
# knot of the fitted surface. Every strip has at least two spans.
_U = (0, 2, 5, 8)
_V = (0, 3, 6, 8)


def _split(s):
    """Raise the multiplicity of each cut from one to three, then take
    adjacent control nets sharing the pole row on their common edge."""
    def cuts(axis):
        return np.repeat(np.array(axis[1:-1]) / axis[-1], 2)

    def strips(axis):
        offsets = np.cumsum(np.r_[0, np.diff(axis) + 2])
        return [slice(i, j + 1) for i, j in zip(offsets, offsets[1:])]

    net = s.insert_knots(u=cuts(_U), v=cuts(_V)).poles
    return [surfacing.Surface(net[i, j]) for i in strips(_U) for j in strips(_V)]


def _sample(patches, per_span):
    """Evaluate at the same parameters on all three versions, seams once."""
    def sites(axis):
        return [np.linspace(0, 1, m * per_span, endpoint=False) if i < len(axis) - 2
                else np.linspace(0, 1, m * per_span + 1) for i, m in enumerate(np.diff(axis))]

    return np.vstack([np.hstack([patches[3*i+j](u, v) for j, v in enumerate(sites(_V))])
                      for i, u in enumerate(sites(_U))])


def _inspect(model, order, original, normals, mesh):
    report = classa.check(model.shape, target="A+", samples=64, grid=36, detail=True)
    counts = report["counts"]
    if (counts["faces"], counts["graded"], counts["openEdges"], counts["singularFaces"]) != (9, 12, 12, 0):
        raise RuntimeError(f"unexpected STEP topology: {counts}")
    patches = [stepedit.to_surface(model.faces[k], nurbs=True)[0] for k in order]
    xyz = _sample(patches, 32)
    delta = xyz - original
    move = np.linalg.norm(delta, axis=2)
    normal = (delta * normals).sum(axis=2)
    # The fit uses even rows AND even columns of the 33 x 33 ray grid.
    held = np.ones(mesh.shape[:2], bool)
    held[::2, ::2] = False
    err = np.linalg.norm(xyz[::8, ::8] - mesh, axis=2)[held]
    metrics = dict(grade=report["class"], graded=counts["graded"], testSamples=err.size,
                   testRmsMm=float(np.sqrt(np.mean(err**2))), testMaxMm=float(err.max()),
                   maxMoveMm=float(move.max()), maxNormalMm=float(np.abs(normal).max()),
                   meanCvEnergy=float(np.mean([f["cvEnergy"] for f in report["faceMetrics"]])),
                   **{key: max(e[key] for e in report["edges"]) for key in ("G0", "G1", "G2", "G3", "combKink")})
    return metrics, patches, move


def benchmark(path, out):
    """Compare STEP edits on the same files. Seven warm calls per method,
    including read, solve, write, face identification and readback checks."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results, images = {}, {}
    for name, grid in panels(path).items():
        s = surfacing.fit_panel(grid[::2, ::2], .25, poles=(11, 11))
        patches = _split(s)
        src = out / f"{name}-source.step"
        with stepedit._quiet():
            surfacing.write_step(surfacing.sew(patches), src, full_precision=True)
        model = stepedit.Model.read(src)
        order = stepedit._face_map([p.face() for p in patches], model.faces)
        if order is None:
            raise RuntimeError(f"{name}: cannot recover input face order")
        faces = np.array(order).reshape(3, 3).tolist()
        t = np.linspace(0., 1., 257)
        n = np.cross(s.derivative(t, t, du=1), s.derivative(t, t, dv=1))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        ref = s(t, t)
        base, before, _ = _inspect(model, order, ref, n, grid)
        if base["maxMoveMm"] > 1.e-8:
            raise RuntimeError(f"{name}: STEP split changed the source by {base['maxMoveMm']} mm")
        results[name] = {"source": base}
        for mode, spans in (("unit", None), ("auto", "auto")):
            dst = out / f"{name}-{mode}.step"
            edit, ms = _median_ms(lambda: stepedit.edit(src, "match-all", out=dst, faces=faces,
                                                         continuity="C3", c3_widths=spans, target="A+"))
            if not edit["ok"] or len(edit["gate"]["touched"]) != 12:
                raise RuntimeError(f"{name} {mode}: {edit['file']}")
            mapping = edit["file"]["faceMap"] or list(range(9))
            ids = [mapping[k] for k in order]
            stats, after, move = _inspect(stepedit.Model.read(dst), ids, ref, n, grid)
            stats.update(editMs=ms, c3Widths=edit["edit"]["c3Widths"])
            results[name][mode] = stats
            if mode == "auto":
                images[name] = before, after, move
    (out / "repair.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    _sheet(images, results, out / "repair.png")
    return results


def _sheet(images, results, path):
    """Compare the reflected strips and map displacement in the input chart."""
    import matplotlib.pyplot as plt
    from ..raster import Camera
    from ..surfacequality import zebra_surfaces

    fig, axes = plt.subplots(len(images), 3, figsize=(16, 13), facecolor="#eff4f6")
    ink = "#203746"
    fig.suptitle("Porsche 911 Carrera 4S    /    Repair across unequal patches", fontsize=22, color=ink)
    for i, (name, (before, after, move)) in enumerate(images.items()):
        cam = Camera(direction="top", width=800, height=420)
        cam.fit(np.concatenate([s.poles.reshape(-1, 3) for s in before + after]))
        for j, (key, patches) in enumerate((("source", before), ("auto", after))):
            tile = axes[i, j]
            tile.imshow(zebra_surfaces(patches, cam, stripes=64, axis=[1., .35, 0.], n=(81, 81)))
            r = results[name][key]
            angle = r["combKink"]
            kink = "< 0.0001°" if angle < .0001 else f"{angle:.2f}°"
            tile.set_title(f"{name.replace('_', ' ').title()}    /    {r['grade']}    /    {kink}", color=ink)
            tile.set_axis_off()
        ax = axes[i, 2]
        x, y = np.ptp(_sample(before, 4)[:, :, :2], axis=(0, 1))
        ax.imshow(move.T, origin="lower", extent=(0, x, 0, y), cmap="magma", vmin=0, vmax=move.max())
        for u, v in zip(_U[1:-1], _V[1:-1]):
            ax.axvline(x*u/8, color="white", ls=":", lw=.8)
            ax.axhline(y*v/8, color="white", ls=":", lw=.8)
        ax.set_axis_off()
        ax.set_title(f"0 – {move.max()*1000:.1f} μm", color=ink)
    for j, label in enumerate(("Input    /    C2", "Repaired    /    C3 auto", "Movement    /    per-panel scale")):
        fig.text((j+.5)/3, .92, label, ha="center", color=ink, fontsize=16, weight="bold")
    fig.text(.5, .025, "Reopened STEP    /    Worst comb angle over 12 joins per panel    /    "
             "Dotted lines mark the cuts. Lighter means more movement at the same parameter.",
             color=ink, ha="center", fontsize=12)
    fig.subplots_adjust(left=.02, right=.98, bottom=.07, top=.87, wspace=.05, hspace=.38)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--out", default="porsche-repair")
    args = parser.parse_args()
    benchmark(args.glb, args.out)
