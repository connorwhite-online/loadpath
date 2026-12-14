"""Compare curvature variation with reflection terms on six Carrera faces.

OPENBLAS_NUM_THREADS=1 python bench/porsche_highlight.py porsche.glb --output nets.npz

Use the pinned GLB and unchanged paint and glass windows of the two
Porsche benchmarks. The plates share samples, control layouts, soft source
band, optimizer and quadrature. Only the fitted energy differs. The
baseline uses fairfit's exact graph residual, without a closed cage.
Add --inspect DIR to include the four-light fit, STEP readback and an independent angular zebra audit.
The latter uses the atan2 of reflected rays like surfacequality, including
lights rotated 22.5 degrees away from the fixed banks.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from loadpath import classa, fairfit, highlight, step, surfacing
from loadpath.benchmarks.porsche import panels as glass, _median_ms
if __package__:
    from .porsche import panels as paint
else:
    from porsche import panels as paint


def six(path):
    yield from paint(path)
    for name, points in glass(path, n=65).items():
        if name in ("windshield", "rear_glass"):
            # Return the glass from Z up to the scene's Y up, increasing Z.
            yield name, points[:, ::-1, [0, 2, 1]] * [1, 1, -1]


_PITCH = np.deg2rad(5.)


def _rays(surface, t):
    n = np.cross(surface.derivative(t, t, 1, 0), surface.derivative(t, t, 0, 1))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return 2*n[..., 2:] * n - [0, 0, 1]


def _audit(surface, size):
    """RMS change of stripe direction and relative spatial frequency per
    image diagonal, with a one-stripe visibility floor. Include unseen banks.
    Compare derivatives of unwrapped angles, independent of the analytic jet.
    """
    t = np.linspace(0, 1, 129)
    rays = _rays(surface, t)
    step = size / (len(t)-1)
    diagonal = np.linalg.norm(size)

    def measure(theta):
        phase = np.arctan2(rays[..., 0]*np.cos(theta) + rays[..., 1]*np.sin(theta), rays[..., 2])
        angle = np.unwrap(np.unwrap(phase, axis=0), axis=1)
        gx, gy = np.gradient(angle, *step)
        xx, xy = np.gradient(gx, *step)
        yx, yy = np.gradient(gy, *step)
        g2 = gx**2 + gy**2
        # H projected on the stripe tangent measures turning, on the
        # normal measures frequency change. Ignore the one-sided stencil.
        scale = diagonal**2 / (g2 + (_PITCH/diagonal)**2)
        scale = np.divide(scale, g2, out=np.zeros_like(g2), where=g2 > 0)
        turn = scale * ((gx*yx - gy*xx)**2 + (gx*yy - gy*xy)**2)
        spacing = scale * ((gx*xx + gy*yx)**2 + (gx*xy + gy*yy)**2)
        return np.array([a[2:-2, 2:-2].mean() for a in (turn, spacing)])

    def banks(orientation):
        change = np.sqrt((measure(orientation) + measure(orientation + np.pi/2))/2)
        return dict(direction=change[0], spacing=change[1], combined=np.linalg.norm(change))

    return dict(axial=banks(0.), diagonal=banks(np.pi/4), oblique=banks(np.pi/8))


def _sheet(pairs, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(pairs), 8, figsize=(26, 17))
    fig.subplots_adjust(left=.085, right=.98, bottom=.045, top=.91, wspace=.05, hspace=.16)
    fig.text(.025, .967, "Porsche 911 Carrera 4S    /    Reflection lines", fontsize=22, weight="bold")
    fig.text(.026, .942, "Open panels   •   0.5 mm soft band   •   5° light pitch   •   "
             "Off-grid RMS in mm   •   Left group uses 0° lights   •   Right group uses 22.5° lights", fontsize=12)
    t = np.linspace(0, 1, 641)
    for row, (name, size, fits) in enumerate(pairs):
        for j, (label, s, stats) in enumerate(fits):
            rays = _rays(s, t)
            for k, theta in enumerate((0., np.pi/8)):
                ax = axes[row, 4*k+j]
                phi = np.arctan2(rays[..., 0]*np.cos(theta) + rays[..., 1]*np.sin(theta), rays[..., 2])
                light = .5 + .5*np.tanh(6*np.sin((2*np.pi/_PITCH)*phi))
                if size[0] >= size[1]:
                    light = light.T
                ax.imshow(light, cmap="gray", vmin=-.15, vmax=1.07, origin="lower",
                          extent=[0, max(size), 0, min(size)], interpolation="lanczos")
                ax.set_axis_off()
                ax.set_title(f"{label}    {stats['testRms']:.3f}", fontsize=11,
                             color=("#26334c", "#2565a1", "#00685f", "#674185")[j], weight="bold")
        axes[row, 0].text(-.05, .5, name.replace("_", " "), ha="right", va="center",
                          fontsize=12, weight="bold", transform=axes[row, 0].transAxes)
    fig.text(.025, .016, "Adapted from Porsche 911 Carrera 4S by Karol Miklas via PlayCanvas   /   CC BY-SA 4.0"
             "     •     Same view and phase within each group. Doors shown lengthwise.", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _rotations(jet, diagonal):
    """Check the angular integral by independent 1° midpoint summation.

    Project the Hessian onto the gradient (spacing) and its perpendicular
    (turning). At stationary points these are undefined, so include the
    unsplit energy there in the total only. Keep the two-light scale.
    """
    _, grad, hess = highlight.field(jet)
    scores = []
    for angle in np.deg2rad(np.arange(180) + .5):
        light = np.array([np.cos(angle), np.sin(angle)])
        g = light @ grad
        H = light @ hess.reshape(-1, 2, 4)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        n = np.divide(g, norm, out=np.zeros_like(g), where=norm > 0)
        H /= np.hypot(norm, 1/diagonal)
        T = H.reshape(-1, 2, 2)
        normal = np.einsum("ni,nij->nj", n, T)
        tangent = np.einsum("ni,nij->nj", n[:, ::-1] * [1, -1], T)
        scores.append([2*np.sum(A**2)/len(g) for A in (H, tangent, normal)])
    mean, turn, spacing = np.mean(scores, axis=0)
    return dict(rotatedMean=mean, rotatedTurn=turn, rotatedSpacing=spacing,
                rotatedWorst=max(row[0] for row in scores))


def benchmark(path, output, band=.5, step_dir=None, inspect=None):
    if inspect is not None:
        from OCP.BRep import BRep_Tool
        inspect.mkdir(parents=True, exist_ok=True)
        step_dir = step_dir or inspect
        pairs = []
    if step_dir is not None:
        step_dir.mkdir(parents=True, exist_ok=True)
    nets, rows = {}, {}
    for name, X in six(path):
        axis = 0 if name.startswith("door") else 1
        lengths = np.ptp(X[:, :, [1-axis, 2]], axis=(0, 1))
        t = np.linspace(0, 1, len(X))[1::2]
        poles = (12, 12)
        B = highlight._matrix(poles, lengths, (t, t))
        fits = []
        modes = ("fairfit", "highlight", "isotropic")
        if inspect is not None:
            modes = ("fairfit", "highlight", "highlight4", "isotropic")
        for mode in modes:
            f, ms = _median_ms(lambda: highlight.fit(X[::2, ::2], axis, band, poles=poles, energy=mode))
            key = name + "_" + mode
            nets[key] = f.poles
            miss = np.linalg.norm(f(t, t) - X[1::2, 1::2], axis=2)
            jet = B @ f.poles[:, :, axis].ravel()
            checked = f
            if step_dir is not None:
                saved = surfacing.write_step(f, step_dir/(key + ".step"), full_precision=True)
                shape = step.read_step(saved)
                if not step.shape_valid(shape):
                    raise ValueError(f"invalid STEP for {key}")
                checked, = classa._topology(shape)[0]
                D = classa._face_eval(checked).grid_derivs(t, t)
                miss = np.linalg.norm(D[0, 0] - X[1::2, 1::2].reshape(-1, 3), axis=1)
                jet = np.column_stack([D[i, j][:, axis] / lengths[0]**i / lengths[1]**j
                                       for i, j in fairfit._DERIVS])
            # Mean squared relative change in stripe frequency and
            # direction, summed over the two stripe fields, per mm².
            field = np.mean(np.sum(highlight._residual(jet, np.linalg.norm(lengths))**2, axis=1))
            report = classa.check(checked, grid=65, detail=True)
            rows[key] = dict(fit=f.fit, stepReadback=step_dir is not None,
                             **_rotations(jet, np.linalg.norm(lengths)), medianMs=ms, fieldVariation=float(field),
                             testRms=float(np.mean(miss**2)**.5), testMax=float(miss.max()),
                             outsideBand=int((miss > band).sum()), grade=report["class"],
                             cvEnergy=report["faceMetrics"][0]["cvEnergy"])
            if inspect is not None:
                back = surfacing.Surface.from_geom(BRep_Tool.Surface_s(checked))
                row = rows[key]
                row["stepGrade"] = report["class"]
                uv = np.linspace(0, 1, 65)
                row["stepMaxDrift"] = float(np.linalg.norm(back(uv, uv) - f(uv, uv), axis=-1).max())
                local = back.with_poles(back.poles[..., [1-axis, 2, axis]])
                row["angular"] = _audit(local, lengths)
                labels = {"fairfit": "Fairfit", "highlight": "2 lights",
                          "highlight4": "4 lights", "isotropic": "All angles"}
                fits.append((labels[mode], local, row))
            print(key, rows[key])
        if inspect is not None:
            pairs.append((name, lengths, fits))
    if inspect is not None:
        _sheet(pairs, inspect / "zebra.png")
    np.savez(output, **nets)
    Path(output).with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--output", type=Path, default=Path("highlight.npz"))
    parser.add_argument("--band", type=float, default=.5)
    parser.add_argument("--step-dir", type=Path, help="export and score reopened STEP faces")
    parser.add_argument("--inspect", type=Path, help="also fit four banks and render angular STEP checks")
    args = parser.parse_args()
    benchmark(args.glb, args.output, args.band, args.step_dir, args.inspect)
