"""Compare panel interior fits on the Porsche Carrera 4S. Requires DracoPy.

https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Pass the downloaded GLB as argument 1, optionally followed by a PNG path. Each window lies inside one paint
panel in this model's world coordinates (metres). Train on alternate samples
in each direction and measure error in mm on the unseen cell centres.
Grades apply to the individual faces only, not the joints or the whole car.
"""
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import trimesh

from loadpath import classa, surfacing


def panels(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa":
        raise ValueError("expected the pinned Porsche GLB linked in this script")
    scene = trimesh.load_scene(path)
    transform, geometry = scene.graph["boot.008_0"]
    paint = scene.geometry[geometry].copy().apply_transform(transform)
    hood, roof, a, b = sorted(paint.split(only_watertight=False), key=lambda m: -m.area)[:4]
    left, right = sorted((a, b), key=lambda m: m.centroid[0])
    for name, mesh, axis, sign, across, along in [
        ("hood", hood, 1, 1, (-.415, .385), (1., 1.60)),
        ("roof", roof, 1, 1, (-.425, .395), (-.44, .025)),
        ("door-X", left, 0, -1, (-.29, .10), (-.21, .55)),
        ("door+X", right, 0, 1, (-.29, .10), (-.21, .55)),
    ]:
        origins = np.zeros((65, 65, 3))
        origins[:, :, axis] = sign * 2
        origins[:, :, 1 - axis] = np.linspace(*across, 65)[:, None]
        origins[:, :, 2] = np.linspace(*along, 65)
        origins = origins.reshape(-1, 3)
        rays = np.zeros_like(origins)
        rays[:, axis] = -sign
        hits, ids, _ = mesh.ray.intersects_location(origins, rays, multiple_hits=False)
        if len(ids) != len(origins):
            raise ValueError(f"{name} window misses panel at {len(origins) - len(ids)} samples")
        yield name, hits[np.argsort(ids)].reshape(65, 65, 3) * 1000


def rms(error):
    return np.sqrt(np.mean(np.sum(error**2, axis=-1)))


def timed(fn):
    """Median of seven warm runs, excluding I/O and panel sampling."""
    result = fn()
    samples = []
    for _ in range(7):
        start = perf_counter()
        fn()
        samples.append(perf_counter() - start)
    return result, 1000 * np.median(samples)


def compare(name, points):
    train = points[::2, ::2]
    t = np.linspace(0, 1, len(points))[1::2]
    base, ms = timed(lambda: surfacing.fit_surface(train))
    budget = base.fit["rmsDeviation"]
    fair, fair_ms = timed(lambda: surfacing.fit_panel(train, budget, poles=(16, 16), degree=5))
    for label, s, fit_ms in [("default", base, ms), ("jerk", fair, fair_ms)]:
        error = s(t, t) - points[1::2, 1::2]
        report, check_ms = timed(lambda: classa.check(s, grid=65, detail=True))
        face = report["faceMetrics"][0]
        print(f"{name:7} {label:7} {report['class']:4} {s.fit['rmsDeviation']:.5f} {rms(error):.5f} "
              f"{np.linalg.norm(error, axis=-1).max():.5f} {face['cvEnergy']:8.3f} {face['extrema']:4} "
              f"{fit_ms:7.2f} {check_ms:7.2f}")
        yield s, report["class"], face["cvEnergy"], rms(error)


def stripes(s, axis, side, width, height):
    """Orthographic reflection of a 5 degree stripe field, sampled in UV."""
    u, v = (height, width) if axis == 0 else (width, height)
    bu, du = [surfacing.basis(len(s.poles), s.udeg, False, np.linspace(0, 1, u), i) for i in (0, 1)]
    bv, dv = [surfacing.basis(s.poles.shape[1], s.vdeg, False, np.linspace(0, 1, v), i) for i in (0, 1)]

    def deriv(a, b):
        return np.stack([a @ p @ b.T for p in s.poles.transpose(2, 0, 1)], axis=-1)

    n = np.cross(deriv(du, bv), deriv(bu, dv))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    view = np.eye(3)[axis] * side
    r = 2 * (n @ view)[..., None] * n - view
    theta = np.arctan2(.8 * r[..., 1 - axis] + .6 * r[..., 2], r @ view)
    light = .5 + .5 * np.tanh(6 * np.cos(72 * theta))
    light = light[::-1] if axis == 0 else light.T[::-1]
    dark, bright = np.array([21, 34, 49]), np.array([239, 245, 249])
    return (dark + (bright - dark) * light[:, :, None]).astype("uint8")


def sheet(rows, path):
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (1680, 2800), "white")
    draw = ImageDraw.Draw(im)

    def text(x, y, string, size=22, bold=False, color="#172638"):
        font = findfont(FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        draw.text((x, y), string, font=ImageFont.truetype(font, size), fill=color, anchor="lt")

    text(60, 44, "Porsche 911 Carrera 4S", 50, True)
    text(60, 118, "Panel interiors   /   Analytic zebra reflections   /   Matched training RMS per panel", 27)
    text(60, 191, "Default   ·   cubic bending", 31, True)
    text(860, 191, "RMS-constrained   ·   quintic jerk", 31, True, "#007364")
    y = 247
    for name, extent, fits in rows:
        axis = 0 if name.startswith("door") else 1
        side = -1 if name == "door-X" else 1
        w = 760
        h = round(w * extent[2] / extent[0] if axis else w * extent[1] / extent[2])
        draw.line((60, y, 1620, y), fill="#c3cdd1", width=2)
        text(60, y + 22, (name[0].upper() + name[1:]).replace("Door", "Door  ").replace("-", "−"), 25, True)
        text(1275, y + 23, f"Training RMS   {fits[0][0].fit['rmsDeviation']:.3f} mm", 23)
        y += 67
        for x, (s, grade, cv, error) in zip((60, 860), fits):
            im.paste(Image.fromarray(stripes(s, axis, side, w, h)), (x, y))
            passed = grade != "none"
            text(x, y + h + 18, grade if passed else "Fail", 24, True, "#007364" if passed else "#ac4027")
            text(x + 98, y + h + 19, f"cvEnergy  {cv:.2f}      Held-out RMS  {error:.3f} mm", 23)
        y += h + 69
    text(60, y + 8, "Single-face grades on 65 × 65 samples. Each pair shares a view and 5° stripe pitch. No seams graded.")
    im.crop((0, 0, 1680, y + 70)).save(path)


if __name__ == "__main__":
    print("panel   fit     grade train  testRMS testMax cvEnergy peaks  fit_ms check_ms")
    rows = [(name, np.ptp(X, axis=(0, 1)), list(compare(name, X))) for name, X in panels(sys.argv[1])]
    if len(sys.argv) > 2:
        sheet(rows, sys.argv[2])
