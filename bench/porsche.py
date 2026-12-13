"""Compare panel interior fits on the Porsche Carrera 4S. Requires DracoPy.

https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Pass the GLB, optionally followed by a PNG path. Add --max-deviation
in mm for a third fit with an extra limit at every training station.
Each window lies inside one paint panel in world coordinates (metres).
Train on alternate samples and measure error in mm on unseen cell centres.
With --compare-peaks compare global backoff, joint fairing and joint fairing
with extra peak constraints sampled from the mesh. All three use the same
grid RMS budget and peak limit. Also audit 10,000 random rays per window.
Grades apply to the individual faces only, not the joints or the whole car.
"""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from loadpath import classa, surfacing


def _probes(mesh, axis, low, high):
    """Triangle lattice with six subdivisions per edge (includes edge
    midpoints and centroids), plus edge crossings of the window boundary.
    Use only projected coordinates. A ray will select the visible sheet.
    """
    uv = (np.asarray(mesh.vertices)[:, [1 - axis, 2]] - low) / (high - low)
    tri = uv[mesh.faces]
    tri = tri[(tri.max(axis=1) >= 0).all(axis=1) & (tri.min(axis=1) <= 1).all(axis=1)]
    n = 6
    bary = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n+1-i)]) / n
    points = [(bary @ tri).reshape(-1, 2)]
    a, b = uv[mesh.edges_unique].transpose(1, 0, 2)
    for k in (0, 1):
        for wall in (0., 1.):
            keep = (a[:, k] - wall) * (b[:, k] - wall) < 0
            step = b[keep] - a[keep]
            t = (wall - a[keep, k]) / step[:, k]
            points.append(a[keep] + t[:, None] * step)
    # Deduplicate the two orientations of each shared edge.
    samples = np.unique(np.vstack(points).round(12), axis=0)
    samples = samples[((samples >= 0) & (samples <= 1)).all(axis=1)]
    if ((samples * 32 % 1 == .5).all(axis=1)).any():
        raise ValueError("a mesh sample coincides with a test centre")
    return samples


def panels(path, compare_peaks=False):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa":
        raise ValueError("expected the pinned Porsche GLB linked in this script")
    rng = np.random.default_rng(17329)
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
        def hits(xy):
            origins = np.zeros((len(xy), 3))
            origins[:, axis] = sign * 2
            origins[:, [1 - axis, 2]] = xy
            rays = np.zeros_like(origins)
            rays[:, axis] = -sign
            points, ids, _ = mesh.ray.intersects_location(origins, rays, multiple_hits=False)
            if len(ids) != len(origins):
                raise ValueError(f"{name} window misses panel at {len(origins) - len(ids)} samples")
            return points[np.argsort(ids)] * 1000

        xy = np.stack(np.meshgrid(np.linspace(*across, 65), np.linspace(*along, 65), indexing="ij"), axis=-1)
        grid = hits(xy.reshape(-1, 2)).reshape(65, 65, 3)
        if not compare_peaks:
            yield name, grid
            continue
        low, high = np.array([across, along]).T
        uv = _probes(mesh, axis, low, high)
        test = rng.random((10000, 2))
        yield name, grid, np.column_stack((uv, hits(low + uv*(high-low)))), (
            test, hits(low + test*(high-low)))


def rms(error):
    return np.sqrt(np.mean(np.sum(error**2, axis=-1)))


def timed(fn):
    """First call and median of seven warm runs, excluding I/O and sampling."""
    start = perf_counter()
    result = fn()
    first = 1000 * (perf_counter() - start)
    samples = []
    for _ in range(7):
        start = perf_counter()
        fn()
        samples.append(perf_counter() - start)
    return result, first, 1000 * np.median(samples)


def compare(name, points, limit, extra=None, audit=None):
    train = points[::2, ::2]
    t = np.linspace(0, 1, len(points))[1::2]
    base = timed(lambda: surfacing.fit_surface(train))
    budget = base[0].fit["rmsDeviation"]
    if extra is None:
        fits = [("default", base)]
        variants = [("jerk", None, "backoff", None)]
        if limit is not None:
            variants.append(("limited", limit, "backoff", None))
    else:
        fits = []
        variants = [("backoff", limit, "backoff", None), ("fair", limit, "fair", None),
                    ("mesh", limit, "fair", extra)]
    for label, cap, method, samples in variants:
        # Time a fresh factorization for each fit before repeating that layout.
        surfacing._quintic_modes.cache_clear()
        fits.append((label, timed(lambda: surfacing.fit_panel(
            train, budget, poles=(16, 16), degree=5, max_deviation=cap, peak_method=method, peak_samples=samples))))
    for label, (s, first, fit_ms) in fits:
        error = s(t, t) - points[1::2, 1::2]
        report, _, check_ms = timed(lambda: classa.check(s, grid=65, detail=True))
        face = report["faceMetrics"][0]
        peak = np.linalg.norm(error, axis=-1).max()
        stats = ""
        if audit is not None:
            uv, target = audit
            d = np.linalg.norm(s(*uv.T, grid=False) - target, axis=1)
            stats = (f" {s.fit.get('peakSampleCount', 0):7} {np.percentile(d, 99):.5f}"
                     f" {d.max():.5f} {np.count_nonzero(d > limit):5}")
        print(f"{name:7} {label:7} {report['class']:4} {s.fit['rmsDeviation']:.5f} "
              f"{s.fit['maxDeviation']:.5f} {rms(error):.5f} {peak:.5f} {face['cvEnergy']:8.3f} "
              f"{face['extrema']:4} {first:8.2f} {fit_ms:7.2f} {check_ms:7.2f}{stats}")
        yield s, report["class"], face["cvEnergy"], rms(error), peak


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


def sheet(rows, path, limit, compare_peaks=False):
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import Image, ImageDraw, ImageFont

    width = 1680 if limit is None else 2480
    im = Image.new("RGB", (width, 2950), "white")
    draw = ImageDraw.Draw(im)

    def text(x, y, string, size=22, bold=False, color="#172638"):
        font = findfont(FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        draw.text((x, y), string, font=ImageFont.truetype(font, size), fill=color, anchor="lt")

    text(60, 44, "Porsche 911 Carrera 4S", 50, True)
    text(60, 118, "Panel interiors   /   Analytic zebra reflections   /   Same RMS budget per panel", 27)
    if compare_peaks:
        text(60, 191, "Global backoff", 31, True)
        text(860, 191, "Joint fairing   ·   grid", 31, True, "#007364")
        text(1660, 191, "Joint fairing   ·   grid + mesh", 31, True, "#215da1")
        text(2000, 119, f"Peak limit   {limit:g} mm", 27, True, "#215da1")
    else:
        text(60, 191, "Default   ·   cubic bending", 31, True)
        text(860, 191, "RMS-constrained   ·   quintic jerk", 31, True, "#007364")
        if limit is not None:
            text(1660, 191, f"Quintic   ·   {limit:g} mm peak limit", 31, True, "#215da1")
    y = 247
    for name, extent, fits in rows:
        axis = 0 if name.startswith("door") else 1
        side = -1 if name == "door-X" else 1
        w = 760
        h = round(w * extent[2] / extent[0] if axis else w * extent[1] / extent[2])
        draw.line((60, y, width - 60, y), fill="#c3cdd1", width=2)
        text(60, y + 22, (name[0].upper() + name[1:]).replace("Door", "Door  ").replace("-", "−"), 25, True)
        metric = "rmsTolerance" if compare_peaks else "rmsDeviation"
        text(width - 460, y + 23, f"Training RMS budget   {fits[0][0].fit[metric]:.3f} mm", 23)
        y += 67
        for x, (s, grade, cv, error, peak) in zip((60, 860, 1660), fits):
            im.paste(Image.fromarray(stripes(s, axis, side, w, h)), (x, y))
            passed = grade != "none"
            text(x, y + h + 18, grade if passed else "Fail", 24, True, "#007364" if passed else "#ac4027")
            text(x + 88, y + h + 19, f"cvEnergy {cv:.2f}     Test RMS {error:.3f}     Max {peak:.3f} mm", 22)
        y += h + 69
    text(60, y + 8, "Single-face grades on 65 × 65 samples. Each pair shares a view and 5° stripe pitch. No seams graded.")
    text(60, y + 49, "Test errors use 1,024 held-out cell centres per panel. Limits apply to training points only.", 22)
    text(60, y + 90, "Derived from Porsche 911 Carrera 4S by Karol Miklas via PlayCanvas   /   CC BY-SA 4.0", 20)
    im.crop((0, 0, width, y + 148)).save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("png", nargs="?")
    parser.add_argument("--max-deviation", type=float, help="peak training error limit in mm")
    parser.add_argument("--compare-peaks", action="store_true", help="compare backoff, fair and extra mesh samples")
    args = parser.parse_args()
    if args.compare_peaks and args.max_deviation is None:
        parser.error("--compare-peaks requires --max-deviation")
    surfacing._occ()
    columns = "panel   fit     grade trainRMS trainMax testRMS testMax cvEnergy peaks first_ms warm_ms check_ms"
    print(columns + ("   extra randP99 randMax  over" if args.compare_peaks else ""))
    rows = [(name, np.ptp(X, axis=(0, 1)), list(compare(name, X, args.max_deviation, *data)))
            for name, X, *data in panels(args.glb, args.compare_peaks)]
    if args.png:
        sheet(rows, args.png, args.max_deviation, args.compare_peaks)
