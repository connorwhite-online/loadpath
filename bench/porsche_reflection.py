"""Matched reflection-line fitting on six interiors of the PlayCanvas Carrera.

Requires the surface and render extras. Pin the GLB from bench/porsche.py.
Use the four paint scans in bench/porsche.py and both glass scans from
loadpath.benchmarks.porsche. All coordinates are millimetres in right-handed
frames with Z out of the panel. Hold back every cell centre from the fits.
Compare fairfit curvature variation with the angular and screen-space
reflection terms in highlight.fit. Grade each face without joins. STEP
and JSON include all four fits. Render curvature vs angular after STEP.
JSON keeps cell-centre fieldPeak and boundaryPeak separate, with UV
locations for both. Peak comparisons on the sheets use the larger.

gridDeviation compares all 65 × 65 source samples with the reopened
STEP, including 2,112 training-cell edge midpoints. Only cell centres
are reserved for testing. Add --mark-deviations for companion zebra
sheets locating every sampled miss outside the band. These grid checks
do not bound the error between samples. Checked on both doors, the
hood, roof and glass, including the outermost sample rows.

Add --guard to check a separate final projection at training points
and mesh probes. Centre samples stay disjoint from all fit points.
With --guard --refine N, also fit N constrained angular refinement
rounds and render the angular pair before and after refinement.
Add --quartic to compare quadratic and quartic refinement from the
same guarded fit. Both use the same number of refinement rounds.
Use --mixed to include both baselines and draw quadratic and mixed
refinement side by side at the same round count. Add --balance-rim
to compare mixed refinement with its adaptive perimeter term.
Use --mixed-rim to compare that mixed fit with a quadratic face
integral and a sixth-power perimeter penalty on the reopened panels.
Add --balance-rim here to also penalize sixth powers across the face
and require separate decreases over the face and its perimeter.
Add --light-sweep to repeat the last angular method with 32 evenly
spaced lights and compare full and compressed fits on the same axes.
Use --sextic to compare quartic with staged quartic then sextic
refinement at the same total round count (at least two).
Use --rim to compare staged sextic with adaptive perimeter weighting.
Use --focus to compare the rim fit with one extra reweighted edge step.
Add --focus-steps N above one to compare one step with up to N steps.
Add --focus-interior to compare edge focus with the same step budget
also available to maxima inside the window.
Add --focus-edge-energy to compare norm and sixth-power energy ratios
on the perimeter with the same focus settings and round budget.
Add --balance-rim to --rim or --focus to compare the selected fit
with balanced perimeter steps at the same round budget.
Use --repair with positive --refine to compare all three screen fits
before and after optional curvature comb repair.
--triangle-precision also bounds the interiors of clipped GLB triangles
and repeats the bound after STEP import.
Use --audit-triangles MM instead to check the exported fit against
those triangles without adding any constraints. A peak interval that
straddles the band is unresolved. Checked on the guarded windshield
where the grid passes but a triangle exceeds the band.

OPENBLAS_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out
"""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from loadpath import classa, step, stepedit, surfacing
from loadpath.benchmarks.porsche import panels, guarded_panels

if __package__:
    from .porsche import panels as paint
else:
    from porsche import panels as paint


def six_faces(path, *, network=False, guard=False):
    """Use a local outward Z for each patch. For the primitive audit
    retain the original network roof and hood alongside the doors."""
    grids, probes = guarded_panels(path) if guard else (panels(path, n=65), {})
    for name, points, *extra in paint(path, compare_peaks=guard):
        if name == "door-X":
            order, signs = [1, 2, 0], [1., -1., -1.]
        elif name == "door+X":
            order, signs = [1, 2, 0], [1., 1., 1.]
        elif not network:
            order, signs = [0, 2, 1], [1., -1., 1.]
        else:
            continue
        g = points[:, ::int(signs[1]), order] * signs
        grids[name] = g
        if guard:
            xyz = extra[0][:, 2:][:, order] * signs
            uv = extra[0][:, :2].copy()
            if signs[1] < 0:
                uv[:, 1] = 1 - uv[:, 1]
            probes[name] = np.column_stack((uv, xyz))
    if len(grids) != 6:
        raise ValueError("expected four upward-facing panels and two doors")
    for name, g in grids.items():
        xy = np.linspace(g[0, 0, :2], g[-1, -1, :2], 65)
        if not (np.isfinite(g).all() and (np.diff(xy, axis=0) > 0).all()
                and np.allclose(g[:, :, 0], xy[:, :1], rtol=0, atol=1e-9)
                and np.allclose(g[:, :, 1], xy[:, 1], rtol=0, atol=1e-9)):
            raise ValueError(f"{name} is not a rectangular height scan")
    if guard:
        for name, rows in probes.items():
            station = rows[:, :2]*32
            if np.any(np.all(np.isclose(station % 1, .5, rtol=0, atol=1e-12), axis=1)):
                raise ValueError(f"{name} probe overlaps a test centre")
        return grids, probes
    return grids


def timed(points, band, methods, repeats, probes, triangles=None, precision=None):
    """Alternate the order of warm fits. Exclude STEP I/O and grading."""
    from loadpath.highlight import fit
    from loadpath.stripefield import Field

    times = {key: [] for key in methods}
    surfaces = {}
    for i in range(repeats + 1):
        for key in methods if i % 2 == 0 else reversed(methods):
            wall, cpu = perf_counter(), process_time()
            options = methods[key].copy()
            energy = options.pop("energy", key)
            refine = options.pop("refine", 0)
            loss = options.pop("refine_loss", "quadratic")
            focus_steps = options.pop("focus_steps", 1)
            focus_interior = options.pop("focus_interior", False)
            focus_edge_energy = options.pop("focus_edge_energy", False)
            balance_rim = options.pop("balance_rim", False)
            compress_lights = options.pop("compress_lights", False)
            field = Field(**options) if energy == "angular" else None
            surfaces[key] = fit(points, axis=2, band=band, energy=energy, highlights=field, refine=refine,
                                peak_samples=probes, peak_triangles=triangles, triangle_precision=precision,
                                refine_loss=loss, focus_steps=focus_steps, focus_interior=focus_interior,
                                focus_edge_energy=focus_edge_energy, balance_rim=balance_rim,
                                compress_lights=compress_lights)
            if i:
                times[key].append((perf_counter() - wall, process_time() - cpu))
    for key in methods:
        wall, cpu = np.median(times[key], axis=0) * 1000
        yield key, surfaces[key], dict(wallMs=float(wall), cpuMs=float(cpu))


def readback(path):
    from OCP.BRep import BRep_Tool

    shape = step.read_step(str(path))
    if not step.shape_valid(shape):
        raise ValueError(f"invalid STEP for {path}")
    face, = classa._topology(shape)[0]
    geom = BRep_Tool.Surface_s(face)
    if not classa._uv_rectangle(face, *geom.Bounds()):
        raise ValueError(f"{path} is not a complete rectangular patch")
    return shape, surfacing.Surface.from_geom(geom)


def _grid_deviation(delta, dz, band):
    """3D misses at matching UV, with signed height along the outward Z axis."""
    # One odd index marks a cell-edge midpoint. Include the outer rim
    # and count each shared edge once. Guard probes can overlap this set.
    nu, nv = delta.shape
    mid = delta[np.arange(nu)[:, None] % 2 != np.arange(nv) % 2]
    scale = np.array([nu - 1, nv - 1])
    peak = np.unravel_index(delta.argmax(), delta.shape)
    outside = np.argwhere(delta > band)
    return dict(samples=delta.size, rmsMm=float(np.mean(delta**2)**.5),
                maxMm=float(delta[peak]), peakUV=(peak / scale).tolist(),
                peakDeltaZMm=float(dz[peak]), aboveBand=len(outside),
                outsideUV=(outside / scale).tolist(),
                trainAboveBand=int((delta[::2, ::2] > band).sum()),
                midpointSamples=mid.size, midpointRmsMm=float(np.mean(mid**2)**.5),
                midpointMaxMm=float(mid.max()), midpointAboveBand=int((mid > band).sum()))


def _triangle_status(peak, band):
    if peak["upper"] <= band:
        return "inside"
    return "outside" if peak["lower"] > band else "unresolved"


def _peak_label(peak):
    """Round the displayed interval outwards. Classify at full precision."""
    lo, hi = peak["lower"], peak["upper"]
    if lo == hi:
        return f"≈ {lo:.5f}"
    return f"{np.floor(lo*1e5)/1e5:.5f}–{np.ceil(hi*1e5)/1e5:.5f}"


def measure(s, path, grid, band, *, mesh=None, precision=None, audit_precision=None):
    from loadpath.stripefield import Field

    with stepedit._quiet():
        surfacing.write_step(s, path, full_precision=True)
    shape, back = readback(path)
    report = classa.check(shape, target="A+", grid=65, samples=65, detail=True)
    face, = report["faceMetrics"]
    xyz = back.grid(*grid.shape[:2])[2]
    if not np.allclose(xyz[:, :, :2], grid[:, :, :2], atol=1e-7, rtol=0):
        raise ValueError(f"{path} lost its linear mapping to the source grid")
    error = xyz - grid
    delta = np.linalg.norm(error, axis=-1)
    train, test = delta[::2, ::2], delta[1::2, 1::2]
    field35, field125, field80 = Field(angles=[35., 125., 80.]).metrics(back, n=65, boundary=True)
    stats = dict(poles=list(back.poles.shape[:2]), degree=[back.udeg, back.vdeg],
                 grade65=report["class"], extrema65=face["extrema"], cvEnergy65=face["cvEnergy"],
                 grade129=classa.check(shape, target="A+", grid=129, samples=129)["class"],
                 trainRmsMm=float(np.mean(train**2)**.5), trainMaxMm=float(train.max()),
                 testRmsMm=float(np.mean(test**2)**.5), testMaxMm=float(test.max()),
                 testAboveBand=int((test > band).sum()),
                 gridDeviation=_grid_deviation(delta, error[:, :, 2], band),
                 field35=field35, field125=field125, field80=field80)
    if mesh is not None:
        from loadpath import panelerror
        xyz, triangles, uv = mesh
        face, = classa._topology(shape)[0]
        tolerance = precision/4 if precision is not None else audit_precision
        check = panelerror.triangle_peak(face, xyz, triangles, uv, tolerance)
        stats.update(trianglePeak=check, triangles=len(triangles), triangleStatus=_triangle_status(check, band))
        if precision is not None:
            if check["upper"] > band:
                raise ValueError(f"{path} exceeds the triangle limit after STEP import")
            stats["triangleWitnessUV"] = s.fit["triangleWitnessUV"]
    return back, stats


def pattern(s, width, height, angle):
    """Top view of an affine XY scan. Sample spline normals at pixel centres."""
    from loadpath.raster import Camera
    from loadpath.surfacequality import _reflection_angles

    u, v = [(np.arange(n) + .5) / n for n in (width, height)]
    normals = np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1))
    theta = np.deg2rad(angle)
    phase = _reflection_angles(normals.reshape(-1, 3), None, Camera(direction="top"),
                               [np.cos(theta), np.sin(theta), 0])
    return 90 * phase.reshape(width, height).T[::-1]  # 360° / 4°


def sheet(rows, path, band, angle, guard, refine=0, bounded=False):
    sheets(rows, {angle: path}, band, guard, refine, bounded)


def sheets(rows, paths, band, guard, refine=0, bounded=False, quartic=False, sextic=False, rim=False, focus=False,
           repair=None, focus_steps=1, focus_interior=False, focus_edge_energy=False, balance_rim=False,
           mark_deviations=False, mixed=False, mixed_rim=False, light_sweep=False):
    """Sample each surface once, retaining only the downsampled tiles."""
    from PIL import Image
    from loadpath.surfacequality import zebra_scan

    angles = list(paths)

    def tiles(surface, extent):
        w, h = np.rint(750 * extent / extent.max()).astype(int)
        images = zebra_scan(surface, 2*w, 2*h, angles, stripes=90)  # 4° pitch
        result = {}
        for angle, light in zip(angles, images):
            tile = Image.fromarray(light).resize((w, h), Image.Resampling.LANCZOS)
            if h > w:
                tile = tile.transpose(Image.Transpose.ROTATE_90)
            result[angle] = tile
        return result

    rendered = [(name, extent, [(tiles(s, extent), row) for s, row in pair])
                for name, extent, pair in rows]
    for angle, path in paths.items():
        outputs = [(path, False)]
        if mark_deviations:
            path = Path(path)
            outputs.append((path.with_stem(path.stem + "-deviation"), True))
        for target, marked in outputs:
            _sheet(rendered, target, band, angle, guard, refine, bounded, quartic, sextic, rim, focus, repair,
                   focus_steps, focus_interior, focus_edge_energy, balance_rim, marked,
                   mixed=mixed, mixed_rim=mixed_rim, light_sweep=light_sweep)


def _mark_deviations(draw, box, rotated, report, witness=None):
    """Map UV to the pixel-centred zebra scan, including its 90° CCW rotation."""
    left, top, width, height = box

    def bounds(u, v, r):
        x, y = (1 - v, 1 - u) if rotated else (u, 1 - v)
        x, y = left + x * width - .5, top + y * height - .5
        return x - r, y - r, x + r, y + r

    for u, v in report["outsideUV"]:
        draw.ellipse(bounds(u, v, 5), fill="#FF775F", outline="#101A24", width=1)
    if report["aboveBand"]:
        u, v = report["peakUV"]
        draw.ellipse(bounds(u, v, 13), outline="#101A24", width=6)
        draw.ellipse(bounds(u, v, 12), outline="#FFD76E", width=4)
    if witness is not None:
        draw.rectangle(bounds(*witness, 19), outline="#101A24", width=6)
        draw.rectangle(bounds(*witness, 18), outline="#65E3C6", width=4)


def _sheet(rows, path, band, angle, guard, refine, bounded, quartic, sextic, rim, focus, repair=None,
           focus_steps=1, focus_interior=False, focus_edge_energy=False, balance_rim=False, marked=False,
           mixed=False, mixed_rim=False, light_sweep=False):
    """Lay out the matched tiles at the same scale within each row."""
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import Image, ImageDraw, ImageFont

    paper, ink, muted, accent = "#101A24", "#F1F5FB", "#A9BDCD", "#65E3C6"
    image = Image.new("RGB", (2080, 4600), paper)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size, color=ink, bold=False, anchor="lt"):
        font = findfont(FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        draw.text((x, y), text, color, ImageFont.truetype(font, size), anchor=anchor)

    label(60, 52, "LOADPATH     /     REFLECTION STUDY", 25, accent, True)
    triangles = marked and any("trianglePeak" in row for _, _, pair in rows for _, row in pair)
    if marked:
        key = "Coral dots mark grid misses. Gold rings mark the worst."
        if triangles:
            key += " Teal squares mark triangle misses."
        label(2020, 52, key, 25, ink, anchor="rt")
    label(60, 116, "Porsche 911 Carrera 4S", 56, bold=True)
    axis = "fit axis" if angle == 35 else "unseen axis"
    if repair or light_sweep:
        axis = "lighting"
    limit = "triangle limit" if bounded else "probe limit" if guard else "soft band"
    label(2020, 134, f"{angle}° {axis}     /     4° pitch     /     {band:g} mm {limit}", 31, muted, anchor="rt")
    label(60, 222, "Six open panels", 33, muted, True)
    titles = ("Guarded angular", "Refined angular") if refine else ("Fairfit curvature energy", "With angular energy")
    if light_sweep:
        titles = ("32 lights", "Same lights, compressed")
    elif repair:
        titles = (repair, "With comb repair")
    elif mixed_rim and balance_rim:
        titles = ("Quadratic face + sextic rim", "Mixed sextic face + sextic rim")
    elif mixed and balance_rim:
        titles = ("Mixed refinement", "Mixed with adaptive rim")
    elif balance_rim:
        titles = ("Original rim steps", "Balanced rim steps")
    elif focus_edge_energy:
        titles = ("Norm-weighted edges", "Energy-weighted edges")
    elif focus_interior:
        titles = ("Edge focus", "Edge and interior focus")
    elif focus_steps > 1:
        titles = ("One focused step", f"Up to {focus_steps} focused steps")
    elif focus:
        titles = ("Adaptive rim weighting", "Focused rim step")
    elif rim:
        titles = ("Quartic then sextic", "Adaptive rim weighting")
    elif sextic:
        titles = ("Quartic refinement", "Quartic then sextic")
    elif mixed_rim:
        titles = ("Mixed refinement", "Quadratic face + sextic rim")
    elif mixed:
        titles = ("Quadratic refinement", "Mixed refinement")
    elif quartic:
        titles = ("Quadratic refinement", "Quartic refinement")
    label(846, 222, titles[0], 33, bold=True, anchor="mt")
    label(1640, 222, titles[1], 33, accent, True, "mt")
    y = 300
    for index, (name, extent, pair) in enumerate(rows, 1):
        bottom = y + pair[0][0][angle].height
        draw.line((60, y - 26, 2020, y - 26), fill="#385166", width=2)
        label(60, y + 22, f"{index:02}", 25, accent, True)
        title = name.replace("door-", "Door −").replace("door+", "Door +").replace("_", " ")
        label(60, y + 80, title[0].upper() + title[1:], 40, bold=True)
        label(60, y + 145, f"{extent[0]:.0f} × {extent[1]:.0f} mm", 27, muted)
        peak = mixed_rim or mixed or quartic or sextic or rim or focus
        label(60, y + 238, "Grid + rim peak" if peak else "Field RMS", 27, muted)
        fields = [row[f"field{angle}"] for _, row in pair]
        a, b = (1e6 * (max(f["fieldPeak"], f["boundaryPeak"] or 0.) if peak else f["fieldRms"]) for f in fields)
        label(60, y + 285, f"{a:.3f} → {b:.3f}", 33, accent if b < a else ink, True)
        label(60, y + 337, "µrad/mm²", 23, muted)
        for cx, (tiles, row) in zip((846, 1640), pair):
            tile = tiles[angle]
            left = cx - tile.width // 2
            image.paste(tile, (left, y))
            grade = "No A grade" if row["grade129"] == "none" else f"Grade {row['grade129']}"
            caption = f"RMS {row['testRmsMm']:.3f}    Peak {row['testMaxMm']:.3f} mm    {grade}"
            if marked:
                report = row["gridDeviation"]
                rotated = extent[1] > extent[0] and tile.width != tile.height
                witness = row["trianglePeak"]["uv"] if row.get("triangleStatus") == "outside" else None
                _mark_deviations(draw, (left, y, *tile.size), rotated, report, witness)
                label(cx, bottom + 22, "Centres    " + caption, 27, anchor="mt")
                label(cx, bottom + 65, f"Grid    {report['aboveBand']} / {report['samples']:,} outside"
                      f"    Peak {report['maxMm']:.3f} mm", 27,
                      "#FF9883" if report["aboveBand"] else accent, anchor="mt")
                if "trianglePeak" in row:
                    check, status = row["trianglePeak"], row["triangleStatus"]
                    colour = {"inside": accent, "outside": "#FF9883", "unresolved": "#FFD76E"}[status]
                    label(cx, bottom + 106, f"Triangle peak    {_peak_label(check)} mm    {status}",
                          26, colour, anchor="mt")
            else:
                label(cx, bottom + 20, caption, 30, anchor="mt")
        y = bottom + 112 + 40*marked + 42*triangles
    label(60, y, "Reopened STEP    /    129 × 129 face check    /    Error at 1,024 withheld cell centres per panel", 29)
    label(60, y + 56, "Adapted from the Porsche model by Karol Miklas via PlayCanvas    ·    CC BY-SA 4.0", 26, muted)
    image.crop((0, 0, image.width, y + 140)).save(path)


def benchmark(grids, out, *, band=.5, strength=1., repeats=4, probes=None, refine=0, meshes=None, precision=None,
              quartic=False, sextic=False, rim=False, focus=False, repair=False, focus_steps=1, focus_interior=False,
              focus_edge_energy=False, balance_rim=False, mark_deviations=False, audit_precision=None,
              mixed=False, mixed_rim=False, light_sweep=False):
    if not isinstance(light_sweep, (bool, np.bool_)) or (light_sweep and repair):
        raise ValueError("light_sweep must be boolean and requires an angular comparison when enabled")
    if mixed_rim and mixed:
        raise ValueError("choose one mixed comparison")
    if not isinstance(balance_rim, (bool, np.bool_)) or (balance_rim and not (mixed or mixed_rim or rim or focus)):
        raise ValueError("balance_rim must be boolean and needs mixed, mixed_rim, rim or focus when enabled")
    mixed = mixed or mixed_rim
    if mixed and (refine < 1 or quartic or sextic or rim or focus or repair):
        raise ValueError("mixed comparison needs positive refinement and no other comparison")
    if not isinstance(focus_edge_energy, (bool, np.bool_)) or (focus_edge_energy and not focus):
        raise ValueError("focus_edge_energy must be boolean and needs focus when enabled")
    if not isinstance(focus_interior, (bool, np.bool_)) or (focus_interior and not focus):
        raise ValueError("focus_interior must be boolean and needs focus when enabled")
    if (not isinstance(focus_steps, (int, np.integer)) or isinstance(focus_steps, bool)
            or focus_steps < 1 or (focus_steps != 1 and not focus)):
        raise ValueError("focus_steps must be a positive integer and needs focus when changed")
    focus_steps = int(focus_steps)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if audit_precision is not None:
        if meshes is None or precision is not None or not np.isfinite(audit_precision) or audit_precision <= 0:
            raise ValueError("triangle audit needs meshes, a positive precision and no triangle constraints")
    elif meshes is not None and (probes is None or precision is None):
        raise ValueError("triangle checks need probes and a precision")
    rows, panels = [], {}
    methods = {"fairfit": {}, "angular": dict(strength=strength, angles=[35., 125.]), "highlight": {}, "isotropic": {}}
    render = ("fairfit", "angular")
    if repair:
        if refine < 1 or probes is None or quartic or sextic or rim or focus:
            raise ValueError("comb repair needs probes, positive refinement and no other comparison")
        labels = {"highlight": "Two screen axes", "highlight4": "Four screen axes", "isotropic": "All screen angles"}
        methods["highlight4"] = {}
        for energy in labels:
            methods[energy + "Repair"] = dict(energy=energy, refine=refine, refine_loss="repair")
    elif refine:
        if probes is None:
            raise ValueError("refinement needs mesh probes")
        methods["refined"] = dict(methods["angular"], energy="angular", refine=refine)
        render = ("angular", "refined")
    rim = rim or focus
    if (sextic or rim) and refine < 2:
        raise ValueError("sextic comparison requires at least two refinement rounds")
    if mixed or quartic or sextic or rim:
        if not refine:
            raise ValueError("quartic comparison requires refinement")
        methods["quartic"] = dict(methods["refined"], refine_loss="quartic")
        render = ("refined", "quartic")
    if mixed:
        methods["mixed"] = dict(methods["refined"], refine_loss="mixed")
        render = ("refined", "mixed")
    if mixed_rim:
        methods["mixed_rim"] = dict(methods["refined"], refine_loss="mixed_rim")
        render = ("mixed", "mixed_rim")
    if sextic or rim:
        methods["sextic"] = dict(methods["refined"], refine_loss="sextic")
        render = ("quartic", "sextic")
    if rim:
        methods["rim"] = dict(methods["refined"], refine_loss="rim")
        render = ("sextic", "rim")
    if focus:
        methods["focus"] = dict(methods["refined"], refine_loss="focus", refine=refine+1)
        render = ("rim", "focus")
        if focus_steps > 1:
            methods["continued"] = dict(methods["focus"], refine=refine+focus_steps, focus_steps=focus_steps)
            render = ("focus", "continued")
        if focus_interior:
            methods["interior"] = dict(methods[render[1]], focus_interior=True)
            render = (render[1], "interior")
        if focus_edge_energy:
            methods["edgeEnergy"] = dict(methods[render[1]], focus_edge_energy=True)
            render = (render[1], "edgeEnergy")
    if balance_rim:
        methods["balancedRim"] = dict(methods[render[1]], balance_rim=True)
        render = (render[1], "balancedRim")
    if light_sweep:
        angles = ((np.arange(32) + .5) * 180 / 32).tolist()
        methods["sweep"] = dict(methods[render[1]], energy="angular", angles=angles)
        methods["compressed"] = dict(methods["sweep"], compress_lights=True)
        render = ("sweep", "compressed")
    for name, grid in grids.items():
        views, panels[name] = {}, {}
        samples = None if probes is None else probes[name]
        mesh = triangles = None
        if meshes is not None:
            xyz, faces = meshes[name]
            lo, hi = grid[0, 0, :2], grid[-1, -1, :2]
            uv = (xyz[:, :2] - lo) / (hi - lo)
            mesh = xyz, faces, uv
            # An audit must not feed mesh vertices or triangles to the fit.
            if precision is not None:
                triangles = faces
                samples = np.vstack((np.column_stack((uv, xyz)), samples))
        for key, s, stats in timed(grid[::2, ::2], band, methods, repeats, samples, triangles, precision):
            if triangles is not None:
                used = np.vstack((uv, np.asarray(s.fit["triangleWitnessUV"]).reshape(-1, 2)))
                if np.any(np.all(np.isclose(used*32 % 1, .5, rtol=0, atol=1e-12), axis=1)):
                    raise ValueError(f"{name} triangle constraint overlaps a test centre")
            back, quality = measure(s, out / f"{name}-{key}.step", grid, band, mesh=mesh,
                                    precision=precision, audit_precision=audit_precision)
            if probes is not None:
                extra = probes[name]
                U, W = surfacing._height_rows(grid, back.uknots, back.vknots, extra)
                values = np.einsum("ni,ijc,nj->nc", U, back.poles, W, optimize=True)
                delta = np.linalg.norm(values - extra[:, 2:], axis=1)
                quality.update(probes=len(extra), probeMaxMm=float(delta.max()),
                               probeAboveBand=int((delta > band).sum()))
            stats.update(quality)
            if "repairStatus" in s.fit:
                stats["repairStatus"] = s.fit["repairStatus"]
            if "focusStatus" in s.fit:
                for field in ("focusStatus", "focusAttempts", "focusAccepted"):
                    stats[field] = s.fit[field]
            if "lightsCompressed" in s.fit:
                stats["lightsCompressed"] = s.fit["lightsCompressed"]
            if "rimStatus" in s.fit:
                stats["rimStatus"] = s.fit["rimStatus"]
            panels[name][key] = stats
            views[key] = back, stats
            print(name, key, json.dumps(stats, allow_nan=False), flush=True)
        rows.append((name, np.ptp(grid[:, :, :2], axis=(0, 1)), views))
    results = dict(softBandMm=band, guarded=probes is not None, strength=strength, warmRepeats=repeats, trainGrid=33,
                   testCentresPerFace=1024, methods=methods, panels=panels)
    if audit_precision is not None:
        results["triangleAuditPrecisionMm"] = audit_precision
    elif meshes is not None:
        results["trianglePrecisionMm"] = precision
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    comparisons = [(render, None)]
    if repair:
        comparisons = [((key, key + "Repair"), title) for key, title in labels.items()]
    for keys, title in comparisons:
        pairs = [(name, extent, [views[k] for k in keys]) for name, extent, views in rows]
        prefix = f"zebra-{keys[0]}" if repair else "zebra"
        paths = {angle: out / f"{prefix}-{angle}.png" for angle in (35, 80)}
        sheets(pairs, paths, band, probes is not None, refine, bounded=precision is not None,
               quartic=quartic, sextic=sextic, rim=rim, focus=focus, repair=title, focus_steps=focus_steps,
               focus_interior=focus_interior, focus_edge_energy=focus_edge_energy, balance_rim=balance_rim,
               mark_deviations=mark_deviations, mixed=mixed, mixed_rim=mixed_rim, light_sweep=light_sweep)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--band", type=float, default=.5)
    parser.add_argument("--strength", type=float, default=1.)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--guard", action="store_true", help="also project into the band at mesh probes")
    parser.add_argument("--mark-deviations", action="store_true",
                        help="also mark full-grid misses outside the band on companion zebra sheets")
    parser.add_argument("--refine", type=int, default=0, help="additional constrained rounds with --guard")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--repair", action="store_true", help="compare comb repair on screen fits")
    comparison.add_argument("--quartic", action="store_true", help="compare quartic and quadratic refinement")
    comparison.add_argument("--mixed", action="store_true", help="compare mixed refinement with both pure losses")
    comparison.add_argument("--mixed-rim", action="store_true", help="compare mixed loss with a sixth-power rim")
    comparison.add_argument("--sextic", action="store_true", help="compare quartic and staged sextic refinement")
    comparison.add_argument("--rim", action="store_true", help="compare staged sextic with adaptive rim weighting")
    comparison.add_argument("--focus", action="store_true", help="compare rim with one extra focused edge step")
    parser.add_argument("--focus-steps", type=int, default=1, help="compare one with up to N focused steps")
    parser.add_argument("--focus-interior", action="store_true", help="also focus on interior peaks")
    parser.add_argument("--focus-edge-energy", action="store_true", help="also focus edges by local energy")
    parser.add_argument("--balance-rim", action="store_true",
                        help="balance area and edge terms for mixed, mixed-rim, rim or focus")
    parser.add_argument("--light-sweep", action="store_true",
                        help="compare full and compressed 32-light angular fits")
    source_check = parser.add_mutually_exclusive_group()
    source_check.add_argument("--triangle-precision", type=float, help="also bound complete triangles to this precision in mm")
    source_check.add_argument("--audit-triangles", type=float, metavar="MM",
                              help="bound deviations over source triangles after export without changing the fit")
    args = parser.parse_args()
    guard = args.guard or args.triangle_precision is not None
    if args.audit_triangles is not None and not (np.isfinite(args.audit_triangles) and args.audit_triangles > 0):
        parser.error("--audit-triangles needs a positive finite precision in mm")
    if args.refine < 0 or (args.refine and not guard):
        parser.error("--refine needs a nonnegative count and --guard when positive")
    if args.light_sweep and args.repair:
        parser.error("--light-sweep requires an angular comparison")
    if args.repair and not args.refine:
        parser.error("--repair needs positive --refine")
    if args.quartic and not args.refine:
        parser.error("--quartic needs positive --refine")
    if args.mixed and not args.refine:
        parser.error("--mixed needs positive --refine")
    if args.mixed_rim and not args.refine:
        parser.error("--mixed-rim needs positive --refine")
    if args.sextic and args.refine < 2:
        parser.error("--sextic needs --refine of at least two")
    if args.rim and args.refine < 2:
        parser.error("--rim needs --refine of at least two")
    if args.focus and args.refine < 2:
        parser.error("--focus needs --refine of at least two")
    if args.focus_interior and not args.focus:
        parser.error("--focus-interior needs --focus")
    if args.focus_edge_energy and not args.focus:
        parser.error("--focus-edge-energy needs --focus")
    if args.balance_rim and not (args.mixed or args.mixed_rim or args.rim or args.focus):
        parser.error("--balance-rim needs --mixed, --mixed-rim, --rim or --focus")
    if args.focus_steps < 1 or (args.focus_steps != 1 and not args.focus):
        parser.error("--focus-steps must be positive and needs --focus when changed")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    grids, probes = six_faces(args.glb, guard=True) if guard else (six_faces(args.glb), None)
    source = None
    if args.triangle_precision is not None or args.audit_triangles is not None:
        if __package__:
            from .porsche_window_mesh import meshes
        else:
            from porsche_window_mesh import meshes
        source = meshes(args.glb, grids)
    benchmark(grids, args.out, band=args.band, strength=args.strength, repeats=args.repeats,
              probes=probes, refine=args.refine, meshes=source, precision=args.triangle_precision,
              quartic=args.quartic, sextic=args.sextic, rim=args.rim, focus=args.focus, repair=args.repair,
              focus_steps=args.focus_steps, focus_interior=args.focus_interior,
              focus_edge_energy=args.focus_edge_energy, balance_rim=args.balance_rim,
              mark_deviations=args.mark_deviations, audit_precision=args.audit_triangles, mixed=args.mixed,
              mixed_rim=args.mixed_rim, light_sweep=args.light_sweep)
