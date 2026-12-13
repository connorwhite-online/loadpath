"""Compare source and STEP reflections on Karol Miklas's 911 Carrera 4S (CC BY-SA 4.0).

With the surface and render extras, first run porsche_vertices, then
python -m loadpath.benchmarks.porsche_zebra porsche.glb out --width 1600

Use --regions on both commands to compare the larger paint and glazing set.
Add --deviation here to map the absolute error at source triangle centres.
With --bands the scale follows the vertex RMS budget across runs, checked
at the band boundaries and on 52,223 Porsche triangles.
Use --normal-error with --regions to compare geometric triangle normals
with STEP normals at the same centres in fixed angular bands.
Add --spline-normals for a separate set of comparisons using the STEP
derivatives at the interpolated UV of every visible fitted sample.
The two visibility tests share the same ray batches. Checked against
independent renders of each camera on 34 reopened Carrera faces.
The fitted faces replace positions and normals at their samples,
keeping the GLB triangles. Interpolation between samples is for display.
The printed grades inspect the trimmed STEP faces, never the joins
or the rest of the car. All views omit the shadow card and clear coat.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from .. import classa, paneltrim
from ..step import read_step
from .porsche_vertices import _deviation, panel_meshes


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _replacement(points, face, label):
    """Recover the fit's principal coordinates, allowing for SVD sign flips."""
    ev = classa._face_eval(face)
    centred = points - points.mean(0)
    axes = np.linalg.svd(centred, full_matrices=False)[2][:2]
    xy = centred @ axes.T
    uv = (xy - xy.min(0)) / np.ptp(xy, axis=0)
    # STEP can come from another machine with different principal axis signs.
    corners = ev.derivs(np.array([[0., 0.], [1., 0.], [0., 1.]]), order=0)[0, 0]
    for i, vector in enumerate(corners[1:] - corners[0]):
        if vector @ axes[i] < 0:
            uv[:, i] = 1 - uv[:, i]
    d = ev.derivs(uv, order=1)
    delta = points - d[0, 0]
    if not np.allclose(delta @ axes.T, 0, atol=1e-6):
        raise ValueError(f"{label}: STEP and source parameter frames disagree")
    rms = np.sqrt(np.mean(np.sum(delta**2, axis=1)))
    print(label, classa.check(face, grid=36)["class"], f"{rms:.3f} mm RMS", flush=True)
    return d[0, 0] / 1000, _unit(np.cross(d[1, 0], d[0, 1])), uv


def _centre_errors(points, triangles, uv, face):
    """Evaluate the B-rep between samples in source triangle order.

    Averaging the three vertex errors would miss a curved crown over
    a flat triangle. Checked with a quadratic bump over a square.
    """
    centres = uv[triangles].mean(axis=1)
    xyz = classa._face_eval(face).derivs(centres, order=0)[0, 0]
    return np.linalg.norm(xyz - points[triangles].mean(axis=1), axis=1)


def _normal_errors(points, triangles, uv, face):
    """Use geometric normals in original GLB triangle order and winding.
    A submesh can be stored in a different order from the source cuts."""
    panel = trimesh.Trimesh(points, triangles, process=False)
    d = classa._face_eval(face).derivs(uv[triangles].mean(axis=1), order=1)
    return paneltrim._normal_error(panel, uv, d)


def _patches(scene, out, report):
    """Recreate the source cuts, including any rejected regions, then
    pair only successful fits with the faces in the saved compound."""
    if report is None:
        samples = dict(panel_meshes(scene))
        if set(samples) != {"roof", "hood", "windshield", "rear"}:
            raise ValueError("expected the Porsche hood, roof and both windows")
        for name, panel in samples.items():
            path = out / f"{name}-panel.step"
            face, = classa._topology(read_step(path))[0]
            yield path.name, None, panel, face
        return

    faces = classa._topology(read_step(out / "panels.step"))[0]
    if report.get("wraps"):
        from ..exterior import _weld

        # Selection depends on the measured fits. Replay exact triangle
        # indices and let _match and _car verify the source and coverage.
        meshes = {}
        with np.load(out / "triangles.npz") as cuts:
            for i, (row, face) in enumerate(zip(report["fits"], faces, strict=True)):
                node = row["node"]
                if node not in meshes:
                    transform, key = scene.graph[node]
                    meshes[node] = _weld(scene.geometry[key].copy().apply_transform(transform).apply_scale(1000))
                ids = cuts[str(i)]
                mesh = meshes[node]
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
                        or ids.min() < 0 or ids.max() >= len(mesh.faces) or len(np.unique(ids)) != len(ids)):
                    raise ValueError(f"invalid source triangle indices for {node}")
                ids = ids.astype(np.intp, copy=False)
                panel = mesh.submesh([ids], append=True, repair=False)
                panel.face_attributes["source"] = ids
                yield f"{i+1:02} {node}", node, panel, face
        return

    candidates = {}
    for node in report["nodes"]:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(transform).apply_scale(1000)
        if report.get("recover"):
            primary, extra = paneltrim.panel_region_groups(mesh, report["minAreaMm2"], trim_spurs=report["trimSpurs"])
            candidates[node] = primary + extra
        else:
            candidates[node] = list(paneltrim.panel_regions(mesh, report["minAreaMm2"], trim_spurs=report["trimSpurs"],
                                                             split_returns=report.get("splitReturns", False),
                                                             trim_pinches=report.get("trimPinches", False)))
    for i, (row, face) in enumerate(zip(report["fits"], faces, strict=True), 1):
        node = row["node"]
        matches = [j for j, m in enumerate(candidates[node])
                   if np.isclose(m.area, row["areaMm2"]) and np.allclose(m.centroid, row["centreMm"])]
        if len(matches) != 1:
            raise ValueError(f"region {i} does not identify one source patch in {node}")
        yield f"{i:02} {node}", node, candidates[node].pop(matches[0]), face


def _match(vertices, faces, panel, node):
    """Map even UV-split seam copies at the same float32 precision and
    scale used for the weld. Region extraction welds in mm, legacy in m."""
    from scipy.spatial import cKDTree

    if node and "source" in panel.face_attributes:
        # _weld and submesh reindex vertices but preserve the order of
        # triangle corners. Verify each corner directly instead of searching
        # the entire GLB node again for each patch.
        ids = panel.face_attributes["source"]
        corners = vertices[faces[ids]] * 1000
        if not np.array_equal(corners.astype("f"), panel.triangles.astype("f")):
            raise ValueError(f"source triangle corners disagree for {node}")
        order = np.argsort(ids)
        return ids[order], panel.faces[order]

    v, p = (vertices*1000, panel.vertices) if node else (vertices, panel.vertices/1000)
    matches = cKDTree(v.astype(np.float32)).query_ball_point(p.astype(np.float32), 0)
    if not all(matches):
        raise ValueError(f"missing source vertices for {node}")
    lookup = np.full(len(v), -1)
    lookup[np.concatenate(matches)] = np.repeat(np.arange(len(p)), list(map(len, matches)))
    mapped = lookup[faces]
    candidates = np.flatnonzero((mapped >= 0).all(1))
    keys = set(map(tuple, np.sort(panel.faces, axis=1)))
    ids = [i for i in candidates if tuple(sorted(mapped[i])) in keys]
    if len(ids) != len(panel.faces) or set(map(tuple, np.sort(mapped[ids], axis=1))) != keys:
        raise ValueError(f"could not identify the original triangles for {node}")
    return np.asarray(ids), mapped[ids]


class _SplineNormals:
    """Keep the STEP evaluator and UVs of each block of replacement
    vertices. Original triangles still use their own shading normals.
    Tested on a quadratic whose corner normals miss an interior tilt."""

    def __init__(self):
        self.starts, self.patches = [], []

    def add(self, start, face, uv, sign):
        self.starts.append(start)
        self.patches.append((classa._face_eval(face), uv, sign))

    def evaluate(self, triangles, a, b, interpolated):
        """At each ray hit a, b are barycentric weights for vertices 1, 2.
        The triangles give visibility and the spline gives the normal."""
        result = interpolated.copy()
        block = np.searchsorted(self.starts, triangles[:, 0], side="right") - 1
        for k in np.unique(block):
            if k < 0:
                continue
            live = np.flatnonzero(block == k)
            ev, uv, sign = self.patches[k]
            i, j, last = (triangles[live] - self.starts[k]).T
            s, t = a[live], b[live]
            params = (1-s-t) * uv[i] + s * uv[j] + t * uv[last]
            d = ev.derivs(params, order=1)
            result[live] = sign * _unit(np.cross(d[1, 0], d[0, 1]))
        return result

    def measure(self, mesh):
        """Area-weighted normal error of vertex interpolation, in degrees,
        at all fitted triangle centres on the display mesh."""
        xyz, n, triangles = mesh
        f = triangles[triangles[:, 0] >= self.starts[0]]
        weights = trimesh.triangles.area(xyz[f])
        mid = np.full((len(f), 1), 1/3)
        approx = _unit(n[f].mean(axis=1))
        exact = self.evaluate(f, mid, mid, approx)
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(exact, approx), axis=1),
                                      (exact * approx).sum(axis=1)))
        return _deviation(angle, weights, "Deg")


def _car(scene, out, report=None, spline=None, *, bands=False, normal_error=False):

    # Honour node transforms and the GLB's original shading normals.
    vertices, normals, triangles, materials = [], [], [], []
    ranges = {}
    offset = face_offset = 0
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        material = mesh.visual.material.name
        if material in ("Material", "coat", "logo"):
            continue
        vertices.append(trimesh.transform_points(mesh.vertices, transform))
        normals.append(_unit(mesh.vertex_normals @ np.linalg.inv(transform[:3, :3])))
        triangles.append(mesh.faces + offset)
        ranges[node] = (slice(offset, offset + len(mesh.vertices)), slice(face_offset, face_offset + len(mesh.faces)))
        face_offset += len(mesh.faces)
        offset += len(mesh.vertices)
        materials.append(np.full(len(mesh.faces), material))
    v, n, f, mat = map(np.concatenate, (vertices, normals, triangles, materials))
    # Keep the neighbouring triangles untouched, including any vertices
    # shared with the rim. Only the selected triangles use STEP samples.
    fitted_faces = f.copy()
    errors = np.full(len(f), np.nan)
    values = np.full(len(f), np.nan) if normal_error else errors
    claimed = np.zeros(len(f), bool)
    rows = []
    for label, node, panel, face in _patches(scene, out, report):
        vs, fs = ranges[node] if node else (slice(0, len(v)), slice(0, len(f)))
        ids, mapped = _match(v[vs], f[fs] - vs.start, panel, node)
        ids += fs.start
        if claimed[ids].any():
            raise ValueError(f"{label}: overlapping regions would replace source triangles twice")
        claimed[ids] = True
        xyz, normal, uv = _replacement(panel.vertices, face, label)
        if report:
            errors[ids] = _centre_errors(panel.vertices, mapped, uv, face)
            if normal_error:
                values[ids] = _normal_errors(panel.vertices, mapped, uv, face)
            if bands or normal_error:
                # ids and mapped follow the original GLB index buffer. Use
                # source area even for triangles hidden from every camera.
                source_triangles = v[f[ids]] * 1000
                peak = int(np.argmax(values[ids]))
                area = trimesh.triangles.area(source_triangles)
                row = dict(face=len(rows), node=node, triangle=int(ids[peak] - fs.start),
                           peakCentreMm=source_triangles[peak].mean(axis=0).tolist(),
                           bandAreaMm2=_band_area(values[ids], area, report["budgetMm"], normal_error))
                if normal_error:
                    row.update(_deviation(values[ids], area, "Deg"))
                else:
                    row["peakMm"] = float(values[ids[peak]])
                rows.append(row)
        fitted_faces[ids] = mapped + offset
        vertices.append(xyz)
        # Keep the outward side lit even if STEP parameter axes are reversed.
        sign = -1 if (normal * panel.vertex_normals).sum() < 0 else 1
        if spline is not None:
            spline.add(offset, face, uv, sign)
        normals.append(sign * normal)
        offset += len(xyz)
        mat[ids] = "paint"  # the same striped finish on glass in both views
    weights = trimesh.triangles.area(v[f[claimed]])
    area = weights.sum()
    print(f"Replaced {claimed.sum():,} unique source triangles ({area:.4f} m²)")
    if report:
        if not np.isclose(area*1e6, report["fittedMm2"]):
            raise ValueError("rendered area differs from fitted area")
        measured = _deviation(errors[claimed], weights)
        if not all(np.isclose(value, report["validation"][key]) for key, value in measured.items()):
            raise ValueError("rendered centre errors differ from the STEP validation report")
        print(f"Coverage of selected paint and glazing: {area*1e6/report['sourceMm2']:.2%}")
        if bands or normal_error:
            totals = np.sum([r["bandAreaMm2"] for r in rows], axis=0)
            if not np.isclose(totals.sum(), report["fittedMm2"]):
                raise ValueError("deviation band areas disagree with fitted area")
            levels = _band_levels(report["budgetMm"], normal_error).tolist() + [None]
            if normal_error:
                angles = _deviation(values[claimed], weights, "Deg")
                expected = report.get("normalError")
                if expected is not None and not all(np.isclose(value, expected[k]) for k, value in angles.items()):
                    raise ValueError("rendered normal errors differ from the STEP validation report")
                print("Source facet to STEP normal error at triangle centres", angles)
                summary = dict(upperDeg=levels, **angles)
                key, filename = "maxDeg", "normal-error.json"
            else:
                summary = dict(upperMm=levels)
                key, filename = "peakMm", "bands.json"
            summary.update(bandAreaMm2=totals.tolist(), bandShare=(totals / totals.sum()).tolist(),
                           peakFace=max(rows, key=lambda r: r[key])["face"], faces=rows)
            (out / filename).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return (v, n, f), (np.concatenate(vertices), np.concatenate(normals), fitted_faces), mat, values


def _studio(ray, n, mat):
    """One set of parallel strip lights shared by every panel and view."""
    q = (ray*n).sum(1, keepdims=True)
    reflected = ray - 2*q*n
    y = reflected[:, 1:2]
    fresnel = (1 - abs(q))**3
    soft = np.maximum(0, n @ _unit(np.array([-.3, .88, .2])))[:, None]
    sky = (np.maximum(y, 0)*[60, 77, 98] + np.exp(-((y-.26)/.085)**2)*[68, 85, 100]
           + np.exp(-((y-.7)/.26)**2)*[34, 37, 40] + fresnel*[49, 61, 77])
    angle = np.arcsin(np.clip(reflected @ _unit(np.array([.24, .85, .45])), -1, 1))
    light = (.5 + .5*np.tanh((np.cos(32*angle + .4)-.18)*5))[:, None]
    colors = [12, 15, 19] + soft*[19, 21, 23] + sky*.25
    colors[mat == "paint"] = ([11, 21, 29] + soft*[5, 22, 34] + sky*.24
                              + light*([126, 168, 178] + soft*[68, 30, 10] + fresnel*40))[mat == "paint"]
    metal = (mat == "silver") | (mat == "lights")
    colors[metal] = [38, 42, 50] + soft[metal]*60 + sky[metal]*1.33
    glass = mat == "glass"
    colors[glass] = [22, 28, 35] + sky[glass]*.85 + 145*np.exp(-((abs(q[glass])-.865)/.034)**2)
    window = mat == "window"
    colors[window] = [6, 13, 21] + sky[window]*.4 + 36*(reflected[window, 2:3]+1)**2
    colors[mat == "Material.001"] = [231, 105, 9]
    return colors


class _ViewMesh:
    """Build each Embree scene once and keep its per-triangle data for all cameras."""

    def __init__(self, mesh, materials, spline=None):
        from embreex import mesh_construction, rtcore_scene

        vertices, self.normals, self.faces = mesh
        self.scene = rtcore_scene.EmbreeScene()
        mesh_construction.TriangleMesh(self.scene, vertices.astype("f"), self.faces.astype("i"))
        self.materials = materials
        self.spline = spline

    def shade(self, eye, ray, directions, rgb, colours):
        hits = self.scene.run(eye, directions, output=1)
        hit = hits["primID"] >= 0
        if not hit.any():
            return
        p = hits["primID"][hit]
        a, b = hits["u"][hit, None], hits["v"][hit, None]
        triangles = self.faces[p]
        i, j, k = triangles.T
        n = _unit(self.normals[i]*(1-a-b) + self.normals[j]*a + self.normals[k]*b)
        if colours is None:
            if self.spline is not None:
                n = self.spline.evaluate(triangles, a, b, n)
            rgb[hit] = _studio(ray[hit], n, self.materials[p])
        else:
            grey = 48 + 90 * np.maximum(0, n @ _unit(np.array([-.3, .88, .2])))
            rgb[hit] = np.where(np.isnan(colours[p, :1]), grey[:, None], colours[p])


def _render(meshes, source, direction, width, colours=None):
    """Trace both versions with exactly the same camera rays and floor."""
    from PIL import Image

    # Frame both views on the *source* bounds so the camera never moves.
    centre = (source.max(0) + source.min(0))/2
    span = np.ptp(source, axis=0)
    back = _unit(np.array(direction))
    right = _unit(np.cross([0, 1, 0], back))
    up = np.cross(back, right)
    eye = centre + 2.3*span.max()*back
    xy = (source-eye) @ np.stack([right, up]).T / ((eye-source) @ back)[:, None]
    scale = max(np.ptp(xy, axis=0) / [.9, .41])
    ox, oy = (xy.min(0) + xy.max(0))/2
    height = round(width*9/16)
    frames = [np.empty((height*width, 3), np.uint8) for _ in meshes]
    for start in range(0, height*width, 100000):
        ix = np.arange(start, min(start + 100000, height*width))
        u, v = (ix % width + .5)/width - .5, (ix//width + .5 - height/2)/width
        ray = _unit(-back + (ox+scale*u[:, None])*right + (oy+scale*(.025-v[:, None]))*up)
        eyes = np.broadcast_to(eye, ray.shape).astype("f")
        directions = ray.astype("f")
        distance = (-span[1]/2 + centre[1] - eye[1])/ray[:, 1]
        x = (eye[0] + ray[:, 0]*distance - centre[0])/span[0]
        z = (eye[2] + ray[:, 2]*distance - centre[2])/span[2]
        shadow = np.exp(-(abs(x)/.53)**6 - (abs(z)/.51)**8)
        floor = [7, 10, 16] + np.exp(-3*u[:, None]**2-30*(v[:, None]-.055)**2)*[39, 48, 57]
        floor *= 1 - .97*shadow[:, None]
        for mesh, pixels in zip(meshes, frames):
            rgb = floor.copy()
            mesh.shade(eyes, ray, directions, rgb, colours)
            pixels[start:start+len(ix)] = np.clip(rgb, 0, 255)
    return [Image.fromarray(pixels.reshape(height, width, 3)) for pixels in frames]


_COLORS = np.array([[45, 119, 174], [67, 202, 196], [239, 218, 128], [250, 141, 76], [232, 64, 89]])


def _band_levels(budget, normal_error=False):
    if normal_error:
        # Display intervals in degrees, independent of the fit's distance budget.
        return np.array([.5, 1., 2., 5.])
    return budget * np.array([.5, 1., 2., 4.])


def _band_area(errors, area, budget, normal_error=False):
    """Sum physical area in the same right-closed bins as the colour legend."""
    levels = _band_levels(budget, normal_error)
    return np.bincount(np.searchsorted(levels, errors), weights=area, minlength=len(levels)+1).tolist()


def _deviation_bands(errors, budget, normal_error=False):
    """Fixed intervals across runs at the same RMS budget. Grey is unmeasured."""
    levels = _band_levels(budget, normal_error)
    live = np.isfinite(errors)
    colours = np.full((len(errors), 3), np.nan)
    colours[live] = _COLORS[np.searchsorted(levels, errors[live])]
    return levels, colours


def _band_map(mesh, source, direction, width, errors, report, font, title, normal_error=False):
    from PIL import Image, ImageDraw

    levels, colours = _deviation_bands(errors, report["budgetMm"], normal_error)
    pic, = _render([mesh], source, direction, 2*width, colours)
    pic = pic.resize((width, round(width*9/16)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(pic)
    draw.text((width*.05, width*.04), "911 Carrera 4S", font=title, fill="#e6f0f5", anchor="lm")
    legend = "FACET TO STEP NORMAL   /   degrees" if normal_error else "TRIANGLE-CENTRE ERROR   /   mm"
    draw.text((width*.95, width*.04), legend + "   /   GREY OUTSIDE FIT",
              font=font, fill="#a0d8e2", anchor="rm")
    labels = [f"≤ {x:g}" for x in levels] + [f"> {levels[-1]:g}"]
    y = pic.height - width*.03
    for i, (color, label) in enumerate(zip(_COLORS, labels)):
        x = width*(.05 + .115*i)
        draw.rectangle((x, y-width*.007, x+width*.018, y+width*.007), fill=tuple(color))
        draw.text((x+width*.026, y), label, font=font, fill="#e6f0f5", anchor="lm")
    draw.text((width*.95, y), "MODEL BY KAROL MIKLAS   /   CC BY-SA 4.0",
              font=font, fill="#90a5b6", anchor="rm")
    return pic


def _error_map(mesh, source, direction, width, errors, report, font, title):
    from matplotlib import colormaps
    from PIL import Image, ImageDraw

    palette = colormaps["plasma"]
    metrics = report["validation"]
    maximum = metrics["maxMm"]
    live = np.isfinite(errors)
    colours = np.full((len(errors), 3), np.nan)
    colours[live] = palette(errors[live] / (maximum or 1))[:, :3] * 255
    pic, = _render([mesh], source, direction, 2*width, colours)
    pic = pic.resize((width, round(width*9/16)), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (width, pic.height + round(width*.075)), "#070a10")
    sheet.paste(pic)
    draw = ImageDraw.Draw(sheet)
    draw.text((.05*width, .04*width), "911 Carrera 4S   /   STEP deviation", font=title, fill="#e6f0f5", anchor="lm")
    summary = f"RMS {metrics['rmsMm']:.3f} mm    P99 {metrics['p99Mm']:.3f} mm    MAX {maximum:.3f} mm"
    draw.text((.95*width, .04*width), summary, font=font, fill="#a0d8e2", anchor="rm")
    left, right = round(.05*width), round(.47*width)
    bar = palette(np.linspace(0, 1, right-left), bytes=True)[None, :, :3]
    sheet.paste(Image.fromarray(bar).resize((right-left, round(width*.012))), (left, pic.height))
    for f in np.linspace(0, 1, 5):
        draw.text((left + f*(right-left), pic.height+.031*width), f"{f*maximum:.2f}", font=font,
                  fill="#e6f0f5", anchor="mm")
    draw.text((.95*width, pic.height+.005*width), "TRIANGLE CENTRE ERROR IN mm    /    GREY = UNFITTED",
              font=font, fill="#e6f0f5", anchor="rm")
    draw.text((.95*width, pic.height+.036*width), "MODEL BY KAROL MIKLAS   /   CC BY-SA 4.0",
              font=font, fill="#90a5b6", anchor="rm")
    return sheet


def main():
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path, help="output directory from porsche_vertices")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--regions", action="store_true", help="read a porsche_vertices --regions run")
    parser.add_argument("--bands", action="store_true", help="use fixed bands relative to the vertex RMS budget")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--deviation", action="store_true", help="render source triangle centre errors instead of stripes")
    mode.add_argument("--normal-error", action="store_true", help="compare geometric mesh and STEP normals in degrees")
    mode.add_argument("--spline-normals", action="store_true", help="evaluate STEP normals at visible fitted samples")
    args = parser.parse_args()
    if args.bands and not args.deviation:
        parser.error("--bands requires --deviation")
    if args.deviation and not args.regions:
        parser.error("--deviation requires --regions")
    if args.normal_error and not args.regions:
        parser.error("--normal-error requires --regions")
    report = json.loads((args.out / "trimmed.json").read_text()) if args.regions else None
    spline = _SplineNormals() if args.spline_normals else None
    scene = trimesh.load_scene(args.model, process=False)
    source, fair, materials, errors = _car(scene, args.out, report, spline, bands=args.bands,
                                          normal_error=args.normal_error)
    if spline is not None:
        metrics = spline.measure(fair)
        print("Vertex normal interpolation error at triangle centres", metrics)
        (args.out / "normals.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    width = args.width
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), round(.013*width))
    title = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), round(.024*width))
    views = [("front", [-.89, .57, .83]), ("rear", [.72, .66, -.92])]
    caption = "FAIRED HOOD, ROOF + FRONT AND REAR GLASS   /   REST ORIGINAL"
    if report:
        views.append(("side", [-1., .20, .10]))
        caption = f"{len(report['fits'])} FAIRED PAINT + GLASS REGIONS   /   REST ORIGINAL"
    meshes = [_ViewMesh(source, materials)]
    if not (args.deviation or args.normal_error):
        meshes.append(_ViewMesh(fair, materials, spline))
    for view, direction in views:
        if args.deviation or args.normal_error:
            inputs = meshes[0], source[0], direction, width, errors, report, font, title
            if args.bands or args.normal_error:
                sheet = _band_map(*inputs, normal_error=args.normal_error)
                suffix = "normal-error" if args.normal_error else "bands"
            else:
                sheet, suffix = _error_map(*inputs), "deviation"
            sheet.save(args.out / f"{view}-{suffix}.png")
            continue
        pair = Image.new("RGB", (width, 2*round(width*9/16)))
        for index, pic in enumerate(_render(meshes, source[0], direction, 2*width)):
            pic = pic.resize((width, pair.height//2), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(pic)
            label = caption if index else "SOURCE MESH"
            draw.text((width*.05, width*.04), "911 Carrera 4S", font=title, fill="#e6f0f5", anchor="lm")
            draw.text((width*.95, width*.04), label, font=font, fill="#a0d8e2", anchor="rm")
            if index:
                if spline is not None:
                    draw.text((width*.05, pic.height-width*.022), "STEP NORMALS AT VISIBLE SAMPLES",
                              font=font, fill="#90a5b6", anchor="lm")
                draw.text((width*.95, pic.height-width*.022), "MODEL BY KAROL MIKLAS   /   CC BY-SA 4.0",
                          font=font, fill="#90a5b6", anchor="rm")
            pair.paste(pic, (0, index*pic.height))
        suffix = "spline" if spline is not None else "pair"
        pair.save(args.out / f"{view}-{suffix}.png")


if __name__ == "__main__":
    main()
