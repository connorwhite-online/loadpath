"""Compare two quintic fits of the same open panels, in millimetres.

python -m loadpath.benchmarks.porsche_vertices porsche.glb out
Reference: https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

By default compare the support rectangles and trimmed fair faces for four
panels after STEP import. With --regions, extract all large shallow regions
of the paint and glazing. Neither mode measures joins between panels.
Whole-triangle normal peaks, the source facets exceeding the centre
limit and the area above it were checked against separate OpenCascade
samples on the reopened paint and glazing.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from .. import classa, surfacing as S
from ..exterior import _weld
from .porsche import _median_ms


def _skin(m):
    # Follow the largest smooth region up to the 10 degree crease used by
    # classa.check. On the two paint panels a few isolated triangles near
    # the rim cross that angle. Recover the actual source islands enclosed
    # by the panel. The largest adjacent remainder carries the folded return.
    adj = m.face_adjacency[m.face_adjacency_angles < np.deg2rad(10)]
    ids = max(trimesh.graph.connected_components(adj), key=lambda ix: m.area_faces[ix].sum())
    keep = np.zeros(len(m.faces), bool)
    keep[ids] = True
    if not keep.all():
        adj = m.face_adjacency[~keep[m.face_adjacency].any(axis=1)]
        rest = trimesh.graph.connected_components(adj, nodes=np.flatnonzero(~keep), min_len=1)
        sub = np.zeros(len(m.vertices), bool)
        sub[m.faces[ids]] = True
        adjacent = [g for g in rest if sub[m.faces[g]].any()]
        adjacent.sort(key=lambda g: m.area_faces[g].sum(), reverse=True)
        for g in adjacent[1:]:
            keep[g] = True
    verts, inverse = np.unique(m.faces[keep].ravel(), return_inverse=True)
    return trimesh.Trimesh(m.vertices[verts] * 1000, inverse.reshape(-1, 3), process=False)


def panel_meshes(scene):
    """Selected triangles in the scene frame, with glTF metres converted to mm."""
    for mesh in scene.dump():
        name = mesh.metadata.get("name")
        if name == "boot.008_0":
            m = _weld(mesh)
            yield "hood", _skin(m)
            # Highest connected paint component, in the scene's Y-up frame.
            roof = max(m.split(only_watertight=False, repair=False), key=lambda part: part.centroid[1])
            yield "roof", _skin(roof)
        elif name in ("windshield_0", "window_rear_0"):
            yield "windshield" if name == "windshield_0" else "rear", _skin(_weld(mesh))


def panels(scene):
    for name, mesh in panel_meshes(scene):
        yield name, mesh.vertices


def baseline(points):
    # Use the same principal plane, degree, net and energy as fit_scattered_panel.
    centre = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - centre, full_matrices=False)
    axes[2] = np.cross(axes[0], axes[1])
    frame = axes[[0, 2, 1]]
    p = (points - centre) @ frame.T
    x, y, z = p.T
    patch = S.fair_patch((x.min(), x.max()), (z.min(), z.max()), p,
                         poles=(10, 10), degree=5, energy="jerk")
    result = S.Surface(patch.poles @ frame + centre, 5, 5)
    err = patch.height(x, z) - y
    result.fit = dict(rmsDeviation=float(np.sqrt(np.mean(err**2))), maxDeviation=float(np.abs(err).max()))
    return result


def _trimmed(surface, mesh, path):
    """Check the actual face after export, including mesh triangle centres
    which were never supplied to the fitter. Errors follow the fit axis."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from ..step import read_step

    start = perf_counter()
    face = S.trim_panel(surface, mesh.faces)
    trim_ms = 1000 * (perf_counter() - start)
    S.write_step(face, path)
    start = perf_counter()
    shape = read_step(path)
    report = classa.check(shape, grid=36)
    check_ms = 1000 * (perf_counter() - start)
    if not BRepCheck_Analyzer(shape).IsValid() or report["counts"]["faces"] != 1:
        raise ValueError(f"invalid STEP panel: {path}")
    imported, = classa._topology(shape)[0]
    uv = surface.sample_uv
    centres = uv[mesh.faces].mean(axis=1)
    xyz = classa._face_eval(imported).derivs(centres, order=0)[0, 0]
    err = np.linalg.norm(xyz - mesh.triangles_center, axis=1)
    a, b, c = uv[mesh.faces].transpose(1, 0, 2)
    area = np.abs((b[:, 0]-a[:, 0]) * (c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1]) * (c[:, 0]-a[:, 0]))
    return shape, dict(grade=report["class"], rimEdges=report["counts"]["openEdges"],
                       footprintFraction=float(area.sum()/2), areaMm2=S._area(imported),
                       centreRmsMm=float(np.sqrt(np.average(err**2, weights=mesh.area_faces))),
                       centreMaxMm=float(err.max()), trimMs=round(trim_ms, 3), readCheckMs=round(check_ms, 3))


def _stripes(path, frame):
    """Reflect parallel strip lights in the reopened quintic, viewed
    square to its sample plane. Use exact tangents, no mesh smoothing."""
    from ..step import read_step

    face, = classa._topology(read_step(path))[0]
    return _reflections(face, frame)


def _reflections(face, frame):
    ev = classa._face_eval(face)
    u = np.linspace(ev.umin, ev.umax, 1200)
    v = np.linspace(ev.vmin, ev.vmax, 600)
    U, V = ev._Bu(u), ev._Bv(v)

    def grid(a, b):
        return np.stack([a @ c @ b.T for c in ev.A.transpose(2, 0, 1)], axis=-1)

    n = np.cross(grid(ev._Bu(u, 1), V), grid(U, ev._Bv(v, 1)))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    a, b, d = frame
    reflected = 2 * (n @ d)[..., None] * n - d
    angle = np.arctan2(reflected @ (.65*a + .76*b), reflected @ d)
    return np.tanh(5 * np.sin(80 * angle)).T


def zebra_sheet(out, meshes, rows):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.tri import Triangulation

    fig, axes = plt.subplots(4, 2, figsize=(14, 17), facecolor="#0b111b")
    fig.subplots_adjust(left=.04, right=.96, top=.86, bottom=.08, hspace=.44, wspace=.08)
    fig.text(.04, .95, "911 Carrera 4S   /   Panel reflections", fontsize=24, color="#edf8ff", weight="bold")
    fig.text(.04, .917, "Reopened STEP    /    10 × 10 quintic control net    /    36 × 36 inspection grid"
             "    /    Identical lighting per pair", color="#9eb8cb", fontsize=13)
    cmap = LinearSegmentedColormap.from_list("ice", ["#122438", "#77b2c6", "#f1fcff"])
    for ax, row in zip(axes.flat, rows):
        name, method = row["panel"], row["method"]
        mesh = meshes[name]
        p = mesh.vertices
        a, b, _ = np.linalg.svd(p - p.mean(0), full_matrices=False)[2]
        stripes = _stripes(out / f"{name}-{method}.step", (a, b, np.cross(a, b)))
        xy = p @ np.stack([a, b]).T
        w, h = np.ptp(xy, axis=0)
        y, x = np.mgrid[0:h:600j, 0:w:1200j]
        inside = Triangulation(*(xy - xy.min(0)).T, mesh.faces).get_trifinder()(x, y) >= 0
        ax.imshow(stripes, cmap=cmap, extent=[0, w, 0, h], origin="lower", interpolation="lanczos",
                  alpha=np.where(inside, 1., .32))
        ax.axis("off")
        title = "Rear glass" if name == "rear" else name.title()
        label = "Pinned" if method == "baseline" else "Faired"
        grade = "Fail" if row["grade"] == "none" else row["grade"]
        ax.set_title(f"{title}   /   {label}", color="white", fontsize=14, pad=10)
        ax.text(.5, -.1, f"{grade}   ·   {row['rmsMm']:.2f} mm RMS", transform=ax.transAxes, ha="center",
                color="#85dbde" if grade != "Fail" else "#f4bd91", fontsize=12)
    fig.text(.04, .025, "Grades cover the entire support rectangle. Dim areas lie outside the trim."
             " RMS measures height error at source vertices.", fontsize=11, color="#9eb8cb")
    fig.savefig(out / "zebra.png", dpi=155)
    plt.close(fig)


def _trim_sheet(out, data, rows):
    """Each trim in its principal plane, with the exact STEP derivatives."""
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as Clip

    n = (len(data) + 3) // 4
    fig, axes = plt.subplots(n, 4, figsize=(16, 3*n + 1.5), squeeze=False, facecolor="#f2f5f4")
    fig.subplots_adjust(left=.025, right=.975, top=1 - .95/(3*n+1.5), bottom=.55/(3*n+1.5), hspace=.4)
    fig.text(.03, 1 - .45/(3*n+1.5), "911 Carrera 4S    /    Trimmed STEP faces", size=19, weight="bold")
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, (face, panel, uv, frame), row) in enumerate(zip(axes.flat, data, rows)):
        rings, _ = S._panel_loops(uv, panel.faces)
        span = np.ptp(panel.vertices @ frame[:2].T, axis=0)
        clip = Clip.make_compound_path(*(Clip(np.vstack((r, r[0])) * span, closed=True) for r in rings))
        img = ax.imshow(_reflections(face, frame), extent=[0, span[0], 0, span[1]],
                        origin="lower", cmap="gray", vmin=-1.2, vmax=1, interpolation="lanczos")
        img.set_clip_path(clip, ax.transData)
        ax.set_title(f"{i+1:02}    /    {row['grade']}    /    {row['areaMm2']/1e6:.3f} m²", fontsize=11)
        ax.text(.5, -.07, f"p99   {row['validation']['p99Mm']:.2f} mm", transform=ax.transAxes,
                ha="center", va="top", size=10, color="#006f71")
    fig.text(.03, .16/(3*n+1.5), "Independent face scales   ·   Area-weighted error at source triangle centres"
             "   ·   Model by Karol Miklas, CC BY-SA 4.0", fontsize=10)
    fig.savefig(out / "trims.png", dpi=150)
    plt.close(fig)


def _deviation(distance, area, unit="Mm"):
    order = np.argsort(distance)
    cumulative = np.cumsum(area[order])
    p99 = distance[order[np.searchsorted(cumulative, .99 * cumulative[-1])]]
    return {"samples": len(distance), "rms" + unit: float(np.sqrt(np.average(distance**2, weights=area))),
            "p99" + unit: float(p99), "max" + unit: float(distance.max())}


def body_regions(source, out, rms, min_area, trim_spurs, images=None, *, wraps=False, split_returns=False,
                 recover=False, trim_pinches=False, max_deviation=None, peak_method="backoff", fill=False,
                 detail_areas=(), refine=False, max_normal_deg=None, triangle_precision=None, nested_comb=False,
                 disjoint_vertices=False, reselect=False, fair=False, normal_precision_deg=None,
                 normal_area_precision=None):
    """Fit all large shallow regions of the paint and glazing, in world mm.
    Check between fit vertices at every source triangle centroid, weighted by
    triangle area. Keep failures in the report and the full area denominator.
    """
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from .. import paneltrim, step, turned

    detail_areas = tuple(detail_areas)
    if reselect and not disjoint_vertices:
        raise ValueError("reselect requires disjoint_vertices")
    if fair and not wraps:
        raise ValueError("fair requires a wrapped panel search")
    if disjoint_vertices and not wraps:
        raise ValueError("disjoint_vertices requires a wrapped panel search")
    if nested_comb and not wraps:
        raise ValueError("nested_comb requires a wrapped panel search")
    if triangle_precision is not None and not wraps:
        raise ValueError("triangle_precision requires a wrapped panel search")
    if (fill or refine) and not wraps:
        raise ValueError("fill and refine require a wrapped panel search")
    if sum((wraps, split_returns, recover)) > 1:
        raise ValueError("choose one panel extraction method")
    if max_normal_deg is not None and not wraps:
        raise ValueError("max_normal_deg requires the wrap search")
    if normal_precision_deg is not None and (not wraps or not np.isfinite(normal_precision_deg)
                                             or normal_precision_deg <= 0):
        raise ValueError("normal_precision_deg requires wraps and a positive finite precision")
    if normal_area_precision is not None and (normal_precision_deg is None or max_normal_deg is None
                                              or not 0 < normal_area_precision < 1):
        raise ValueError("normal_area_precision requires a normal audit, a limit and a fraction between 0 and 1")
    if detail_areas and not wraps:
        raise ValueError("detail areas require the wrap search")
    start = perf_counter()
    scene = trimesh.load_scene(source, process=False, skip_materials=True)
    # Body paint and glazing only. Exclude the duplicate coat, ground and cabin.
    nodes = ("boot.008_0", "boot.005_0", "boot.002_0", "boot.001_0",
             "boot.004_0", "windshield_0", "window_rear_0")
    meshes = {}
    for name in nodes:
        transform, key = scene.graph[name]
        meshes[name] = scene.geometry[key].copy().apply_transform(transform).apply_scale(1000)
    loaded = perf_counter()
    source_area = sum(m.area for m in meshes.values())
    limits = dict(max_deviation=max_deviation, peak_method=peak_method)
    regions, extra, rejected = [], [], []
    for name, mesh in meshes.items():
        if wraps:
            chosen, failed = paneltrim.fit_panel_regions(mesh, min_area, rms, trim_spurs=trim_spurs,
                                                        detail_areas=detail_areas, fill=fill, refine=refine,
                                                        max_normal_deg=max_normal_deg,
                                                        triangle_precision=triangle_precision,
                                                        nested_comb=nested_comb, disjoint_vertices=disjoint_vertices,
                                                        reselect=reselect, fair=fair, **limits)
            for p, s, f in chosen:
                destination = extra if p.metadata.get("remainder") or "detail_area" in p.metadata else regions
                destination.append((name, p, s, f))
            rejected.extend(dict(node=name, areaMm2=r["area"], centreMm=r["centre"], reason=r["reason"])
                            for r in failed)
            continue
        if recover:
            primary, local = paneltrim.panel_region_groups(mesh, min_area, trim_spurs=trim_spurs)
            extra.extend((name, p, None, None) for p in local)
        else:
            primary = paneltrim.panel_regions(mesh, min_area, trim_spurs=trim_spurs, split_returns=split_returns,
                                             trim_pinches=trim_pinches)
        regions.extend((name, p, None, None) for p in primary)
    if detail_areas:
        extra.sort(key=lambda row: -row[1].metadata.get("detail_area", min_area))
    split = perf_counter()
    shape = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(shape)
    fitted = []
    # Append recovered sheets after every original to preserve STEP face IDs.
    for index, (name, panel, surface, face) in enumerate(regions + extra):
        row = dict(node=name, recovered=index >= len(regions), areaMm2=float(panel.area), centreMm=panel.centroid.tolist())
        if "detail_area" in panel.metadata:
            row["detailAreaMm2"] = panel.metadata["detail_area"]
        if "area_before_pinch_trim" in panel.metadata:
            row["pinchTrim"] = dict(removedFaces=panel.metadata["pinch_faces_removed"],
                                    removedMm2=panel.metadata["area_before_pinch_trim"] - row["areaMm2"])
        if surface is None:
            try:
                if split_returns or recover:
                    surface, face = paneltrim.fit_trimmed_panel(panel, rms, **limits)
                else:
                    surface = S.fit_scattered_panel(panel.vertices, rms, **limits)
                    face = S.trim_panel(surface, panel.faces)
            except ValueError as exc:
                rejected.append(dict(row, reason=str(exc)))
                continue
        builder.Add(shape, face)
        edges = np.count_nonzero(np.bincount(panel.edges_unique_inverse) == 1)
        fit = dict(surface.fit, edges=int(edges), holes=int(1-panel.euler_number))
        fitted.append((panel, surface.sample_uv, dict(row, fit=fit)))
    if not fitted:
        raise ValueError(f"No panels fitted: {rejected}")
    if wraps:
        # Reproduce the selected source cuts without repeating the search.
        masks = {name: np.zeros(len(m.faces), bool) for name, m in meshes.items()}
        vertices = {name: set() for name in meshes}
        indices = {}
        for i, (panel, _, row) in enumerate(fitted):
            ids = panel.face_attributes["source"]
            claimed = masks[row["node"]]
            if claimed[ids].any():
                raise RuntimeError("two selected panels claim the same source triangle")
            claimed[ids] = True
            if disjoint_vertices:
                # Check the original triangle corners independently of the
                # selector's welded vertex numbering, at glTF precision.
                node = row["node"]
                mesh = meshes[node]
                corners = mesh.vertices[np.unique(mesh.faces[ids])]
                points = set(map(tuple, np.asarray(corners, np.float32)))
                if not vertices[node].isdisjoint(points):
                    raise RuntimeError("two selected panels share a source vertex")
                vertices[node].update(points)
            indices[str(i)] = ids
        np.savez_compressed(out / "triangles.npz", **indices)
    built = perf_counter()
    saved = step.write_step(shape, str(out / "panels.step"), pcurves=True, decimals=None,
                            verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise RuntimeError("invalid panel STEP on readback")
    faces = classa._topology(saved["readBackShape"])[0]
    if len(faces) != len(fitted):
        raise RuntimeError("face count changed on readback")
    written = perf_counter()
    rows, errors, areas, angles = [], [], [], []
    for face, (panel, params, row) in zip(faces, fitted):
        grade = turned.grade(face, "A")
        if (nested_comb or "fairFraction" in row["fit"]) and not paneltrim._regular_trim(face, nested_comb=True):
            raise RuntimeError("reopened STEP failed the nested curvature check")
        if grade["counts"]["openEdges"] != row["fit"]["edges"] or "wiggle" not in grade["worst"]:
            raise RuntimeError("lost trim edges or insufficient grading samples")
        frame = np.linalg.svd(panel.vertices - panel.vertices.mean(axis=0), full_matrices=False)[2]
        frame[2] = np.cross(frame[0], frame[1])
        uv = params[panel.faces].mean(axis=1)
        if not classa._inside(face, uv).all():
            raise RuntimeError("source triangle centre outside the reopened trim")
        d = classa._face_eval(face).derivs(uv, order=1)
        delta = d[0, 0] - panel.triangles_center
        angle = paneltrim._normal_error(panel, params, d)
        if max_normal_deg is not None and angle.max() > max_normal_deg:
            raise RuntimeError("reopened STEP exceeds the source normal limit")
        angles.append(angle)
        # UV is linear in the principal plane. A tangential offset means
        # the imported face or its parameterisation does not match this panel.
        if not np.allclose(delta @ frame[:2].T, 0, atol=1e-6):
            raise RuntimeError("source and STEP parameter frames disagree")
        if triangle_precision is not None:
            from ..panelerror import triangle_peak
            peak = triangle_peak(face, panel.vertices, panel.faces, params, triangle_precision/2)
            peak["sourceTriangle"] = int(panel.face_attributes["source"][peak["triangle"]])
            if peak["upper"] > max_deviation:
                raise RuntimeError(f"reopened STEP exceeds the triangle limit: {peak}")
            row["trianglePeak"] = peak
        if normal_precision_deg is not None:
            # The centre screen guides selection. Only audit the full
            # triangle after STEP readback, independently of that screen.
            from ..panelerror import triangle_normal_peak
            peak = triangle_normal_peak(face, panel.vertices, panel.faces, params, normal_precision_deg,
                                        limit_deg=max_normal_deg, area_precision=normal_area_precision)
            peak["sourceTriangle"] = int(panel.face_attributes["source"][peak["triangle"]])
            if max_normal_deg is not None:
                for group in ("overLimit", "unresolved"):
                    for entry in peak[group]:
                        j = entry["triangle"]
                        entry.update(sourceTriangle=int(panel.face_attributes["source"][j]),
                                     centreDeg=float(angle[j]), areaMm2=float(panel.area_faces[j]))
            row["normalPeak"] = peak
        if images is not None:
            images.append((face, panel, params, frame))
        errors.append(np.linalg.norm(delta, axis=1))
        areas.append(panel.area_faces)
        rows.append(dict(row, grade=grade["class"], extrema=grade["worst"]["wiggle"]["value"],
                         validation=_deviation(errors[-1], areas[-1]),
                         normalError=_deviation(angle, areas[-1], "Deg")))
    end = perf_counter()
    stages = dict(load=loaded-start)
    if wraps:
        stages.update(searchFitTrim=built-loaded)
    else:
        stages.update(segment=split-loaded, fitTrim=built-split)
    stages.update(step=written-built, validate=end-written)
    extra = {} if normal_precision_deg is None else dict(normalPrecisionDeg=normal_precision_deg)
    if normal_precision_deg is not None and max_normal_deg is not None:
        # Ownership was checked above. Count each whole source triangle
        # once, even if several subtriangles crossed the limit.
        extra["normalLimit"] = {}
        for group in ("overLimit", "unresolved"):
            entries = [item for row in rows for item in row["normalPeak"][group]]
            extra["normalLimit"][group] = dict(triangles=len(entries),
                                               areaMm2=sum(item["areaMm2"] for item in entries))
        if normal_area_precision is not None:
            extra["normalAreaPrecision"] = normal_area_precision
            extra["normalLimit"]["areaAboveMm2"] = {
                side: sum(item["areaMm2"] * item[side + "Fraction"] for row in rows
                          for group in ("overLimit", "unresolved") for item in row["normalPeak"][group])
                for side in ("lower", "upper")}
    return dict(trimSpurs=trim_spurs, wraps=wraps, fill=fill, refine=refine, splitReturns=split_returns, recover=recover,
                detailAreasMm2=list(detail_areas), peakMethod=peak_method, nestedComb=nested_comb,
                disjointVertices=disjoint_vertices, reselect=reselect, fair=fair,
                trimPinches=trim_pinches, sourceMm2=float(source_area), maxDeviationMm=max_deviation,
                trianglePrecisionMm=triangle_precision, nodes={k: float(v.area) for k, v in meshes.items()},
                fittedMm2=float(sum(r["areaMm2"] for r in rows)), minAreaMm2=min_area, budgetMm=rms,
                validation=_deviation(np.concatenate(errors), np.concatenate(areas)),
                maxNormalDeg=max_normal_deg,
                normalError=_deviation(np.concatenate(angles), np.concatenate(areas), "Deg"),
                seconds=end-start, stages=stages,
                rejected=rejected, fits=rows, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rms", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--zebra", action="store_true", help="render both fits using the render extra")
    parser.add_argument("--regions", action="store_true", help="fit connected paint and glazing with their trims")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--wraps", action="store_true", help="also search folded paint regions with local views")
    parser.add_argument("--disjoint-vertices", action="store_true",
                        help="exclude shared source vertices across smooth components of each --wraps mesh")
    parser.add_argument("--reselect", action="store_true",
                        help="compare all verified trims after the final --disjoint-vertices pass")
    parser.add_argument("--fill", action="store_true", help="fit whole remaining sheets after --wraps")
    polish = parser.add_mutually_exclusive_group()
    polish.add_argument("--refine", action="store_true", help="reduce vertex peaks on selected --wraps trims")
    polish.add_argument("--fair", action="store_true",
                        help="reduce curvature variation on fixed --wraps trims within 100 poles per face")
    parser.add_argument("--keep-spurs", action="store_true", help="retain sawteeth along the segmented rims")
    search.add_argument("--recover", action="store_true", help="fit local crowns on unused wraparound regions")
    search.add_argument("--split-returns", action="store_true", help="split unused returns and refit rippled trims")
    parser.add_argument("--trim-pinches", action="store_true", help="open point contacts on split return rims")
    parser.add_argument("--max-deviation", type=float, help="also cap error at every fit vertex in mm (--regions)")
    parser.add_argument("--max-normal-deg", type=float,
                        help="bound the fitted normal angle from each source facet at its centre (--wraps)")
    parser.add_argument("--normal-precision-deg", type=float,
                        help="audit whole-triangle peak error in degrees and locate facets exceeding "
                             "--max-normal-deg when supplied (--wraps)")
    parser.add_argument("--normal-area-precision", type=float,
                        help="bound the fraction of each source triangle above the normal limit "
                             "to this absolute precision (--wraps)")
    parser.add_argument("--peak-method", choices=("backoff", "project"), default="backoff",
                        help="how to enforce --max-deviation on individual vertices")
    parser.add_argument("--nested-comb", action="store_true",
                        help="also check curvature at the grid-72 midpoints during fitting and STEP readback")
    parser.add_argument("--triangle-precision", type=float,
                        help="bound --max-deviation across triangles to this precision in mm (--wraps)")
    parser.add_argument("--min-area", type=float, default=100000., help="minimum trimmed panel area in mm²")
    parser.add_argument("--detail-areas", type=float, nargs="+", default=(),
                        help="decreasing areas in mm² for additional passes over unused triangles (--wraps)")
    args = parser.parse_args()
    if args.repeats < 1 or not np.isfinite(args.rms) or args.rms <= 0:
        parser.error("repeats and RMS must be positive")
    if args.wraps:
        args.regions = True
    if args.reselect and not args.disjoint_vertices:
        parser.error("--reselect requires --disjoint-vertices")
    if args.disjoint_vertices and not args.wraps:
        parser.error("--disjoint-vertices requires --wraps")
    if args.fair and not args.wraps:
        parser.error("--fair requires --wraps")
    if args.fill and not args.wraps:
        parser.error("--fill requires --wraps")
    if args.refine and not args.wraps:
        parser.error("--refine requires --wraps")
    if args.nested_comb and not args.wraps:
        parser.error("--nested-comb requires --wraps")
    if args.detail_areas and not args.wraps:
        parser.error("--detail-areas requires --wraps")
    if args.max_normal_deg is not None and (not args.wraps or not 0 < args.max_normal_deg < 90):
        parser.error("--max-normal-deg requires --wraps and a limit between 0 and 90 degrees")
    if args.normal_precision_deg is not None and (not args.wraps or not np.isfinite(args.normal_precision_deg)
                                                  or args.normal_precision_deg <= 0):
        parser.error("--normal-precision-deg requires --wraps and a positive finite precision")
    if args.normal_area_precision is not None and (args.normal_precision_deg is None or args.max_normal_deg is None
                                                  or not 0 < args.normal_area_precision < 1):
        parser.error("--normal-area-precision requires --normal-precision-deg, --max-normal-deg "
                     "and a fraction between 0 and 1")
    if args.peak_method == "project" and args.max_deviation is None:
        parser.error("--peak-method project requires --max-deviation")
    if args.keep_spurs and not args.regions:
        parser.error("--keep-spurs requires --regions")
    if args.recover and not args.regions:
        parser.error("--recover requires --regions")
    if args.split_returns and not args.regions:
        parser.error("--split-returns requires --regions")
    if args.trim_pinches and not args.split_returns:
        parser.error("--trim-pinches requires --split-returns")
    if args.max_deviation is not None and (not args.regions or not np.isfinite(args.max_deviation)
                                           or args.max_deviation <= 0):
        parser.error("--max-deviation requires --regions and a positive finite limit")
    if args.triangle_precision is not None and (not args.wraps or args.max_deviation is None
                                                or not 0 < args.triangle_precision < args.max_deviation):
        parser.error("--triangle-precision requires --wraps and a positive precision below --max-deviation")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.regions:
        params = args.source, args.out, args.rms, args.min_area, not args.keep_spurs
        images = [] if args.zebra else None
        search_options = dict(wraps=args.wraps, detail_areas=args.detail_areas, peak_method=args.peak_method,
                              split_returns=args.split_returns, recover=args.recover,
                              trim_pinches=args.trim_pinches, max_deviation=args.max_deviation, fill=args.fill,
                              refine=args.refine, max_normal_deg=args.max_normal_deg,
                              normal_precision_deg=args.normal_precision_deg,
                              normal_area_precision=args.normal_area_precision,
                              triangle_precision=args.triangle_precision, nested_comb=args.nested_comb,
                              disjoint_vertices=args.disjoint_vertices, reselect=args.reselect, fair=args.fair)
        report = body_regions(*params, images=images, **search_options)
        runs = [body_regions(*params, **search_options) for _ in range(args.repeats)]
        ms = float(np.median([r["seconds"] for r in runs])) * 1000
        stages = {k: float(np.median([r["stages"][k] for r in runs])) * 1000 for k in report["stages"]}
        report.update(warmMedianMs=ms, warmStageMedianMs=stages, repeats=args.repeats)
        if images:
            _trim_sheet(args.out, images, report["fits"])
        (args.out / "trimmed.json").write_text(json.dumps(report, indent=2) + "\n")
        print(len(report["fits"]), "faces", report["validation"], round(ms), "ms")
        if args.normal_precision_deg is not None:
            peaks = [row["normalPeak"] for row in report["fits"]]
            print("Whole-triangle normal peak (degrees)", max(p["lowerDeg"] for p in peaks),
                  "to", max(p["upperDeg"] for p in peaks))
            if args.max_normal_deg is not None:
                groups = report["normalLimit"].copy()
                area = groups.pop("areaAboveMm2", None)
                print("Source triangles by normal limit (whole triangle areas)", groups)
                if area is not None:
                    print("Source area above normal limit (mm²)", area)
        return
    start = perf_counter()
    scene = trimesh.load_scene(args.source, process=False, skip_materials=True)
    meshes = dict(panel_meshes(scene))
    if len(meshes) != 4:
        raise ValueError("expected the Porsche hood, roof and both windows")
    report = dict(meshes=len(scene.geometry), triangles=sum(len(m.faces) for m in scene.geometry.values()),
                  intakeMs=round((perf_counter()-start)*1000, 2), repeats=args.repeats,
                  grid=36, budgetMm=args.rms, fits=[])
    trimmed = []
    for name, mesh in meshes.items():
        points = mesh.vertices
        for method, fn in [("baseline", baseline), ("fair", lambda p: S.fit_scattered_panel(p, args.rms))]:
            surface, fit = _median_ms(lambda: fn(points), args.repeats)
            path = args.out / f"{name}-{method}.step"
            S.write_step(surface, path)
            grade, check = _median_ms(lambda: classa.check_file(path, grid=36, detail=True), args.repeats)
            face, = grade["faceMetrics"]
            row = dict(panel=name, method=method, points=len(points), grade=grade["class"],
                       rmsMm=surface.fit["rmsDeviation"], maxMm=surface.fit["maxDeviation"], extrema=face["extrema"],
                       cvEnergy=face["cvEnergy"], fitMs=round(fit, 3), readCheckMs=round(check, 3))
            if method == "fair":
                shape, row["trimmed"] = _trimmed(surface, mesh, args.out / f"{name}-panel.step")
                trimmed.append(shape)
            print(row, flush=True)
            report["fits"].append(row)
    S.write_step(trimmed, args.out / "porsche-panels.step")
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")

    if args.zebra:
        zebra_sheet(args.out, meshes, report["fits"])


if __name__ == "__main__":
    main()
