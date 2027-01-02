"""
Is the skin fair? Curvature, continuity and zebra, measured before a person
has to see it.

A surface reads as one smooth form when its curvature changes slowly and
its edges carry curvature across. A designer checks that by eye, with
zebra stripes (reflections of a row of strip lights: they kink at a
tangent break, bend sharply at a curvature break and wobble over a lump)
and curvature maps. Here the same checks are numbers, so a script can
catch a phantom ridge or a lump before anyone looks:

- `surface_curvature(s)`: principal and mean curvature over a B-spline
  surface (surfacing.Surface or any OpenCascade face);
- `edge_continuity(shape)`: across every edge two faces share, the gap
  (G0, mm), the angle between their tangent planes (G1, degrees) and the
  jump in curvature across the edge (G2, 1/mm and as a share);
- `mesh_curvature(mesh)`: the same on a triangle mesh (a field model's
  marching-cubes skin, a scan), from smoothed vertex normals;
- `fairness(mesh)`: the flaws, found and placed: *tight* spots (a radius
  under the smallest the design means to have) and *wobbles* (curvature
  that departs from its own smoothed self by more than a tolerance: the
  lumps, dips and phantom ridges a blend leaves). Each is a cluster with
  its place, size and worst value; features meant to be sharp (a groove,
  a grille) are left out with `ignore`;
- `zebra_surface` on a spline, `zebra_surfaces` on a patch network,
  `zebra_sweep` for moving stripes and `ZebraView` to change light axes
  and stripe density on a fixed view. Checked on a tilted mirror,
  overlapping patches and six reopened Carrera panels at three densities.
  Checked light and density changes with both idle and paused sweeps.
  Checked strip-local RGB averaging for stills against dense sums on
  empty, opaque and partially covered strips through 17x17 sampling.
  Compared supersampled RGB spans with wide integer sums on mixed
  coverage and on the six reopened panels.
  Compared one-off RGB shading with and without a warm scan kernel
  against direct shading at byte transitions and on those six panels.
  Compared fixed-camera patch rejection with full tessellation on
  rational patches and six closed STEP fixtures from Carrera scans.
  Checked shared grid indices against independent tessellation on those
  fixtures and the six open panels, including refined boundary fans.
  Checked reuse of knot-matched sampling grids against per-patch grids
  on those views, offset creases and periodic seams.
  Compared reuse of patch-local indices with expanded triangle tables
  on mixed grids, creases, depth ties and both Carrera visibility passes.
  Compared shared derivative grids with expanded parameters on creases,
  refined rims and the same Carrera panels and fixtures.
  Checked vertex buffer reuse against separate projections on those views,
  including rotated silhouette samples and two supersampled passes.
  Compared blockwise projection with a single vertex batch on creases,
  refined rims and six Carrera STEP fixtures, including depth ties.
  `zebra_scan` and `zebra_scan_frames` for several light angles on an
  affine XY scan, checked on a translated mirror, a scaled rational
  saddle and six reopened Carrera windows. Checked nearly vertical
  strip directions against a tilted mirror and independent STEP
  tangents in both top and oblique views. Compared fused normal planes
  and top reflections with packed NumPy normals on grazing and singular
  grids and the six reopened Carrera windows. Compared shared side
  projections with independent lights on grazing rays and the six
  reopened windows in both views. Checked fused phase lookup against
  direct shading at every gray transition and on the six reopened
  windows under rotating lights. `zebra_scan_sweep` slides
  bands along a fixed reflection field, checked on a tilted crease
  and against direct shading on the same six windows. Checked cached
  scan phase indices on both sides of every stripe byte transition.
  Compared phase-aligned tables with shifted indices over a full turn,
  including wide guards, compiled and NumPy lookups, and compact and
  regular sweeps of the six reopened windows.
  Checked packed sweep phases against direct shading around every
  byte boundary and on the six reopened Carrera windows. Checked
  indexing by groups of eight against direct offsets on those panels,
  partial groups and both sides of the index width changes. Checked
  compiled unpacking against direct phases and the NumPy path. Compared
  the compact sweep guard with the union of shifted shading tables
  through 360 frames and checked longer periods and six STEP windows.
  Compared compiled scan sweeps with direct shading on a rational
  saddle and six reopened Carrera networks, including interpolated rays.
  Checked cropped scans against full frames on a rational saddle
  and the six reopened Carrera panels, including rotated samples.
  Checked scan-order subpixel sums against row-major images on the
  six panels, including cropped scans and moving lights. Checked strip
  sums in cached stills, rotations and sweeps against full-frame sums
  on the same windows, including short final strips. Checked tiled
  writes against those scans at power-of-two heights and against
  direct byte averages for narrow and wide sums.
  Compared optional per-pixel ray interpolation with dense subpixel
  grids on those panels and direct sampling on creases and steep slopes.
  Checked the compact corner bases and restricted direct sampling
  against full-strip rays on the six windows, including grazing views.
  Compared masked copies of steep rays with indexed replacement on
  the same windows, including tilted crops, partial strips and a
  grazing roof view that releases its unused corner samples.
  Checked on-demand spline rows for shifted samples against full
  basis tables on the six windows and a cropped rational spline.
  Checked single-row and single-column scans against full grids at
  grazing views of a periodic cylinder and the reopened STEP windows.
  `ZebraGrid` and `zebra_scan_views` share analytic normals across views. Checked
  against fresh scans, rigidly rotated control nets and independent STEP
  normals on six reopened Carrera panels. Checked packed buffer reuse
  against camera normals on those faces and strided tangent grids.
  Compared reuse of disposable spline tangents with separate normals
  and rays on those panels, including grazing views and cropped scans.
  Compared strip-local sums
  with full-frame accumulation on those panels and a rational saddle,
  including rotated subpixels, narrow crops and final partial strips.
  Checked tilted phase sweeps against repeated grid images and
  OpenCascade derivatives on those faces.
  `ZebraScan` keeps one light fixed while changing stripe density
  and phase. Checked cached angles against fresh scans of those six
  faces and a rational saddle, including interleaved sweeps.
  Compared snapshots from `ZebraGrid` with direct scans on the same
  faces, including tilted views and cropped, rotated sampling.
  Checked shared indices against direct shading of interleaved sweeps
  and stills on a rational saddle and the reopened Carrera windows.
  Compared repeated stills with fresh scans at arbitrary phases on
  those panels and on both sides of every gray-level transition.
  Checked phase-specific scan tables against direct shading at half-bin
  shifts and on the six reopened faces with grid and rotated samples.
  `zebra_image` / `curvature_image` and `quality_sheet` on a mesh, from
  any camera (raster.Camera). Reflections checked on a flat mirror, a
  crease and overlapping panels. Local spline normals checked against full
  derivatives at repeated knots and periodic seams. In-place RGB stripe shading
  checked against separate phase and intensity arrays on masked images
  and six reopened Carrera windows. Checked camera projection and
  interpolated normals on a distant mirror and translated Carrera patches.
  Compared componentwise reflection with full XYZ arrays on the Carrera
  mesh and six STEP windows, including rotated samples and silhouettes.
  Checked indexed mesh visibility against expanded triangles on the
  Carrera, overlapping faces and meshes with unused vertices.
  Checked compact sample owners against 64-bit IDs on the Carrera
  mesh and six reopened STEP panels, including silhouette tiles.
  Compared zebra smoothing with the unique-edge graph on the Carrera
  and on duplicate, collapsed and non-manifold triangles. Checked
  fused normal smoothing against sparse matrix products on the same
  meshes, including isolated vertices and repeated passes.
  Checked blocked mesh reflection angles against full-frame reflection
  on the Carrera, sparse masks and oblique perspective views.
  Checked reuse of the private normal buffer for orthographic rays and
  packed still angles against separate full-frame arrays on the Carrera.
  Checked compiled perspective reflections against NumPy rays and
  angles for grid, rotated and Hammersley samples on the Carrera.
  Checked shared-direction orthographic reflections separately against
  NumPy on the Carrera, grazing angles and zero-length normals.
  Compared ZebraView.from_mesh stills and crossing light sweeps with
  separate zebra_image calls on the Carrera and its six source windows.
  Checked grid and rotated mesh samples against selected rays from dense
  renders of overlapping spheres, the Carrera and those source windows.
  Checked ray refinement against analytic graphs and independent height
  intersections on six reopened Carrera panels. Compared skipping frozen
  rays with full refinement on those panels and six closed STEP fixtures.
  Compared reuse of visible patch evaluators across strips and silhouettes
  with fresh evaluators on rational creases and six closed Carrera STEP fixtures.
  Checked perimeter tessellation against analytic silhouettes and the
  same intersections.
  Checked subpixel coverage against a cut mirror, overlapping patches,
  full RGB block averages and higher-resolution renders of the reopened panels.
  Checked stripwise RGB averaging against wide integer sums on neutral
  and coloured backgrounds, including the six Carrera silhouettes.
  Checked rotated sample locations against selected high-resolution rays
  and independent intersections on the same six STEP faces. Checked
  row batches against full-frame rays on overlapping panels and the
  reopened STEP faces. Checked cached sweep intensities against direct
  shading at byte transitions and on the same six panels. Checked sparse
  silhouette sampling against full supersampling on overlapping patches
  and independent area integration on the reopened STEP faces. Checked
  packed sweep samples against direct RGB block sums and all phases
  of two light sweeps on the same six faces. Checked 3 × 3 sweeps with
  5 × 5 silhouette samples against integer averages on those panels.
  Checked repeated arbitrary phases against direct shading near
  transitions and on the reopened panels. Compared replayed and
  interleaved periods with direct shading on those panels.
  Checked blockwise light projection and phase indexing against full
  arrays at the angle branch cut and on the six Carrera panels.
  Checked single-frame stripe lookup against direct RGB shading at
  gray transitions and on the same six reopened STEP windows. Compared
  phase-specific guards with direct shading at half-bin ties, near the
  signed index limits and on the Carrera mesh and six STEP windows.
  Compared span-based RGB sweeps against masked images on the Carrera
  mesh, six reopened STEP windows and silhouettes with holes.
  Checked supersampled spans against dense subrow counts on those
  views with grid and rotated samples.
  Compared top-view scan rays with general camera reflections on a rational
  saddle, grazing normals and the six reopened Carrera windows. Checked
  grid and rotated scan samples against high-resolution pixel averages
  on a rational saddle and those six windows. Checked scan shading
  against direct evaluation around every byte transition and on the
  reopened panels with grid and rotated samples. Compared shifted
  Hammersley samples with selected fine rays in UV and perspective
  views and with dense grid averages on the six Carrera STEP windows.
  Checked the stripe table and its transition guards against direct
  shading at all 65,536 phases.
"""
from __future__ import annotations

from functools import lru_cache, partial
from math import gcd
from numbers import Real

import numpy as np


# ---- B-rep ----------------------------------------------------------------

def _as_face(s):
    from .surfacing import Surface
    if isinstance(s, Surface):
        return s.face()
    return s


def surface_curvature(s, n=(60, 60)):
    """{"points", "normal", "k1", "k2" (principal, 1/mm, k1 >= k2), "mean",
    "gauss", "minRadius", "maxAbsCurvature"} on an n grid over a face's
    parameter range."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    f = _as_face(s)
    ad = BRepAdaptor_Surface(f)
    u = np.linspace(ad.FirstUParameter(), ad.LastUParameter(), n[0])
    v = np.linspace(ad.FirstVParameter(), ad.LastVParameter(), n[1])
    P = np.zeros(n + (3,))
    N = np.zeros(n + (3,))
    K1 = np.zeros(n)
    K2 = np.zeros(n)
    pr = BRepLProp_SLProps(ad, 2, 1e-7)
    for i, a in enumerate(u):
        for j, b in enumerate(v):
            pr.SetParameters(float(a), float(b))
            p = pr.Value()
            P[i, j] = (p.X(), p.Y(), p.Z())
            if pr.IsCurvatureDefined():
                K1[i, j], K2[i, j] = pr.MaxCurvature(), pr.MinCurvature()
                nn = pr.Normal()
                N[i, j] = (nn.X(), nn.Y(), nn.Z())
            else:
                K1[i, j] = K2[i, j] = np.nan
    a = np.nanmax(np.maximum(np.abs(K1), np.abs(K2)))
    return {"points": P, "normal": N, "k1": K1, "k2": K2, "mean": 0.5 * (K1 + K2), "gauss": K1 * K2,
            "maxAbsCurvature": float(a), "minRadius": float(1.0 / a) if a > 0 else float("inf")}


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out = []
    ex = TopExp_Explorer(_as_face(shape), TopAbs_FACE)
    while ex.More():
        out.append(TopoDS.Face(ex.Current()))
        ex.Next()
    return out


def _normal_curvature(pr, d):
    """Normal curvature of the surface in tangent direction d (unit)."""
    from OCP.gp import gp_Dir
    k1, k2 = pr.MaxCurvature(), pr.MinCurvature()
    dmax, dmin = gp_Dir(), gp_Dir()
    pr.CurvatureDirections(dmax, dmin)
    c = d @ np.array([dmax.X(), dmax.Y(), dmax.Z()])
    return k1 * c * c + k2 * (1.0 - c * c)


def edge_continuity_slow(shape, samples=24, skip_seams=True):
    """Every edge shared by two faces of `shape`: [{"edge" index, "G0" (mm,
    the largest gap), "G1" (degrees, the largest angle between the faces'
    tangent planes), "G2" (1/mm, the largest jump in normal curvature
    across the edge, square to it), "G2share" (that jump over the larger
    curvature, 0 = curvature continuous), "point" (where the worst G1 is)}]
    plus a summary {"edges", "worstG0", "worstG1", "worstG2", "worstG2share"}.
    (Read G2share beside G2: across an edge where both faces are nearly
    flat square to it, a jump no eye sees is still a large share.)"""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS

    from .surfacing import _edge_face_map
    m = _edge_face_map()
    TopExp.MapShapesAndAncestors_s(_as_face(shape), TopAbs_EDGE, TopAbs_FACE, m)
    out = []
    all_faces = []
    from OCP.TopExp import TopExp_Explorer
    ex = TopExp_Explorer(_as_face(shape), TopAbs_FACE)
    while ex.More():
        if not any(ex.Current().IsSame(g) for g in all_faces):
            all_faces.append(ex.Current())
        ex.Next()
    for i in range(1, m.Extent() + 1):
        fl = list(m.FindFromIndex(i))
        e = TopoDS.Edge(m.FindKey(i))
        uniq = []
        for f in fl:
            f = TopoDS.Face(f)
            if not any(f.IsSame(g) for g in uniq):
                uniq.append(f)
        if len(uniq) != 2:
            continue
        fa, fb = uniq
        if skip_seams and BRep_Tool.IsClosed_s(e, fa):
            continue
        ce = BRepAdaptor_Curve(e)
        t0, t1 = ce.FirstParameter(), ce.LastParameter()
        rows = []
        for t in np.linspace(t0, t1, samples + 2)[1:-1]:
            from OCP.gp import gp_Pnt, gp_Vec
            p, tv = gp_Pnt(), gp_Vec()
            ce.D1(float(t), p, tv)
            T = np.array([tv.X(), tv.Y(), tv.Z()])
            T = T / max(np.linalg.norm(T), 1e-30)
            vals = []
            for f in (fa, fb):
                c2 = BRep_Tool.CurveOnSurface_s(e, f, 0.0, 0.0)
                uv = c2.Value(float(t))
                sa = BRepAdaptor_Surface(f)
                pr = BRepLProp_SLProps(sa, float(uv.X()), float(uv.Y()), 2, 1e-7)
                q = pr.Value()
                nn = pr.Normal()
                Nv = np.array([nn.X(), nn.Y(), nn.Z()])
                if f.Orientation() == TopAbs_REVERSED:
                    Nv = -Nv
                d = np.cross(Nv, T)
                d /= max(np.linalg.norm(d), 1e-30)
                k = _normal_curvature(pr, d) if pr.IsCurvatureDefined() else np.nan
                if f.Orientation() == TopAbs_REVERSED:
                    k = -k
                vals.append((np.array([q.X(), q.Y(), q.Z()]), Nv, k))
            (pa, na, ka), (pb, nb, kb) = vals
            g0 = float(np.linalg.norm(pa - pb))
            g1 = float(np.degrees(np.arccos(np.clip(abs(na @ nb), -1, 1))))
            g2 = float(abs(ka - kb))
            share = g2 / max(abs(ka), abs(kb), 1e-9)
            rows.append((g0, g1, g2, share, pa, na))
        r = np.array([x[:4] for x in rows])
        w = int(np.argmax(r[:, 1]))
        pts = np.array([x[4] for x in rows])
        nrm = np.mean([x[5] for x in rows], axis=0)
        out.append({"edge": i, "G0": float(r[:, 0].max()), "G1": float(r[:, 1].max()), "G2": float(r[:, 2].max()),
                    "G2share": float(r[:, 3].max()), "point": np.round(rows[w][4], 2).tolist(),
                    "faces": sorted(next((k for k, g in enumerate(all_faces) if g.IsSame(f)), -1) for f in (fa, fb)),
                    "centre": pts.mean(0).tolist(), "normal": (nrm / max(np.linalg.norm(nrm), 1e-30)).tolist(),
                    "points": pts})
    summ = {"edges": len(out),
            "worstG0": max((x["G0"] for x in out), default=0.0),
            "worstG1": max((x["G1"] for x in out), default=0.0),
            "worstG2": max((x["G2"] for x in out), default=0.0),
            "worstG2share": max((x["G2share"] for x in out), default=0.0)}
    return out, summ


def edge_continuity(shape, samples=24, skip_seams=True):
    """`edge_continuity_slow`'s numbers (to 1e-9), from classa.edge_metrics:
    surface derivatives for every sample of every edge in one batch per
    face, several times faster. Rows also carry "G3", "stripeKink" and the
    rest of classa.edge_metrics."""
    from .classa import edge_metrics
    rows, _ = edge_metrics(shape, samples)
    summ = {"edges": len(rows),
            "worstG0": max((x["G0"] for x in rows), default=0.0),
            "worstG1": max((x["G1"] for x in rows), default=0.0),
            "worstG2": max((x["G2"] for x in rows), default=0.0),
            "worstG2share": max((x["G2share"] for x in rows), default=0.0)}
    return rows, summ


def joins(shape, g1=0.5, g2=0.002, samples=24):
    """Every join of a B-rep (the shared edges between one pair of faces,
    taken together: a boss's root, an opening's lip, a cap's rim), graded:
    [{"faces", "G0", "G1", "G2", "grade", "centre", "normal", "radius"}],
    worst first. grade is "crease" (tangent planes differ by more than `g1`
    degrees: an edge meant to be seen, or a mistake), "tangent" (planes
    agree, curvature jumps by more than `g2` /mm: a reflection bends
    there) or "curvature" (continuous to both). A designer's STEP exterior
    or a surfaced part reads the same way."""
    rows, _ = edge_continuity(shape, samples)
    by = {}
    for r in rows:
        by.setdefault(tuple(r["faces"]), []).append(r)
    out = []
    for fc, rs in by.items():
        pts = np.vstack([r["points"] for r in rs])
        c = pts.mean(0)
        n = np.mean([r["normal"] for r in rs], axis=0)
        w1, w2 = max(r["G1"] for r in rs), max(r["G2"] for r in rs)
        out.append({"faces": list(fc), "G0": max(r["G0"] for r in rs), "G1": w1, "G2": w2,
                    "grade": "crease" if w1 > g1 else "tangent" if w2 > g2 else "curvature",
                    "centre": c.tolist(), "normal": (n / max(np.linalg.norm(n), 1e-30)).tolist(),
                    "radius": float(np.linalg.norm(pts - c, axis=1).max())})
    rank = {"crease": 0, "tangent": 1, "curvature": 2}
    out.sort(key=lambda j: (rank[j["grade"]], -j["G1"], -j["G2"]))
    return out


def join_sheet(shape, path, mesh=None, limit=12, stripes=16, size=520, **grade):
    """A close-up of every join (`joins`), zebra-striped, each framed on
    its own edge and titled with its grade and numbers: the check a
    surfacing artist makes by eye, for every opening and mount at once.
    With no shared edges, show the whole surface shaded and striped.
    Returns the joins."""
    from .surfacing import mesh as _mesh
    js = joins(shape, **grade)
    m = mesh if mesh is not None else _mesh(shape, 0.01, 0.05)
    titles = [f"faces {j['faces'][0]}-{j['faces'][1]}: {j['grade']}\n"
              f"gap {j['G0']:.4f} mm, {j['G1']:.2f} deg, curvature jump {j['G2']:.4f} /mm" for j in js[:limit]]
    _closeups(m, js[:limit], titles, path, stripes, size)
    return js


def _closeups(m, items, titles, path, stripes=16, size=520, overview=False):
    """One zebra close-up per item ({"centre", "normal", "radius"}), each
    seen from outside and off its normal so the stripes cross it.
    `overview`: two views of the whole part first, each item numbered
    where it is (on the side that faces the view)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .raster import Camera, render, shade_image
    whole = not items and not overview
    n0 = 2 if overview or whole else 0
    cols = min(4, max(1, len(items) + n0))
    rws = int(np.ceil((len(items) + n0) / cols)) or 1
    fig, axes = plt.subplots(rws, cols, figsize=(3.6 * cols, 3.9 * rws), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    if whole:
        # A single NURBS face has no joins to frame. Choose the oblique
        # view with the most projected area so a flat patch stays visible.
        views = np.array([[x, -1, z] for x in (-1, 1) for z in (-1, 1)])
        projected = np.abs(m.face_normals @ views.T)
        view = views[np.argmax(m.area_faces @ projected)]
        cam = Camera(direction=view, width=size, height=size)
        clay, zebra = axes.ravel()
        clay.imshow(shade_image(render(m, cam), background=(255, 255, 255)))
        clay.set_title("Shaded surface", fontsize=10)
        zebra.imshow(zebra_image(m, cam, stripes))
        zebra.set_title("Zebra reflections", fontsize=10)
    if overview:
        mid, span = m.bounds.mean(0), float(np.linalg.norm(np.ptp(m.bounds, axis=0)))
        for ax, d in zip(axes.ravel(), ((1.0, -1.0, 0.8), (-1.0, 1.0, -0.8))):
            d = np.asarray(d) / np.linalg.norm(d)
            cam = Camera(position=mid + 2.0 * span * d, look_at=mid, ortho=1.08 * span, width=size, height=size)
            ax.imshow(shade_image(render(m, cam)))
            for i, j in enumerate(items):
                if np.asarray(j["normal"]) @ d > 0.15:
                    x, y, _ = cam.project(j["centre"])[0]
                    ax.text(x, y, str(i + 1), fontsize=7, ha="center", va="center", color="white",
                            bbox={"boxstyle": "circle,pad=0.15", "fc": "#c0392b", "ec": "none"})
            ax.set_title("from above" if d[2] > 0 else "from below", fontsize=7.5)
    for i, (ax, j, title) in enumerate(zip(axes.ravel()[n0:], items, titles)):
        c, n = np.asarray(j["centre"]), np.asarray(j["normal"])
        if not j.get("outward") and n @ (c - m.centroid) < 0:
            n = -n
        side = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        view = n + 0.8 * side + 0.45 * np.cross(n, side)
        r = max(j["radius"], 1.0)
        cam = Camera(position=c + 6.0 * r * view / np.linalg.norm(view), look_at=c, ortho=3.4 * r, width=size, height=size)
        near = m
        if overview:                # only what is near: a recess's edge is not hidden behind the wall round it
            keep = np.linalg.norm(np.asarray(m.triangles_center) - c, axis=1) < 2.6 * r
            near = m.submesh([np.nonzero(keep)[0]], append=True, repair=False)
        ax.imshow(zebra_image(near, cam, stripes))
        ax.set_title((f"{i + 1}. " if overview else "") + title, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def mesh_joins(mesh, min_radius=None, crease=40.0, min_size=None):
    """The edges and rounds of a mesh exterior (a designer's STL, where no
    faces say where one surface ends), graded as `joins` grades a B-rep.

    A mesh turns only across its edges: an edge's dihedral angle over the
    mean height of its two triangles is the curvature across it. Edges
    that turn more than `crease` degrees at once are creases (or rounds
    finer than the mesh shows). Faces whose curvature is over
    1/`min_radius` (default: the part's smallest extent, so the body's own
    form is not counted) gather into rounds; each is read across its
    width: a round whose curvature is already at its full value at the rim
    is a constant radius (an arc: "tangent", the curvature jumps where it
    starts), one whose curvature grows in from the rim is "curvature".
    Under four facets across, the mesh cannot tell: "unresolved".

    Returns [{"grade", "kind": "crease" | "round", "concave", "centre",
    "normal", "radius" (to frame it), "angle" (degrees turned), and for a
    round "roundRadius" (mm, median), "width" (mm), "facets" (across),
    "rim" (rim curvature / peak), "area"; "length" (mm it runs)}], longest
    first. A round is as tight as half `min_radius` somewhere and reaches
    out to where the radius passes `min_radius`. `min_size` (mm, default 2 % of the longest
    extent) drops shorter creases and smaller rounds."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    ext = np.ptp(V, axis=0)
    thr = 1.0 / float(min_radius if min_radius is not None else ext.min())
    size0 = float(min_size if min_size is not None else 0.02 * ext.max())
    fa = np.asarray(mesh.area_faces, float)
    FN = np.asarray(mesh.face_normals, float)
    C = np.asarray(mesh.triangles_center, float)
    adj = np.asarray(mesh.face_adjacency)
    ang = np.asarray(mesh.face_adjacency_angles, float)
    ed = np.asarray(mesh.face_adjacency_edges)
    convex = np.asarray(mesh.face_adjacency_convex, bool)
    el = np.linalg.norm(V[ed[:, 0]] - V[ed[:, 1]], axis=1)
    h = 2.0 * fa[adj] / np.maximum(el[:, None], 1e-12)             # each triangle's height off the shared edge
    kap = 2.0 * ang / np.maximum(h.sum(1), 1e-12)
    is_crease = ang > np.radians(crease)
    turning = ~is_crease & (kap > thr) & (ang > np.radians(0.5))
    out = []
    # creases: chains of sharp edges joined at their ends
    ce = np.nonzero(is_crease)[0]
    if len(ce):
        g = sparse.coo_matrix((np.ones(len(ce)), (ed[ce, 0], ed[ce, 1])), shape=(len(V), len(V)))
        _, lab = connected_components(g, directed=False)
        for k in np.unique(lab[ed[ce, 0]]):
            e = ce[lab[ed[ce, 0]] == k]
            length = float(el[e].sum())
            if length < size0:
                continue
            P = 0.5 * (V[ed[e, 0]] + V[ed[e, 1]])
            i = e[np.argmax(ang[e])]
            n = FN[adj[i]].sum(0)
            out.append({"grade": "crease", "kind": "crease", "concave": bool(not convex[i]),
                        "centre": (0.5 * (V[ed[i, 0]] + V[ed[i, 1]])).tolist(),
                        "normal": (n / max(np.linalg.norm(n), 1e-30)).tolist(), "outward": True,
                        "radius": float(min(np.linalg.norm(P - P.mean(0), axis=1).max(), 0.12 * ext.max()) or 1.0),
                        "angle": float(np.degrees(np.median(ang[e]))), "length": length})
    # rounds: faces that turn, gathered across the edges they share
    kf = np.zeros(len(F))
    hf = np.zeros(len(F))
    df = np.zeros((len(F), 3))                    # each face's turning edge: the round runs along it
    edir = (V[ed[:, 1]] - V[ed[:, 0]]) / np.maximum(el[:, None], 1e-12)
    for i in np.nonzero(turning)[0][np.argsort(kap[turning])]:      # the strongest edge of each face wins
        for s in (0, 1):
            f = adj[i, s]
            kf[f], hf[f], df[f] = kap[i], h[i, s], edir[i]
    band = kf > 0
    smooth = adj[~is_crease]
    for _ in range(2):          # a facet inside a round with no turning edge of its own (two neighbours in) is in
        cnt = np.zeros(len(F), int)
        np.add.at(cnt, smooth[:, 0], band[smooth[:, 1]])
        np.add.at(cnt, smooth[:, 1], band[smooth[:, 0]])
        fill = ~band & (cnt >= 2)
        if not fill.any():
            break
        for a, b in ((smooth[:, 0], smooth[:, 1]), (smooth[:, 1], smooth[:, 0])):
            t = fill[a] & band[b] & (kf[b] > kf[a])
            kf[a[t]], hf[a[t]], df[a[t]] = kf[b[t]], hf[b[t]], df[b[t]]
        band |= fill & (kf > 0)
    link = ~is_crease & band[adj[:, 0]] & band[adj[:, 1]]
    g = sparse.coo_matrix((np.ones(link.sum()), (adj[link, 0], adj[link, 1])), shape=(len(F), len(F)))
    _, lab = connected_components(g, directed=False)
    rimedge = is_crease | (band[adj[:, 0]] != band[adj[:, 1]])
    for k in np.unique(lab[band]):
        f = np.nonzero(band & (lab == k))[0]
        area = float(fa[f].sum())
        if area < size0 ** 2:
            continue
        inb = np.zeros(len(F), bool)
        inb[f] = True
        re_ = np.nonzero(rimedge & (inb[adj[:, 0]] | inb[adj[:, 1]]))[0]
        mine = np.where(inb[adj[re_, 0]], adj[re_, 0], adj[re_, 1])
        along = np.abs((edir[re_] * df[mine]).sum(1)) > 0.5          # a rim the round runs along, not one of its ends
        re_ = re_[along]
        rim_len = float(el[re_].sum())
        if rim_len < 1e-9:
            continue                # no rim to start from: the body's own form, or a bore's wall (its ends are creases)
        width = 2.0 * area / rim_len
        w = fa[f]
        order = np.argsort(kf[f])
        cw = np.cumsum(w[order]) / w.sum()
        med = float(kf[f][order][np.searchsorted(cw, 0.5)])
        facets = width / max(float((w * hf[f]).sum() / w.sum()), 1e-12)
        if facets < 1.0 or kf[f][order][min(np.searchsorted(cw, 0.9), len(f) - 1)] < 2.0 * thr:
            continue                # stray edges, or the form grazing the threshold: a round is twice as tight
        rimf = np.unique(np.r_[adj[re_, 0], adj[re_, 1]])
        rimf = rimf[inb[rimf]]
        tree = cKDTree(C[f])
        peak = np.array([kf[f][nb].max() for nb in tree.query_ball_point(C[rimf], max(width, 1e-9))])
        rim = float(np.average(kf[rimf] / peak, weights=fa[rimf]))
        e_in = turning & inb[adj[:, 0]] & inb[adj[:, 1]]
        grade = "unresolved" if facets < 4 else "tangent" if rim >= 0.75 else "curvature" if rim <= 0.5 else "unresolved"
        i = f[np.argmin(np.abs(kf[f] - med))]
        out.append({"grade": grade, "kind": "round",
                    "concave": bool(convex[e_in].mean() < 0.5) if e_in.any() else False,
                    "centre": C[i].tolist(), "normal": FN[i].tolist(), "outward": True,
                    "radius": float(np.clip(3.0 * width, 0.05 * ext.max(), 0.25 * ext.max())),
                    "angle": float(np.degrees(width * (w * kf[f]).sum() / w.sum())),
                    "roundRadius": 1.0 / med, "width": width, "facets": float(facets), "rim": rim, "area": area,
                    "length": 0.5 * rim_len})
    out.sort(key=lambda j: -j["length"])
    return out


def mesh_join_sheet(mesh, path, limit=12, stripes=16, size=520, **grade):
    """`join_sheet` for a mesh: a zebra close-up of each of `mesh_joins`."""
    js = mesh_joins(mesh, **grade)
    titles = []
    for j in js[:limit]:
        if j["kind"] == "crease":
            titles.append(f"crease, {'concave' if j['concave'] else 'convex'}\n{j['angle']:.0f} deg, {j['length']:.0f} mm long")
        else:
            titles.append(f"round: {j['grade']}, {'concave' if j['concave'] else 'convex'}\nR {j['roundRadius']:.1f} mm, turns {j['angle']:.0f} deg, "
                          f"{j['width']:.1f} mm wide ({j['facets']:.0f} facets), rim/peak {j['rim']:.2f}")
    _closeups(mesh, js[:limit], titles, path, stripes, size, overview=True)
    return js


# ---- meshes ---------------------------------------------------------------

def _adjacency(mesh):
    import scipy.sparse as sp
    E = np.asarray(mesh.edges_unique)
    n = len(mesh.vertices)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    return A, E


def _smooth(A, X, iterations):
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    for _ in range(iterations):
        X = 0.5 * X + 0.5 * (A @ X) / deg[:, None] if X.ndim == 2 else 0.5 * X + 0.5 * (A @ X) / deg
    return X


def mesh_curvature(mesh, smooth=2, radius=None, k=20):
    """Per-vertex curvature of a triangle mesh: {"mean" (signed, 1/mm,
    positive convex), "k1", "k2" (principal), "max" (the larger |k|),
    "normal" (smoothed)}. A quadric z = a x^2 + b xy + c y^2 + d x + e y
    is fitted at each vertex to its `k` nearest vertices (within `radius`
    mm, default 3 mean edge lengths) in the frame of its smoothed normal,
    so marching-cubes noise and long thin CAD triangles do not read as
    curvature."""
    from scipy.spatial import cKDTree
    A, E = _adjacency(mesh)
    V = np.asarray(mesh.vertices, float)
    N = _smooth(A, np.asarray(mesh.vertex_normals, float), smooth)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    h = float(np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1).mean())
    radius = radius or 3.0 * h
    tree = cKDTree(V)
    dist, idx = tree.query(V, k=min(k, len(V)), workers=-1)
    n = len(V)
    k1 = np.zeros(n)
    k2 = np.zeros(n)
    # a tangent frame per vertex
    ref = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T1 = np.cross(N, ref)
    T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    T2 = np.cross(N, T1)
    for s0 in range(0, n, 200_000):
        sl = slice(s0, min(n, s0 + 200_000))
        D = V[idx[sl]] - V[sl][:, None, :]
        x = np.einsum("nkj,nj->nk", D, T1[sl])
        y = np.einsum("nkj,nj->nk", D, T2[sl])
        z = np.einsum("nkj,nj->nk", D, N[sl])
        w = np.exp(-(dist[sl] / radius) ** 2)
        M = np.stack([x * x, x * y, y * y, x, y], -1) * w[..., None]
        rhs = z * w
        MtM = np.einsum("nki,nkj->nij", M, M) + 1e-9 * np.eye(5)
        Mtb = np.einsum("nki,nk->ni", M, rhs)
        c = np.linalg.solve(MtM, Mtb[..., None])[..., 0]
        a, b, cc = c[:, 0], c[:, 1], c[:, 2]
        # shape operator of z = f(x, y) at the origin, slope included
        fx, fy = c[:, 3], c[:, 4]
        g = 1.0 + fx * fx + fy * fy
        E1, F1, G1 = 1 + fx * fx, fx * fy, 1 + fy * fy
        L, Mm, Nn = 2 * a / np.sqrt(g), b / np.sqrt(g), 2 * cc / np.sqrt(g)
        det = E1 * G1 - F1 * F1
        H = (E1 * Nn - 2 * F1 * Mm + G1 * L) / (2 * det)
        K = (L * Nn - Mm * Mm) / det
        r = np.sqrt(np.maximum(H * H - K, 0))
        # the normal points out: a convex surface bends away from it (z < 0)
        k1[sl], k2[sl] = -(H - r), -(H + r)
    mean = 0.5 * (k1 + k2)
    return {"mean": mean, "k1": np.maximum(k1, k2), "k2": np.minimum(k1, k2),
            "max": np.maximum(np.abs(k1), np.abs(k2)), "normal": N}


def _geodesic_smooth(mesh, X, radius):
    """X smoothed over about `radius` mm on the surface (repeated
    neighbour averaging: diffusion to that radius)."""
    A, E = _adjacency(mesh)
    V = np.asarray(mesh.vertices, float)
    h = float(np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1).mean())
    rounds = int(min(max((radius / max(h, 1e-6)) ** 2, 1), 600))
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    for _ in range(rounds):
        X = 0.5 * X + 0.5 * (A @ X) / deg
    return X


def _clusters(mesh, flag, values, kind, min_area):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(mesh.faces)
    E = np.asarray(mesh.edges_unique)
    keep = flag[E[:, 0]] & flag[E[:, 1]]
    n = len(mesh.vertices)
    G = sp.coo_matrix((np.ones(keep.sum()), (E[keep, 0], E[keep, 1])), shape=(n, n))
    nc, lab = connected_components(G, directed=False)
    va = np.zeros(n)
    fa = np.asarray(mesh.area_faces)
    for k in range(3):
        np.add.at(va, F[:, k], fa / 3.0)
    V = np.asarray(mesh.vertices)
    out = []
    for c in np.unique(lab[flag]):
        idx = np.nonzero((lab == c) & flag)[0]
        area = float(va[idx].sum())
        if area < min_area:
            continue
        w = idx[np.argmax(np.abs(values[idx]))]
        out.append({"kind": kind, "at": np.round(V[w], 1).tolist(), "centroid": np.round(V[idx].mean(0), 1).tolist(),
                    "area": round(area, 1), "worst": float(values[w]), "vertices": idx})
    out.sort(key=lambda r: -r["area"] * abs(r["worst"]))
    return out


def fairness(mesh, min_radius=3.0, wobble=0.02, scale=8.0, ignore=None, min_area=4.0, smooth=2):
    """The flaws of a skin, found and placed.

    - tight: the largest normal curvature at a vertex is over 1/min_radius
      (a radius under the smallest the design means to have);
    - wobble: the mean curvature departs from itself smoothed over `scale`
      mm by more than `wobble` 1/mm (a 50 mm radius bump on a flat face is
      0.02): a lump, a dip, or a phantom ridge where blends overlap. The
      broad form (the head's round, a grip) is the smoothed part and is
      not counted.

    `ignore`: a function (N, 3) points -> bool, True where sharp is meant
    (grooves, grilles, lens rims, the part line). Clusters under `min_area`
    mm^2 are dropped (mesh noise). Returns {"tight", "wobble": [clusters],
    "score": {"tightArea", "wobbleArea", "wobbleRMS" (1/mm, over the
    checked area), "checkedArea"}, "curvature": per-vertex arrays}."""
    import trimesh  # noqa: F401
    c = mesh_curvature(mesh, smooth)
    V = np.asarray(mesh.vertices)
    ok = np.ones(len(V), bool)
    if ignore is not None:
        ok &= ~np.asarray(ignore(V), bool)
    base = _geodesic_smooth(mesh, c["mean"], scale)
    dev = c["mean"] - base
    tight = ok & (c["max"] > 1.0 / min_radius)
    wob = ok & (np.abs(dev) > wobble)
    F = np.asarray(mesh.faces)
    va = np.zeros(len(V))
    fa = np.asarray(mesh.area_faces)
    for k in range(3):
        np.add.at(va, F[:, k], fa / 3.0)
    chk = float(va[ok].sum())
    t = _clusters(mesh, tight, c["max"], "tight", min_area)
    w = _clusters(mesh, wob, dev, "wobble", min_area)
    score = {"checkedArea": round(chk, 0),
             "tightArea": round(float(va[tight].sum()), 1),
             "wobbleArea": round(float(va[wob].sum()), 1),
             "wobbleRMS": float(np.sqrt((va[ok] * dev[ok] ** 2).sum() / max(chk, 1e-9))),
             "tightClusters": len(t), "wobbleClusters": len(w)}
    return {"tight": t, "wobble": w, "score": score,
            "curvature": {"mean": c["mean"], "max": c["max"], "deviation": dev, "checked": ok}}


def summary(report, top=8):
    """A fairness report without per-vertex arrays: for JSON."""
    def strip(cl):
        return [{k: v for k, v in x.items() if k != "vertices"} for x in cl[:top]]
    return {"score": report["score"], "tight": strip(report["tight"]), "wobble": strip(report["wobble"])}


# ---- pictures ---------------------------------------------------------------

def _pixel_interp(mesh, r, X, *, packed=False):
    """Per-pixel value of a per-vertex quantity X, interpolated across each
    triangle for a raster.render result r. Packed values follow mask order."""
    cam = r["camera"]
    owner = r["owner"]
    vals = _pixel_values(cam.project(mesh.vertices), np.asarray(mesh.faces), owner, X, cam.perspective)
    if packed:
        return vals
    m = owner >= 0
    out = np.full(m.shape + vals.shape[1:], np.nan)
    out[m] = vals
    return out


@lru_cache(maxsize=1)
def _pixel_kernel():
    # Keep numba off the import path for non-rendering quality checks.
    from .raster import _sample_xy_jit, njit

    @njit(cache=True)
    def interpolate(S, F, owner, X, perspective, clamp, offsets, first_row, sensor, uv_map, face_map):
        """Interpolate only visible samples. Avoid a pixels × corners ×
        components array for a large inspection image."""
        out = np.empty((np.count_nonzero(owner >= 0), X.shape[1]))
        k = 0
        for j in range(owner.shape[0]):
            for i in range(owner.shape[1]):
                t = owner[j, i]
                if t < 0:
                    continue
                if face_map is None:
                    a, b, c = F[t]
                else:
                    ends, shifts, starts = face_map
                    patch = np.searchsorted(ends, t, side="right")
                    a, b, c = F[t - shifts[patch]]
                    base = starts[patch]
                    a, b, c = a + base, b + base, c + base
                # Same determinant as raster._raster, which has already
                # rejected degenerate triangles.
                x, y, z = S[c]
                ax, ay = S[a, 0] - x, S[a, 1] - y
                bx, by = S[b, 0] - x, S[b, 1] - y
                if sensor is None:
                    sx, sy = _sample_xy_jit(i, j + first_row, offsets)
                else:
                    rows, cols = sensor
                    sx, sy = _sample_xy_jit(cols[k], rows[k], offsets)
                px, py = sx - x, sy - y
                det = ax * by - bx * ay
                wa = (px * by - py * bx) / det
                wb = (ax * py - ay * px) / det
                wc = 1. - wa - wb
                wa, wb, wc = max(wa, 0.), max(wb, 0.), max(wc, 0.)
                if perspective:
                    # Recover weights in the surface plane from screen space.
                    wa, wb, wc = wa / S[a, 2], wb / S[b, 2], wc / z
                scale = wa + wb + wc
                wa, wb, wc = wa / scale, wb / scale, wc / scale
                if uv_map is not None:
                    # All three corners belong to one patch, even on a
                    # boundary fan. Only their parameter indices move.
                    ends, shifts = uv_map
                    if face_map is None:
                        patch = np.searchsorted(ends, a, side="right")
                    shift = shifts[patch]
                    a, b, c = a - shift, b - shift, c - shift
                for d in range(X.shape[1]):
                    va, vb, vc = X[a, d], X[b, d], X[c, d]
                    value = wa * va + wb * vb + wc * vc
                    if clamp:
                        # Rounding a one-sided parameter back onto the
                        # knot would pick the normal on the other side.
                        value = min(max(va, vb, vc), max(min(va, vb, vc), value))
                    out[k, d] = value
                k += 1
        return out

    return interpolate


def _pixel_values(S, F, owner, X, perspective, *, clamp=False, offsets=None, first_row=0, sensor=None,
                  uv_map=None, face_map=None):
    X = np.asarray(X, float)
    if X.ndim not in (1, 2) or (len(X) if uv_map is None else uv_map[0][-1]) != len(S):
        raise ValueError("expected one value per vertex")
    values = X if X.ndim == 2 else X[:, None]
    vals = _pixel_kernel()(S, F, owner, values, perspective, clamp, offsets, first_row, sensor, uv_map, face_map)
    return vals if X.ndim == 2 else vals[:, 0]


def zebra_surface(surface, camera, stripes=14, axis=None, n=(161, 161), background=(255, 255, 255),
                  *, spline_normals=False, phase=0., ray_steps=0, boundary_factor=1, supersample=1,
                  sample_pattern="grid", edge_supersample=None):
    """Zebra image of a regular, untrimmed `surfacing.Surface`. Interpolate
    analytic unit normals on an n=(nu, nv) parameter grid, with no normal
    smoothing. This keeps the edge of a curved panel from looking flat
    where facet normals would have neighbours on only one side. Checked
    against a quadratic panel in tests/test_surfacing.py. With
    spline_normals=True, evaluate normals at visible UVs instead.
    Positive ray_steps also refine those UVs toward the pixel rays as
    in zebra_surfaces. Set boundary_factor to subdivide the perimeter
    for visibility. The optional phase shifts the pattern in radians.
    supersample sets the number of samples per pixel along each axis.
    See zebra_surfaces for rotated and Hammersley patterns and
    edge_supersample for denser silhouette sampling."""
    return zebra_surfaces([surface], camera, stripes, axis, n, background,
                          spline_normals=spline_normals, phase=phase, ray_steps=ray_steps,
                          boundary_factor=boundary_factor, supersample=supersample,
                          sample_pattern=sample_pattern, edge_supersample=edge_supersample)


def _zebra_knots(surface, axis):
    knots, degree, periodic = surface._axis(axis)
    k, mult = np.unique(knots[(knots >= 0) & (knots <= 1)], return_counts=True)
    crease = k[(mult == degree) & (k > 0) & (k < 1)]
    return k, crease, periodic and degree == 1


def _zebra_axis(surface, axis, count):
    """Position and derivative parameters. Duplicate C0 knot lines so
    triangles on the two sides use different limiting normals."""
    t = np.linspace(0, 1, count)
    k, crease, seam = _zebra_knots(surface, axis)
    # A nonuniform span can fit entirely between two grid samples.
    lo, hi = k[:-1], k[1:]
    missed = np.searchsorted(t, lo, "right") == np.searchsorted(t, hi)
    if missed.any() or crease.size:
        t = np.unique(np.r_[t, crease, lo[missed], hi[missed], (lo[missed] + hi[missed]) / 2])
    if crease.size:
        t = np.insert(t, np.searchsorted(t, crease), crease)
    d = t.copy()
    left = np.searchsorted(t, crease)
    d[left] = np.nextafter(crease, 0.)
    if seam:
        d[-1] = np.nextafter(1., 0.)
    return t, d


def _zebra_mesh(surface, n, factor, layouts):
    """Position and derivative grids, with patch-local triangle indices."""
    u, a = _zebra_axis(surface, "u", n[0])
    v, b = _zebra_axis(surface, "v", n[1])
    grids = [(u, v, a, b)]
    if factor > 1:
        from .surfaceedit import _span_grid

        def insert(t, d):
            # Original vertices already include both sides of a crease.
            # Keep inserted derivative sites on their side after rounding.
            x = _span_grid(t, factor)[:-1].reshape(-1, factor)[:, 1:]
            return x.ravel(), np.minimum(x, d[1:, None]).ravel()

        x, dx = insert(u, a)
        y, dy = insert(v, b)
        grids.extend([(x, v[[0, -1]], dx, b[[0, -1]]),
                      (u[[0, -1]], y, a[[0, -1]], dy)])

    # Knots and creases can change the grid dimensions. Only the final
    # dimensions and perimeter subdivision affect the triangle layout.
    key = len(u), len(v), factor
    if key not in layouts:
        layouts[key] = _zebra_faces(*key)
    return grids, layouts[key]


def _zebra_faces(nu, nv, factor):
    index = np.arange(nu*nv).reshape(nu, nv)
    faces = []
    if factor > 1:
        # Each boundary interval adds factor - 1 vertices per side.
        start = index.size
        along_u = np.arange(start, start + 2*(nu-1)*(factor-1)).reshape(-1, 2)
        start += along_u.size
        along_v = np.arange(start, start + 2*(nv-1)*(factor-1)).reshape(2, -1).T

        # Join each subdivided edge to the opposite interior vertex.
        # At a corner the adjacent fans meet on the diagonal from the
        # corner to the first interior vertex. Even at n=2, _zebra_axis
        # supplies interior samples for otherwise unsampled spans.
        # Rotate the grid for the far side. Transposing it for v
        # reverses winding, so reverse those triangles too.
        for grid, extra, reverse in ((index, along_u, False), (index.T, along_v, True)):
            for side, mids in ((grid, extra[:, 0]), (grid[::-1, ::-1], extra[::-1, 1])):
                outer, inner = side[:, 0], side[:, 1]
                path = np.column_stack((outer[:-1], mids.reshape(-1, factor-1), outer[1:]))
                apex = inner[1:].copy()
                apex[-1] = inner[-2]
                fan = np.column_stack((path[:, :-1].ravel(), path[:, 1:].ravel(), np.repeat(apex, factor)))
                # Non-corner cells also need the triangle along the inner edge.
                fill = np.column_stack((outer[1:-2], inner[2:-1], inner[1:-2]))
                faces.extend((fan[:, ::-1], fill[:, ::-1]) if reverse else (fan, fill))
        index = index[1:-1, 1:-1]

    i = index[:-1, :-1].reshape(-1, 1)
    faces.extend([i + [0, nv, nv + 1], i + [0, nv + 1, 1]])
    return faces


def _zebra_index_dtype(count):
    # The last index is count - 1. Keep -1 for uncovered samples.
    return np.int32 if count <= 1 + np.iinfo(np.int32).max else np.int64


def _zebra_owners(shape, faces, face_map=None):
    # A shared triangle table may cover many instances of each layout.
    # The rasterizer writes global triangle IDs, even in sparse tiles.
    count = len(faces) if face_map is None else face_map[0][-1]
    return np.full(shape, -1, _zebra_index_dtype(count))


def _zebra_indices(blocks, vertex_count):
    """Offset each local layout directly into the shared raster index array."""
    dtype = _zebra_index_dtype(vertex_count)
    faces = np.empty((sum(len(block) for _, block in blocks), 3), dtype=dtype)
    start = 0
    for offset, block in blocks:
        stop = start + len(block)
        np.add(block, offset, out=faces[start:stop])
        start = stop
    return faces


def _zebra_topology(meshes, vertex_count):
    """Keep one triangle table per layout when patches share a grid shape."""
    # _zebra_mesh shares the same layout object even for different knot
    # locations. The parameter grids are packed independently below.
    if len({id(layout) for _, layout in meshes}) == len(meshes):
        blocks = [(offset, block) for offset, layout in meshes for block in layout]
        return _zebra_indices(blocks, vertex_count), None

    first = {}
    blocks = []
    ends, shifts, starts = [], [], []
    size = total = 0
    for offset, layout in meshes:
        key = id(layout)
        count = sum(map(len, layout))
        if key not in first:
            first[key] = size
            blocks.extend((0, block) for block in layout)
            size += count
        # A global triangle t uses row t - shift and vertices relative
        # to offset. Patch ends stay in global triangle order.
        shifts.append(total - first[key])
        starts.append(offset)
        total += count
        ends.append(total)
    return _zebra_indices(blocks, vertex_count), (np.asarray(ends), np.asarray(shifts), np.asarray(starts))


def _zebra_parameters(patches):
    """Expand distinct derivative grids and map global vertices to their UV rows."""
    starts = {}
    unique = []
    ends, shifts = [], []
    size = total = 0
    for grids in patches:
        # Equal dimensions need not mean equal knots. Include the exact
        # one-sided sites at creases, periodic seams and subdivided rims.
        key = tuple((a.tobytes(), b.tobytes()) for a, b in grids)
        count = sum(len(a)*len(b) for a, b in grids)
        if key not in starts:
            starts[key] = size
            unique.extend(grids)
            size += count
        # One constant shift covers the interior and both perimeter grids.
        shifts.append(total - starts[key])
        total += count
        ends.append(total)

    uv = np.empty((size, 2))
    start = 0
    for a, b in unique:
        stop = start + len(a)*len(b)
        grid = uv[start:stop].reshape(len(a), len(b), 2)
        grid[:, :, 0] = a[:, None]
        grid[:, :, 1] = b
        start = stop
    mapping = None if size == total else (np.asarray(ends), np.asarray(shifts))
    return uv, mapping


def _normal_poles(surface):
    # Only tangent directions matter. Remove the origin before weighting
    # so its rounding error cannot look like a ripple. A common binary
    # scale keeps the cross product and its squared length in range.
    poles = surface.poles - surface.poles[0, 0]
    _, exponent = np.frexp(np.max(np.abs(poles)))
    np.ldexp(poles, -exponent, out=poles)
    return poles


def _normal_lengths(n, *, out=None):
    lengths = np.sqrt(np.einsum("ij,ij->i", n, n), out=out)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("undefined surface normal on the zebra grid")
    return lengths


def _zebra_normals(a, b):
    n = np.cross(a, b).reshape(-1, 3)
    n /= _normal_lengths(n)[:, None]
    return n


@lru_cache(maxsize=1)
def _spline_normal_kernel():
    """Local polynomial tangents for paired UVs. Checked against the full
    spline derivatives at repeated knots, on periodic seams and inside spans."""
    from .raster import njit

    @njit(cache=True)
    def basis(t, knots, p, b, d):
        # Right limit except at the end of the last span. Every denominator
        # contains this nonempty span, even at a full-multiplicity crease.
        span = np.searchsorted(knots, t, side="right") - 1
        span = min(max(span, p), len(knots) - p - 2)
        b[0] = 1.
        for k in range(1, p + 1):
            carry = 0.
            for j in range(k):
                lo, hi = knots[span + 1 - k + j], knots[span + 1 + j]
                part = b[j] / (hi - lo)
                if k == p:
                    # Degree p-1 basis times p / span width. Apply these
                    # coefficients to adjacent pole differences below.
                    d[j] = p * part
                b[j] = carry + (hi - t) * part
                carry = (t - lo) * part
            b[k] = carry
        return span - p

    @njit(cache=True)
    def tangent(bu, bv, net, i, j):
        x = y = z = 0.
        for a in range(len(bu)):
            for b in range(len(bv)):
                w = bu[a] * bv[b]
                x += w * net[i+a, j+b, 0]
                y += w * net[i+a, j+b, 1]
                z += w * net[i+a, j+b, 2]
        return x, y, z

    @njit(cache=True)
    def evaluate(params, live, out, tu, tv, p, q, up, vp, du, dv):
        bu, bv = np.empty(p + 1), np.empty(q + 1)
        dbu, dbv = np.empty(p), np.empty(q)
        for k in live:
            u, v = params[k]
            i = basis(u % 1. if up else u, tu, p, bu, dbu)
            j = basis(v % 1. if vp else v, tv, q, bv, dbv)
            a, b, c = tangent(dbu, bv, du, i, j)
            d, e, f = tangent(bu, dbv, dv, i, j)
            x, y, z = b*f - c*e, c*d - a*f, a*e - b*d
            length = np.sqrt(x*x + y*y + z*z)
            if not np.isfinite(length) or length == 0.:
                raise ValueError("undefined surface normal on the zebra grid")
            out[k, 0], out[k, 1], out[k, 2] = x / length, y / length, z / length

    # raster.njit can return an ordinary function when compilation is
    # unavailable or disabled. Use the vectorized evaluator in that case.
    return evaluate if hasattr(evaluate, "py_func") else None


def _sensor_coords(camera, i, j, offsets):
    from .raster import _sample_xy

    sx, sy = _sample_xy(i, j, offsets)
    scale = camera.focal if camera.perspective else camera.width / camera.ortho
    return (sx - camera.width / 2) / scale, (camera.height / 2 - sy) / scale


def _ray_normals(ev, uv, pixels, camera, limits, steps, offsets=None):
    """Newton correction on the visible sheet. ev evaluates relative to the eye."""
    j, i = np.divmod(pixels, camera.width)
    x, y = _sensor_coords(camera, i, j, offsets)

    # A pinhole ray satisfies X - x*Z = Y - y*Z = 0 in camera space.
    # Differentiate these linear constraints along the patch tangents.
    def project(a):
        u, v = a @ camera.right, a @ camera.up
        if camera.perspective:
            depth = a @ camera.forward
            return u - x*depth, v - y*depth
        return u, v

    # Stay on the original side of each crease, even if a trial lands
    # exactly on a knot. Smooth knot lines can be crossed freely.
    lo, hi = np.empty_like(uv), np.empty_like(uv)
    for k, (crease, seam) in enumerate(limits):
        end = np.nextafter(1., 0.) if seam else 1.
        if not len(crease):
            lo[:, k], hi[:, k] = 0., end
            continue
        side = np.searchsorted(crease, uv[:, k], side="right")
        lo[:, k] = np.r_[0., crease][side]
        hi[:, k] = np.r_[np.nextafter(crease, 0.), end][side]

    subset = None
    for step in range(steps + 1):
        if subset is None:
            d = ev.derivs(uv, order=1)
            p, a, b = d[0, 0], d[1, 0], d[0, 1]
        else:
            # The live set can shrink below the dense evaluator's cutoff.
            # Keep both the original spline arithmetic and the full row
            # layout for camera dot products, which can round differently
            # on a shorter batch. Frozen rows cannot re-enter the solve.
            d = ev._local_derivs(*uv[subset].T, order=1)
            p[subset], a[subset], b[subset] = d[0, 0], d[1, 0], d[0, 1]
        depth = p @ camera.forward
        r, s = project(p)
        if not camera.perspective:
            r, s = r - x, s - y
        xu, yu = project(a)
        xv, yv = project(b)
        det = xu*yv - xv*yu
        error = np.hypot(r, s)
        if camera.perspective:
            error /= np.where(depth > 0., depth, np.inf)
        # Freeze each ray independently at its last improvement. A
        # projected fold can make the next step singular or reverse it.
        if step == 0:
            da, db = a, b
            facing = np.sign(det)
            live = (depth > 0.) & (det != 0.)
        else:
            live &= (depth > 0.) & (np.sign(det) == facing) & (error < best)
            if live.all():
                da, db = a, b
            else:
                # Keep the last accepted tangents separate from the
                # trial buffers before reusing them on the next step.
                np.copyto(da, a, where=live[:, None])
                np.copyto(db, b, where=live[:, None])
                if step < steps and ev._local_pairs(len(uv), 1):
                    subset = np.flatnonzero(live)
        if step == steps or not live.any():
            break
        best = error
        delta = np.column_stack((r*yv - s*xv, s*xu - r*yu))
        delta[~live] = 0.
        np.divide(delta, det[:, None], out=delta, where=live[:, None])
        uv = np.clip(uv - delta, lo, hi)
    return _zebra_normals(da, db)


def _zebra_evaluators(camera, ray_steps):
    """Prepare each visible spline in the original eye frame, within one view."""
    from .classa import _BSplineFace
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    cache = {}
    remaining = _BASIS_CACHE_MAX_ENTRY

    def prepare(surface):
        nonlocal remaining
        # The projection holds every surface alive across both passes.
        # Supersampling changes the sensor scale but never the eye.
        key = id(surface)
        if key in cache:
            return cache[key]
        ev = _BSplineFace.from_surface(surface)
        limits = ()
        if ray_steps:
            ev.origin -= camera.position
            limits = tuple(_zebra_knots(surface, axis)[1:] for axis in ("u", "v"))
        block = max(1, _BASIS_CACHE_MAX_ENTRY // max(ev.A[0].nbytes, ev.A[:, 0].nbytes))
        # Count the translated net, both identity bases and any crease
        # arrays. A single large face can exceed the entire budget.
        size = ev.A.nbytes + ev.origin.nbytes + ev._Bu.c.nbytes + ev._Bv.c.nbytes
        size += sum(crease.nbytes for crease, _ in limits)
        entry = ev, limits, block
        if size <= remaining:
            cache[key] = entry
            remaining -= size
        return entry

    return prepare


def _visible_normals(patches, visible, params, *, camera=None, pixels=None, ray_steps=0, offsets=None,
                     prepare=None):
    """Evaluate only the front patch at each visible sample, grouped by patch."""
    if prepare is None:
        prepare = _zebra_evaluators(camera, ray_steps)
    kernel = None if ray_steps else _spline_normal_kernel()
    ends = np.cumsum([count for _, count in patches])
    ids = np.searchsorted(ends, visible, side="right")
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(ids, minlength=len(patches)))]
    normals = np.empty((len(params), 3))
    for (surface, _), start, end in zip(patches, starts, starts[1:]):
        if start == end:
            continue
        if kernel is not None and surface.weights is None:
            # Take adjacent pole differences before blending so a large
            # world offset cannot drown out a small slope.
            poles, _ = surface._expanded_net()
            kernel(params, order[start:end], normals, surface.uknots, surface.vknots,
                   surface.udeg, surface.vdeg, surface.uperiodic, surface.vperiodic,
                   np.diff(poles, axis=0), np.diff(poles, axis=1))
            continue
        # Keep the homogeneous quotient rule for rational patches and bound
        # the largest basis contraction for high-resolution views.
        ev, limits, block = prepare(surface)
        for offset in range(start, end, block):
            live = order[offset:min(offset + block, end)]
            if ray_steps:
                normals[live] = _ray_normals(ev, params[live], pixels[live], camera, limits, ray_steps, offsets)
                continue
            d = ev.derivs(params[live], order=1)
            normals[live] = _zebra_normals(d[1, 0], d[0, 1])
    return normals


def zebra_surfaces(surfaces, camera, stripes=14, axis=None, n=(161, 161), background=(255, 255, 255),
                   *, spline_normals=False, phase=0., ray_steps=0, boundary_factor=1, supersample=1,
                   sample_pattern="grid", edge_supersample=None):
    """Reflect strip lights on a flat iterable of untrimmed Surface patches.
    A shared depth buffer selects the visible patch at each pixel. Each
    side of a seam keeps its analytic normals, including at sharp folds.
    Aligned edges with matching knot vectors use the same tessellation.
    Each patch starts at n=(nu, nv) samples with extra probes in missed
    knot spans. boundary_factor subdivides each outer grid interval
    into that many chords, improving coverage at curved patch edges
    without refining the interior grid. It cannot resolve silhouettes
    due to interior folds. With spline_normals=True, interpolate UVs with
    perspective correction and evaluate tangents at visible samples. The
    tessellation still determines coverage and depth. Positive ray_steps
    enable spline normals and take up to that many Newton steps toward
    the pixel centre on the selected patch. Keep only closer projections
    with the original facing and crease side. A coarse grid can still
    miss an occlusion or silhouette. Checked on overlapping panels,
    sharp knots and a cubic with a hidden interior slope.
    The optional phase shifts the pattern in radians. supersample=k
    averages k × k independently shaded samples per pixel, including
    background at silhouettes. This multiplies the ray count by k².
    The default sample_pattern="grid" uses subpixel centres. "rotated"
    spreads the same rays over k² distinct rows and columns for finer
    coverage of nearly horizontal and vertical edges. "hammersley"
    uses bit-reversed shifts on those rows and columns to reduce
    aliasing of narrow bands. It requires powers of two for both k
    and any edge_supersample. All patterns coincide at k=1. The two
    shifted patterns also coincide at k=2.

    Set edge_supersample to an integer larger than k to replace pixels
    touching a surface/background transition with a denser square of
    samples. Detection includes diagonal neighbours on the original
    sample grid. This misses features invisible on that grid
    and does not refine internal seams between opaque surfaces."""
    rays, render = _zebra_view(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                               supersample, sample_pattern, edge_supersample, background)
    angles = _stripe_angles(rays, _stripe_axes(camera, axis))
    return render(_stripe_still(angles, stripes, phase))


def zebra_scan(surface, width, height, angles, stripes=14, *, phase=0., supersample=1,
               sample_pattern="grid", crop=None, interpolate_rays=False, camera=None):
    """Zebra images of one untrimmed scan at fixed UV coordinates.

    Return one grayscale uint8 image per strip angle in degrees from
    camera right toward up. The default looks down on an XY height
    scan. Pass an orthographic camera to tilt the reflections while
    keeping pixels fixed on the surface, without foreshortening.
    The scan spans the image, with u to the right and v up. Use analytic
    spline normals with no tessellation or visibility test. A singular
    sample has no reflection and raises ValueError. Shift the stripes
    by phase radians, or use zebra_scan_sweep to slide them one period.

    Set crop=(left, top, right, bottom) to evaluate only a rectangle
    on the width × height pixel grid. Use integer pixel edges from
    the top left, excluding right and bottom. Only sampled normals
    inside the rectangle are checked.

    The default samples pixel centres. Set supersample=k to average k²
    shaded bytes per pixel, rounding half up. As in zebra_surfaces, use
    sample_pattern="rotated" or "hammersley" to spread these samples
    over k² distinct rows and columns. For narrow bands, try
    "hammersley" at k=4 or 8. This layout requires a power of two.
    For a smooth preview with k > 2, interpolate_rays=True shades the
    same subpixel positions with directions interpolated from four
    spline evaluations per pixel. This can miss small features and
    singularities. Use the default for exact normals. Patches with
    potential creases and pixels with steep corner slopes use direct
    sampling even in preview mode.
    Checked on a bilinear mirror and six reopened Carrera windows.
    For long sequences consumed one image at a time, use zebra_scan_frames.
    For repeated changes of density or phase at one angle, use ZebraScan.
    For multiple viewing directions, use zebra_scan_views for a batch
    or ZebraGrid to keep the normals for later views.
    """
    phase = _stripe_phase(phase)
    lights, blocks, shape, area = _scan_setup(surface, width, height, angles, stripes,
                                              supersample, sample_pattern, crop, interpolate_rays, camera)
    return _scan_images(lights, blocks, shape, area, stripes, phase)


def _scan_light_groups(lights):
    if len(lights) == 1:  # Streaming frames shade one light at a time.
        return ((0,),)
    # _scan_lights uses either +Z or -Z for the side axis. Group by
    # orientation so even interleaved lights need just one live projection.
    groups = {}
    for i, (_, side) in enumerate(lights):
        groups.setdefault(side[2], []).append(i)
    return groups.values()


def _scan_images(lights, blocks, shape, area, stripes, phase, *, bases=None):
    """Share a strip across all lights and views, resolving it before moving on."""
    lights = list(lights)
    groups = _scan_light_groups(lights)
    # A single view supplies reflected rays directly. A camera batch
    # supplies normals to reflect once per camera and sample offset.
    cameras = (None,) if bases is None else bases
    samples = shape[0] * shape[1] * area * len(cameras) * len(lights)
    kernel = _scan_kernel_for_batch(samples)
    targets = images = None
    offset = 0
    for cols, vectors in blocks:
        if targets is None:
            size = _scan_sum_shape(shape, area, cols.stop)
            if size != shape:
                images = [[np.empty(shape, np.uint8) for _ in lights] for _ in cameras]
            targets = [[_scan_buffer(size, area) for _ in lights] for _ in cameras]
        region = cols if images is None else slice(0, cols.stop - cols.start)
        for basis, buffers in zip(cameras, targets):
            rays = vectors if basis is None else _scan_reflect(vectors, basis)
            for indices in groups:
                # Keep the dot product for each sign to preserve signed
                # zeros at the atan2 cut. Resolve into the original order.
                side = lights[indices[0]][1]
                projected = rays @ side if len(indices) > 1 else None
                for i in indices:
                    _scan_strip(buffers[i], region, rays, lights[i], stripes, phase, projected, kernel)
                del projected
        del rays, vectors  # Release the strip before sampling the next one.
        if images is None:
            continue
        offset += 1
        if offset == area:
            for view, buffers in zip(images, targets):
                for image, buffer in zip(view, buffers):
                    _scan_resolve(image, cols, buffer[:, region], area)
            offset = 0

    if images is None:
        images = targets
        for view in images:
            for i, buffer in enumerate(view):
                view[i] = _scan_finish(buffer, area)
    return images[0] if bases is None else images


def zebra_scan_frames(surface, width, height, angles, stripes=14, *, phase=0., supersample=1,
                      sample_pattern="grid", crop=None, interpolate_rays=False, camera=None):
    """Iterate over independent zebra_scan images as the light rotates.

    Camera, phase, sampling, crop and ray interpolation match zebra_scan.
    Cache the reflected rays in the requested rectangle once
    (three float64 values per sample, supersample² samples per pixel)
    and shade one complete image on demand. For a few angles zebra_scan
    uses less memory by keeping only a strip of rays at a time.
    """
    phase = _stripe_phase(phase)
    lights, blocks, shape, area = _scan_setup(surface, width, height, angles, stripes,
                                              supersample, sample_pattern, crop, interpolate_rays, camera)
    # Keep the same strip boundaries as zebra_scan, including the tail,
    # so both paths use the same dot products at every pixel.
    strips = list(blocks)

    return (_scan_images([light], strips, shape, area, stripes, phase)[0] for light in lights)


def zebra_scan_sweep(surface, width, height, angle, frames, stripes=14, *, supersample=1,
                     sample_pattern="grid", crop=None, interpolate_rays=False, camera=None,
                     compact=False):
    """Slide the stripes one period at a fixed scan angle in degrees.

    Yield independent grayscale zebra_scan images at phases 2πi/frames,
    starting at zero and omitting the duplicate endpoint. Project each
    subpixel once. Repeated frames can cache a uint16 index per sample.
    Set compact=True to trade extra lookup work for a smaller cache.
    On large scans, eligible strips retain exact phases only for samples
    near a grayscale threshold at one or more requested offsets.
    Long sweeps can compile the same lookup as RGB views and a separate
    compact phase gather on first use. Short sweeps reuse warm kernels.
    Camera, crop and ray interpolation match zebra_scan. Interpolation
    reduces spline evaluations without changing the sampling grid.
    """
    _check_sweep_frames(frames)
    lights, blocks, shape, area = _scan_setup(surface, width, height, [angle], stripes,
                                              supersample, sample_pattern, crop, interpolate_rays, camera)
    return _scan_sweep(blocks, next(lights), shape, area, frames, stripes, compact)


def _scan_sweep(blocks, light, shape, area, frames, stripes, compact):
    if not isinstance(compact, (bool, np.bool_)):
        raise ValueError("compact must be a boolean")
    # Release each strip of rays after projection. Keep unrounded phases
    # for exact shading near byte transitions, before subpixel averaging.
    phases = ((cols, stripes * _stripe_angles(rays, light)) for cols, rays in blocks)
    indexed = _scan_patterns(phases, index=frames > 1, frames=frames if compact else None)
    return _scan_period(indexed, shape, area, frames)


def _scan_basis(camera):
    if camera.perspective:
        raise ValueError("a zebra grid requires an orthographic camera")
    return np.stack((camera.right, camera.up, -camera.forward))


def _scan_reflect(normals, basis):
    # Work in camera coordinates so the strip axes and atan2 cut match
    # a top scan of the rigidly rotated surface.
    # Keep the matrix product for a one-pixel crop too, as in _scan_geometry.
    if normals.shape[1] == 1:
        rays = (basis @ normals.repeat(2, axis=1))[:, :1]
    else:
        rays = basis @ normals
    rays *= -2. * rays[2]
    np.subtract(0., rays[:2], out=rays[:2])
    np.subtract(-1., rays[2], out=rays[2])
    return rays.T


def zebra_scan_views(surface, width, height, cameras, angles, stripes=14, *, phase=0.,
                     supersample=1, sample_pattern="grid", crop=None):
    """Render a batch of orthographic views at fixed UVs, one strip at a time.

    Return one list of grayscale images per camera, in input order.
    Each list matches ZebraGrid.images with the same strip angles in
    degrees from camera right toward up. As in ZebraGrid there is no
    foreshortening or visibility test. Crop and sampling match zebra_scan.

    Evaluate each normal once and share it across cameras. Use this for
    a few known views of a large scan. Use ZebraGrid to keep the normals
    when exploring more views interactively.
    """
    bases = [_scan_basis(camera) for camera in cameras]
    if not bases:
        raise ValueError("expected at least one camera")
    phase = _stripe_phase(phase)
    lights = _scan_lights(angles, stripes)
    blocks, shape, area = _scan_geometry(surface, width, height, supersample, sample_pattern, crop,
                                         _scan_normals, reuse_tangents=True)
    return _scan_images(lights, blocks, shape, area, stripes, phase, bases=bases)


class ZebraGrid:
    """Keep analytic normals at fixed UV samples while changing the view.

    Use the sampling and crop options of zebra_scan. Store three float64
    components per subpixel. Rebuild after changing the surface or grid.
    Images show the same UV rectangle in every view, with u right and v
    up. There is no visibility test or foreshortening. For a projected
    view of overlapping patches, use zebra_surfaces. For a fixed batch
    of views without retaining the normals, use zebra_scan_views.
    Once a view and strip angle are chosen, use ZebraScan.from_grid
    to vary stripe density and phase without projecting the normals again.
    """

    def __init__(self, surface, width, height, *, supersample=1, sample_pattern="grid", crop=None):
        blocks, self._shape, self._area = _scan_geometry(
            surface, width, height, supersample, sample_pattern, crop, _scan_normals, reuse_tangents=True)
        self._normals = list(blocks)

    def images(self, angles, stripes=14, *, camera=None, phase=0.):
        """Return grayscale scans for strip angles in degrees from camera right toward up.

        Only the orientation of the orthographic camera matters. The
        default is the top view of zebra_scan. Phase is in radians.
        """
        blocks = self._rays(camera)
        phase = _stripe_phase(phase)
        lights = _scan_lights(angles, stripes)
        return _scan_images(lights, blocks, self._shape, self._area, stripes, phase)

    def sweep(self, angle, frames, stripes=14, *, camera=None, compact=False):
        """Slide stripes one period as in zebra_scan_sweep, reusing this grid's normals.

        As in images, measure angle in degrees from camera right toward up.
        Project each sample once, then shade one independent frame at a time.
        compact=True reduces the sweep cache where possible, leaving the
        stored grid normals intact.
        """
        _check_sweep_frames(frames)
        light = next(_scan_lights([angle], stripes))
        return _scan_sweep(self._rays(camera), light, self._shape, self._area, frames, stripes, compact)

    def _rays(self, camera):
        from .raster import Camera

        if camera is None:
            camera = Camera(direction="top")
        basis = _scan_basis(camera)
        return ((cols, _scan_reflect(normals, basis)) for cols, normals in self._normals)


class ZebraScan:
    """Snapshot one view and strip angle in degrees at fixed UVs.

    Use the same geometry and sampling options as zebra_scan. Cache
    one float64 reflection angle per subpixel in the requested rectangle.
    A multi-frame sweep or a second still at one density caches a
    uint16 phase index per eligible subpixel. Stills and sweeps at
    that density share the index. Active sweeps keep their own
    references if the density changes.
    Rebuild if the surface, camera, light direction or sampling changes.
    """

    def __init__(self, surface, width, height, angle, *, supersample=1, sample_pattern="grid",
                 crop=None, interpolate_rays=False, camera=None):
        lights, blocks, shape, area = _scan_setup(
            surface, width, height, [angle], 1, supersample, sample_pattern, crop, interpolate_rays, camera)
        self._set_scan(blocks, next(lights), shape, area)

    @classmethod
    def from_grid(cls, grid, angle, *, camera=None):
        """Project an existing ZebraGrid once for repeated stills and sweeps.

        Use the grid's crop and subpixel samples. As in ZebraGrid.images,
        angle is in degrees from camera right toward up. The default is a
        top view. The snapshot stores its angles independently of the grid.
        """
        light = next(_scan_lights([angle], 1))
        scan = cls.__new__(cls)
        scan._set_scan(grid._rays(camera), light, grid._shape, grid._area)
        return scan

    def _set_scan(self, blocks, light, shape, area):
        self._shape, self._area = shape, area
        # Keep signed angles before scaling or wrapping. A fractional
        # stripe count can distinguish opposite sides of the atan2 cut.
        self._angles = [(cols, _stripe_angles(rays, light)) for cols, rays in blocks]
        self._last = None

    def _index(self, stripes, *, repeat):
        # Repeated frames justify indexing even on the first sweep.
        # Keep one density here. Each iterator holds its chosen strips
        # and its own scratch, so another request cannot change its frames.
        key = (type(stripes), stripes)
        last = self._last
        if last is not None and last[0] == key:
            if last[1] is not None:
                return last[1]
            repeat = True
        indexed = _scan_patterns(self._angles, stripes) if repeat else None
        self._last = key, indexed
        return indexed

    def image(self, stripes=14, *, phase=0.):
        """Return an independent grayscale image at a phase in radians."""
        phase = _stripe_phase(phase)
        _check_scan_stripes(stripes)
        indexed = self._index(stripes, repeat=False)
        if indexed is not None:
            return _scan_frame(indexed, self._shape, self._area, phase, _scan_scratch(indexed), stripes)

        samples = ((cols, _scan_shades(angles, stripes, phase)) for cols, angles in self._angles)
        return _scan_accumulate(samples, self._shape, self._area)

    def sweep(self, frames, stripes=14):
        """Slide the bands one period as in zebra_scan_sweep."""
        _check_sweep_frames(frames)
        _check_scan_stripes(stripes)
        indexed = self._index(stripes, repeat=frames > 1)
        if indexed is None:
            indexed = _scan_patterns(self._angles, index=False)
        return _scan_period(indexed, self._shape, self._area, frames, stripes)


@lru_cache(maxsize=1)
def _scan_guard(frames):
    # Every 'period' frames the phase advances by exactly 'width' bins
    # in real arithmetic. A 240-frame sweep has 16 copies of 15 offsets.
    _, _, crossings = _stripe_intervals()
    copies = gcd(int(frames), _STRIPE_BINS)
    period, width = int(frames) // copies, _STRIPE_BINS // copies
    # Bound both the phase sequence and the crossing work before
    # traversing a potentially unbounded lazy sweep.
    if int(frames) >= _STRIPE_BINS or period * len(crossings) >= _STRIPE_BINS:
        return None

    # Keep the actual floating offsets used by playback. Bound each
    # group by its extreme residuals so rounding cannot lose a guard.
    phases = np.fromiter(_stripe_period(float, frames), float, count=int(frames))
    residual = phases.reshape(copies, period)
    residual *= _PHASE_SCALE
    shifts = np.rint(residual[0]).astype(np.intp)
    residual -= shifts + np.arange(copies)[:, None] * width
    if np.any(np.abs(residual) >= .5):
        return None  # The rounded shifts might not repeat.
    smallest, largest = residual.min(axis=0), residual.max(axis=0)
    guard = np.zeros(width, bool)
    # Fit both arrays of crossing indices in one table's byte budget.
    block = max(1, _STRIPE_BINS // (2 * len(crossings) * np.dtype(np.intp).itemsize))
    for start in range(0, period, block):
        part = slice(start, start+block)
        low, high = _stripe_guard_bins(crossings, smallest[part, None], largest[part, None])
        if np.any(high - low > 1):
            return None  # Two endpoints would miss an interior bin.
        for bins in (low, high):
            guard[(bins - shifts[part, None]) % width] = True
    if guard.all():
        return None
    guard = np.tile(guard, copies)
    guard.flags.writeable = False
    return guard


@lru_cache(maxsize=1)
def _scan_ranks():
    # For each byte mask, count the set bits before each sample.
    # Column eight gives the total number stored for this group.
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")
    ranks = np.zeros((256, 9), np.uint8)
    np.cumsum(bits, axis=1, out=ranks[:, 1:])
    return ranks


def _scan_pack(source, bins, guard):
    keep = guard.take(bins, mode="clip")
    positions = np.flatnonzero(keep)
    # Store a mask and a starting offset per eight samples. Padding
    # bits in the last mask are zero, so only real samples contribute.
    masks = np.packbits(keep, bitorder="little")
    width = np.min_scalar_type(positions.size)
    dtype = np.dtype([("mask", np.uint8), ("start", width)])
    if masks.size * dtype.itemsize + positions.size * source.itemsize >= source.nbytes:
        return source
    index = np.empty(masks.size, dtype)
    index["mask"] = masks
    index["start"][0] = 0
    np.cumsum(_scan_ranks()[masks[:-1], 8], dtype=width, out=index["start"][1:])
    return index, source[positions]


def _scan_patterns(strips, stripes=None, *, index=True, frames=None):
    patterns = []
    guard = None
    size = samples = 0
    for cols, source in strips:
        bins = None
        if index and source.size >= _SCAN_MIN_SAMPLES:
            bins = _scan_bins(source if stripes is None else stripes * source)
        if bins is None:
            patterns.append((cols, source, None))
            continue
        size = max(size, bins.size)
        # Once the sweep qualifies for frame-specific tables, they
        # apply to every indexed strip, including earlier subpixels.
        if frames is not None and samples < _STRIPE_BINS <= samples + bins.size:
            guard = _scan_guard(frames)
            if guard is not None:
                for i, (part, values, ids) in enumerate(patterns):
                    if ids is not None:
                        patterns[i] = (part, _scan_pack(values, ids, guard), ids)
        if guard is not None:
            source = _scan_pack(source, bins, guard)
        samples += bins.size
        patterns.append((cols, source, bins))
    return patterns, size, samples


@lru_cache(maxsize=4)
def _scan_unpack_kernel(dtype):
    # A separate dispatcher per record type keeps a warm narrow index
    # from triggering compilation for a wider one on a short sweep.
    from .raster import njit

    @njit(cache=True)
    def gather(index, exact, uncertain, ranks, phase, values):
        for i, j in enumerate(uncertain):
            group = index[j >> 3]
            offset = group["start"] + ranks[group["mask"], j & 7]
            values[i] = exact[offset] + phase

    return gather if hasattr(gather, "py_func") else None


def _scan_unpackers(patterns, frames):
    # Count only the packed strips that can share each compilation.
    # On the Carrera windshield this saved about 0.16 ns per indexed
    # sample and compiled in 80–125 ms with the lookup already warm.
    counts = {}
    for _, source, bins in patterns:
        if isinstance(source, tuple):
            dtype = source[0].dtype
            counts[dtype] = counts.get(dtype, 0) + bins.size
    kernels = {}
    for dtype, count in counts.items():
        gather = _scan_unpack_kernel(dtype)
        if gather is not None and (gather.signatures or count * frames >= 800_000_000):
            kernels[dtype] = gather
    return kernels


def _scan_scratch(indexed, frames=0):
    # On the Carrera scans a cold lookup cost about 0.4 s and saved
    # 1–2 ns per indexed sample. Only a long sweep starts compilation.
    patterns, size, samples = indexed
    lookup = _sweep_kernels()[0] if size else None
    if lookup is None or (not lookup.signatures and samples * frames < 400_000_000):
        return None
    unpack = _scan_unpackers(patterns, frames) if frames else None
    return lookup, np.empty(size, np.uint8), np.empty(size, np.intp), unpack


def _scan_frame(indexed, shape, area, phase, scratch, stripes=None):
    # A standalone sweep owns scaled phases. A snapshot keeps angles
    # and only multiplies the samples that need exact shading.
    samples = _scan_frame_samples(indexed, phase, scratch, stripes)
    return _scan_accumulate(samples, shape, area)


def _scan_frame_samples(indexed, phase, scratch, stripes):
    patterns, _, samples = indexed
    # A normalized float16 phase can round to the float16 value of
    # 2π. Wrap in double precision to keep the still's actual offset.
    # On the Carrera scans a fresh table paid off by 64k indexed
    # samples, counting all strips and subpixel offsets together.
    if samples >= _STRIPE_BINS:
        _, table = _stripe_frame_table(float(phase), align=True)
    else:
        table = _stripe_window(float(phase)) if samples else None
    for cols, source, bins in patterns:
        if bins is None:
            gray = _scan_shades(source, stripes, phase)
        elif scratch is None:
            gray = _scan_lookup(source, bins, phase, stripes, table=table)
        else:
            lookup, values, indices, unpack = scratch
            gray = values[:bins.size]
            count = lookup(bins, table, gray, indices)
            gray = _scan_transitions(source, gray, indices[:count], phase, stripes, unpack)
        yield cols, gray
        del gray


def _scan_period(indexed, shape, area, frames, stripes=None):
    scratch = _scan_scratch(indexed, int(frames))
    shade = partial(_scan_frame, indexed, shape, area, scratch=scratch, stripes=stripes)
    return _stripe_period(shade, frames)


def _check_zebra_sampling(supersample, sample_pattern):
    if (isinstance(supersample, (bool, np.bool_)) or not isinstance(supersample, (int, np.integer))
            or supersample < 1):
        raise ValueError("supersample must be a positive integer")
    if not isinstance(sample_pattern, str) or sample_pattern not in ("grid", "rotated", "hammersley"):
        raise ValueError("sample_pattern must be 'grid', 'rotated' or 'hammersley'")
    k = int(supersample)
    if sample_pattern == "hammersley" and k & (k-1):
        raise ValueError("Hammersley sampling requires a power of two for supersample and edge_supersample")


def _zebra_strata(k, sample_pattern):
    """Fine horizontal shift index per subrow, also mirrored vertically per column."""
    if sample_pattern == "grid" or k == 1:
        return None
    if sample_pattern == "rotated":
        return range(k)
    # With k = 2**m, reverse the m bits of each cell index. In screen
    # order this pairs fine column x with reverse_2m(x) XOR (k-1), a
    # digitally shifted Hammersley set. Every dyadic rectangle of area
    # 1/k² contains one sample, including every k × k lattice cell.
    bits = k.bit_length() - 1
    return [int(f"{i:0{bits}b}"[::-1], 2) for i in range(k)]


def _stripe_sum_dtype(area):
    # One byte per sample, plus the half-up rounding offset.
    return np.min_scalar_type(np.iinfo(np.uint8).max * area + area // 2)


def _scan_sum_shape(shape, area, width):
    # The first strip is the widest. Keep a separate byte image only if
    # shrinking the accumulator saves more than a byte per pixel.
    if area > 1 and (shape[1] - width) * _stripe_sum_dtype(area).itemsize > shape[1]:
        return shape[0], width
    return shape


def _scan_write(image, columns):
    # A row reads one value from each column. At a 4 KiB stride all
    # those values compete for the same L1 cache set. With 64 sets
    # and eight ways on the Carrera test CPU, 8 columns fit at 4 KiB,
    # 16 at 2 KiB, 32 at 1 KiB. Below 512 bytes of common alignment
    # the extra slices cost more than they saved. Only views are split.
    stride = columns.strides[1]
    if stride % 512 == 0:
        block = 8 * (4096 // gcd(4096, stride))
        if block < columns.shape[1]:
            for start in range(0, columns.shape[1], block):
                image[:, start:start+block] = columns[:, start:start+block]
            return
    image[:] = columns


def _scan_resolve(image, cols, sums, area):
    sums //= area
    _scan_write(image[:, cols], sums)
    sums.fill(area // 2)


def _scan_accumulate(samples, shape, area):
    # Cached strips retain the geometry order, with all subpixel offsets
    # for one column range together. Consume each gray strip before the
    # next lookup reuses its scratch buffer.
    buffer = image = None
    offset = 0
    for cols, gray in samples:
        if buffer is None:
            size = _scan_sum_shape(shape, area, cols.stop)
            buffer = _scan_buffer(size, area)
            if size != shape:
                image = np.empty(shape, np.uint8)
        region = cols if image is None else slice(0, cols.stop - cols.start)
        _scan_samples(buffer, region, gray)
        del gray  # Release the previous strip before shading the next one.
        if image is not None:
            offset += 1
            if offset == area:
                _scan_resolve(image, cols, buffer[:, region], area)
                offset = 0
    return _scan_finish(buffer, area) if image is None else image


def _scan_buffer(shape, area):
    if area == 1:
        return np.empty(shape, np.uint8)
    # Tangent grids produce columns from bottom to top. Match that
    # traversal so each subpixel strip adds into contiguous storage.
    return np.full(shape, area // 2, dtype=_stripe_sum_dtype(area), order="F")[::-1]


def _scan_finish(image, area):
    if area == 1:
        return image
    image //= area
    # Restore row-major order once, as we narrow the finished sums.
    result = np.empty(image.shape, np.uint8)
    _scan_write(result, image)
    return result


def _scan_bounds(width, height, crop):
    def integer(n):
        return isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_))

    if any(not integer(n) or n < 1 for n in (width, height)):
        raise ValueError("expected positive integer scan dimensions")
    if crop is None:
        return 0, 0, int(width), int(height)
    try:
        left, top, right, bottom = crop
    except (TypeError, ValueError):
        raise ValueError("expected crop=(left, top, right, bottom)") from None
    if not all(integer(n) for n in (left, top, right, bottom)):
        raise ValueError("expected integer crop edges")
    left, top, right, bottom = map(int, (left, top, right, bottom))
    if not (0 <= left < right <= int(width) and 0 <= top < bottom <= int(height)):
        raise ValueError("expected a nonempty crop inside the scan")
    return left, top, right, bottom


def _check_scan_stripes(stripes):
    if not isinstance(stripes, Real) or not np.isfinite(stripes) or stripes <= 0:
        raise ValueError("expected a positive stripe count")


def _scan_setup(surface, width, height, angles, stripes, supersample, sample_pattern, crop,
                interpolate_rays=False, camera=None):
    if not isinstance(interpolate_rays, (bool, np.bool_)):
        raise ValueError("interpolate_rays must be a boolean")
    lights = _scan_lights(angles, stripes)
    if camera is None:
        evaluate = _scan_rays
    else:
        basis = _scan_basis(camera)

        def evaluate(a, b, *, overwrite=False, kernel=None):
            return _scan_reflect(_scan_normals(a, b, overwrite=overwrite, kernel=kernel), basis)

    blocks, shape, area = _scan_geometry(surface, width, height, supersample, sample_pattern, crop,
                                         evaluate, interpolate_rays, reuse_tangents=True)
    return lights, blocks, shape, area


_STRIPE_PARALLEL = np.sqrt(np.finfo(float).eps)


def _scan_lights(angles, stripes):
    _check_scan_stripes(stripes)
    theta = np.deg2rad(np.asarray(angles, float))
    if theta.ndim != 1 or not len(theta) or not np.isfinite(theta).all():
        raise ValueError("expected finite strip angles in degrees")
    # In camera coordinates the perpendicular is (-sin, cos, 0).
    # Orient it toward camera up, or toward right for a vertical
    # strip, matching _stripe_axes without projecting one light at a time.
    c, s = np.cos(theta), np.sin(theta)
    sign = np.sign(np.where(np.abs(c) < _STRIPE_PARALLEL, -s, c))
    zero = np.zeros_like(theta)
    up = np.column_stack((-s*sign, c*sign, zero))
    side = np.column_stack((zero, zero, sign))
    return zip(up, side)


def _scan_axis(surface, axis, start, stop, size, period, preview, *, single_use):
    """Select spline rows for one subpixel offset across a cropped axis."""
    from .surfacing import Surface, _BASIS_CACHE_MAX_ENTRY, _open_basis

    def sites(first, last, stride=1):
        # Index the full subpixel grid before normalizing, even for a crop.
        return (np.arange(first, last, stride) + .5) / (size*period)

    def basis(first, last, stride=1):
        t = sites(first, last, stride)
        return {d: surface._basis(axis, t, d) for d in (0, 1)}

    # A shifted grid visits each fine row once per strip. If the full
    # matrix would miss the cache, evaluate just the requested rows and
    # keep these one-use slices out of the shared fitting cache as well.
    stream = False
    if single_use and getattr(surface._basis, "__func__", None) is Surface._basis:
        knots, degree, periodic = surface._axis(axis)
        n = surface.poles.shape[0 if axis == "u" else 1]
        stream = not periodic and (stop-start)*period*n*np.dtype(float).itemsize > _BASIS_CACHE_MAX_ENTRY

    if not preview and not stream:
        full = basis(start*period, stop*period)

        def direct(offset, cols=slice(None)):
            return {d: b[offset::period][cols] for d, b in full.items()}

        return direct

    # Smooth previews reuse the two ends for the corner probes.
    ends = {}
    if preview:
        ends = {i: basis(start*period + i, stop*period, period) for i in (0, period-1)}

    @lru_cache(maxsize=1)
    def interior(lo, hi):
        return basis((start+lo)*period, (start+hi)*period)

    def select(offset, cols=slice(0, stop-start)):
        if offset in ends:
            return {d: b[cols] for d, b in ends[offset].items()}
        if stream:
            t = sites((start+cols.start)*period + offset, (start+cols.stop)*period, period)
            values, slopes = _open_basis(knots, degree, t, 1, through=True)
            return {0: values, 1: slopes}
        rows = interior(cols.start, cols.stop)
        return {d: b[offset::period] for d, b in rows.items()}

    return select


def _scan_geometry(surface, width, height, supersample, sample_pattern, crop, evaluate,
                   interpolate_rays=False, *, reuse_tangents=False):
    from .surfacing import Surface, _BASIS_CACHE_MAX_ENTRY

    left, top, right, bottom = _scan_bounds(width, height, crop)
    width, height = int(width), int(height)
    shape = bottom - top, right - left
    _check_zebra_sampling(supersample, sample_pattern)
    k = int(supersample)

    # One tensor grid per subpixel offset. Both shifted patterns select
    # k² offsets on a k² × k² grid without evaluating the other rays.
    strata = _zebra_strata(k, sample_pattern)
    period = k*k if strata is not None else k
    preview = interpolate_rays and k > 2 and _scan_smooth(surface)
    # Image rows run downwards. Start v at the bottom and reverse on write.
    step = max(1, _BASIS_CACHE_MAX_ENTRY // (3 * shape[0] * np.dtype(float).itemsize))
    # Strips partition u, but every strip reuses the same v rows.
    Bu = _scan_axis(surface, "u", left, right, width, period, preview, single_use=strata is not None)
    Bv = _scan_axis(surface, "v", height-bottom, height-top, height, period, preview,
                    single_use=strata is not None and shape[1] <= step)
    poles = _normal_poles(surface)
    # Native polynomial products own two fresh grids of three planes.
    # Custom partials may borrow their inputs and a rational grid would
    # retain the fourth (weight) plane in every cached strip.
    reuse = (reuse_tangents and getattr(surface._partials, "__func__", None) is Surface._partials
             and surface.weights is None)
    if reuse and min(step, *shape) > 1:
        # Count tangent pairs, independent of the number of lights or views.
        # A smooth preview starts with just the four corner grids.
        samples = shape[0] * shape[1] * (4 if preview else k*k)
        kernel = _scan_ray_kernel_for_grid(samples, top=evaluate is _scan_rays)
        if kernel is not None:
            evaluate = partial(evaluate, kernel=kernel)

    def offsets():
        for index in range(k*k):
            j, i = divmod(index, k)
            # v increases upwards, opposite the camera's row index.
            if strata is None:
                yield i, j
            else:
                yield i*k + strata[k-1-j], j*k + strata[i]

    def sample(cols, x, y):
        u, v = Bu(x, cols), Bv(y)
        nu, nv = cols.stop - cols.start, shape[0]
        # A singleton switches the spline products to matrix-vector
        # arithmetic. Its rounding can flip a grazing ray across the
        # atan2 cut. Repeat the same site without probing outside a crop.
        if nu == 1:
            u = {d: rows.repeat(2, axis=0) for d, rows in u.items()}
        if nv == 1:
            v = {d: rows.repeat(2, axis=0) for d, rows in v.items()}
        grid = surface._partials(u, v, values=poles, order=1)
        if nu == 1 or nv == 1:
            return evaluate(grid[1, 0][:nu, :nv], grid[0, 1][:nu, :nv])
        if reuse:
            return evaluate(grid[1, 0], grid[0, 1], overwrite=True)
        return evaluate(grid[1, 0], grid[0, 1])

    def strips():
        for start in range(0, shape[1], step):
            yield slice(start, min(start + step, shape[1]))

    def blocks():
        if preview:
            for cols in strips():
                yield from _scan_bilinear(sample, cols, period, offsets(), shifted=strata is not None)
        else:
            # Finish every subpixel offset of a strip together so a
            # batch needs wide integer sums only for these columns.
            for cols in strips():
                for x, y in offsets():
                    yield cols, sample(cols, x, y)

    return blocks(), shape, k*k


def _scan_smooth(surface):
    # A full-multiplicity interior knot can hide a normal discontinuity.
    for axis in ("u", "v"):
        knots, degree, _ = surface._axis(axis)
        inner = knots[(knots > 0) & (knots < 1)]
        if np.any(np.unique(inner, return_counts=True)[1] >= degree):
            return False
    return True


def _scan_bilinear(rays, cols, period, offsets, *, shifted=False):
    """Blend the extreme subpixel rays within each pixel, before atan2."""
    ends = (0, period-1)
    corners = [rays(cols, x, y) for y in ends for x in ends]
    # Positive z keeps every blend away from the horizontal light axis.
    # Decide per pixel, so cropping does not change the fallback.
    steep = np.logical_or.reduce([corner[:, 2] <= 0 for corner in corners])
    count = np.count_nonzero(steep)
    if count == steep.size:
        # Only the regular grid revisits the four corners. On a fully
        # steep strip the shifted patterns need no corner rays after this.
        if shifted:
            corners.clear()
    else:
        corners = np.stack(corners)
    if 0 < count < steep.size:
        # Samples are packed in column order. Keep the full v grid and
        # restrict direct evaluations to the columns spanning steep pixels.
        width = cols.stop - cols.start
        height = steep.size // width
        active = np.flatnonzero(steep.reshape(width, height).any(axis=1))
        first, last = active[0], active[-1]
        if first == last and width > 1:
            # A single row of u bases would switch the spline products
            # from matrix to vector arithmetic and round differently.
            first = max(0, first-1)
            last = first+1
        direct = slice(cols.start + first, cols.start + last + 1)
        span = slice(first*height, (last+1)*height)
        mask = steep[span]
    for x, y in offsets:
        if not shifted and x in ends and y in ends:
            yield cols, corners[2*(y != 0) + (x != 0)]
            continue
        if count == steep.size:
            yield cols, rays(cols, x, y)
            continue
        # A common scale cancels between the two projected components.
        # Interpolating angles instead would cross the branch cut.
        u, v = x / (period-1), y / (period-1)
        weights = [(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]
        out = np.einsum("i,ijk->jk", weights, corners)
        if count:
            _scan_copy_steep(out[span], rays(direct, x, y), mask)
        yield cols, out


def _scan_copy_steep(target, exact, mask):
    # Tilted rays are contiguous per coordinate. Copy each plane without
    # gathering temporary XYZ rows. Release the direct rays before yielding.
    for dst, src in zip(target.T, exact.T):
        np.copyto(dst, src, where=mask)


def _scan_cross(a, b, *, out=None, overwrite=False):
    # Spline tangents are contiguous per coordinate. Pack XYZ together
    # for the length reduction to keep the rounding of _zebra_normals.
    ax, ay, az = np.moveaxis(a, -1, 0)
    bx, by, bz = np.moveaxis(b, -1, 0)
    x = ay*bz - az*by
    length = None
    if overwrite:
        # After X, only Y still needs az and bz. After Y, only Z
        # needs the other four planes. Leave all of b free for packing.
        y = np.multiply(az, bx, out=az)
        y -= np.multiply(ax, bz, out=bz)
        z = np.multiply(ax, by, out=ax)
        z -= np.multiply(ay, bx, out=ay)
        xyz = x, y, z
        length = ay.ravel()
        if out is None:
            out = b.transpose(2, 0, 1).reshape(b.shape)
    else:
        xyz = x, az*bx - ax*bz, ax*by - ay*bx
    packed = np.stack(xyz, axis=-1, out=out).reshape(-1, 3)
    return xyz, packed, _normal_lengths(packed, out=length)


def _scan_vectors(a, b, kernel, *, top):
    u = a.transpose(2, 0, 1).reshape(3, -1)
    v = b.transpose(2, 0, 1).reshape(3, -1)
    # Normal planes can replace the corresponding tangent planes one
    # sample at a time. Packed top rays would overwrite later tangents.
    out = np.empty((u.shape[1], 3)) if top else v
    if not kernel(u, v, out, top):
        raise ValueError("undefined surface normal on the zebra grid")
    return out


def _scan_normals(a, b, *, overwrite=False, kernel=None):
    """Keep each component contiguous for repeated camera transforms."""
    if overwrite and kernel is not None:
        return _scan_vectors(a, b, kernel, top=False)
    xyz, packed, length = _scan_cross(a, b, overwrite=overwrite)
    # Once the length reduction has read the packed triples, reuse their
    # storage for the normalized planes. The source components are separate.
    normals = packed.reshape(3, -1)
    for component, row in zip(xyz, normals):
        np.divide(component.ravel(), length, out=row)
    return normals


def _scan_rays(a, b, *, overwrite=False, kernel=None):
    """Reflect the top camera's (0, 0, -1) direction over a strip of tangents."""
    if overwrite and kernel is not None:
        return _scan_vectors(a, b, kernel, top=True)

    # Reuse the packed cross product for the rays.
    (x, y, z), rays, length = _scan_cross(a, b, overwrite=overwrite)
    length = length.reshape(z.shape)
    z /= length
    scale = -2. * z
    # Subtract from +0 as in the camera path to preserve the atan2 cut.
    for k, component in enumerate((x, y)):
        component /= length
        component *= scale
        np.subtract(0., component.ravel(), out=rays[:, k])
    z *= scale
    np.subtract(-1., z.ravel(), out=rays[:, 2])
    return rays


def _scan_direct(values):
    # Keep the scan's original arithmetic order at byte transitions
    # (the RGB camera path rounds differently).
    np.sin(values, out=values)
    values *= 6.
    np.tanh(values, out=values)
    values *= 100.
    values += 140.
    return values.astype(np.uint8)


# The warm lookup broke even near 2k samples on the Carrera scan.
_SCAN_MIN_SAMPLES = 4096
# On the Carrera scan the fused lookup saved about 1 ns per sample.
# Importing numba and compiling took up to 1.5 s from scratch, but
# only 90 ms to compile after evaluating the quintic spline basis.
_SCAN_COLD_SAMPLES = 1_600_000_000
_SCAN_COMPILE_SAMPLES = 128_000_000


def _compiled_kernel(factory):
    # Avoid importing numba just to check. A cached dispatcher may
    # still be cold, for example after a batch of flat mirrors.
    if factory.cache_info().currsize:
        kernel = factory()
        if getattr(kernel, "signatures", ()):
            return kernel
    return None


def _scan_ray_kernel_for_grid(samples, *, top=True):
    # The Carrera tilted scan saved about 4 ns per normal. With the
    # quintic basis warm, allow 230 ms to compile. Fusing the top
    # reflection too pays off sooner. Cold import took up to 1.3 s.
    if samples >= 330_000_000:
        return _scan_ray_kernel()
    if samples >= (40_000_000 if top else 58_000_000):
        from .surfacing import _quintic_basis_kernel
        if _compiled_kernel(_quintic_basis_kernel) is not None:
            return _scan_ray_kernel()
    return _compiled_kernel(_scan_ray_kernel) if samples >= _SCAN_MIN_SAMPLES else None


@lru_cache(maxsize=1)
def _scan_ray_kernel():
    """Fuse the cross product, normalization and optional top reflection without fast math."""
    from .raster import njit

    @njit(cache=True, error_model="numpy")
    def vectors(a, b, out, top):
        valid = True
        for i in range(a.shape[1]):
            x = a[1, i]*b[2, i] - a[2, i]*b[1, i]
            y = a[2, i]*b[0, i] - a[0, i]*b[2, i]
            z = a[0, i]*b[1, i] - a[1, i]*b[0, i]
            length = np.sqrt(x*x + z*z + y*y)
            valid &= (length > 0.) & np.isfinite(length)
            x /= length
            y /= length
            z /= length
            if top:
                scale = -2. * z
                out[i, 0] = 0. - x*scale
                out[i, 1] = 0. - y*scale
                out[i, 2] = -1. - z*scale
            else:
                out[0, i] = x
                out[1, i] = y
                out[2, i] = z
        return valid

    if not hasattr(vectors, "py_func"):
        return None
    # einsum on packed triples can reduce in a different order on
    # other NumPy builds. A last bit can flip the stripe at grazing
    # incidence. Slopes in sixths distinguish all three orders even
    # after the square root. Check both outputs before opting in.
    u, v = np.mgrid[-6:7, -6:7] / 6.
    a = np.stack((np.ones_like(u), np.zeros_like(u), u)).transpose(1, 2, 0)
    b = np.stack((np.zeros_like(v), np.ones_like(v), v)).transpose(1, 2, 0)
    for evaluate in (_scan_rays, _scan_normals):
        packed = evaluate(a, b)
        fused = evaluate(a, b, overwrite=True, kernel=vectors)
        if not np.array_equal(packed.view(np.uint64), fused.view(np.uint64)):
            return None
    return vectors


def _scan_kernel_for_batch(samples):
    if samples >= _SCAN_COLD_SAMPLES:
        return _scan_shading_kernel()
    if samples >= _SCAN_COMPILE_SAMPLES:
        from .surfacing import _quintic_basis_kernel
        if _compiled_kernel(_quintic_basis_kernel) is not None:
            return _scan_shading_kernel()
    return _compiled_kernel(_scan_shading_kernel)


@lru_cache(maxsize=1)
def _scan_shading_kernel():
    """Index disposable phases and record ambiguous samples in one pass."""
    from .raster import njit

    @njit(cache=True)
    def shade(values, table, gray, uncertain):
        count = 0
        for i in range(len(values)):
            # Match _scan_bins, including negative turns and half-bin ties.
            key = np.int32(np.rint(values[i] * _PHASE_SCALE))
            level = table[np.uint16(key)]
            gray[i] = level
            if level == 0:
                uncertain[count] = i
                count += 1
        return count

    return shade if hasattr(shade, "py_func") else None


def _scan_indexable(values):
    # Keep short strips and uniform mirrors on the direct path.
    limit = np.iinfo(np.int32).max / _PHASE_SCALE
    return (values.size >= _SCAN_MIN_SAMPLES and values.dtype == np.float64
            and -limit < values.min() < values.max() < limit)


def _scan_bins(values):
    """Round phases within signed range, then wrap to one revolution."""
    if not _scan_indexable(values):
        return None

    # The signed range bounds roundoff for _stripe_frame_table.
    scaled = values * _PHASE_SCALE
    np.rint(scaled, out=scaled)
    return scaled.astype(np.int32).astype(np.uint16)


def _scan_gray(values, kernel=None):
    """Consume a strip of phases, looking up only unambiguous gray levels."""
    if kernel is not None:
        if not _scan_indexable(values):
            return _scan_direct(values)
        gray = np.empty(values.size, np.uint8)
        uncertain = np.empty(values.size, np.intp)
        count = kernel(values, _stripe_table(centered=True), gray, uncertain)
        return _scan_transitions(values, gray, uncertain[:count], 0.)
    bins = _scan_bins(values)
    if bins is None:
        return _scan_direct(values)
    # The phase is already included, so every strip can use the same table.
    return _scan_lookup(values, bins, 0., table=_stripe_table(centered=True))


def _scan_lookup(pattern, bins, phase, stripes=None, *, table=None):
    if table is None:
        table = _stripe_table()
    # Every uint16 index is in range for a full turn. The wrap loop
    # can skip clipping both ends of the range on each lookup.
    gray = table.take(bins, mode="wrap")
    return _scan_transitions(pattern, gray, np.flatnonzero(gray == 0), phase, stripes)


def _scan_transitions(pattern, gray, uncertain, phase, stripes=None, unpack=None):
    # The RGB renderer rounds differently. Recompute ambiguous scan bytes
    # at their original phases before accumulating subpixel samples.
    if not uncertain.size:
        return gray
    full = uncertain.size == gray.size
    if isinstance(pattern, tuple):
        index, exact = pattern
        gather = unpack.get(index.dtype) if unpack and stripes is None else None
        if gather is not None:
            # Only gather and add here. Keep the same NumPy sin and tanh
            # calls even when the result is one ulp from a byte change.
            values = np.empty(uncertain.size)
            gather(index, exact, uncertain, _scan_ranks(), phase, values)
        else:
            group, bit = uncertain >> 3, uncertain & 7
            offsets = index["start"][group] + _scan_ranks()[index["mask"][group], bit]
            values = _scan_values(exact[offsets], stripes, phase)
    else:
        source = pattern if full else pattern[uncertain]
        values = _scan_values(source, stripes, phase)
    if full:
        return _scan_direct(values)
    gray[uncertain] = _scan_direct(values)
    return gray


def _scan_strip(image, cols, rays, light, stripes, phase=0., projected=None, kernel=None):
    # Unlike a cached scan, release the angles before indexing the gray table.
    values = _scan_values(_stripe_angles(rays, light, projected), stripes, phase)
    _scan_samples(image, cols, _scan_gray(values, kernel))


def _scan_shades(angles, stripes, phase):
    return _scan_gray(_scan_values(angles, stripes, phase))


def _scan_values(angles, stripes, phase):
    if stripes is None:
        return angles + phase  # Already scaled by the sweep.
    values = stripes * angles
    if phase:
        values += phase
    return values


def _scan_samples(image, cols, gray):
    samples = gray.reshape(-1, len(image)).T
    if image.dtype == np.uint8:
        _scan_write(image[::-1, cols], samples)
    else:
        # Each subgrid contributes the byte a single scan would emit.
        image[::-1, cols] += samples


def zebra_sweep(surfaces, camera, frames, stripes=14, axis=None, n=(161, 161),
                background=(255, 255, 255), *, spline_normals=False, ray_steps=0, boundary_factor=1,
                axes=None, supersample=1, sample_pattern="grid", edge_supersample=None):
    """Inspect untrimmed patches under moving strip lights at a fixed camera.

    Return independent RGB images at phases 2πi/frames, starting with
    zebra_surfaces and omitting the duplicate endpoint. For several lights,
    pass axes instead of axis. Each world-space direction gets a full
    period in input order. Use frames=1 for one still per direction.
    The iterator shares visibility, normals and reflected rays across all
    lights and computes the stripe angles once per direction.

    Pass [surface] to inspect a single patch. As in zebra_surfaces,
    boundary_factor subdivides the perimeter for visibility and ray_steps
    refines the spline parameters once for the entire sweep. With
    supersample=k, reuse k × k rays per pixel across phases and lights.
    sample_pattern and its factor requirements are as in zebra_surfaces.
    Optional edge_supersample reuses the finer silhouette rays as well.
    """
    lights = _sweep_lights(camera, frames, axis, axes)
    rays, render = _zebra_view(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                               supersample, sample_pattern, edge_supersample, background,
                               sweep=frames > 1)

    def grays(light):
        angles = _stripe_angles(rays, light)
        if frames == 1:
            return _stripe_period(partial(_stripe_still, angles, stripes), frames)
        return _sweep_grays(stripes * angles, frames)

    return _sweep_images(grays, render, lights)


class ZebraView:
    """Snapshot untrimmed patches or a triangle mesh for repeated zebra inspection.

    Use the visibility and sampling options of zebra_surfaces for patches
    or construct a mesh view with ZebraView.from_mesh. Change
    stripe density, phase or world-space light direction without tracing
    new rays. Build a new view for changes to geometry, camera, background
    or sampling. In addition to coverage, keep three float64 ray components
    and the last light's angle per visible sample, including edge samples.
    Sweeps and repeated stills share one phase index at the last
    density, adding at most one uint16 bin per sample to the view.
    For a single sequence, zebra_sweep can release the rays sooner.
    """

    def __init__(self, surfaces, camera, n=(161, 161), background=(255, 255, 255), *,
                 spline_normals=False, ray_steps=0, boundary_factor=1, supersample=1,
                 sample_pattern="grid", edge_supersample=None):
        rays, render = _zebra_view(
            surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
            supersample, sample_pattern, edge_supersample, np.array(background, copy=True), sweep=True)
        self._set_view(camera, rays, render)

    @classmethod
    def from_mesh(cls, mesh, camera, *, smooth=2, background=(255, 255, 255),
                  supersample=1, sample_pattern="grid"):
        """Prepare a fixed view with the framing and normal smoothing of zebra_image.

        Rasterize once using the same sample patterns as zebra_image.
        Rebuild after editing the mesh, camera, smoothing count, sampling
        or background. For one still use zebra_image.
        """
        normals, mask, sensor, offsets = _mesh_zebra_normals(mesh, camera, smooth, supersample, sample_pattern)
        rays = _mesh_reflections(normals, mask, sensor, offsets=offsets, overwrite=True)
        del normals
        render = _stripe_renderer(mask, np.array(background, copy=True), supersample, sweep=True)
        view = cls.__new__(cls)
        view._set_view(camera, rays, render)
        return view

    def _set_view(self, camera, rays, render):
        from types import SimpleNamespace

        self._rays, self._render = rays, render
        self._camera = SimpleNamespace(up=camera.up.copy(), right=camera.right.copy())
        self._last = None
        self._index = None

    def _angles(self, light):
        # Preserve signed zeros at atan2's branch cut for fractional counts.
        key = tuple(v.tobytes() for v in light)
        last = self._last
        if last is not None and last[0] == key:
            return last[1]
        # Both entries can hold the old angles. Drop them before
        # projecting the next light. Live sweeps own their shaders.
        del last
        self._last = self._index = None
        angles = _stripe_angles(self._rays, light)
        self._last = (key, angles)
        return angles

    def _shader(self, light, stripes, *, repeat):
        angles = self._angles(light)
        if angles.size < _STRIPE_BINS or not isinstance(stripes, Real):
            return partial(_stripe_gray, stripes * angles)

        # One sweep already has repeated phases. A single still needs
        # a second request before indexing pays off. Keep the scalar
        # precision in the key to preserve rounding at byte transitions.
        key = (type(stripes), stripes)
        last = self._index
        if last is not None and last[0] is angles and last[1] == key:
            if last[2] is not None:
                return last[2]
            repeat = True
        # Keep the angles but release idle bins before indexing a new density.
        del last
        self._index = None
        shade = _stripe_lookup(angles, stripes=stripes) if repeat else None
        self._index = (angles, key, shade)
        if not repeat:
            return partial(_stripe_still, angles, stripes)
        return shade if shade is not None else partial(_stripe_gray, stripes * angles)

    def image(self, stripes=14, axis=None, *, phase=0.):
        """Return an independent RGB still at the requested phase in radians."""
        shade = self._shader(_stripe_axes(self._camera, axis), stripes, repeat=False)
        return self._render(shade(phase))

    def sweep(self, frames, stripes=14, axis=None, *, axes=None):
        """Iterate through one period per light as in zebra_sweep."""
        lights = _sweep_lights(self._camera, frames, axis, axes)

        def grays(light):
            # Capture this light's shader even if another iterator
            # changes the view's most recent light or stripe density.
            shade = self._shader(light, stripes, repeat=frames > 1)
            return _stripe_period(shade, frames)

        return _sweep_images(grays, self._render, lights)


def _check_sweep_frames(frames):
    if isinstance(frames, (bool, np.bool_)) or not isinstance(frames, (int, np.integer)) or frames < 1:
        raise ValueError("frames must be a positive integer")


def _sweep_lights(camera, frames, axis, axes):
    _check_sweep_frames(frames)
    if axes is None:
        axes = (axis,)
    elif axis is not None:
        raise ValueError("specify either axis or axes")
    # Snapshot the light directions, including when the caller reuses one
    # vector while iterating. Validate before doing the visibility pass.
    lights = tuple(_stripe_axes(camera, direction) for direction in axes)
    if not lights:
        raise ValueError("axes must contain at least one light direction")
    return lights


def _sweep_images(grays, render, lights):
    def period(light):
        return (render(gray) for gray in grays(light))

    # A single period needs only its pattern and mask. For multiple lights
    # keep three ray components per visible sample and one pattern at a time.
    if len(lights) == 1:
        return period(lights[0])
    return (image for light in lights for image in period(light))


def _surface_angles(surfaces, camera, axis, n, spline_normals, ray_steps=0, boundary_factor=1,
                    supersample=1, sample_pattern="grid"):
    rays, mask = _surface_rays(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                               supersample, sample_pattern)
    return _stripe_angles(rays, _stripe_axes(camera, axis)), mask


def _surface_rays(surfaces, camera, n, spline_normals, ray_steps, boundary_factor, supersample,
                  sample_pattern="grid"):
    sample = _project_zebra(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                            supersample, sample_pattern)
    return sample(supersample, final=True)


def _silhouette_pixels(mask, k):
    """Mark both sides of each coverage change, including partially covered pixels."""
    # Include diagonal neighbours so a corner grazing a pixel is not
    # missed. Every sample in a mixed 2 × 2 block touches a transition.
    a = mask[:-1, :-1]
    mixed = (a != mask[1:, :-1]) | (a != mask[:-1, 1:]) | (a != mask[1:, 1:])
    edge = np.zeros_like(mask)
    for block in (edge[:-1, :-1], edge[1:, :-1], edge[:-1, 1:], edge[1:, 1:]):
        block |= mixed
    h, w = mask.shape
    return edge.reshape(h//k, k, w//k, k).any(axis=(1, 3))


def _zebra_view(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                supersample, sample_pattern, edge_supersample, background, *, sweep=False):
    sample = _project_zebra(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                            supersample, sample_pattern, edge_supersample)
    rays, mask = sample(supersample, final=edge_supersample is None)
    render = _stripe_renderer(mask, background, supersample, sweep=sweep)
    if edge_supersample is None:
        return rays, render

    edge = _silhouette_pixels(mask, int(supersample))
    y, x = np.nonzero(edge)
    if not len(y):
        return rays, render
    extra, coverage = sample(edge_supersample, (y, x), final=True)
    # Each tile resolves to one pixel in a single-column RGB image.
    bg = np.broadcast_to(background, edge.shape + (3,))[y, x, None]
    fine = _stripe_renderer(coverage, bg, edge_supersample, sweep=sweep)
    split = len(rays)

    def resolve(gray):
        image = render(gray[:split])
        image[y, x] = fine(gray[split:])[:, 0]
        return image

    return np.concatenate((rays, extra)), resolve


def _outside_zebra_view(poles, camera, origin):
    """Reject only if the entire control hull is outside one camera plane."""
    # Positive spline weights keep both the sampled surface and its
    # triangles inside the hull. Test linear inequalities before dividing
    # by depth, even when some poles are behind the eye.
    local = poles.reshape(-1, 3) - origin
    eye = camera.position - origin
    # Leave room for cancellation in the shared evaluation frame and
    # one pixel for the rasterizer's outward-rounded triangle bounds.
    guard = np.sqrt(np.finfo(float).eps) * max(np.max(np.abs(local)), np.max(np.abs(eye)))
    d = local - eye
    z = d @ camera.forward
    if np.all(z < -guard):
        return True
    span = camera.mm_per_pixel(1.)
    if camera.perspective:
        span = span * (z + guard)
    for axis, size in ((camera.right, camera.width), (camera.up, camera.height)):
        bound = (.5 * size + 1) * span + guard
        x = d @ axis
        if np.all(x > bound) or np.all(x < -bound):
            return True
    return False


def _zebra_grid_normals(surface, standard, a, b, out):
    """Write one derivative grid into its slice of the vertex table."""
    if not standard:
        normals = _zebra_normals(surface.derivative(a, b, du=1), surface.derivative(a, b, dv=1))
        if len(normals) != len(out):
            raise ValueError("expected one value per vertex")
        out[:] = normals
        return

    # Tangents may use each patch's own origin. Keep one-sided
    # derivative parameters distinct from the position grid.
    Bu = {i: surface._basis("u", a, i) for i in (0, 1)}
    Bv = {i: surface._basis("v", b, i) for i in (0, 1)}
    d = surface._partials(Bu, Bv, values=_normal_poles(surface), order=1)
    _, normals, length = _scan_cross(d[1, 0], d[0, 1], out=out.reshape(len(a), len(b), 3))
    normals /= length[:, None]


def _project_zebra_grids(grids, camera, origin):
    """Pack native grids straight into the storage for their projected triples."""
    from .raster import Camera
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    count = sum(len(u) * len(v) for _, u, v in grids)
    screen = np.empty((count, 3))
    # Keep whole vector groups together across patch boundaries. A dot
    # product on an isolated tail can round differently and move a tie.
    # Automatic framing needs every vertex before projection.
    capacity = max(1, _BASIS_CACHE_MAX_ENTRY // screen.strides[0])
    block = 1 << (capacity.bit_length() - 1)
    frame_block = 0
    if camera.frame or camera.position is None:
        # Frame once, keeping the local triples in raster order so each
        # projected block can replace its own inputs. Custom fits still
        # receive the entire world-space cloud in a single call.
        if (type(camera) is Camera and getattr(camera.fit, "__func__", None) is Camera.fit
                and count >= 2*block):
            frame_block = block
        block = count
    start = stop = offset = 0
    for surface, u, v in grids:
        xyz = surface._evaluate(u, v, 0, 0, True, False, values=surface.poles - origin)
        points = xyz.reshape(len(u) * len(v), 3)
        while len(points):
            if offset == stop:
                start = offset
                stop = count if count - start < 2*block else start + block
                # Contractions produce contiguous coordinate planes. Keep
                # that layout for projection, then reuse the same
                # memory in raster order (consecutive x, y, depth).
                vertices = screen[start:stop]
                if not frame_block:
                    vertices = vertices.reshape(3, -1).T
            n = min(len(points), stop - offset)
            vertices[offset-start:offset-start+n] = points[:n]
            offset += n
            points = points[n:]
            if offset == stop:
                if frame_block:
                    return camera._project(vertices, origin, reuse=True, frame_block=frame_block)
                projected = camera._project(vertices, origin, reuse=True)
                if projected.shape != vertices.shape:
                    raise ValueError("expected one projected point per zebra vertex")
                screen[start:stop] = projected
        del xyz, points
    return screen


def _project_zebra(surfaces, camera, n, spline_normals, ray_steps, boundary_factor,
                   supersample, sample_pattern, edge_supersample=None):
    """Project and tessellate once for both the full view and any silhouette pass."""
    from .raster import Camera
    from .surfacing import Surface
    if min(n) < 2:
        raise ValueError("zebra grid needs at least two samples per axis")
    _check_zebra_sampling(supersample, sample_pattern)
    if edge_supersample is not None and (
            isinstance(edge_supersample, (bool, np.bool_))
            or not isinstance(edge_supersample, (int, np.integer)) or edge_supersample <= supersample):
        raise ValueError("edge_supersample must be an integer larger than supersample")
    if edge_supersample is not None:
        _check_zebra_sampling(edge_supersample, sample_pattern)
    if (isinstance(ray_steps, (bool, np.bool_)) or not isinstance(ray_steps, (int, np.integer))
            or ray_steps < 0):
        raise ValueError("ray_steps must be a nonnegative integer")
    if (isinstance(boundary_factor, (bool, np.bool_)) or not isinstance(boundary_factor, (int, np.integer))
            or boundary_factor < 1):
        raise ValueError("boundary_factor must be a positive integer")
    spline_normals = spline_normals or ray_steps > 0
    surfaces = tuple(surfaces)
    if not surfaces:
        raise ValueError("zebra needs at least one surface")
    # Shared edge vertices must be evaluated in the same frame, independent
    # of patch order. Leave custom evaluators and camera projections alone.
    native = [isinstance(s, Surface) and type(s).__call__ is Surface.__call__
              and getattr(s.derivative, "__func__", None) is Surface.derivative for s in surfaces]
    origin = None
    if all(native) and getattr(camera.project, "__func__", None) is Camera.project:
        # Remove only the translation common to the patch anchors. A
        # distant off-screen patch must not displace a nearby one.
        anchors = np.array([s.poles[0, 0] for s in surfaces])
        origin = np.clip(0., anchors.min(axis=0), anchors.max(axis=0))
    elif ray_steps:
        raise ValueError("ray_steps requires native spline surfaces and camera projection")
    # Automatic framing needs every patch, as does the shared origin above.
    # In a wide shot a single visible pole usually rules out rejection.
    # Check those anchors together before scanning any complete nets.
    check_hull = np.zeros(len(surfaces), bool)
    if (origin is not None and not camera.frame and camera.position is not None
            and (camera.focal if camera.perspective else camera.ortho) > 0):
        x, y, z = camera.project(anchors - origin, origin=origin).T
        check_hull = (z <= 0) | (x < 0) | (x > camera.width) | (y < 0) | (y > camera.height)
    plan, meshes, patches, samples = [], [], [], []
    layouts, templates = {}, {}
    factor = int(boundary_factor)
    offset = 0
    for surface, standard, check in zip(surfaces, native, check_hull):
        if check and _outside_zebra_view(surface.poles, camera, origin):
            continue
        # Resolution and rim subdivision are fixed for this view. Exact
        # knot sequences determine the sites, including both sides of a
        # crease. Custom evaluators may retain or modify their inputs.
        if standard and type(surface) is Surface and len(surfaces) > 1:
            key = (surface.udeg, surface.uperiodic, surface.uknots.tobytes(),
                   surface.vdeg, surface.vperiodic, surface.vknots.tobytes())
            if key not in templates:
                templates[key] = _zebra_mesh(surface, n, factor, layouts)
            grids, triangles = templates[key]
        else:
            grids, triangles = _zebra_mesh(surface, n, factor, layouts)
        meshes.append((offset, triangles))
        plan.append((surface, standard, grids))
        offset += sum(len(u)*len(v) for u, v, _, _ in grids)
        if spline_normals:
            patches.append((surface, sum(map(len, triangles))))
            samples.append([(a, b) for _, _, a, b in grids])

    del templates
    # The layout fixes every vertex offset, including crease duplicates
    # and boundary fans. Avoid holding all patch normals a second time
    # while concatenating them for interpolation.
    points = []
    if not spline_normals:
        values = np.empty((offset, 3))
    start = 0
    for surface, standard, grids in plan:
        for u, v, a, b in grids:
            if origin is None:
                points.append(surface(u, v).reshape(-1, 3))
            else:
                points.append((surface, u, v))
            if spline_normals:
                continue
            stop = start + len(u) * len(v)
            _zebra_grid_normals(surface, standard, a, b, values[start:stop])
            start = stop
    del plan
    if not points:
        def blank(k, edge=None, *, final=False):
            return np.empty((0, 3)), np.zeros((camera.height*k, camera.width*k), bool)
        return blank

    # A custom projection can retain its input or return a read-only view.
    if origin is None:
        vertices = np.concatenate(points)
        del points
        S = camera.project(vertices)
        del vertices
    else:
        S = _project_zebra_grids(points, camera, origin)
        del points
    # The compiled rasterizer reads indices without bounds checks.
    if S.shape != (offset, 3):
        raise ValueError("expected one projected point per zebra vertex")
    F, face_map = _zebra_topology(meshes, offset)
    del meshes, layouts, triangles
    uv_map = prepare = None
    if spline_normals:
        values, uv_map = _zebra_parameters(samples)
        prepare = _zebra_evaluators(camera, ray_steps)

    scale = 1

    def sample(k, edge=None, *, final=False):
        nonlocal S, scale
        if S is None:
            raise RuntimeError("zebra projection already consumed")
        screen = S
        if final:
            S = None
        # A power of two changes only the exponent, so a denser edge
        # pass can scale that private buffer directly. Other primary
        # factors can round at a depth tie and need a separate copy.
        k = int(k)
        if k != scale:
            ratio = k if scale == 1 else k / scale
            reuse = origin is not None and (final or (k & (k - 1)) == 0)
            screen = np.multiply(screen, (ratio, ratio, 1), out=screen if reuse else None)
            if reuse:
                scale = k
        return _raster_rays(screen, F, values, patches, camera, spline_normals, ray_steps,
                            k, sample_pattern, edge, uv_map, face_map, prepare)

    return sample


def _zebra_sensor(camera, k):
    """Match the scaled screen coordinates without resizing the original camera."""
    from copy import copy

    if k == 1:
        return camera
    sensor = copy(camera)
    sensor.width *= k
    sensor.height *= k
    if sensor.perspective:
        sensor.focal *= k
    return sensor


def _zebra_offsets(camera, k, sample_pattern):
    strata = _zebra_strata(k, sample_pattern)
    if strata is None:
        return None
    # Repeat the shifts every pixel, keeping each ray in its own cell.
    return np.tile((np.asarray(strata) + .5) / k - .5, max(camera.width, camera.height))


def _raster_rays(S, F, samples, patches, camera, spline_normals, ray_steps, k, sample_pattern, edge,
                 uv_map, face_map, prepare):
    from .raster import _raster
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    offsets = _zebra_offsets(camera, k, sample_pattern)
    camera = _zebra_sensor(camera, k)
    shape = camera.height, camera.width
    tiles = None
    if edge is not None:
        # One k × k tile per selected output pixel, in mask order.
        y, x = edge
        # Without JIT, tile*k - y can use the tile scalar's own dtype.
        # Allow for both the packed and the original sensor rows.
        dtype = _zebra_index_dtype(max(len(y)*k, camera.height))
        tiles = np.full((camera.height // k, camera.width // k), -1, dtype)
        tiles[y, x] = np.arange(len(y), dtype=dtype)
        shape = len(y)*k, k
    depth = np.full(shape, np.inf)
    owner = _zebra_owners(shape, F, face_map)
    # Each grid vertex participates in several triangles. Keep both the
    # full view and the sparse silhouette pass on the shared vertex array.
    _raster(S, camera.width, camera.height, depth, owner, camera.perspective, offsets, tiles,
            faces=F, face_map=face_map)
    del depth, tiles
    mask = owner >= 0

    def reflect(start, stop):
        # Recover the global sensor coordinates even when a batch
        # splits a tile. Interpolation, Newton steps and reflection must
        # use the same ray as the depth test, including rotated offsets.
        owners = owner[start:stop]
        covered = mask[start:stop]
        sensor = pixels = None
        if edge is not None:
            rows, cols = np.nonzero(covered)
            tile, subrow = np.divmod(rows + start, k)
            sensor = y[tile]*k + subrow, x[tile]*k + cols
            if ray_steps:
                pixels = sensor[0]*camera.width + sensor[1]
        elif ray_steps:
            pixels = np.flatnonzero(covered) + start * camera.width
        values = _pixel_values(S, F, owners, samples, camera.perspective,
                               clamp=spline_normals, offsets=offsets, first_row=start, sensor=sensor,
                               uv_map=uv_map, face_map=face_map)
        if spline_normals:
            values = _visible_normals(patches, owners[covered], values, camera=camera,
                                      pixels=pixels, ray_steps=int(ray_steps), offsets=offsets,
                                      prepare=prepare)
        return _reflected_rays(values, covered, camera, normalize=True, offsets=offsets,
                               first_row=start, sensor=sensor)

    # Bound each temporary XYZ array by the spline workspace budget or
    # one sensor row. Pack the visible rays in the same order as mask.
    rows = max(1, _BASIS_CACHE_MAX_ENTRY // (3 * owner.shape[1] * np.dtype(float).itemsize))
    if rows >= len(owner):
        return reflect(0, len(owner)), mask
    rays = np.empty((np.count_nonzero(mask), 3))
    cursor = 0
    for start in range(0, len(owner), rows):
        block = reflect(start, start + rows)
        rays[cursor:cursor + len(block)] = block
        cursor += len(block)
    return rays, mask


def _zebra_adjacency(mesh):
    """Unit edge weights for normal smoothing, in vertex index order."""
    import scipy.sparse as sp
    import trimesh

    # Keep custom edge definitions. On a native Trimesh, let its cache
    # invalidate the graph on edits just as it would for edges_unique.
    if type(mesh) is not trimesh.Trimesh or not hasattr(mesh, "_cache"):
        return _adjacency(mesh)[0]
    cache = mesh._cache
    key = "loadpath.zebra_adjacency"
    graph = cache[key]
    if graph is None:
        # Collapse repeated undirected edges in the upper triangle.
        # Boolean addition keeps one entry regardless of face count.
        # Symmetrize in float so a self-edge still contributes twice.
        faces = np.asarray(mesh.faces)
        other = np.roll(faces, -1, axis=1)
        n = len(mesh.vertices)
        edges = np.minimum(faces, other).ravel(), np.maximum(faces, other).ravel()
        upper = sp.csr_matrix((np.ones(faces.size, bool), edges), shape=(n, n)).astype(float)
        del edges, other
        graph = upper + upper.T
        graph.sort_indices()
        cache[key] = graph
    return graph


@lru_cache(maxsize=1)
def _zebra_smooth_kernel():
    """Accumulate all three normal components and the degree in one CSR walk."""
    from .raster import njit

    @njit(cache=True, boundscheck=True)
    def smooth(indptr, indices, weights, normals, iterations):
        # Alternate private buffers so every row sees the previous pass.
        first = np.empty_like(normals)
        second = np.empty_like(normals) if iterations > 1 else first
        for step in range(iterations):
            out = first if step % 2 == 0 else second
            for i in range(len(normals)):
                x = y = z = degree = 0.
                for p in range(indptr[i], indptr[i + 1]):
                    j = indices[p]
                    w = weights[p]
                    degree += w
                    x += w * normals[j, 0]
                    y += w * normals[j, 1]
                    z += w * normals[j, 2]
                # A self-edge counts twice. An isolated vertex keeps
                # half its normal, just as in _smooth.
                if degree == 0.:
                    degree = 1.
                out[i, 0] = .5 * normals[i, 0] + .5 * x / degree
                out[i, 1] = .5 * normals[i, 1] + .5 * y / degree
                out[i, 2] = .5 * normals[i, 2] + .5 * z / degree
            normals = out
        return out

    return smooth if hasattr(smooth, "py_func") else None


def _smooth_zebra(graph, normals, iterations):
    from operator import index
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    iterations = index(iterations)
    if iterations <= 0:
        return normals
    # Avoid compiling for small meshes that fit the usual workspace.
    if (normals.nbytes > _BASIS_CACHE_MAX_ENTRY and normals.flags.c_contiguous
            and normals.shape == (graph.shape[0], 3)):
        kernel = _zebra_smooth_kernel()
        if kernel is not None:
            return kernel(graph.indptr, graph.indices, graph.data, normals, iterations)
    return _smooth(graph, normals, iterations)


def _mesh_zebra_samples(mesh, camera, normals, *, k=1, offsets=None):
    """Rasterize and interpolate without clay shading buffers."""
    from .raster import Camera, _raster

    vertices = np.asarray(mesh.vertices, float)
    faces = np.asarray(mesh.faces)
    # The compiled rasterizer reads indices without bounds checks.
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2
            or faces.shape[1] != 3 or faces.dtype.kind not in "iu"):
        raise ValueError("expected vertices and indexed triangles")
    if faces.size and (int(faces.min()) < -len(vertices) or int(faces.max()) >= len(vertices)):
        raise IndexError("triangle vertex index out of range")
    faces = np.ascontiguousarray(faces, np.intp)
    # Custom projections may depend on the entire input. Preserve separate
    # calls for triangle corners and vertex attributes in that case.
    shared = (type(camera) is Camera and getattr(camera.project, "__func__", None) is Camera.project
              and getattr(camera.fit, "__func__", None) is Camera.fit and vertices.flags.c_contiguous)
    points = vertices if shared else vertices[faces].reshape(-1, 3)
    if camera.frame or camera.position is None:
        # Fit the original camera to the referenced vertices before scaling.
        bounds = points
        if shared:
            used = np.zeros(len(vertices), bool)
            used[faces] = True
            if not used.all():
                bounds = vertices[used]
        camera.fit(bounds)
        del bounds

    def project(points):
        screen = camera.project(points)
        if screen.shape != points.shape:
            raise ValueError("expected one projected point per mesh vertex")
        if k > 1:
            # Only the native projection returns a private writable buffer.
            screen = np.multiply(screen, (k, k, 1), out=screen if shared else None)
        return screen

    screen = project(points)
    del points
    height, width = camera.height*k, camera.width*k
    depth = np.full((height, width), np.inf)
    owner = _zebra_owners((height, width), faces)
    if shared:
        # Overlapping mesh layers benefit from early depth rejection.
        # Keep the ordinary path for single-layer spline grids.
        _raster(screen, width, height, depth, owner, camera.perspective, offsets, faces=faces, early_depth=True)
    else:
        _raster(screen.reshape(-1, 3, 3), width, height, depth, owner, camera.perspective, offsets)
        screen = project(vertices)
    del depth
    return _pixel_values(screen, faces, owner, normals, camera.perspective, offsets=offsets), owner >= 0


def _mesh_zebra_normals(mesh, camera, smooth, supersample, sample_pattern):
    _check_zebra_sampling(supersample, sample_pattern)
    k = int(supersample)
    offsets = _zebra_offsets(camera, k, sample_pattern)
    normals = np.asarray(mesh.vertex_normals, float)
    if smooth:
        normals = _smooth_zebra(_zebra_adjacency(mesh), normals, smooth)
    values, mask = _mesh_zebra_samples(mesh, camera, normals, k=k, offsets=offsets)
    return values, mask, _zebra_sensor(camera, k), offsets


def zebra_image(mesh, camera, stripes=14, axis=None, smooth=2, background=(255, 255, 255), *, phase=0.,
                supersample=1, sample_pattern="grid"):
    """Zebra stripes (H, W, 3 uint8): the reflection of a row of parallel
    strip lights, as a car designer's studio shows them. The lights run
    along `axis` (world, default the camera's right), so the stripes cross
    the form; they stay smooth over a G2 surface, bend sharply at a
    curvature break, kink at a tangent break, and wobble over a lump.
    The optional phase shifts the pattern in radians. The default shades
    pixel centres. supersample=k averages k × k shaded samples per pixel,
    including background at silhouettes. As in zebra_surfaces, use
    sample_pattern="rotated" or "hammersley" (power-of-two k) for
    k² distinct rows and columns.
    For repeated stills or sweeps at this camera use ZebraView.from_mesh."""
    normals, mask, sensor, offsets = _mesh_zebra_normals(mesh, camera, smooth, supersample, sample_pattern)
    angles = _mesh_reflections(normals, mask, sensor, _stripe_axes(sensor, axis),
                               offsets=offsets, overwrite=True)
    return _stripe_frame(angles, mask, background, phase, stripes=stripes, supersample=supersample)


def _zebra_pixels(n, m, camera, stripes, axis, background, phase=0., *, supersample=1, offsets=None):
    angles = _reflection_angles(n, m, camera, axis, offsets=offsets)
    return _stripe_frame(angles, m, background, phase, stripes=stripes, supersample=supersample)


def _reflection_angles(n, m, camera, axis, *, offsets=None):
    return _mesh_reflections(n, m, camera, _stripe_axes(camera, axis), offsets=offsets)


@lru_cache(maxsize=2)
def _mesh_ray_kernel(*, orthographic=False):
    """Check the packed and broadcast dot products independently for each lens."""
    from .raster import Camera, _sample_xy_jit, njit

    @njit(cache=True, boundscheck=True, error_model="numpy")
    def reflect(n, mask, forward, right, up, focal, offsets):
        # Orthographic samples share one direction. Walk the packed
        # buffer as a single row, without scanning the coverage mask.
        h, w = (1, len(n)) if focal is None else mask.shape
        k = 0
        for j in range(h):
            for i in range(w):
                if focal is None:
                    a, b, c = forward
                else:
                    if not mask[j, i]:
                        continue
                    if offsets.size:
                        sx, sy = _sample_xy_jit(i, j, offsets)
                    else:
                        sx, sy = _sample_xy_jit(i, j, None)
                    u = (sx - w / 2) / focal
                    v = (h / 2 - sy) / focal
                    a = forward[0] + u*right[0] + v*up[0]
                    b = forward[1] + u*right[1] + v*up[1]
                    c = forward[2] + u*right[2] + v*up[2]
                x, y, z = n[k, 0], n[k, 1], n[k, 2]
                length = max(np.sqrt(x*x + y*y + z*z), 1e-12)
                x /= length
                y /= length
                z /= length
                # The checked einsum reduces X and Z first and adds to +0.
                scale = 2. * (x*a + z*c + y*b + 0.)
                n[k, 0] = a - scale*x
                n[k, 1] = b - scale*y
                n[k, 2] = c - scale*z
                k += 1
        if k != len(n):
            raise ValueError("expected one normal per covered sample")

    if not hasattr(reflect, "py_func"):
        return None
    # A different einsum reduction can move a grazing stripe. Check the
    # compiled arithmetic against NumPy before using it on this build.
    cam = Camera(position=(1., 2., 3.), look_at=(0., 0., 0.), width=13, height=9,
                 ortho=4. if orthographic else None)
    mask = np.ones((cam.height, cam.width), bool)
    n = np.arange(3*mask.size, dtype=float).reshape(-1, 3) - mask.size
    offsets = _zebra_offsets(cam, 2, "rotated")
    expected = _reflected_rays(n, mask, cam, normalize=True, offsets=offsets)
    reflect(n, mask, cam.forward, cam.right, cam.up, cam.focal, offsets)
    return reflect if n.tobytes() == expected.tobytes() else None


def _mesh_reflections(n, m, camera, axes=None, *, offsets=None, overwrite=False):
    """Project still angles or reflect view rays. Only overwrite private XYZ samples."""
    from .raster import Camera
    from .surfacing import _probe_blocks

    step = _stripe_block_size(np.dtype(float).itemsize)
    # Borrowed orthographic normals share a single incident direction.
    # Private mesh draws can instead reuse storage one block at a time.
    if len(n) <= step or (not camera.perspective and not overwrite):
        rays = _reflected_rays(n, m, camera, normalize=True, offsets=offsets)
        return rays if axes is None else _stripe_angles(rays, axes)

    # Only the native projection guarantees a matching mask and sensor.
    # Read the mask once for perspective rays and skip it for parallel rays.
    if overwrite and type(camera) is Camera and n.shape[1:] == (3,):
        kernel = _mesh_ray_kernel() if camera.perspective else _mesh_ray_kernel(orthographic=True)
        if kernel is not None:
            args = (m, camera.forward, camera.right, camera.up, camera.focal,
                    np.empty(0) if offsets is None else offsets)
            if camera.perspective or axes is None:
                kernel(n, *args)
            if axes is None:
                return n
            out = n.reshape(-1)[:len(n)]
            for block in _probe_blocks(len(n), step):
                if not camera.perspective:
                    kernel(n[block], *args)
                # Finish both projections before overwriting any rays.
                out[block] = _stripe_angles(n[block], axes)
            return out

    # Recover sensor coordinates in mask order, even across row gaps.
    pixels = np.flatnonzero(m) if camera.perspective else None
    if axes is None:
        out = n if overwrite else np.empty_like(n, dtype=float)
    else:
        # Reflect a whole block before writing. Its angles take just one
        # slot per XYZ triple, so they cannot reach unread normals.
        out = n.reshape(-1)[:len(n)] if overwrite else np.empty(len(n))
    for block in _probe_blocks(len(n), step):
        sensor = None if pixels is None else np.divmod(pixels[block], m.shape[1])
        rays = _reflected_rays(n[block], None, camera, normalize=True, offsets=offsets, sensor=sensor)
        if axes is None:
            out[block] = rays
        else:
            _project_stripe_angles(rays, axes, out[block])
        del rays, sensor
    return out


def _reflected_rays(n, m, camera, *, normalize=False, offsets=None, first_row=0, sensor=None):
    """Reflect the camera rays about unit normals, normalizing interpolants if needed."""
    rays = np.empty_like(n, dtype=float)
    if normalize:
        # Use the output for unit normals until the dot products are ready.
        # Sum squares in XYZ order as in the three-component vector norm.
        x, y, z = n.T
        length = np.sqrt(x*x + y*y + z*z)
        np.maximum(length, 1e-12, out=length)
        for component, out in zip(n.T, rays.T):
            np.divide(component, length, out=out)
        n = rays
        del length
    d = camera.forward
    if camera.perspective:
        # Invert Camera.project at the sample. Only the reflected
        # ray's angle matters, so its length can vary across the sensor.
        if sensor is None:
            j, i = np.nonzero(m)
            if first_row:
                j += first_row
        else:
            j, i = sensor
        x, y = _sensor_coords(camera, i, j, offsets)
        del j, i
        d = np.empty(n.shape)
        for c in range(3):
            d[:, c] = camera.forward[c] + x * camera.right[c] + y * camera.up[c]
        del x, y
    # Keep the packed dot product's rounding, including at grazing angles.
    scale = np.einsum("...i,...i->...", n, d)
    scale *= 2.
    for component, direction, out in zip(n.T, d.T, rays.T):
        np.multiply(scale, component, out=out)
        np.subtract(direction, out, out=out)
    return rays


def _stripe_axes(camera, axis):
    # Nearly parallel axes can lose several digits in the projection.
    # Use extra precision where available for just this one light frame.
    ax = np.asarray(axis if axis is not None else camera.right, np.longdouble)
    length = np.linalg.norm(ax)
    if ax.shape != (3,) or not np.isfinite(length) or length == 0:
        raise ValueError("stripe axis must be a finite nonzero 3-vector")
    ax = ax / length
    up = camera.up - (camera.up @ ax) * ax
    if np.linalg.norm(up) < _STRIPE_PARALLEL:
        up = camera.right - (camera.right @ ax) * ax
    # Reorthogonalize before normalization. When the strip nearly
    # parallels camera up, scaling the small residual also magnifies
    # any component left along the strip, moving grazing reflections.
    up -= (up @ ax) * ax
    up /= np.linalg.norm(up)
    # A scalar cross product avoids array dispatch per light. Keep the
    # ray products and the byte keys in ZebraView in float64.
    x, y, z = ax
    a, b, c = up
    side = np.array([y*c - z*b, z*a - x*c, x*b - y*a], float)
    return up.astype(float), side


def _stripe_block_size(itemsize):
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # Keep the XYZ rays and one side projection local to a block.
    # The up projection can go straight into the final angles.
    return max(2, _BASIS_CACHE_MAX_ENTRY // (4 * itemsize))


def _project_stripe_angles(rays, axes, out, projected=None):
    up, side = axes
    np.matmul(rays, up, out=out)
    np.arctan2(out, rays @ side if projected is None else projected, out=out)


def _stripe_angles(refl, axes, projected=None):
    """Return per-ray angles, optionally reusing the strip's side projection."""
    from .surfacing import _probe_blocks

    up, side = axes
    step = _stripe_block_size(refl.itemsize)
    if len(refl) <= step:
        angles = refl @ up
        return np.arctan2(angles, refl @ side if projected is None else projected, out=angles)

    angles = np.empty(len(refl), dtype=np.result_type(refl, up, side))
    for block in _probe_blocks(len(refl), step):
        part = None if projected is None else projected[block]
        _project_stripe_angles(refl[block], axes, angles[block], part)
    return angles


def _stripe_phase(phase):
    if not isinstance(phase, Real) or not np.isfinite(phase):
        raise ValueError("stripe phase must be a finite angle in radians")
    return phase % (2 * np.pi)


def _stripe_gray(pattern, phase):
    # Leave the cached sweep pattern untouched. Keep the RGB arithmetic
    # in order since regrouping it can shift a quantized edge by a level.
    val = pattern + _stripe_phase(phase)
    np.sin(val, out=val)
    val *= 6.
    np.tanh(val, out=val)
    val *= .5
    val += .5
    val *= 200
    val += 40
    return val.astype(np.uint8)


# A uint16 phase index wraps at one revolution. A zero table entry
# signals an uncertain byte (the stripe itself ranges from 40 to 239).
_STRIPE_BINS = np.iinfo(np.uint16).max + 1
_PHASE_SCALE = _STRIPE_BINS / (2 * np.pi)
_PHASE_ROUNDOFF = 4 * np.finfo(float).eps


def _stripe_shift(phase):
    return np.uint16(round(float(_stripe_phase(phase)) * _PHASE_SCALE) % _STRIPE_BINS)


def _stripe_still(angles, stripes, phase):
    """Shade one image without compiling a sweep kernel or retaining phase bins."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    if angles.size < _STRIPE_BINS or not isinstance(stripes, Real):
        return _stripe_gray(stripes * angles, phase)

    # The scan kernel can round and look up a new density in one pass
    # if already compiled. Align the guards with the original pattern
    # so only the exact RGB calculation below needs to add the phase.
    kernel = _compiled_kernel(_scan_shading_kernel)
    _, table = _stripe_frame_table(phase, align=True)
    step = max(1, _BASIS_CACHE_MAX_ENTRY // (2 * angles.itemsize))
    gray = np.empty(len(angles), np.uint8)
    indices = None
    for start in range(0, len(angles), step):
        part = slice(start, start + step)
        pattern = stripes * angles[part]
        values = gray[part]
        if kernel is not None and _scan_indexable(pattern):
            if indices is None:
                indices = np.empty(len(pattern), np.intp)
            count = kernel(pattern, table, values, indices)
            uncertain = indices[:count]
        else:
            bins = _scan_bins(pattern)
            if bins is None:
                values[:] = _stripe_gray(pattern, phase)
                continue
            table.take(bins, mode="wrap", out=values)
            if not values.any():
                # The whole block falls on transitions. Skip the index array.
                values[:] = _stripe_gray(pattern, phase)
                continue
            uncertain = np.flatnonzero(values == 0)
        if uncertain.size == values.size:
            values[:] = _stripe_gray(pattern, phase)
        elif uncertain.size:
            values[uncertain] = _stripe_gray(pattern[uncertain], phase)
    return gray


@lru_cache(maxsize=1)
def _stripe_intervals():
    # Invert 140 + 100*tanh(6*sin(theta)) at each byte boundary.
    # A rising crossing includes equality. A falling one changes byte
    # strictly after the crossing, including at the half turn.
    levels = np.arange(41, 240)
    rising = np.arcsin(np.arctanh((levels - 140) / 100) / 6) * _PHASE_SCALE
    falling = _STRIPE_BINS // 2 - rising
    starts = np.concatenate((np.ceil(rising), np.floor(falling) + 1)).astype(np.intp)
    starts = np.sort(starts % _STRIPE_BINS)  # Level 140 starts at zero.
    lengths = np.diff(starts, append=_STRIPE_BINS)
    gray = _stripe_gray((starts + lengths // 2) / _PHASE_SCALE, 0.)
    return np.repeat(gray, lengths), starts, np.concatenate((rising, falling))


@lru_cache(maxsize=2)
def _stripe_table(*, centered=False):
    if centered:
        return _stripe_frame_table(0.)[1]
    return _stripe_window(0.)


@lru_cache(maxsize=1)
def _stripe_guard_turns():
    levels, starts, _ = _stripe_intervals()
    table = levels.copy()
    # Guard both sides of each change, including the wrap. Allow half
    # a bin per rounded phase plus one for floating-point error.
    for offset in (-2, -1, 0, 1):
        table[(starts + offset) % _STRIPE_BINS] = 0
    return np.tile(table, 2)


def _stripe_window(phase):
    # The fixed wide guard works at any shift. Two adjacent turns let
    # even a short scan wrap with a slice instead of shifting each bin.
    start = int(_stripe_shift(phase))
    return _stripe_guard_turns()[start:start + _STRIPE_BINS]


def _stripe_guard_bins(crossings, residual, max_residual=None):
    # For residual d in [-.5, .5], bin b covers b + d +/- .5. This
    # includes b itself, so its byte is safe unless the interval contains
    # a crossing. Guard the nearest bin to each crossing minus d, or both
    # neighbours at a tie. Negative indices wrap across zero.
    upper = crossings - residual
    lower = upper if max_residual is None else crossings - max_residual
    # Same four-error allowance as _stripe_lookup, now bounded by the
    # signed 32-bit range of the unwrapped source bins.
    error = _PHASE_ROUNDOFF * np.iinfo(np.int32).max
    return np.rint(lower - error).astype(np.intp), np.rint(upper + error).astype(np.intp)


def _stripe_frame_table(phase, *, align=False):
    """Guard just the source bins that can straddle a byte change at this phase."""
    scaled = float(_stripe_phase(phase)) * _PHASE_SCALE
    shift = round(scaled)
    levels, _, crossings = _stripe_intervals()
    low, high = _stripe_guard_bins(crossings, scaled - shift)
    if align and shift:
        # The entry at b must equal the guarded level at b + shift.
        # Rotate the levels while copying, and move both guards back
        # by the same integer offset as in _scan_guard.
        table = np.concatenate((levels[shift:], levels[:shift]))
        table[(low - shift).astype(np.uint16)] = 0
        table[(high - shift).astype(np.uint16)] = 0
        return np.uint16(0), table
    table = levels.copy()
    table[low] = 0
    table[high] = 0
    return np.uint16(shift % _STRIPE_BINS), table


@lru_cache(maxsize=1)
def _sweep_kernels():
    """Keep compilation optional for sweeps and repeated stills."""
    from .raster import njit

    @njit(cache=True)
    def lookup(bins, table, gray, uncertain):
        # Both tables already start at this frame's phase. The entire
        # uint16 range indexes one turn without per-sample wrapping.
        count = 0
        for j in range(len(bins)):
            value = table[bins[j]]
            gray[j] = value
            if value == 0:
                uncertain[count] = j
                count += 1
        return count

    @njit(cache=True)
    def resolve(gray, runs, base, k, shift, image):
        # The visible rays are packed in sensor order. Within a row
        # the samples belonging to each pixel are consecutive, even
        # across holes in the mask. Accumulate just one output row.
        h, w = image.shape[:2]
        sums = np.empty(w, np.int64)
        # Divide each rounded sum by the same area. Both fit in 16 bits,
        # so rounding the 32-bit reciprocal up adds less than 1/area
        # to the quotient. Its integer part is exact, even at multiples.
        area = k*k
        scale = ((1 << 32) + area - 1) // area
        n = 0
        for y in range(h):
            sums[:] = 0
            for a in range(k):
                for x in range(w):
                    size = runs[y*k + a, x]
                    if size == 0:
                        continue
                    # Numba specializes on None, so power-of-two grids
                    # keep just the original 2- and 4-sample fast paths.
                    if size == 2:
                        sums[x] += gray[n] + gray[n+1]
                    elif size == 4:
                        sums[x] += gray[n] + gray[n+1] + gray[n+2] + gray[n+3]
                    elif shift is None and size == 3:
                        sums[x] += gray[n] + gray[n+1] + gray[n+2]
                    elif shift is None and size == 5:
                        sums[x] += gray[n] + gray[n+1] + gray[n+2] + gray[n+3] + gray[n+4]
                    else:
                        for i in range(size):
                            sums[x] += gray[n+i]
                    n += size
            if shift is not None:
                for x in range(w):
                    for c in range(3):
                        image[y, x, c] = (base[c, y, x] + sums[x]) >> shift
            else:
                for x in range(w):
                    for c in range(3):
                        image[y, x, c] = ((base[c, y, x] + sums[x]) * scale) >> 32

    return (lookup, resolve) if hasattr(lookup, "py_func") else (None, None)


def _stripe_lookup(source, *, stripes=None):
    """Index constant-byte intervals, retaining exact inputs for transitions."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # Budget one bin for roundoff in converting radians to bins and
    # adding the phase (at most four float64 rounding errors). Avoid
    # building the table for a single frame or a short pattern.
    limit = 1 / (_PHASE_ROUNDOFF * _PHASE_SCALE)
    if source.size < _STRIPE_BINS or source.dtype != np.float64:
        return None
    # A view supplies angles instead of phases. Scaling the two extrema
    # as an array preserves dtype promotion and bounds either stripe sign
    # without materializing a full phase array.
    bounds = np.array([source.min(), source.max()])
    if stripes is not None:
        bounds = stripes * bounds
        if bounds.dtype != np.float64:
            return None
    peak = max(abs(bounds[0]), abs(bounds[1]))
    if not peak < limit:
        return None

    # Bound scratch space even on a flat mirror where every ray may
    # need the direct calculation. Narrow signed indices modulo one turn.
    step = max(1, _BASIS_CACHE_MAX_ENTRY // source.itemsize)
    # Round in float64, then use a smaller signed temporary when safe.
    kind = np.int32 if peak < np.iinfo(np.int32).max / _PHASE_SCALE else np.int64
    bins = np.empty(len(source), np.uint16)
    for start in range(0, len(source), step):
        part = slice(start, start + step)
        if stripes is None:
            scaled = source[part] * _PHASE_SCALE
        else:
            scaled = stripes * source[part]
            scaled *= _PHASE_SCALE
        np.rint(scaled, out=scaled)
        bins[part] = scaled.astype(kind)
        del scaled
    # Larger unwrapped phases still need the full two-bin guard.
    wide = kind == np.int64
    lookup, _ = _sweep_kernels()
    # A view already owns the angles. Avoid keeping another float per ray
    # or sharing mutable index scratch between concurrent requests.
    scratch = np.empty(min(step, len(bins)), np.intp) if lookup is not None and stripes is None else None

    def shade(phase):
        if wide:
            table = _stripe_window(phase)
        else:
            _, table = _stripe_frame_table(phase, align=True)
        gray = np.empty(len(bins), np.uint8)
        indices = scratch
        if lookup is not None and indices is None:
            indices = np.empty(min(step, len(bins)), np.intp)
        for start in range(0, len(bins), step):
            part = slice(start, start + step)
            values = gray[part]
            if lookup is None:
                values[:] = table[bins[part]]
                uncertain = np.flatnonzero(values == 0)
            else:
                count = lookup(bins[part], table, values, indices)
                uncertain = indices[:count]
            if uncertain.size:
                exact = source[part][uncertain]
                if stripes is not None:
                    exact = stripes * exact
                values[uncertain] = _stripe_gray(exact, phase)
        return gray

    return shade


def _sweep_grays(pattern, frames):
    """Reuse only constant-byte intervals. Shade transitions at the original angles."""
    shade = _stripe_lookup(pattern) if frames > 1 else None
    yield from _stripe_period(shade if shade is not None else partial(_stripe_gray, pattern), frames)


def _stripe_period(shade, frames):
    return (shade(2 * np.pi * i / frames) for i in range(frames))


def _stripe_totals(values, k, dtype):
    # Add contiguous rows first, then the k columns of each pixel.
    h, width = values.shape
    rows = values.reshape(h // k, k, width).sum(axis=1, dtype=dtype)
    sums = rows[:, ::k].copy()
    for i in range(1, k):
        sums += rows[:, i::k]
    return sums


@lru_cache(maxsize=1)
def _stripe_span_kernel():
    from .raster import njit

    @njit(cache=True)
    def fill(gray, ends, visible, color, rgb):
        r, g, b = color
        lo = n = 0
        for hi in ends:
            # Flat slices give the compiler contiguous triples with no
            # mask branch or coordinate calculation inside either loop.
            pixels = rgb[3*lo:3*hi]
            size = hi - lo
            if visible:
                values = gray[n:]
                for i in range(size):
                    v = values[i]
                    pixels[3*i] = v
                    pixels[3*i+1] = v
                    pixels[3*i+2] = v
                n += size
            else:
                for i in range(size):
                    pixels[3*i] = r
                    pixels[3*i+1] = g
                    pixels[3*i+2] = b
            visible = not visible
            lo = hi

    return fill if hasattr(fill, "py_func") else None


def _stripe_spans(mask, background):
    """Cache alternating background and visible runs in packed ray order."""
    if not mask.size or mask.dtype != np.bool_ or np.shape(background) != (3,):
        return None
    fill = _stripe_span_kernel()
    if fill is None:
        return None
    flat = mask.ravel()
    changes = np.empty(flat.size, bool)
    np.not_equal(flat[1:], flat[:-1], out=changes[:-1])
    changes[-1] = True
    # Even a finely perforated mesh should cost no more to keep than
    # the original mask. Check before allocating an index per span.
    if np.count_nonzero(changes) * np.dtype(np.intp).itemsize >= mask.nbytes:
        return None
    ends = np.flatnonzero(changes)
    ends += 1
    visible = flat[0]
    size = np.count_nonzero(flat)
    shape = mask.shape + (3,)
    color = np.clip(np.asarray(background, float), 0, 255).astype(np.uint8)
    # A new view may only render one still. Defer cold compilation until
    # the second frame and release the original mask after the first.
    first = None if fill.signatures else mask

    def render(gray):
        nonlocal first
        if gray.shape != (size,):
            raise ValueError("expected one stripe value per visible sample")
        initial = first
        if initial is not None:
            first = None
            return _stripe_rgb(gray, initial, color)
        image = np.empty(shape, np.uint8)
        fill(gray, ends, visible, color, image.ravel())
        return image

    return render


@lru_cache(maxsize=1)
def _stripe_subrow_kernel():
    from .raster import njit

    @njit(cache=True)
    def resolve(gray, ends, counts, starts, missing, color, w, rgb):
        # Each sensor row has its own cursor into the packed samples.
        # Keep these local so simultaneous sweeps can share the view.
        pos = starts.copy()
        sums = np.empty(w, np.int32)
        k = counts.shape[1]
        area = k*k
        scale = ((1 << 32) + area - 1) // area  # exact as in _sweep_kernels
        r, g, b = color
        half = area // 2
        lo = 0
        for t, hi in enumerate(ends):
            row = (lo // w)*k
            width = hi - lo
            pixels = rgb[3*lo:3*hi]
            lo = hi
            uncovered = missing[t]
            if uncovered == area:
                # No sample cursor moves across a background span.
                for i in range(width):
                    pixels[3*i] = r
                    pixels[3*i+1] = g
                    pixels[3*i+2] = b
                continue
            sums[:width] = 0
            for j in range(k):
                size = counts[t, j]
                if size == 0:
                    continue
                values = gray[pos[row+j]:]
                pos[row+j] += width * size
                # Constant strides let the compiler sum adjacent pixels
                # together on the common 2x2, 3x3 and 4x4 grids.
                if size == 1:
                    for i in range(width):
                        sums[i] += values[i]
                elif size == 2:
                    for i in range(width):
                        sums[i] += values[2*i] + values[2*i+1]
                elif size == 3:
                    for i in range(width):
                        sums[i] += values[3*i] + values[3*i+1] + values[3*i+2]
                elif size == 4:
                    for i in range(width):
                        sums[i] += values[4*i] + values[4*i+1] + values[4*i+2] + values[4*i+3]
                else:
                    for i in range(width):
                        total = 0
                        for a in range(size):
                            total += values[size*i+a]
                        sums[i] += total
            if uncovered == 0 or r == g == b:
                # All channels share a single rounded gray level.
                bias = uncovered*r + half
                for i in range(width):
                    v = ((sums[i] + bias) * scale) >> 32
                    pixels[3*i] = v
                    pixels[3*i+1] = v
                    pixels[3*i+2] = v
            else:
                red, green, blue = uncovered*r + half, uncovered*g + half, uncovered*b + half
                for i in range(width):
                    pixels[3*i] = ((sums[i] + red) * scale) >> 32
                    pixels[3*i+1] = ((sums[i] + green) * scale) >> 32
                    pixels[3*i+2] = ((sums[i] + blue) * scale) >> 32

    return resolve


def _stripe_subrow_spans(runs, color, k):
    """Group pixels with equal visible counts in *each* sensor subrow."""
    h, w = runs.shape[0] // k, runs.shape[1]
    if not runs.size or color.shape != (3,):
        return None
    changes = np.zeros((h, w), bool)
    for j in range(k):
        row = runs[j::k]
        changes[:, :-1] |= row[:, 1:] != row[:, :-1]
    changes[:, -1] = True  # a span cannot cross an output row
    # Short spans cost more to decode. Require the change bitmap and
    # span table together to fit in the space used by the dense counts.
    color = color.astype(np.uint8)
    index_bytes = np.dtype(np.intp).itemsize
    per_span = index_bytes + k + np.dtype(np.uint16).itemsize
    table_bytes = np.count_nonzero(changes)*per_span + h*k*index_bytes + color.nbytes
    if changes.nbytes + table_bytes >= runs.nbytes:
        return None

    ends = np.flatnonzero(changes)
    y, x = np.divmod(ends, w)
    counts = runs.reshape(h, k, w)[y, :, x]
    ends += 1
    # A 16x16 background pixel has 256 missing samples.
    missing = k*k - counts.sum(axis=1, dtype=np.uint16)
    totals = runs.sum(axis=1, dtype=np.intp)
    starts = totals.cumsum() - totals
    size = int(totals.sum())
    resolve = _stripe_subrow_kernel()

    def render(gray):
        if gray.shape != (size,):
            raise ValueError("expected one stripe value per visible sample")
        image = np.empty((h, w, 3), np.uint8)
        resolve(gray, ends, counts, starts, missing, color, w, image.ravel())
        return image

    return render


def _stripe_renderer(mask, background, supersample, *, sweep=False):
    """Resolve shaded samples, preserving distinct normals across creases."""
    k = int(supersample)
    if k == 1:
        if sweep:
            spans = _stripe_spans(mask, background)
            if spans is not None:
                return spans
        return lambda gray: _stripe_rgb(gray, mask, background)

    h, w = mask.shape[0] // k, mask.shape[1] // k
    area = k * k
    dtype = _stripe_sum_dtype(area)
    color = np.clip(np.asarray(background, float), 0, 255)
    # The packed kernel needs only the visible sample count per subrow.
    # A grid with 16-bit sums has at most 16 samples per subrow.
    if sweep and dtype == np.uint16:
        _, resolve = _sweep_kernels()
        if resolve is not None:
            subrows = mask.reshape(h*k, w, k)
            runs = subrows[:, :, 0].astype(np.uint8)
            for i in range(1, k):
                runs += subrows[:, :, i]
            if mask.dtype == np.bool_:
                spans = _stripe_subrow_spans(runs, color, k)
                if spans is not None:
                    return spans
            bg = np.empty((3, h, w), np.uint8)
            bg.transpose(1, 2, 0)[:] = color
            covered = runs.reshape(h, k, w).sum(axis=1, dtype=dtype)
            base = (area - covered) * bg + area // 2
            size = int(covered.sum())
            shift = area.bit_length() - 1 if area.bit_count() == 1 else None

            def packed(gray):
                if gray.shape != (size,):
                    raise ValueError("expected one stripe value per visible sample")
                image = np.empty((h, w, 3), np.uint8)
                resolve(gray, runs, base, k, shift, image)
                return image

            return packed

    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # Budget whole output rows for the sample bytes, column sums, pixel
    # sums and RGB planes. Keep the packed rays in sensor order across strips.
    row_bytes = w * (area + (k + 4) * dtype.itemsize)
    step = max(1, _BASIS_CACHE_MAX_ENTRY // max(1, row_bytes))
    color = color.astype(np.uint8)
    bg = np.broadcast_to(color, (h, w, 3)).transpose(2, 0, 1)
    # A constant gray background can go straight into uncovered samples.
    # Cache the three rounded background sums only for a sweep. A still
    # needs just the color until it resolves each strip.
    neutral = color.size and color.min() == color.max()
    fill = color.flat[0] if neutral else 0
    strips = []
    n = 0
    for y in range(0, h, step):
        part = slice(y, y + step)
        visible = mask[y*k:(y + step)*k]
        count = np.count_nonzero(visible)
        back = None if neutral or count == visible.size else bg[:, part]
        if sweep and count and back is not None:
            covered = _stripe_totals(visible, k, dtype)
            back = (area - covered) * back + area // 2
        strips.append((part, visible, slice(n, n + count), back))
        n += count

    def render(gray):
        if gray.shape != (n,):
            raise ValueError("expected one stripe value per visible sample")
        image = np.empty((h, w, 3), np.uint8)
        buffer = None
        for part, visible, rays, back in strips:
            count = rays.stop - rays.start
            if not count:
                if back is None:
                    image[part].fill(fill)
                else:
                    for channel in range(3):
                        image[part, :, channel] = back[channel]
                continue
            if count == visible.size:
                samples = np.asarray(gray[rays], np.uint8).reshape(visible.shape)
            else:
                if buffer is None:
                    # Only the final strip can be shorter than the others.
                    buffer = np.empty(visible.shape, np.uint8)
                samples = buffer[:len(visible)]
                samples.fill(fill)
                samples[visible] = gray[rays]
            sums = _stripe_totals(samples, k, dtype)
            if back is None:
                sums += area // 2
                sums //= area
                rgb = (sums, sums, sums)
            else:
                if sweep:
                    rgb = back + sums
                else:
                    rgb = (area - _stripe_totals(visible, k, dtype)) * back
                    sums += area // 2
                    rgb += sums
                rgb //= area
            for channel in range(3):
                image[part, :, channel] = rgb[channel]
            del rgb, sums
        return image

    return render


def _stripe_frame(angles, mask, background, phase, *, stripes=1, supersample=1):
    render = _stripe_renderer(mask, background, supersample)
    return render(_stripe_still(angles, stripes, phase))


def _stripe_rgb(gray, mask, background):
    # Applying the 2D mask to the whole RGB image would allocate pairs
    # of row and column indices for every visible pixel.
    img = np.empty(mask.shape + (3,), np.uint8)
    bg = np.clip(np.asarray(background, float), 0, 255)
    if bg.shape == (3,):
        for channel in range(3):
            img[..., channel] = bg[channel]
    else:
        img[:] = bg
    for channel in range(3):
        img[..., channel][mask] = gray
    return img


def curvature_image(mesh, camera, values, limit=None, background=(255, 255, 255)):
    """Per-vertex `values` (a curvature, a deviation) as colour over the
    shaded form: blue negative, white zero, red positive, clipped at
    `limit` (default the 98th percentile of |values|)."""
    from .raster import render, shade_image
    r = render(mesh, camera)
    g = shade_image(r, background=background).astype(float) / 255.0
    x = _pixel_interp(mesh, r, np.asarray(values, float))
    lim = float(limit if limit is not None else np.nanpercentile(np.abs(values), 98) or 1.0)
    t = np.clip(np.nan_to_num(x) / lim, -1, 1)
    red = np.array([0.80, 0.15, 0.12])
    blue = np.array([0.12, 0.30, 0.80])
    white = np.array([0.97, 0.97, 0.97])
    col = np.where(t[..., None] >= 0, white + t[..., None] * (red - white), white - t[..., None] * (blue - white))
    lum = g.mean(-1, keepdims=True)
    img = np.where(r["mask"][..., None], col * (0.45 + 0.55 * lum), g)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def quality_sheet(meshes, path, cameras, titles=None, reports=None, stripes=14, limit=None, caption=None):
    """One sheet: for each mesh (rows), zebra and curvature-deviation
    images through each camera (columns), the flaws ringed. `reports`:
    fairness() results, one per mesh (computed when missing)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not isinstance(meshes, (list, tuple)):
        meshes = [meshes]
    reports = reports or [fairness(m) for m in meshes]
    titles = titles or [f"#{i + 1}" for i in range(len(meshes))]
    nc = 2 * len(cameras)
    fig, axes = plt.subplots(len(meshes), nc, figsize=(3.4 * nc, 3.4 * len(meshes)), squeeze=False)
    for row, (m, rep, tt) in enumerate(zip(meshes, reports, titles)):
        dev = rep["curvature"]["deviation"]
        dev = np.where(rep["curvature"]["checked"], dev, 0.0)
        for k, cam in enumerate(cameras):
            z = zebra_image(m, cam, stripes)
            cimg = curvature_image(m, cam, dev, limit=limit or 0.06)
            for col, (img, kind) in enumerate(((z, "zebra"), (cimg, "curvature off its smooth self"))):
                ax = axes[row, 2 * k + col]
                ax.imshow(img)
                ax.set_axis_off()
                ax.set_title(f"{tt}: {kind}", fontsize=8)
                if col == 1:
                    for cl in rep["wobble"][:12]:
                        p = cam.project(np.asarray([cl["at"]], float))[0]
                        ax.add_patch(plt.Circle((p[0], p[1]), 14, fill=False, color="k", lw=0.8))
        s = rep["score"]
        axes[row, 0].text(0.0, -0.06, f"wobble {s['wobbleArea']:.0f} mm² in {s['wobbleClusters']} spots, "
                          f"RMS {s['wobbleRMS'] * 1000:.1f}/m; tight {s['tightArea']:.0f} mm²",
                          transform=axes[row, 0].transAxes, fontsize=8, va="top")
    if caption:
        fig.suptitle(caption, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
