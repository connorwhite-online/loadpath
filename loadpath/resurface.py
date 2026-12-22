"""Generated mesh in, a few faired patches out: `loadpath resurface`.

An image-to-3D mesh (Tripo, Meshy) settles what a picture cannot: depth,
the back, the proportions. It is not a surface: it is lumpy (the field it
was marched from is wrong smoothly, by 0.3-1% of the size), its edges are
melted and it is not quite symmetric. `loadpath surface` (subd.py) fits a
mesh to its own local scatter, which on such a mesh is the lumps. This is
the route a surfacing artist takes over a scan instead: read the intent,
then build few patches that follow the mesh loosely.

1. symmetry (symmetry.py): mirror planes and an axis of revolution, each
   accepted by a test against random planes. The mismatch between the
   mesh and its image measures the lumps (per side, mismatch / sqrt 2):
   the one noise number local scatter cannot give;
2. lines (featurelines.py): creases and ridges that stand out of what
   lumps of that size produce; lines a person marked (`lines=`) are taken
   as given and are not second-guessed;
3. families (families.py): which regions are a plane, a cylinder, a
   revolution, by model selection at the lumps' size; those are fitted
   to the ideal surface, not to the mesh;
4. cage (sparsecage.py): a symmetric all-quad layout with the fewest
   star points, loops on the lines, as dense as the form (not the lumps)
   needs. Where the box cage's search stops short of the form and its
   result fails the shape gate (a car body's arches and greenhouse), the
   quad_cage route's cage is laid and fitted too, and the result the
   source lies nearer is kept (`_quad_route_due`, `_closer`; the cage
   report's "routes" says what each gave);
5. fit (fairfit.py): least variation of curvature (what a highlight
   shows), the weight set by the measured lumps, exactly symmetric;
6. patches (subdlines.py, subdg2.py): bicubic rectangles along the cage's
   lines, curvature-continuous caps at star points; STEP;
7. gates: the Class-A check of the imported STEP faces (classa.check), the
   deviation to the mesh that came in (a result is NOT meant to sit on
   it: about the lumps' size away is right, several times that is a
   missed form), the shape gate (`shape_gate`: the SOURCE's surface,
   before any sealing, against the result, which a valid solid that lost
   a greenhouse or a figure's arms fails; "shapeGate" in the result) and
   the wall time.

Assumed: a closed mesh in mm (exterior.load_exterior first for a broken
one); lumps independent on the two sides of a mirror. Without a symmetry
the lump size comes from the families' residual or the fit's own
estimate, and the result is fairer but hardly closer to the intent
(measured: fairfit.py). Checked against benchmarks/generated.py (truth
known): see docs/RESURFACE.md for the table.
"""
import time

import numpy as np

TIME_GATE = 60.0          # s, end to end on 4 cores: the target asked for
FINE = 20000              # facets of the surface handed back (quads of the limit mesh), at least
SHAPE_SHARE = 0.01        # share of the source's surface the shape gate lets lie past its bound (the gate reads its p99)
SHAPE_SAMPLES = 30000     # samples of the source the shape gate reads (the p99's scatter is set by the lumps' count, not this)


def marked_lines(lines):
    """Lines a person marked, as featurelines.FeatureLine: each a dict
    {"points": [[x, y, z], ...], "kind": "crease" | "ridge" (default
    crease), "closed": bool (default: ends within a point spacing)} or a
    FeatureLine already."""
    from .featurelines import FeatureLine

    out = []
    for ln in lines or []:
        if isinstance(ln, FeatureLine):
            out.append(ln)
            continue
        P = np.asarray(ln["points"], float)
        step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        closed = bool(ln.get("closed", np.linalg.norm(P[0] - P[-1]) <= 1.5 * step))
        kw = dict(points=P, closed=closed, kind=ln.get("kind", "crease"), radius=float(ln.get("radius", 0.0)),
                  angle=float(ln.get("angle", 90.0)), confidence=1.0)
        try:
            out.append(FeatureLine(**kw, melt_ratio=0.0))
        except TypeError:
            out.append(FeatureLine(**kw))
    return out


def _coarse(mesh, sigma, floor=0.0):
    """The mesh at the edge length the lumps leave readable, for the line
    read: a crest's place is known no better than the lumps (featurelines
    measures about 2.5 sigma of position error at typical lumps), and its
    curvature fits cost with the vertex count (a 310k-face bottle: 50 s on
    the mesh as given, 12 s at 2.5 sigma edges, the same lines). The mesh
    as given when it is already that coarse, sigma is not known, or
    fast_simplification (the render extra) is not installed.

    `floor`: the closest the surface will be laid to the mesh
    (subd.pick_tolerance). A clean mesh has a mirror mismatch of 0.01-0.04
    mm, so sigma alone decimates nothing and a 350k-face car skin reads
    for 65 s; a crest's position is no better needed than the surface is
    laid, so the read scale follows max(sigma, floor). Measured: on the
    car skin the floor (0.28 mm, so 0.7 mm edges) is below the mesh's own
    1.3 mm edge, nothing is decimated there; decimating it to 2.5 / 4 mm
    edges reads 18 / 7 lines instead of 110 (a different, coarser answer),
    so the car's speed comes from featurelines' cost, not from here."""
    s = max(float(sigma or 0.0), float(floor or 0.0))
    if not s:
        return mesh
    h = 2.5 * s
    n = int(mesh.area / (np.sqrt(3.0) / 4.0 * h * h))
    if n >= 0.7 * len(mesh.faces):
        return mesh
    try:
        import fast_simplification
        import trimesh
    except ImportError:
        return mesh
    V, F = fast_simplification.simplify(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces), target_count=n)
    return trimesh.Trimesh(V.astype(float), F, process=True)


def edge_loops(cage):
    """The cage's closed edge loops that pass no star point: arrays of
    edge indices, each loop once."""
    from .subd import _twins

    Q, QE = cage.Q, cage.QE
    tq, tk = _twins(cage)
    tq, tk = tq.reshape(-1, 4), tk.reshape(-1, 4)
    seen = np.zeros(len(cage.E), bool)
    out = []
    for q0, k0 in np.argwhere(~seen[QE]):
        if seen[QE[q0, k0]]:
            continue
        es, h = [], (int(q0), int(k0))
        for _ in range(len(cage.E)):
            es.append(int(QE[h]))
            k1 = (h[1] + 1) % 4
            if cage.valence[Q[h[0], k1]] != 4:
                break
            h = (int(tq[h[0], k1]), (int(tk[h[0], k1]) + 1) % 4)
            if h == (int(q0), int(k0)):
                seen[es] = True
                out.append(np.asarray(es))
                break
    return out


def feature_cuts(H, C, mesh, families=None, lines=None):
    """The cage edges a patch must end at (bool per edge of H.cage): the
    closed edge loops where the form changes character, which is where a
    surfacer ends a primary surface and starts a blend. A loop is one when
    - the faces either side of it hold different regions of the families
      (a face holds a region that has a row of its limit samples or
      more; a face holding two is the blend between them, and differs
      from both), over most of its length, or
    - it runs along a feature line: every vertex of it within the line's
      own melt radius of the line.
    The limit surface is the same whatever the boundaries (rectangles meet
    C2 along a regular loop); what changes is that no single face runs
    flat, fillet, wall, which no fit makes a two-extrema curvature comb
    of because the form itself is not one. With cuts the rectangles are
    not merged across the star points' lines either (a band between two
    loops would run half round the form, wall, corner, wall). Assumed: a
    loop is a boundary as a whole or not at all (most of its edges
    decide). Measured the other way, every edge between differing faces
    cut (bench, typical, pitch 0.5, seed 0 / 1, faces with a wiggle):
    remote 3 / 1 for 10 / 0 by loops, bottle 10 for 12, mouse the same,
    at 76-81 faces on the remote for 46-58: not taken."""
    from scipy.spatial import cKDTree

    cage = H.cage
    cuts = np.zeros(len(cage.E), bool)
    loops = edge_loops(cage)
    if not loops:
        return cuts
    P = H.M @ C
    regions = getattr(families, "regions", None) if families is not None else None
    if regions is not None and len(regions) > 1:
        lab = np.asarray(families.labels)[cKDTree(np.asarray(mesh.triangles_center)).query(P)[1]]
        lab = lab[H.G].reshape(len(cage.Q), -1)
        # the regions a face holds: each with at least a row of the face's samples (a stray label is not a region)
        row = H.G.shape[1]
        face = np.stack([(lab == k).sum(axis=1) >= row for k in range(len(regions))], 1)
        # the two faces of every edge
        o = np.argsort(cage.QE.ravel(), kind="stable")
        two = (o // 4).reshape(-1, 2)
        differ = (face[two[:, 0]] != face[two[:, 1]]).any(axis=1)
        for es in loops:
            if differ[es].mean() > 0.5:
                cuts[es] = True
    marked = [ln for ln in (lines or []) if getattr(ln, "radius", 0) and len(ln.points) > 1]
    if marked:
        VL = _limit_of_vertices(H, P)
        for ln in marked:
            tree = cKDTree(_dense(np.asarray(ln.points, float), bool(ln.closed), 0.25 * float(ln.radius)))
            for es in loops:
                vs = np.unique(cage.E[es])
                if tree.query(VL[vs])[0].max() <= float(ln.radius):
                    cuts[es] = True
    return cuts


def _limit_of_vertices(H, P):
    """Limit point of every cage vertex (corner samples of the faces' grids)."""
    cage = H.cage
    out = np.zeros((cage.n, 3))
    G = H.G
    s = G.shape[1] - 1
    for k, (i, j) in enumerate(((0, 0), (s, 0), (s, s), (0, s))):
        out[cage.Q[:, k]] = P[G[:, i, j]]
    return out


def _dense(P, closed, step):
    """A polyline resampled no coarser than `step`."""
    if closed:
        P = np.concatenate([P, P[:1]])
    out = []
    for a, b in zip(P[:-1], P[1:]):
        k = max(int(np.ceil(np.linalg.norm(b - a) / max(step, 1e-9))), 1)
        out.append(a + (b - a) * (np.arange(k) / k)[:, None])
    return np.concatenate(out + [P[-1:]])


def _brep(cage, tolerance, g2=True, progress=None, mesh=None, families=None, lines=None):
    """The fitted cage as sewn faces: rectangles along its lines, else face
    by face (subd.export_surface's two routes, without its density loop).
    With `mesh` and families or lines, the rectangles also end on the
    loops where the form changes character (`feature_cuts`), when the
    layout takes them (`lay_out(cuts=)`)."""
    import inspect

    from OCP.BRepCheck import BRepCheck_Analyzer

    from . import subd

    Hp = subd.Hierarchy(subd.Cage(cage.V, cage.Q, sharp=cage.sharp), subd.LEVEL + 1)
    b, q = None, {}
    try:
        from .subdlines import lay_out
        kw, ncut = {}, 0
        if mesh is not None and "cuts" in inspect.signature(lay_out).parameters:
            cuts = feature_cuts(Hp, cage.V, mesh, families, lines)
            ncut = int(cuts.sum())
            if ncut:
                kw["cuts"] = cuts
        b, q = lay_out(Hp, cage.V, tolerance, progress=progress, g2=g2, merge=not kw, **kw)
        if b is None and kw:
            b, q = lay_out(Hp, cage.V, tolerance, progress=progress, g2=g2)
            ncut = 0
        q = dict(q, cutEdges=ncut)
        if b is not None:
            band = [x for x in b if x[0] == "band"]
            b = [x for x in b if x[0] != "band"]
            if band:
                bs, lay = subd.patches(Hp, cage.V, 3, irregular=7, refine=0)
                keep = set(band[0][1].tolist())
                sel = [k for k, c in enumerate(lay) if c[0] in keep]
                b += subd.pack(Hp, cage.V, [bs[k] for k in sel], [lay[k] for k in sel])
            q = dict(q, layout="lines")
    except Exception as e:                       # the layout is an optimisation; a solid is the deliverable
        b, q = None, {"layout": f"lines layout failed ({type(e).__name__}: {e})"}
    shape = free = None
    if b is not None:
        shape, free = subd.to_brep(b)
        if free or not BRepCheck_Analyzer(shape).IsValid():
            q = {"layout": f"faces (lines layout sews with {free} free edges)"}
            b = None
    if b is None:
        why = q.get("layout")
        bs, lay = subd.patches(Hp, cage.V, 3, irregular=7, refine=0)
        q = subd.patch_quality(Hp, cage.V, bs, lay)
        q["layout"] = why or "faces"
        b = subd.pack(Hp, cage.V, bs, lay)
        shape, free = subd.to_brep(b)
    return shape, int(len(b)), int(free), bool(BRepCheck_Analyzer(shape).IsValid()), q


def _layout_brep(cage, box, tolerance, samples, sigma, baseline, progress=None, mesh=None):
    """The box cage's rectangles on the fine cage's limit surface
    (subdlayout.lay_on), as (shape, faces, free, valid, quality) when it
    sews into a valid solid whose shape gate reads no worse than the limit
    surface's own (`baseline`) plus the tolerance, else (None, ..., why, None).
    The last item is (surfaces, n): the faces and the grid each is read on
    for the gates (16 points per fine cage edge, the level they were fitted
    at: OpenCascade's mesher at a tenth of the tolerance ran a 9 GB machine
    out of memory on the truck's six faces of 237k poles)."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    from . import subd
    from .subdlayout import LayoutError, lay_on, tessellate
    src = None
    if mesh is not None:
        # fitted to the mesh's own points (one per facet of S at the level the layout reads it), not to
        # S: S's comb (its span ripple) is not copied, and the crisp edges S rounds are read off the mesh
        # (car: input p99 0.99 -> 0.28 mm at 57k -> 128k poles; 11.7k poles unrefined already 0.83). A
        # point counts as missed only past S's own miss of it plus the tolerance. Drawn apart from the
        # gate's samples (seed 1), so the gate reads points the fit did not see
        import trimesh
        src = trimesh.sample.sample_surface(mesh, 256 * len(cage.Q), seed=1)[0]
    try:
        surfaces, rep = lay_on(cage, box, tolerance, source=src)
    except LayoutError as e:
        return None, None, None, None, f"refused: {e}", None
    shape, free = subd.to_brep(surfaces)
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    if free or not valid:
        return None, None, None, None, f"sews with {free} free edges, valid {valid}", None
    # what is delivered is the file: a solid valid in memory read back from STEP with one face invalid (a
    # generated pod, 2026-12-14: 6 faces, 11,400 poles, face 3 of 0.33 m^2), so the file is what is checked
    import os
    import tempfile
    from .step import write_step
    with tempfile.TemporaryDirectory() as tmp:
        wrote = write_step(shape, os.path.join(tmp, "layout.step"), verify=True, decimals=None, keep_readback=True)
    if not wrote.get("readBackValid"):
        bad = _brep_faults(wrote["readBackShape"]) if "readBackShape" in wrote else []
        said = "; ".join(f"face {f['face']} ({f['area']:.3g} mm^2): {', '.join(f['why']) or 'BRepCheck'}" for f in bad[:3])
        return None, None, None, None, f"its STEP reads back invalid{': ' + said if said else ''}", None
    side = max(max(r["edges"]) for r in rep["rectangles"])
    per_edge = np.sqrt(len(cage.Q) / len(box.Q))            # fine cage edges along one layout edge
    n = int(np.ceil(16 * side * per_edge)) + 1
    g = shape_gate(tessellate(surfaces, n), samples["X"], sigma, tolerance, samples["buried"])
    if progress:
        progress(f"coarse layout: {len(surfaces)} faces, {rep['poles']} poles, the source's p99 {g['lostP99']:.3f} mm "
                 f"off it (limit surface {baseline['lostP99']:.3f})")
    if g["lostP99"] > baseline["lostP99"] + tolerance:
        return (None, None, None, None,
                f"source p99 {g['lostP99']:.3f} mm against {baseline['lostP99']:.3f} on the limit surface", None)
    # the comb read at least once per fine cage edge across the largest face: the detail the form has
    grid = int(np.clip(np.ceil(side * per_edge), 12, 64))
    q = dict(layout="coarse", coarseLayout={k: rep[k] for k in ("faces", "layoutQuads", "layoutStars", "lines", "poles",
                                                                "toFine", "seconds")}, sourceP99=g["lostP99"], grid=grid)
    return shape, len(surfaces), 0, True, q, (surfaces, n)


def _brep_faults(shape):
    """The faces BRepCheck finds invalid, and what of each it finds: [{face (index, classa's order), area
    (mm^2), why: the wire checks that fail (IntersectWires, ClassifyWires, OrientationOfWires), "unorientable",
    "edge k invalid" for its edges that fail, "tolerance" where the face's exceeds its least edge's (BRepCheck
    asks it no larger), "self-intersecting" (BRepAlgoAPI_Check on the face alone)}]."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Check
    from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_Face, BRepCheck_NoError
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .classa import _topology
    an = BRepCheck_Analyzer(shape)
    out = []
    for i, f in enumerate(_topology(shape)[0]):
        if an.IsValid(f):
            continue
        why = []
        c = BRepCheck_Face(f)
        for name, st in (("IntersectWires", c.IntersectWires()), ("ClassifyWires", c.ClassifyWires()),
                         ("OrientationOfWires", c.OrientationOfWires())):
            if st != BRepCheck_NoError:
                why.append(f"{name} {str(st).split('.')[-1]}")
        if c.IsUnorientable():
            why.append("unorientable")
        ex, k, tols = TopExp_Explorer(f, TopAbs_EDGE), 0, []
        while ex.More():
            e = TopoDS.Edge(ex.Current())
            tols.append(BRep_Tool.Tolerance_s(e))
            if not an.IsValid(e):
                why.append(f"edge {k} invalid")
            ex.Next()
            k += 1
        if tols and BRep_Tool.Tolerance_s(f) > min(tols):
            why.append(f"tolerance {BRep_Tool.Tolerance_s(f):.3g} over its edges' {min(tols):.3g}")
        try:
            if not BRepAlgoAPI_Check(f, False, True).IsValid():
                why.append("self-intersecting")
        except Exception:                        # the check is a diagnosis, not the verdict
            pass
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        out.append(dict(face=i, area=float(g.Mass()), why=why))
    return out


def _failing_share(shape, quality):
    """The share of `shape`'s area on faces that fail the Class-A check `quality` (classa.check with
    detail): a face that wiggles, or one beside an edge that breaks G0, G1 or a stripe."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    from .classa import _edge_failures, _topology
    faces = _topology(shape)[0]
    area = []
    for f in faces:
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        area.append(float(g.Mass()))
    area = np.asarray(area)
    bad = {m["face"] for m in quality.get("faceMetrics", []) if m.get("wiggle")}
    crease = set(quality.get("creases") or [])
    live = [r for r in quality.get("edges", []) if r["edge"] not in crease]
    for rows in _edge_failures(live, quality["thresholds"]).values():
        for r in rows:
            bad.update(int(x) for x in r["faces"])
    return float(area[sorted(bad)].sum() / area.sum()) if len(bad) else 0.0


def _nearest(mesh, points):
    """Closest triangle points, distances and face numbers. libigl's AABB
    search avoids enumerating every triangle touched by a query box."""
    try:
        import igl
    except ImportError:
        import trimesh
        return trimesh.proximity.closest_point(mesh, points)
    squared, faces, closest = igl.point_mesh_squared_distance(
        np.ascontiguousarray(points, dtype=float), np.ascontiguousarray(mesh.vertices, dtype=float),
        np.ascontiguousarray(mesh.faces, dtype=np.int64))
    return closest, np.sqrt(np.maximum(np.asarray(squared).ravel(), 0)), np.asarray(faces).ravel()


def deviation(surface, mesh, n=SHAPE_SAMPLES, seed=0):
    """Signed distance from the result to the mesh that came in, mm (+
    outside it): {"rms", "p99", "max", "mean"} over samples of the result."""
    import trimesh

    P, _ = trimesh.sample.sample_surface(surface, n, seed=seed)
    q, d, tri = _nearest(mesh, P)
    s = np.sign(np.einsum("ij,ij->i", P - q, mesh.face_normals[tri]))
    d = d * np.where(s == 0, 1.0, s)
    return dict(rms=float(np.sqrt((d ** 2).mean())), p99=float(np.percentile(np.abs(d), 99)),
                max=float(np.abs(d).max()), mean=float(d.mean()))


def shape_limit(share=SHAPE_SHARE):
    """How many noise RMS (tau, `shape_gate`) the source may lie off a
    result that carries its form, on all but `share` of its surface:
    20/3 at 1%. Gauss's inequality (1823): an error with one mode, at
    zero, and second moment tau^2 lies past k tau on at most 4 / (9 k^2)
    of the surface, whatever its tails, so k = sqrt(4 / (9 share)). No
    Gaussian tail is assumed: the bench's rough meshes are heavier-tailed
    than lumps alone (a lean of the whole form, melted edges; p99 / RMS
    of the source's distance 3.0-3.1 for a Gaussian's 2.6) and their
    sigma reads 0.72-0.76 mm for 0.9 in the field, so a Gaussian p99 of
    sigma (2.58 tau, 2.9-3.3 with its sampling scatter at 200-1000
    lumps) fails good fits that measure 3.3-3.8 tau."""
    return float(np.sqrt(4.0 / (9.0 * float(share))))


def _normal_p99(share=SHAPE_SHARE):
    """The deviations a normal passes, either way, on `share` of its draws: 2.58 at 1%."""
    from statistics import NormalDist
    return NormalDist().inv_cdf(1.0 - 0.5 * float(share))


def source_samples(source, skin=None, probe=None, n=SHAPE_SAMPLES, seed=0):
    """Samples of the source's outer surface for `shape_gate`, and the
    share of the source's samples left out (`buried`). Not sealed
    (`skin` None): all of it. Sealed: the samples outside the skin, and
    those under it within the probe's radius (`probe`: the seal's
    "reach", the ball's radius or, for a union of closed parts sealed
    with no ball, the pitch the skin was marched at). Deeper in, no ball
    of that radius resting on the skin reaches a point (a cabin behind
    the glass, an engine bay, the end of an arm inside the body), and no
    surface of the skin is meant to carry it; a gap the ball bridged lies
    within its radius, so what the seal swallowed (a figure's arms under
    an 8 mm probe) still counts against the result, and so does anything
    the skin left outside (a fin thinner than its grid), however far. A
    sample is outside when the skin's winding number there is under a
    half (libigl; without it, when it lies on the outward side of its
    closest triangle, which misreads samples whose closest point is on a
    crease: 128 of a figure's 30,000, all deep in its neck)."""
    return _sample_distances(source, skin, probe, n, seed)[:2]


def _sample_distances(source, skin, probe, n=SHAPE_SAMPLES, seed=0, walls=None):
    """Keep the distances measured to select exposed samples. The first
    seal gate uses exactly those triangles and points, in the same order.
    `walls`: the seal's report's, when it filled a room: a sample inside
    the skin that bounds the room (`envelope.room_walls`) is buried at
    any depth."""
    import trimesh

    # Same area-weighted draw as trimesh.sample_surface, but a dense upload
    # needs only one weight per face, not edge vectors for every triangle.
    V, F = np.asarray(source.vertices, float), np.asarray(source.faces)
    area = np.empty(len(F))
    for start in range(0, len(F), 65536):
        batch = slice(start, start + 65536)
        area[batch] = trimesh.triangles.area(V[F[batch]])
    np.cumsum(area, out=area)
    rng = np.random.default_rng(seed)
    T = V[F[np.searchsorted(area, rng.random(int(n)) * area[-1])]]
    uv = rng.random((len(T), 2, 1))
    flip = uv.sum(axis=1).ravel() > 1
    uv[flip] = 1 - uv[flip]
    X = T[:, 0] + ((T[:, 1:] - T[:, :1]) * uv).sum(axis=1)
    if skin is None or not probe:
        return X, 0.0, None
    q, d, tri = _nearest(skin, X)
    try:
        import igl
        out = np.asarray(igl.fast_winding_number(np.asarray(skin.vertices, float), np.asarray(skin.faces, np.int64), X)) < 0.5
    except ImportError:
        out = np.einsum("ij,ij->i", X - q, skin.face_normals[tri]) > 0
    reach = d <= float(probe)
    if walls:
        from .envelope import room_walls
        inside = np.flatnonzero(reach & ~out)
        reach[inside[room_walls(source, X[inside], walls)]] = False
    reach |= out
    return X[reach], float(1.0 - reach.mean()), d[reach]


def shape_gate(surface, X, sigma, tolerance, buried=0.0, share=SHAPE_SHARE, features=False):
    """Does the result still carry the source's shape? The distance from
    samples `X` of the source's surface (`source_samples`) to `surface`
    (the result), against what the noise model allows.

    A result that carries the form leaves the source off it by the lumps
    it did not follow and its own form error: d = (I - S) lumps - bias,
    second moment tau^2 <= sigma^2 + tolerance^2 (sigma the lumps' RMS,
    a share phi <= 1 of it left; the tolerance the RMS form error the
    cage was laid to; the two independent). The gate fails when more
    than `share` of the source lies past `shape_limit` tau of the result
    (its p99 does): the bound holds for any one-moded error about the
    form (Gauss's inequality), so what lies past it is form the result
    does not have. A tolerance floor keeps tau above a clean mesh's
    facets (the cage's tolerance is never under subd.pick_tolerance).

    Returns {lostP99, lostRms (mm), lostShare (the share past the
    bound), noise (tau, mm), sigma, tolerance, ratio (lostP99 / tau),
    limit (the bound / tau), pass, samples, buried (`source_samples`)}.

    With `features`, also a feature lost in one place, which the p99
    over the whole surface lets through when it is under `share` of it
    (a leg drawn to a cone, a neck's end face rounded off):
    `lost_features`, in "features" (each one's area, centre and largest
    miss) with "wavelength" the lumps' it read; the gate fails on any.

    Checked against (2026-12-12, resurface at a517d84, tau from the run's
    sigma and tolerance): bench mouse, bottle, remote at typical lumps,
    seed 0: 2.3, 2.7, 2.7 tau, nothing past the bound; at rough lumps
    3.3, 3.3, 3.8 (the same measure on that commit's STEPs); the car's
    clean form as its own input 1.2; the noisy car whose box cage lost
    the greenhouse and arches 14.2 (15% of the source past the bound); a
    generated figure (welded GLB, an 8 mm seal probe, a spindle out) 118
    (54%)."""
    q, d, tri = _nearest(surface, X)
    g = _distance_gate(d, sigma, tolerance, buried, share)
    if features:
        bound = shape_limit(share) * float(np.hypot(float(sigma or 0.0), float(tolerance)))
        side = np.sign(np.einsum("ij,ij->i", np.asarray(X, float) - q, np.asarray(surface.face_normals)[tri]))
        lost, w = lost_features(X, side * d, bound)
        g.update(features=lost, wavelength=None if w is None else round(w, 2))
        g["pass"] = bool(g["pass"] and not lost)
    return g


def whole_symmetries(mesh, syms, floor, n=SHAPE_SAMPLES):
    """The symmetries of `syms` (symmetry.find_symmetries) that `mesh` carries over its whole surface, and
    the others with their gate: (held, [(symmetry, gate)]). find_symmetries reads a plane robustly, so a
    detail on one side only does not drag it, and a plane that matches all but a neck on one end, legs
    underneath or bosses on one wall passes its test; held exactly by the cage and the fit, such a plane
    averages the detail with empty space (a pod-like box: a mirror at x = 0 read past its neck and one
    at z = 140 past its legs, 2026-12-14: the neck faired to a blob, p99 36 mm for a 24 mm bound, and on
    a generated pod its legs drawn to cones). The test is the shape gate on the image: the mesh's samples
    mirrored (an axis: turned by pi) and their distance to the mesh, the difference of two lump fields,
    second moment 2 sigma^2 (sigma the symmetry's own `noise`) plus the facets' `floor`, past the bound
    on no more than its share and no feature lost. Its sigma stays the lumps' reading either way: the
    matching part measures them.

    A lost feature (`lost_features`) is looked for past a normal's p99 (2.58 deviations), not past the gate's bound:
    the size of a place, not its height, tells form from lumps there. A smooth Gaussian field's crest h
    past u deviations is 4 pi sigma_g^2 h / u in area and h is exponential of mean 1 / u, so one over a
    period square (4 pi^2 sigma_g^2) has the odds exp(-pi u^2), 1e-9 at 2.58. Checked against (2026-12-22):
    the bench's mouse, bottle and remote at three lump levels, two draws each: none of their 28 true planes
    and axes has such a place, the mouse's false fore-aft plane at rough lumps (noise 1.03 for 0.71 mm) has
    one of 330 mm^2; an SO-ARM101 under arm at 0.40 mm lumps, whose top and bottom end in different
    chamfers and pads, has four of 150 to 480 mm^2 for that plane and none past the gate's bound, and
    holding it cost 0.10 mm RMS to the truth (0.485 for 0.389)."""
    X = source_samples(mesh, n=n)[0]
    held, unheld = [], []
    normals = np.asarray(mesh.face_normals)
    for sym in syms:
        Y = sym.image(X)
        q, d, tri = _nearest(mesh, Y)
        g = _distance_gate(d, np.sqrt(2.0) * float(sym.noise), floor, 0.0)
        bound = _normal_p99() * float(np.hypot(np.sqrt(2.0) * float(sym.noise), floor))
        lost, w = lost_features(Y, np.sign(np.einsum("ij,ij->i", Y - q, normals[tri])) * d, bound)
        g.update(features=lost, wavelength=w)
        g["pass"] = bool(g["pass"] and not lost)
        (held.append(sym) if g["pass"] else unheld.append((sym, g)))
    return held, unheld


def lump_wavelength(X, z):
    """The lumps' wavelength (their spectrum's knee, mm) from `z`, the
    source's signed distance off a result that carries its form at its
    samples `X`: the robust semivariogram of z (fairfit._variogram)
    matched to the lumps' model, sigma^2 (1 - exp(-(pi r / wavelength)^2))
    for the covariance exp(-r^2 / (4 sigma_g^2)), sigma_g = wavelength /
    (2 pi) (generated._degrade, fairfit._lump_fields), over wavelengths
    from two sample spacings to a third of the size. The residual, not
    fair_fit's reading: a lean of the whole form (the warp) pulls the
    mirror images' mismatch toward the longest lags, and fair_fit read
    317 mm for a pod-like part's 59 mm lumps. Checked against
    (2026-12-14): the pods of `lost_features`, 59.8 and 58.6 mm lumps,
    off their in-place grown results: 62 and 68 mm; off the clean form:
    57 mm."""
    from scipy.spatial import cKDTree
    from .fairfit import _best_wavelength, _match, _variogram

    X, z = np.asarray(X, float), np.asarray(z, float)
    s = float(cKDTree(X).query(X, k=2)[0][:, 1].mean()) * 2.0
    size = float(np.linalg.norm(np.ptp(X, axis=0)))
    lags = np.geomspace(s, size / 4.0, 16)
    mid = np.sqrt(lags[1:] * lags[:-1])
    g = _variogram(X, z[:, None], lags, np.random.default_rng(0), m=3000)[:, 0]
    ws = np.geomspace(2.0 * s, size / 3.0, 24)
    fits = [_match(g, 1.0 - np.exp(-(mid * np.pi / w) ** 2)) for w in ws]
    return _best_wavelength(ws, np.array([f[1] for f in fits]), np.array([f[0] for f in fits]))[1]


def lost_features(X, z, bound):
    """The places where the source lies past the shape gate's `bound` off
    the result (`z`: each sample's signed distance, `X`: the samples)
    over more of it than a lump reaches: ([{area (mm^2), centre, max
    (mm)}], largest first; the lumps' wavelength read, `lump_wavelength`,
    or None where too little was past the bound to need it, or most of
    the source was, which the p99 fails and which leaves no lumps to read
    it from). One lump's crest lies within half its period, a disc wavelength
    / 2 across, pi wavelength^2 / 16 of the surface, and above u RMS a
    smooth Gaussian field's crests average 4 pi sigma_g^2 / u^2 =
    wavelength^2 / (pi u^2) (Adler 1981, from its second spectral moment
    1 / (2 sigma_g^2)): under a hundredth of wavelength^2 at the bound's
    6.7. The samples past the bound, joined where two lie within two
    sample spacings (area per sample 4 x the mean nearest-neighbour
    distance squared, a uniform draw's), make one place each; a place
    over wavelength^2, a whole period square and five crests' discs, is
    form the result does not have. Assumes the samples finer than the
    lumps (spacing under a quarter wavelength: 30,000 samples on the
    bench's forms and a 560 mm pod give 1 and 6 mm for 12 and 60 mm
    lumps).

    Checked against (2026-12-14): a pod-like box with a neck, two legs
    and four bosses at 3.6 mm lumps (wavelength 60 mm), its in-place
    grown result passing the p99 (20.4 mm for a 23.9 mm bound, 0.77%
    past it): the neck's end face, 8,000 mm^2 past the bound and 52.6 mm
    off at most, the next places 400 and 110 mm^2."""
    from scipy.spatial import cKDTree
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    X, z = np.asarray(X, float), np.asarray(z, float)
    d = np.abs(z)
    past = np.flatnonzero(d > float(bound))
    if len(past) <= 4:                  # the least wavelength read is two spacings: four samples' area
        return [], None
    within = np.flatnonzero(d <= float(bound))      # the lumps, read where the result carries the form
    if len(within) < len(past):         # most of the source missed: the p99 fails it, and no lumps are carried to read
        return [], None
    each = 4.0 * float(cKDTree(X).query(X, k=2)[0][:, 1].mean()) ** 2
    wavelength = lump_wavelength(X[within], z[within])
    least = float(wavelength) ** 2
    if len(past) * each <= least:
        return [], wavelength
    pairs = cKDTree(X[past]).query_pairs(2.0 * np.sqrt(each), output_type="ndarray")
    n = len(past)
    A = (sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs)
         else sp.coo_matrix((n, n)))
    _, lab = connected_components(A, directed=False)
    out = []
    for c in np.flatnonzero(np.bincount(lab) * each > least):
        own = past[lab == c]
        out.append(dict(area=round(len(own) * each, 1), centre=[round(float(v), 2) for v in X[own].mean(0)],
                        max=round(float(d[own].max()), 3)))
    return sorted(out, key=lambda f: -f["area"]), wavelength


def _with_folds(gate, fit):
    """The shape gate failed where the fit left its limit surface folded over (fair_fit's "folds",
    subd._folds: a fine quad turned past 60 degrees from its neighbours across a smooth edge): a surface
    that covers some of space twice is no solid's boundary, whatever its distance to the source. A box
    cage of 304 quads on a pod-like box with 130 mm legs, 2026-12-14: 2 folds left, its legs drawn to
    spikes with a fin of doubled surface between them (23 cm^3 inside it twice), while the source lay
    within 13.6 mm of it for a 26 mm bound."""
    n = int((fit or {}).get("folds") or 0)
    if not n:
        return gate
    return dict(gate, folds=n, **{"pass": False})


def _folds_said(g):
    return f", its fit folds over at {g['folds']} faces" if g.get("folds") else ""


def _lost_said(g):
    """", a feature lost (...)" for a progress line, or nothing."""
    f = g.get("features") or []
    if not f:
        return ""
    return (f", {len(f)} feature{'s' if len(f) > 1 else ''} lost (the largest {f[0]['area']:.0f} mm^2 about "
            f"{tuple(round(v) for v in f[0]['centre'])}, {f[0]['max']:.1f} mm off)")


def _distance_gate(d, sigma, tolerance, buried, share=SHAPE_SHARE):
    tau = float(np.hypot(float(sigma or 0.0), float(tolerance)))
    k = shape_limit(share)
    p = float(np.percentile(d, 100.0 * (1.0 - share)))
    return dict(lostP99=round(p, 4), lostRms=round(float(np.sqrt((d ** 2).mean())), 4),
                lostShare=round(float((d > k * tau).mean()), 4), noise=round(tau, 4),
                sigma=round(float(sigma or 0.0), 4), tolerance=round(float(tolerance), 4),
                ratio=round(p / tau, 2), limit=round(k, 2), samples=int(len(d)), buried=round(float(buried), 3),
                **{"pass": bool(p <= k * tau)})


def _with_shape(quality, gate):
    """The shape gate's verdict in the Class-A report (classa.check's
    dict), so its "pass" is never true for a result that lost the shape:
    quality["shapeGate"], a "shape" failure first in "failures" and a count in
    counts["fail"] when it fails. A report that could not grade (pass
    None) is left as it is."""
    if not isinstance(quality, dict) or quality.get("pass") is None:
        return quality
    quality["shapeGate"] = bool(gate["pass"])
    fail = (quality.get("counts") or {}).get("fail")
    if isinstance(fail, dict):
        fail["shape"] = int(not gate["pass"])
    if not gate["pass"]:
        quality["pass"] = False
        row = dict(metric="shape", value=gate["ratio"], limit=gate["limit"], unit="x noise",
                   lostP99=gate["lostP99"], lostShare=gate["lostShare"])
        if gate.get("features"):
            row["features"] = gate["features"]
        quality["failures"] = [row] + list(quality.get("failures") or [])
    return quality


def _quad_route_due(crep, gate, tol):
    """Whether the box cage is to be tried against the quad_cage route's
    (`sparsecage`, `route="quad_cage"`): all three of the box route
    taken, its search stopped short of the form it was laid on (not
    converged, and its estimated RMS form error, `formError`, over the
    tolerance the cage was laid to: the form missed on the whole, not a
    few faces over), and its result failing the shape gate. Not on
    `converged` alone: the bench's three forms all stop with faces still
    over (the bottle at 400 quads, 0.13 mm for 0.14) and carry the shape.
    Not on the gate alone: a cage that met the skin it was laid on and
    still lost the source lost it in the seal, which no cage of that skin
    gives back."""
    return bool(crep.get("route") == "box" and not crep.get("converged", True)
                and float(crep.get("formError") or 0.0) > float(tol) and not gate["pass"])


def _grown(first, laid, skin_gate, mesh, why, progress, cap=None, inset=None):
    """The quad_cage route's cage laid again, finer where its result misses the skin (`mesh`) by more than
    the shape gate's bound: each cage laid, as (cage, report, fit report, surface, gate). It stops, and says
    which (`progress`), when a cage that keeps the mesh's handles passes the gate, the cage reaches `cap`
    quads (sparsecage.QUADS_DENSE), the field asks no more quads than the round before, no layout is found,
    or two rounds running miss the skin by no less than the best before them (one may not: Instant Meshes'
    rows fall differently at each count, sparsecage._quad_route). No count of rounds is set: the field
    grows every round and the cap ends it. `first`: the route's own result (`laid`'s tuple).

    Where the result misses (subd.deviation, both ways: the skin's samples off the limit surface and the
    limit points off the skin) the edge is cut by subdsize.finer_where_missed, aimed at nine tenths of the
    gate's bound, at most halved a round. The rate is the one subd.surface_mesh uses for a feature
    narrower than a face, 2, until two rounds measure it (clipped to 2-4). The cage's quad count then
    follows the field. With `inset` (resurface's: `_inset_cage`, then fitted and gated as `laid` does) a
    round first grows the cage in place, a ring of quads inset where it misses, and lays it afresh only
    where no clean edit comes out: everything that does not miss keeps its faces, so the mesh's handles
    are kept and flat walls are not laid finer (a pod-like box with a neck, legs and bosses, 3.6 mm
    lumps, on 4 cores: 474 -> 564 quads in one round, p99 20.4 mm for a 23.9 mm bound, 331 s in all,
    G1 breaks 6, kinks 3, wiggle faces 63; laid afresh, 474 -> 479 -> 579 quads, p99 16.0 mm, 682 s,
    25, 18 and 58, but 12 Class-A creases to the inset cage's 1: the found lines laid as creases on the
    inset cage, as the fresh lay lays them, put G1 back to 25 and kinks to 21, so they are not). A cage that loses one of the mesh's handles (sparsecage._layout_rank) is drawn
    again at that size with the next seeds, up to sparsecage.DRAWS draws as the route's own growing step
    lays; it is not a result, so it neither passes nor counts toward the stall, and where every draw
    loses one the growth goes on from the closest. The search that laid `first` stops on its RMS estimate
    of the form error, which a loss over a small share of the surface does not move: a lost leg or neck,
    or flat walls rounded off (a generated pod, 2026-12-13: 66 quads at 2.1 mm estimated for a 2.1 mm
    tolerance, p99 89.6 mm; grown, 33.0 mm at 385 quads, 28.3 at 532, 25.5 at 924 for a 24.3 mm bound,
    then 24.0 at 1375 with a handle lost)."""
    from . import sparsecage, subd, subdsize

    cap = sparsecage.QUADS_DENSE if cap is None else int(cap)
    area = float(mesh.area)
    prev, size, hist, asked = first, None, [], 0

    def stop(reason):
        if progress:
            progress(f"growth stopped: {reason}")

    def whole(r):
        return r[1].get("handles") is not False

    while True:
        c, g = prev[0], prev[4]
        if whole(prev):
            if g["pass"]:
                return stop(f"the shape gate passes at {len(c.Q)} quads")
            hist.append((len(c.Q), skin_gate(prev[3], g)["lostP99"]))
            if len(hist) >= 3 and min(hist[-1][1], hist[-2][1]) >= min(h_[1] for h_ in hist[:-2]):
                return stop(f"two rounds running miss the skin by no less than {min(h_[1] for h_ in hist[:-2]):.2f} "
                            "mm (p99) before them")
        if len(c.Q) >= cap:
            return stop(f"{len(c.Q)} quads reach the cap of {cap}")
        rate = 2.0
        if len(hist) >= 2 and hist[-2][1] > hist[-1][1] > 0 and hist[-1][0] > hist[-2][0]:
            rate = float(np.clip(2.0 * np.log(hist[-2][1] / hist[-1][1]) / np.log(hist[-1][0] / hist[-2][0]), 2.0, 4.0))
        H = subd.Hierarchy(subd.Cage(c.V, c.Q, sharp=c.sharp), subd.LEVEL)
        _, (d1, d2, Xc) = subd.deviation(H, c.V, mesh)
        bound = float(g["limit"]) * float(g["noise"])
        if inset is not None and whole(prev):
            got = inset(prev, H, d1, d2, Xc, 0.9 * bound)
            if got is not None:
                if progress:
                    progress(f"grew the quad_cage cage in place where it misses the skin by over {0.9 * bound:.2f} mm: "
                             f"{len(c.Q)} -> {len(got[0].Q)} quads")
                yield got
                prev = got
                continue
        h = (np.full(len(mesh.vertices), np.sqrt(area / len(c.Q))) if size is None
             else size["h"] * np.sqrt(size["faces"] / len(c.Q)))
        h = subdsize.finer_where_missed(mesh, h, np.concatenate([Xc, H.M @ c.V]), np.concatenate([d2, d1]),
                                        0.9 * bound, rate)
        size = subdsize.for_field(mesh, h, budget=cap)
        if size["faces"] <= max(len(c.Q), asked):
            return stop(f"the field asks ~{size['faces']} quads, no more than the {max(len(c.Q), asked)} before")
        asked = size["faces"]
        if progress:
            progress(f"growing the quad_cage cage where it misses the skin by over {bound:.2f} mm: {len(c.Q)} -> "
                     f"~{size['faces']} quads (rate {rate:.1f})")
        draws = []
        for seed in range(sparsecage.DRAWS):
            try:
                got = laid("quad_cage", why, size=dict(size, seed=seed))
            except (sparsecage.LayoutRejected, subd.CageTopologyError, ValueError) as e:
                if not draws:
                    return stop(f"no layout at ~{size['faces']} quads ({type(e).__name__}: {e})")
                break
            yield got
            draws.append(got)
            if whole(got):
                break
            if progress and seed + 1 < sparsecage.DRAWS:
                progress(f"the grown cage of {len(got[0].Q)} quads lost one of the mesh's handles: drawn again "
                         f"(seed {seed + 1})")
        prev = next((d for d in draws if whole(d)), None)
        if prev is None:
            prev = min(draws, key=lambda d: skin_gate(d[3], d[4])["lostP99"])
            if progress:
                progress(f"every draw at ~{size['faces']} quads lost a handle; grown on from the closest "
                         f"({len(prev[0].Q)} quads)")


def _inset_cage(c, H, d1, d2, X, aim, mesh, data, tol):
    """The fitted cage `c` grown in place where its limit surface misses `mesh` by more than `aim` (`H`: its
    hierarchy, d1, d2, X: subd.deviation's), as the printed-part path repairs a fitted cage (subdedit): a
    ring of quads inset in those faces, the control points within subdedit.RINGS faces of it fitted again
    (`data`: mesh samples) and every other face, control point and star point kept, so the mesh's handles
    are kept too. Returns (cage, faces inset), or None where no clean outline comes out, a vertex is left
    on two faces, or the edit folds the surface."""
    from . import subd, subdedit

    faces, _ = subdedit.coarse_faces(H, c.V, d1, d2, X, np.zeros(len(d1), bool), aim)
    if not len(faces):
        return None
    got = subdedit.inset(c.V, c.Q, faces)
    if got is None:
        return None
    V, Q, touched = got
    c2 = subd.Cage(V, Q, sharp=subd.carry(c.V, c.sharp, V))
    if (np.bincount(c2.Q.ravel(), minlength=c2.n) < 3).any():
        return None
    H2 = subd.Hierarchy(c2, H.level)
    try:
        subdedit.refit(c2, H2, mesh, touched, data, settle=float(tol) / 50)
    except (ValueError, RuntimeError):
        return None
    if subdedit._new_folds(H2, c2.V, H, c.V):
        return None
    return c2, int(len(faces))


def _closer(new, old):
    """`new` (a shape gate's report) is the better result than `old`: it
    passes where `old` fails, or neither passes and the source lies nearer
    it (the p99). Where both pass `old` (the box cage: symmetric, fewer
    faces) stays."""
    if bool(new["pass"]) != bool(old["pass"]):
        return bool(new["pass"])
    return not old["pass"] and new["lostP99"] < old["lostP99"]


def _route_entry(rep, gate, quads):
    """What a route laid, for the report's "routes"."""
    return dict(route=rep.get("route"), handles=rep.get("handles"), quads=int(quads),
                formError=round(float(rep.get("formError") or 0.0), 4),
                converged=None if rep.get("converged") is None else bool(rep["converged"]), seconds=rep.get("seconds"),
                shapeGate={k: gate[k] for k in ("lostP99", "ratio", "pass")})


class SealLost(ValueError):
    """The seal alone lost the source's shape, so nothing was fitted. `report`: resurface's "seal" dict
    (probe, genus, tried, gate)."""

    def __init__(self, report):
        self.report = report
        g = report["gate"]
        ball = (f"the ball that loses least of it is {report['probe']:g} mm" if report["probe"]
                else "its closed parts were united with no ball")
        if report.get("rooms"):
            ball += f" with {report['rooms']} room(s) filled"
        tried = "; ".join(f"{c['probe']:g} mm" + (" with rooms filled" if c.get("rooms") else "") + ": " +
                          ("nothing enclosed" if c["euler"] is None else
                          f"genus {(2 - c['euler']) // 2}, p99 {c['lostP99']} mm") for c in report["tried"])
        super().__init__(
            f"seal: closing this mesh loses its shape, so nothing was fitted. {report['parts']} parts, {report['closedParts']} of them "
            f"closed; {ball} (pitch {report['pitch']:g} mm), and the skin that leaves has {g['lostP99']:g} mm of the source "
            f"missing at the 99th percentile ({g['lostShare']:.1%} of it past the bound): {g['ratio']:g} x the noise "
            f"{g['noise']:g} mm against a limit of {g['limit']:g}. Probes tried: {tried}. Close the open sheets in the mesh "
            "(the gap that needs that ball), or pass seal=True (--seal) to fit this skin as it is.")


def _fill_gaps(mesh, progress=None):
    """The skin's handles narrower than the densest quad cage carries, filled (handles.py): None when
    there are none (genus 0, or every handle wide enough), else {mesh (the filled skin), handles, F, lo,
    pitch, width (the narrowest gap carried, mm), inside (callable: which points are in a gap)}."""
    from . import handles as hd
    from . import sparsecage

    if not mesh.is_watertight or mesh.euler_number >= 2 * mesh.body_count:
        return None
    w = hd.carried_width(float(mesh.area), sparsecage.QUADS_DENSE)
    hs, F, lo, pitch = hd.find(mesh.vertices, mesh.faces, w)
    if not hs:
        return None
    filled, _ = hd.fill(F, lo, pitch, hs)
    gap = np.zeros(F.shape, bool)
    for h in hs:
        gap[tuple(h["voxels"].T)] = True

    def inside(X):
        i = np.round((np.asarray(X, float) - lo) / pitch).astype(np.int64)
        ok = ((i >= 0) & (i < gap.shape)).all(axis=1)
        r = np.zeros(len(i), bool)
        # a sample on a gap's wall sits within a node of the gap's nodes
        from scipy import ndimage
        g1 = ndimage.binary_dilation(gap)
        r[ok] = g1[tuple(i[ok].T)]
        return r
    if progress:
        progress(f"handles: {len(hs)} narrower than the {w:.2f} mm the densest cage carries "
                 f"({', '.join(f'{h['width']:.1f}' for h in hs)} mm), filled for the cage")
    return dict(mesh=canonical(filled), handles=hs, F=F, lo=lo, pitch=pitch, width=w, inside=inside)


def canonical(mesh):
    """The same mesh with its vertices and faces in an order that depends
    on the geometry alone: vertices sorted by (x, y, z), each triangle
    turned to start at its lowest vertex (winding kept), triangles sorted.
    Two files of one mesh that differ in vertex or face order then give
    the same arrays, and every sampled, seeded or tie-broken step after
    (the seal's samples, the cage's pool, closest-point ties) the same
    result: a figure in two vertex orders took an 8 and a 10.7 mm seal and
    came out 0.32 and 0.60 mm from its skin. Assumed: positions are already
    welded (exterior._weld), so no two vertices share a position."""
    import trimesh

    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, np.int64)
    order = np.lexsort((V[:, 2], V[:, 1], V[:, 0]))
    rank = np.empty(len(V), np.int64)
    rank[order] = np.arange(len(V))
    F = rank[F]
    k = np.argmin(F, axis=1)
    F = np.take_along_axis(F, (k[:, None] + np.arange(3)) % 3, axis=1)
    F = F[np.lexsort((F[:, 2], F[:, 1], F[:, 0]))]
    return trimesh.Trimesh(V[order], F, process=False)


def resurface(mesh, out=None, lines=None, symmetry="auto", find_lines=True, sharpen=False, families=True,
              tolerance=None, g2=True, target="A", check=True, heatmap=None, progress=None, seal="auto", seal_pitch=None,
              body=False, source=None, layout=True, fill_handles=False, no_harm=True, holes=True):
    """A closed generated mesh (trimesh, mm) to a faired, symmetric,
    sparse B-spline solid. An STL path uses native mm and its own frame.
    `lines`: marked character lines (`marked_lines`
    forms), held as creases/ridges. `symmetry`: "auto" (found and tested),
    None, or a list of symmetry.Symmetry. `out`: a .step path to write.
    `heatmap`: a .png path for the deviation to the input, six views.
    `source`: original triangles in the same mm frame for the shape gate
    and `toSource` distances when `mesh` has been simplified or wrapped.
    Returns a dict: "surface" (trimesh of the written STEP, or the limit
    surface or turned B-rep without `out`), "shape" (OpenCascade), "step", "inspection"
    (measurement basis), "faces", "valid", "freeEdges", "quads", "stars",
    "symmetry", "sigma", "lines", "regions", "deviation", "shapeGate"
    (`shape_gate`: the source against the result; its verdict is also in
    the quality's "pass"), "quality" (the Class-A check), "fit", "cage",
    "stages" (seconds each), "seconds", "withinTime", "seal" (None, or
    what sealing the input did, see below).
    With the automatic defaults a closed CAD mesh can fit directly
    from its measured parting planes, sections or openings. Its original
    triangles are checked against the fit in both directions. Explicit
    seal, marks, a body extraction or a symmetry override use the cage.
    `seal`: an input that is not one closed skin (overlapping closed parts: a generated
    figure; panels and parts with gaps, a cabin behind glass: a car's mesh) is sealed first by
    envelope.seal_mesh and the skin is what is resurfaced: the union of its closed parts, with a ball
    rolled round the outside only where sheets are open, as small as closes them, handles kept (the cage
    follows the genus). "auto": when the mesh is not watertight or has more than one shell (a closed skin
    with holes through it needs no ball: one closed 10 of an SO-ARM101 under arm's 20); a seal that by itself loses the source's shape (`shape_gate` on the sealed skin,
    read as soon as the symmetry gives the noise, before any line, cage or fit) stops the run with
    `SealLost`, which says which ball closes the mesh and how far that leaves the skin from the source.
    True: always seal, and fit that skin whatever the gate says of it (the result then fails the shape
    gate at the end). False: never. "seal" in the result: {probe (mm; 0: no ball), closed, kept (the
    seal's own verdict at the tolerance floor), genus, parts, closedParts, seconds, pitch, faces, buried,
    reach, limit (mm: what the seal was allowed to lose, the gate's bound at the tolerance floor), rooms
    (hollows filled behind a door: envelope.seal), tried,
    gate: the shape gate on the skin alone {lostP99, lostRms, ratio, limit, pass}, toSource:
    the output's distance to the input's own triangles, rms / p99 / max in mm: the gaps the skin bridged
    count in it}. `seal_pitch`: the seal's grid pitch, mm (default: 1/300 of the longest extent).
    `body`: the input is one fused skin of a body and things attached to it (a generated car with its
    wheels, roof rack and mirrors; a product with its knobs), and the BODY is what is resurfaced
    (bodyparts.body: the mesh's solid by winding number, or the seal's skin when it does not bound one;
    parts thinner than the body that leave it at a re-entrant root come off, the body is closed across
    each root by the ball that found the part, and its handles are filled). The shape gate, the seal's
    gate and the deviation are then to the body's share of the source; the parts are reported apart in
    "parts": [{kind ("revolution": a wheel, a knob; else "part"), lo, hi (bounding box, mm), centre, axis,
    radius (mm, the ball), share (of the solid's volume), area (of the source's surface)}], and "body":
    {solid ("winding" | "seal"), parts, partsVolume, partsArea, closing (mm), genus, seconds}. Off by
    default: on a mesh with no parts it only costs the time (the Tripo SUV: 30 s of intake).
    `layout`: where the quad route's cage is kept over the box cage, the box cage's rectangles are laid
    on the quad cage's limit surface as one B-spline each (`_layout_brep`, subdlayout.lay_on: a handful
    of faces with only the box's star points); kept when it sews into a valid solid that misses the
    source by no more than the limit surface does plus the tolerance (the rule a revolution passes),
    else today's export (patches["coarseLayout"] says why).

    `fill_handles`: the skin's handles narrower than the densest quad cage keeps open (handles.py) are
    filled for the cage, their source samples left out of the gates, and cut back out of the solid;
    "handles" reports {carried (mm), pitch, cut, filled: [{width, centre}]}, None when off or none.

    `holes`: the holes a tool made (round, counterbored, square, slotted; through or blind) are read off a
    closed input, filled for the cage and cut back out of the solid as exact cylinders and prisms
    (bores.py); narrow handles that are none are filled and cut back too. "holes" reports [{axis, centre,
    blind, rms (the wall's misfit, mm), spans, cut}], None when off or none. The shape gate reads the
    source outside them; the Class-A check grades the skin before the cut."""
    from . import fairfit, sparsecage, subd

    t0 = time.time()
    stages = {}
    symmetry_unheld = []           # found planes the whole mesh does not carry (`whole_symmetries`)

    def stage(name, t):
        stages[name] = round(stages.get(name, 0.0) + time.time() - t, 2)
        if progress:
            progress(f"{name}: {stages[name]} s")

    # For an untransformed STL, fitting the original requires neither a
    # full defect report nor a decimated mesh. Defer both until a cage
    # is needed. Mirrored winding still takes the regular intake first.
    automatic = (seal == "auto" and seal_pitch is None and not body and not lines and not sharpen
                 and isinstance(symmetry, str) and symmetry == "auto" and find_lines and families and g2)
    deferred = None
    if _stl_path(mesh):
        from .exterior import _from_source
        if source is not None:
            raise ValueError("an STL path already supplies the original triangles")
        if automatic:
            deferred = _from_source(mesh)[0]
            if deferred.volume <= 0:
                deferred = None
        if deferred is not None:
            mesh = deferred
        else:
            mesh, source = _input_meshes(mesh, None, None, None, "auto" if body else seal)
    mesh = canonical(mesh)          # the result must not depend on the order a file lists its vertices in
    source = mesh if source is None else canonical(source)
    # A measured section can carry openings or separate shells that a
    # union or a sparse cage would lose. Keep edits on their usual route.
    if automatic:
        from . import primitivesolid, productfit
        direct = (productfit.recover(source, out, tolerance, target, check, progress)
                  or primitivesolid.recover(source, out, tolerance, target, check, progress))
        if direct is not None:
            if heatmap:
                from .benchmarks.resurface_bench import heatmap as draw
                draw(direct["surface"], source, str(heatmap))
            sec = round(time.time() - t0, 2)
            return dict(direct, seconds=sec, withinTime=bool(sec <= TIME_GATE))
    if deferred is not None:
        # The normal fallback can still simplify the working mesh. Its
        # reference remains the original triangles in the same frame.
        prepared, original = _input_meshes(deferred, None, None, None, seal)
        if original is not None:
            mesh = canonical(prepared)
        del deferred, prepared, original
    do_seal = seal is True or (seal == "auto" and not (mesh.is_watertight and mesh.body_count == 1))

    def intake(lim):
        """The skin (the mesh itself when it needs no seal), sealed to keep the source within `lim` mm, and
        what is read off it before any fitting: (mesh, sealed, syms, sigma, floor, samples, gate of the skin)."""
        m, sealed, bparts, walls = mesh, None, None, None
        if body:
            from . import bodyparts
            t = time.time()
            b = bodyparts.body(mesh.vertices, mesh.faces, pitch=seal_pitch, limit=lim, progress=progress)
            stage("body", t)
            m, brep, bparts = b["mesh"], b["report"], b
            srep = brep.get("seal") or {}
            walls = srep.get("walls")
            ball = max(float(brep["closing"] or 0.0), float(srep.get("probe") or 0.0))
            sealed = dict(probe=round(ball, 3), closed=True, kept=bool(brep["kept"]), genus=brep["genus"],
                          parts=int(srep.get("parts", 1)), closedParts=int(srep.get("closedParts", 0)), seconds=stages["body"],
                          pitch=round(b["pitch"], 4), faces=int(len(m.faces)), buried=round(float(srep.get("buried", 0.0)), 3),
                          reach=round(max(ball, b["pitch"]), 4), dropped=round(float(srep.get("dropped", 0.0)), 4),
                          limit=round(float(lim), 4), solid=brep["solid"], rooms=int(srep.get("rooms", 0)),
                          tried=[dict(probe=round(c["probe"], 3), euler=c["euler"], kept=bool(c["kept"]),
                                      lostP99=None if c["lostP99"] is None or not np.isfinite(c["lostP99"]) else round(c["lostP99"], 3),
                                      **({"rooms": c["rooms"]} if c.get("rooms") else {}))
                                 for c in srep.get("tried", [])])
            bfound["body"] = dict(solid=brep["solid"], parts=brep["parts"], partsVolume=round(brep["partsVolume"], 4),
                                 partsArea=round(brep["partsArea"], 4), closing=brep["closing"], genus=brep["genus"],
                                 seconds=stages["body"])
            bfound["parts"] = [dict(kind=p["kind"], lo=np.round(p["lo"], 2).tolist(), hi=np.round(p["hi"], 2).tolist(),
                                   centre=np.round(p["centre"], 2).tolist(), axis=np.round(p["axis"], 4).tolist(),
                                   radius=round(p["radius"], 3), share=round(p["share"], 5), area=round(p["area"], 5))
                              for p in sorted(b["parts"], key=lambda p: -p["share"])]
        elif do_seal:
            from .envelope import seal_mesh
            t = time.time()
            m, srep = seal_mesh(mesh.vertices, mesh.faces, pitch=seal_pitch, limit=lim, progress=progress)
            walls = srep.get("walls")
            stage("seal", t)
            sealed = dict(probe=round(srep["probe"], 3), closed=bool(srep["closed"]), kept=bool(srep["kept"]), genus=srep["genus"],
                          parts=srep["parts"], closedParts=srep["closedParts"], seconds=stages["seal"], pitch=round(srep["pitch"], 4),
                          faces=srep["faces"], buried=round(srep["buried"], 3), reach=round(srep["reach"], 4),
                          dropped=round(srep["dropped"], 4), limit=round(float(lim), 4), rooms=int(srep.get("rooms", 0)),
                          tried=[dict(probe=round(c["probe"], 3), euler=c["euler"], kept=bool(c["kept"]),
                                      lostP99=None if c["lostP99"] is None or not np.isfinite(c["lostP99"]) else round(c["lostP99"], 3),
                                      **({"rooms": c["rooms"]} if c.get("rooms") else {}))
                                 for c in srep["tried"]])
        t = time.time()
        if symmetry == "auto":
            from .symmetry import find_symmetries
            syms = find_symmetries(m)
        else:
            syms = list(symmetry or [])
        sigma = float(min(s.noise for s in syms)) if syms else None
        stage("symmetry", t)
        # never closer than the part could be made or the mesh's own sampling scatter allows (subd.pick_tolerance):
        # a clean mesh has no lumps, its mirror mismatch is its facets, and a cage chased to that is `loadpath
        # surface`'s job (a real water bottle: sigma 0.01 mm, the sparse layout found no cage at all)
        floor = subd.pick_tolerance(noise=subd.noise(m))[0]
        if syms and symmetry == "auto":
            syms, unheld = whole_symmetries(m, syms, floor)
            for s_, g_s in unheld:
                if progress:
                    progress(f"symmetry {s_.kind} {np.round(s_.normal, 3).tolist()} not held: the mesh's image misses it "
                             f"(p99 {g_s['lostP99']:.2f} mm, limit {g_s['limit'] * g_s['noise']:.2f}){_lost_said(g_s)}")
            symmetry_unheld = [dict(kind=s_.kind, point=np.asarray(s_.point, float).tolist(),
                                    normal=np.asarray(s_.normal, float).tolist(), lostP99=g_s["lostP99"],
                                    features=g_s.get("features") or []) for s_, g_s in unheld]
        samples, g0 = {}, None
        if sealed is not None:
            # the seal against the source before anything is fitted to it: a skin that has already lost the
            # shape (arms webbed, a handle filled) is not worth a cage, and no cage gives the shape back
            t = time.time()
            samples["X"], samples["buried"], distances = _sample_distances(source, m, sealed["reach"], walls=walls)
            if bparts is not None:
                # the body's share of the source: a wheel's samples are not the body's to carry
                own = bodyparts.assign(samples["X"], bparts["labels"], bparts["lo"], bparts["pitch"]) < 0
                samples["X"] = samples["X"][own]
                if distances is not None:
                    distances = distances[own]
            g_ = 1
            for s_ in syms:
                g_ *= 8 if s_.kind == "axis" else 2
            tol = max(sigma / np.sqrt(min(g_, 8)), floor) if sigma else floor
            if distances is None:
                distances = _nearest(m, samples["X"])[1]
            g0 = _distance_gate(distances, sigma, tol, samples["buried"])
            sealed["gate"] = {k: g0[k] for k in ("lostP99", "lostRms", "lostShare", "noise", "ratio", "limit", "pass", "buried")}
            stage("gates", t)
            if progress:
                progress(f"seal ({'no ball' if not sealed['probe'] else 'a %.2f mm ball' % sealed['probe']}, genus {sealed['genus']}): "
                         f"the source's p99 {g0['lostP99']:.3f} mm off the skin, {g0['ratio']:.1f} x its noise {g0['noise']:.3f} mm "
                         f"(limit {g0['limit']:.1f}): {'kept' if g0['pass'] else 'LOST'}")
        return m, sealed, syms, sigma, floor, samples, g0

    # What the seal may cost the source: the shape gate's bound at the least noise a fit is ever held to (the
    # lumps are not known until a skin's symmetry is read). Measured the other way on a Flipper One's exterior
    # (its halves differ by 0.9 mm, so the gate's bound is 7.1 mm and not 0.67): sealed again to the skin's
    # own bound it takes the 6.2 mm ball to genus 0 as before this rule, 52 faces, Class A, 1.28 mm RMS from
    # the source in 74 s; at the floor a 0.77 mm ball, genus 4, 148 faces, 0.94 mm in 75 s. The floor keeps
    # more of the source, and the run does not seal twice.
    lim = shape_limit() * subd.pick_tolerance(noise=subd.noise(mesh))[0] if do_seal or body else None
    bfound = {}
    mesh, sealed, syms, sigma, floor, samples, g0 = intake(lim)
    if sealed is not None and not g0["pass"] and seal is not True:
        raise SealLost(sealed)
    # `fill_handles`: handles narrower than the densest cage carries filled for the cage and cut back
    # from the solid (handles.py). Off by default: the cut's tool is the gap's voxel skin, one STEP face a
    # facet (Flipper hull: 8028 faces, 843 s, shape gate passes at 3.0 mm where it failed at 12.2)
    gaps = _fill_gaps(mesh, progress) if fill_handles else None
    if gaps is not None:
        t = time.time()
        # the cage is laid on the skin with the gaps it cannot carry filled; the source's samples in
        # them are the cut's to give back, not the cage's to reach (handles.py)
        mesh = gaps.pop("mesh")
        if not samples:
            samples["X"], samples["buried"] = source_samples(source)
        out_ = ~gaps["inside"](samples["X"])
        samples["buried"] = 1.0 - (1.0 - float(samples["buried"])) * float(out_.mean())
        samples["X"] = samples["X"][out_]
        stage("handles", t)

    bored = None
    if holes and not body and mesh.is_watertight and mesh.is_winding_consistent and mesh.body_count == 1:
        # the holes a tool made come off the skin before a cage is laid on it and are cut back exactly from
        # the solid (bores.py): their source samples are the cut's to give back, not the cage's to reach
        from . import bores
        t = time.time()
        noise_ = float(np.hypot(sigma or 0.0, floor))
        filled, found_holes, left = bores.close(mesh, sigma or 0.0, floor, progress=progress)
        if filled is not mesh:
            bored = dict(holes=found_holes, gaps=left, input=mesh)
            mesh = canonical(filled)
            if not samples:
                samples["X"], samples["buried"] = source_samples(source)
            # a source sample in a hole, on its wall or at its rim is one the filled skin does not come near
            out_ = ~bores.inside(found_holes, samples["X"], 2.0 * noise_)
            samples["X"] = samples["X"][out_]
            samples["buried"] = 1.0 - (1.0 - float(samples["buried"])) * float(out_.mean())
        stage("holes", t)

    def laid_to():
        """How far the cage may miss the form, mm (the comment at the cage stage says why)."""
        g_img = 1
        for s_ in syms:
            g_img *= 8 if s_.kind == "axis" else 2
        return float(tolerance) if tolerance else (max(sigma / np.sqrt(min(g_img, 8)), floor) if sigma else floor)

    given = marked_lines(lines)
    axis = next((s for s in syms if s.kind == "axis"), None)
    can_turn = axis is not None and not given and not sharpen

    def checked_turn(base, tol, baseline=None):
        # An accepted profile needs both a valid graded solid and an
        # independent measurement against the original input triangles.
        from .axisfit import direct_candidate
        from .turned import turned_surface

        try:
            candidate = (direct_candidate(base, axis, sigma, tol, target) if baseline is None
                         else turned_surface(base, axis, tol, target))
            if candidate is None:
                return None
            shape, faces, q = candidate
            skin, ids = subd.tessellate(shape, deflection=float(tol) / 10)
            if len(np.unique(ids)) != faces:
                return None
            if not samples:
                samples["X"], samples["buried"] = source_samples(source)
            g = shape_gate(skin, samples["X"], sigma, tol, samples["buried"], features=True)
            if not g["pass"]:
                return None
            if baseline is not None and (g["lostP99"] > baseline["lostP99"] + tol
                                         or g["lostRms"] > baseline["lostRms"] + tol):
                return None
            return shape, faces, q, skin, g
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            if progress:
                progress(f"revolution skipped ({exc})")
            return None

    # The rotational fit uses the same tolerance as the eight images
    # of a symmetric box cage. Avoid the cage altogether on a clean fit.
    turned = None
    if can_turn and sigma and (g0 is None or g0["pass"]):
        t = time.time()
        tol = float(tolerance) if tolerance else max(sigma / np.sqrt(8), floor)
        turned = checked_turn(mesh, tol)
        stage("axisFit", t)

    t = time.time()
    found = []
    if find_lines and not turned:
        from .featurelines import edge_kind, feature_lines
        try:
            found = feature_lines(_coarse(mesh, sigma, floor), noise=sigma, symmetry=syms or None)
        except Exception as e:
            if progress:
                progress(f"feature lines not read ({type(e).__name__}: {e})")
        if not sharpen:
            # edge or blend, line by line (featurelines.edge_kind): a found line is a crease only where no
            # smooth span the cage may lay carries the mesh's own profile across it to the tolerance and a
            # creased one stands nearer. On a melted, lumpy mesh that is no line (a sharp edge blurred by s
            # reads a radius of about 2 s, which the spans the mesh allows carry: the bench, where found
            # lines taken sharp read mouse 0.33 against 0.13 mm to truth); on a crisp one its edges.
            # featurelines' own kind (the radius against the melt it read off the sharpest line, which that
            # line passes by construction) is what `sharpen` keeps.
            span = sparsecage.shortest_span(float(np.median(mesh.edges_unique_length)), laid_to())
            for f in found:
                f.kind = edge_kind(f.radius, f.angle, laid_to(), span)
        if given:
            # a marked line stands; a found line beside one is the same line read worse
            from scipy.spatial import cKDTree
            tree = cKDTree(np.concatenate([g.points for g in given]))
            reach = 2.0 * max(float(np.median(np.linalg.norm(np.diff(g.points, axis=0), axis=1))) for g in given)
            found = [f for f in found if np.median(tree.query(f.points)[0]) > max(reach, 3.0 * (sigma or 0.0))]
    all_lines = given + found
    stage("lines", t)

    t = time.time()
    fam = None
    if families and not turned:
        from .families import surface_families
        try:
            fam = surface_families(mesh, noise=sigma, lines=all_lines or None, symmetry=syms or None)
            if sigma is None and np.isfinite(getattr(fam, "sigma", np.nan)) and fam.sigma > 0:
                sigma = float(fam.sigma)
        except Exception as e:
            if progress:
                progress(f"families not read ({type(e).__name__}: {e})")
    stage("families", t)

    t = time.time()
    # how far the cage may miss the form: what the lumps leave in the fitted surface, not the lumps themselves.
    # The fit averages the mesh with its g images (a mirror: 2, two mirrors: 4, an axis: the 8 of the cage's
    # square), so sigma / sqrt(g) of lump is left; a cage laid only to sigma stops while the form error still
    # leads (mouse, seed 1: 32 quads and 0.39 mm to truth at sigma, 48 quads and 0.18 mm at sigma / sqrt 2).
    # The tolerance sets which cages the search visits; with a symmetry the one kept is the one the held-out
    # half of the mesh scores best (sparsecage: mirror cross-validation), and fair_fit's weight likewise.
    tol = laid_to()
    stage("cage", t)

    def laid(route="auto", why=None, size=None):
        """A cage by `route`, fair-fitted, its limit surface and the shape gate on it: (cage, report, fit
        report, surface, gate). `size`: the quad_cage route's cage laid to that edge field (`_grown`)."""
        t = time.time()
        c = sparsecage.sparse_cage(mesh, tol, symmetry=syms or None, lines=all_lines or None, families=fam, sigma=sigma,
                                   route=route, fallback=why, size=size)
        rep = dict(getattr(c, "report", {}) or {})
        stage("cage", t)
        return finish(c, rep)

    def finish(c, rep):
        """`c` fair-fitted, its limit surface and the shape gate on it: laid's tuple."""
        t = time.time()
        c, _, fr = fairfit.fair_fit(c, mesh, sigma, symmetry=syms or None, lines=all_lines or None, families=fam)
        # read fine enough that the facets are not the error measured (a 32-quad cage at the fit's level is
        # 500 facets: 0.1 mm of chord on a mouse): at least FINE facets, each level four times the last
        lv = int(np.clip(np.ceil(np.log(FINE / max(len(c.Q), 1)) / np.log(4.0)), 2, 5))
        surf = fairfit.limit_mesh(subd.Hierarchy(subd.Cage(c.V, c.Q, sharp=c.sharp), lv), c.V)
        stage("fit", t)
        t = time.time()
        if not samples:
            # the shape against the SOURCE (a sealed skin can itself have lost it), with the lumps the fit read
            samples["X"], samples["buried"] = source_samples(source)
        g = _with_folds(shape_gate(surf, samples["X"], sigma if sigma else fr.get("sigma"), tol, samples["buried"],
                                   features=True), fr)
        stage("gates", t)
        if progress:
            progress(f"shape gate ({rep.get('route')} cage, {len(c.Q)} quads): the source's p99 {g['lostP99']:.3f} mm "
                     f"off the result, {g['ratio']:.1f} x its noise {g['noise']:.3f} mm (limit {g['limit']:.1f})"
                     f"{_lost_said(g)}{_folds_said(g)}: {'pass' if g['pass'] else 'FAIL'}")
        return c, rep, fr, surf, g

    skin = {}

    def skin_gate(surf, g):
        """The shape gate of the skin the cage was laid on (`mesh`, sealed or not) against `surf`, with `g`'s
        noise: whether the cage carries what it was given."""
        if "X" not in skin:
            skin["X"] = source_samples(mesh)[0]
        return shape_gate(surf, skin["X"], g["sigma"], g["tolerance"], features=True)

    def inset(prev, H, d1, d2, X, aim):
        """`prev`'s cage grown in place (`_inset_cage`) and finished; None where no clean edit comes out."""
        t = time.time()
        if "data" not in skin:
            skin["data"] = subd._samples(mesh, 300_000)
        got = _inset_cage(prev[0], H, d1, d2, X, aim, mesh, skin["data"], tol)
        stage("cage", t)
        if got is None:
            return None
        return finish(got[0], dict(prev[1], sized=None, seed=None, inset=got[1]))

    def grow(base, best, routes, why):
        """`best` (laid's tuple) or the closer of the quad_cage cages `_grown` lays from `base`, each entered in
        `routes`."""
        for g_ in _grown(base, laid, skin_gate, mesh, why, progress, inset=inset):
            keep = g_[1].get("handles") is not False and _closer(g_[4], best[4])
            routes.append(dict(_route_entry(g_[1], g_[4], len(g_[0].Q)), grown=True, kept=keep))
            if keep:
                for r_ in routes[:-1]:
                    r_["kept"] = False
                best = g_
        return best

    box = None
    if turned:
        cage, crep, frep = None, dict(route="axis", converged=True), dict(sigma=sigma)
    else:
        cage, crep, frep, surface, gate = laid()
        lost = None
        if crep.get("route") == "box" and not gate["pass"] and not _quad_route_due(crep, gate, tol):
            gs = skin_gate(surface, gate)
            if not gs["pass"] or gate.get("folds"):
                lost = gs
        if _quad_route_due(crep, gate, tol) or lost is not None:
            why = (f"the box cage stopped short of the form (estimated {crep['formError']:.2f} mm RMS for {tol:.2f}: "
                   f"{crep.get('stopped')}) and its result lost the source's shape ({gate['ratio']:.1f} x the noise, "
                   f"limit {gate['limit']:.1f})") if lost is None else (
                   f"the box cage's fit folds over at {gate['folds']} faces, though its estimate read "
                   f"{crep['formError']:.2f} mm RMS for {tol:.2f} ({crep.get('stopped')})") if gate.get("folds") else (
                   f"the box cage's result misses the skin it was laid on (p99 {lost['lostP99']:.2f} mm, {lost['ratio']:.1f} x "
                   f"the noise, limit {lost['limit']:.1f}), though its estimate read {crep['formError']:.2f} mm RMS for "
                   f"{tol:.2f} ({crep.get('stopped')})")
            if progress:
                progress(f"{why}: trying the quad_cage route")
            routes = [_route_entry(crep, gate, len(cage.Q))]
            try:
                alt = laid("quad_cage", why)
            except Exception as e:                   # the box's result stands; a second route is a chance, not a need
                routes.append(dict(route="quad_cage", error=f"{type(e).__name__}: {e}", kept=False))
                alt = None
            swap = alt is not None and alt[1].get("handles") is not False and _closer(alt[4], gate)
            if alt is not None:
                routes.append(dict(_route_entry(alt[1], alt[4], len(alt[0].Q)), kept=swap))
            routes[0]["kept"] = not swap
            if swap:
                box = cage
                cage, crep, frep, surface, gate = alt
            if not gate["pass"] and alt is not None and alt[1].get("handles") is not False:
                # neither passes: the quad_cage route's cage laid finer where its result misses the skin
                cage, crep, frep, surface, gate = grow(alt, (cage, crep, frep, surface, gate), routes, why)
            crep["routes"] = routes
        elif not gate["pass"] and crep.get("route") == "quad_cage" and crep.get("handles") is not False:
            # the box did not apply and the quad_cage route's result fails: laid finer where it misses the skin
            why = crep.get("fallback") or "the box route did not apply"
            routes = [dict(_route_entry(crep, gate, len(cage.Q)), kept=True)]
            got = grow((cage, crep, frep, surface, gate), (cage, crep, frep, surface, gate), routes, why)
            if got[0] is not cage:
                cage, crep, frep, surface, gate = got
                crep["routes"] = routes

    t = time.time()
    if not turned and can_turn and gate["pass"] and not np.any(cage.crease):
        turned = checked_turn(surface, tol, gate)
    if turned:
        shape, faces, q, surface, gate = turned
        valid, free = True, 0
        if progress:
            progress(f"revolution: {q['meridianPoles']} meridian poles, {faces} rational patches")
    else:
        coarse, read_on, graded = None, None, None
        if layout and box is not None:
            coarse = _layout_brep(cage, box, tol, samples, sigma if sigma else frep.get("sigma"), gate, progress,
                                  mesh=mesh)
        if coarse is not None and coarse[0] is not None and check:
            # the coarse layout only where it fails no more of its area on the Class-A check than the lines
            # layout (a generated pod, 2026-12-14: 6 faces each wiggling, the legs gone and a needle at the
            # pipe end, against 69 of the lines layout's 809 faces)
            from . import classa
            lines_b = _brep(cage, tol, g2=g2, progress=progress, mesh=mesh, families=fam, lines=all_lines)
            try:
                gc = classa.check(coarse[0], target=target, grid=coarse[4]["grid"], detail=True,
                                  form=classa.MeshForm(surface.vertices, surface.faces, surface.vertex_normals))
                gl = classa.check(lines_b[0], target=target, detail=True)
                share = (_failing_share(coarse[0], gc), _failing_share(lines_b[0], gl))
            except Exception as e:
                share, gc, gl = None, None, None
                why_not = f"not graded ({type(e).__name__}: {e})"
            if share is not None and share[0] <= share[1]:
                shape, faces, free, valid, q, read_on = coarse
                graded = gc
            else:
                why_not = (why_not if share is None else f"fails the Class-A check on {share[0]:.0%} of its area, the "
                           f"lines layout on {share[1]:.0%}")
                shape, faces, free, valid, q = lines_b
                graded = gl
                q = dict(q, coarseLayout=dict(coarse[4]["coarseLayout"], refused=why_not))
            if progress:
                progress(f"coarse layout {'kept' if q.get('layout') == 'coarse' else 'refused'}: "
                         + (f"fails {share[0]:.0%} of its area on the Class-A check, the lines layout {share[1]:.0%}"
                            if share is not None else why_not))
        elif coarse is not None and coarse[0] is not None:
            shape, faces, free, valid, q, read_on = coarse
        else:
            shape, faces, free, valid, q = _brep(cage, tol, g2=g2, progress=progress, mesh=mesh, families=fam,
                                                 lines=all_lines)
            if coarse is not None:
                q = dict(q, coarseLayout=coarse[-2])
        if bored is not None and valid:
            from . import bores
            t_ = time.time()
            bored["skin"] = shape
            shape, bored["cut"] = bores.cut(shape, bored["holes"], float(gate["lostP99"]) + tol, progress)
            if bored["gaps"]:
                from . import handles as hd
                shape, _ = hd.cut(shape, bored["gaps"], progress)
            faces = bores.count_faces(shape)
            stage("holesCut", t_)
        if gaps is not None and valid:
            from . import handles as hd
            # each filled gap cut back out, its tool reaching past the result's skin by what the result
            # was measured to stand off the filled skin's source (the gate's p99) and a node
            reach = float(gate["lostP99"]) + gaps["pitch"]
            shape, gaps["cut"] = hd.cut(shape, hd.tools(gaps["F"], gaps["lo"], gaps["pitch"], gaps["handles"], reach),
                                       progress)
            if progress:
                progress(f"handles: {gaps['cut']} of {len(gaps['handles'])} gaps cut back as trimmed holes")
    step = None
    if out:
        from .step import write_step
        from .stepedit import Model
        wrote = write_step(shape, str(out), verify=valid and not free, decimals=None, keep_readback=True)
        step = str(out)
        # Verification checks BRep validity and the solid count. Count
        # open edges on the file, excluding seams and collapsed poles.
        back = Model(wrote["readBackShape"]) if "readBackShape" in wrote else Model.read(step)
        shape, faces, free = back.shape, len(back.faces), back.open
        valid = bool(wrote.get("readBackValid") and back.solids and not free)
    stage("patches", t)

    t = time.time()
    quality = None
    if check and not turned and graded is not None:
        # graded once before the choice, on the faces now written (decimals None: the file's geometry)
        quality = {k: v for k, v in graded.items() if k not in ("edges", "faceMetrics")}
    elif check:
        from . import classa
        try:
            if turned:
                from .turned import grade
                quality = grade(shape, target)
            elif q.get("layout") == "coarse":
                # a face of the coarse layout stands for a large piece of the body: its iso-curves may turn as
                # often as the limit surface it was fitted to turns along them (classa: judged against a form)
                quality = classa.check(shape, target=target, grid=q["grid"],
                                       form=classa.MeshForm(surface.vertices, surface.faces, surface.vertex_normals))
            else:
                # a cut trims faces and leaves their surfaces alone, so the skin is graded whole: the holes'
                # rims are creases, and a sliver between a hole and a patch's border has no comb to read
                quality = classa.check(bored["skin"] if bored is not None and "skin" in bored else shape, target=target)
        except Exception as e:
            quality = {"pass": None, "error": f"{type(e).__name__}: {e}"}
    inspection = dict(basis="brep" if turned else "limit")
    whole = mesh if bored is None else bored["input"]      # what the result is held to: the skin with its holes
    noharm = None
    if step:
        # Budget a tenth of the fit tolerance for chord error. Reuse
        # the same source samples and limits used to choose the cage.
        chord = float(tol) / 10.0
        if read_on is not None:
            # the coarse layout's faces as written, read on their own parameter grids (`_layout_brep`)
            from .subdlayout import tessellate as grid_tessellate
            surface = grid_tessellate(*read_on)
            inspection = dict(basis="step-grid", grid=read_on[1], triangles=len(surface.faces))
        else:
            surface, face_ids = subd.tessellate(shape, deflection=chord)
            if len(np.unique(face_ids)) != faces:
                raise RuntimeError("resurface: could not tessellate every face of the written STEP")
            inspection = dict(basis="step", deflection=chord, triangles=len(surface.faces))
        gate = _with_folds(shape_gate(surface, samples["X"], sigma if sigma else frep.get("sigma"), tol,
                                      samples["buried"], features=True), frep)
        if progress:
            progress(f"written STEP: source p99 {gate['lostP99']:.3f} mm{_lost_said(gate)}, shape "
                     f"{'pass' if gate['pass'] else 'FAIL'}")
        if no_harm and not gate["pass"] and not turned:
            # do no harm: a result farther from the source than its lumps allow is farther from the form
            # than the source itself, so the source fitted within that noise (`_no_harm`) is kept instead
            # the source itself when it is closed: a sealed skin has already filled the vents and gaps
            # the fit should keep (Flipper One measured: 1.74 mm RMS to the input fitting the sealed skin)
            fit_on = source if getattr(source, "is_watertight", False) else whole
            harm = _no_harm(fit_on, str(out), gate, lambda S, rep_: _with_folds(shape_gate(
                S, samples["X"], sigma if sigma else frep.get("sigma"), tol, samples["buried"], features=True), rep_),
                chord, progress)
            if harm["kept"]:
                shape, faces, free, valid, surface, gate = (harm.pop(k) for k in
                                                            ("shape", "faces", "free", "valid", "surface", "gate"))
                inspection = dict(basis="step", deflection=chord, triangles=len(surface.faces))
                if check:
                    from . import classa
                    try:
                        quality = classa.check(shape, target=target)
                    except Exception as e:
                        quality = {"pass": None, "error": f"{type(e).__name__}: {e}"}
            noharm = {k: v for k, v in harm.items() if k in ("kept", "tolerance", "seconds", "lostP99", "folds", "why")}
    if quality is not None:
        _with_shape(quality, gate)
    dev = deviation(surface, whole)
    if heatmap:
        from .benchmarks.resurface_bench import heatmap as draw
        draw(surface, whole, str(heatmap))

    to_source = None
    if sealed is not None or source is not mesh:
        import trimesh
        pts = trimesh.sample.sample_surface(surface, SHAPE_SAMPLES, seed=0)[0]
        dd = _nearest(source, pts)[1]
        to_source = dict(rms=round(float(np.sqrt((dd ** 2).mean())), 4), p99=round(float(np.percentile(dd, 99)), 4),
                         max=round(float(dd.max()), 4))
        if sealed is not None:
            sealed["toSource"] = to_source
    stage("gates", t)
    sec = round(time.time() - t0, 2)
    val = np.bincount(np.asarray(cage.Q).ravel(), minlength=len(cage.V)) if cage is not None else np.empty(0)
    return {
        "surface": surface, "shape": shape, "step": step, "faces": faces, "valid": valid, "freeEdges": free,
        "quads": int(len(cage.Q)) if cage is not None else 0, "stars": int((val != 4).sum()), "patches": q,
        "symmetry": [dict(kind=s.kind, point=np.asarray(s.point, float).tolist(), normal=np.asarray(s.normal, float).tolist(),
                          rms=round(float(s.rms), 4), noise=round(float(s.noise), 4),
                          coverage=round(float(s.coverage), 3)) for s in syms],
        "symmetryUnheld": symmetry_unheld,
        "sigma": sigma, "tolerance": tol,
        "lines": [dict(kind=ln.kind, closed=bool(ln.closed), points=int(len(ln.points)),
                       marked=i < len(given)) for i, ln in enumerate(all_lines)],
        "regions": [dict(kind=r.kind, area=round(float(r.area), 1), rms=round(float(r.rms), 4))
                    for r in (fam.regions if fam is not None else [])],
        "deviation": {k: round(v, 4) for k, v in dev.items()}, "shapeGate": gate, "quality": quality,
        "inspection": inspection, "toSource": to_source, "noHarm": noharm,
        "fit": {k: v for k, v in frep.items() if k != "trail"}, "cage": crep,
        "stages": stages, "seconds": sec, "withinTime": bool(sec <= TIME_GATE), "seal": sealed,
        "body": bfound.get("body"), "parts": bfound.get("parts"),
        "holes": None if bored is None else [dict(b.report(), cut=b in bored.get("cut", [])) for b in bored["holes"]],
        "handles": None if gaps is None else dict(
            carried=round(gaps["width"], 3), pitch=round(gaps["pitch"], 4), cut=gaps.get("cut", 0),
            filled=[dict(width=round(h["width"], 3), centre=np.round(h["centre"], 2).tolist()) for h in gaps["handles"]]),
    }


def _no_harm(mesh, out, gate, regate, chord, progress=None):
    """The source fitted within the noise the shape gate allows (`subd.export_surface` at tau =
    hypot(sigma, tolerance): its smooth cage dense enough that the result stays inside the lumps), for a
    result that failed the gate. Written beside `out` and moved over it only if its own gate is the
    nearer: {kept, tolerance, seconds, lostP99, folds, why, and when kept shape, faces, free, valid,
    surface, gate}. `regate(surface, report)` gates it with export_surface's report, so on its own folds:
    given the faired fit's, a generated pod's replacement (745 faces, 2026-12-16) read its 2 folds and
    failed. Checked on the Flipper One truth case (typical lumps): resurface 1.50 mm RMS to the STEP
    against the input's 0.94, this fit 0.97."""
    import os

    from . import subd
    from .stepedit import Model

    t = time.time()
    tau = float(gate["noise"])
    tmp = out + ".noharm.step"
    try:
        made = subd.export_surface(mesh, tmp, tolerance=tau, progress=progress)
        back = Model.read(tmp)
        surface, face_ids = subd.tessellate(back.shape, deflection=chord)
    except Exception as e:
        return dict(kept=False, tolerance=round(tau, 4), seconds=round(time.time() - t, 1),
                    why=f"{type(e).__name__}: {e}")
    g = regate(surface, made)               # its own folds, not the faired fit's
    kept = bool(g["lostP99"] < gate["lostP99"])
    if progress:
        progress(f"do no harm: the source fitted within {tau:.3f} mm, source p99 {g['lostP99']:.3f} mm against "
                 f"{gate['lostP99']:.3f}: {'kept' if kept else 'not kept'}")
    out_ = dict(kept=kept, tolerance=round(tau, 4), seconds=round(time.time() - t, 1), lostP99=g["lostP99"],
                folds=int(made.get("folds", 0)))
    if kept:
        os.replace(tmp, out)
        valid = bool(back.solids and not back.open)
        out_.update(shape=back.shape, faces=len(back.faces), free=back.open, valid=valid, surface=surface, gate=g)
    else:
        os.remove(tmp)
    return out_


def _raw_mesh(source, size, scale, up):
    """The file's triangles as they are (all bodies, gaps and all), scaled and turned up as
    exterior.load_exterior would: what `seal` takes."""
    from . import exterior as ex

    m, _, _, sdf = ex._from_source(source)
    if sdf is not None or m is None:
        raise ValueError("resurface: a distance grid is meshed by load_exterior; give it a mesh to seal")
    ext = ".glb" if str(source).lower().endswith((".glb", ".gltf")) else ""
    T = ex._up_matrix(up or ("+y" if ext else "+z"))
    s = float(scale) if scale else (float(size) / float(np.ptp(m.vertices, axis=0).max()) if size else 1.0)
    S = np.eye(4)
    S[:3, :3] *= s
    m.apply_transform(T @ S)
    return m


def _stl_path(source):
    import os
    return isinstance(source, (str, os.PathLike)) and os.fspath(source).lower().endswith(".stl")


def _input_meshes(source, size, scale, up, seal):
    """Fit mesh and, only when changed, the original in its frame. A clean
    scaled or turned part is centred by load_exterior. A broken input
    handed to the envelope keeps its scaled, turned origin."""
    from .exterior import _from_source, load_exterior

    try:
        ext = load_exterior(source, size=size, scale=scale, up=up, wrap="never" if seal is not False else "auto")
    except ValueError as exc:
        if seal is False or "not one clean closed body" not in str(exc):
            raise
        return _raw_mesh(source, size, scale, up), None
    original = None
    if (ext.report.get("decimated") or ext.report.get("wrap")) and not ext.report.get("meshed"):
        original = _from_source(source)[0]
        original.apply_transform(ext.transform)
    return ext.mesh, original


def source_distances(source, points, *, size=None, scale=None, up=None, seal="auto"):
    """Unsigned distances in mm from STEP-space points to input triangles.
    Supply the same intake options used for resurface_file. Query original
    triangles even when a seal or simplification was used during fitting."""
    P = np.asarray(points, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3 or not np.isfinite(P).all():
        raise ValueError("source_distances needs finite (n, 3) points in the STEP frame")
    if not len(P):
        return np.empty(0)
    mesh, original = _input_meshes(source, size, scale, up, seal)
    return _nearest(original if original is not None else mesh, P)[1]


def resurface_file(source, out, lines=None, size=None, scale=None, up=None, heatmap=None, progress=None,
                   view_lines=None, image=None, seal="auto", **kw):
    """`loadpath resurface`: any mesh file in (exterior.load_exterior
    closes and scales it), `out` (.step) and a .json report beside it.
    `seal` (see `resurface`): unless False, a file that is not one clean closed body is not wrapped by
    load_exterior but handed over as it is to be sealed by the envelope.
    `image` compares the input and written STEP to one concept silhouette
    through one fitted camera. Only `view_lines` constrains the fit."""
    import json
    import os

    if (_stl_path(source) and size is None and scale is None and up is None
            and seal == "auto" and image is None and view_lines is None and lines is None):
        mesh, original = source, None
    else:
        mesh, original = _input_meshes(source, size, scale, up, "auto" if kw.get("body") else seal)
    if isinstance(lines, (str, os.PathLike)):
        with open(lines) as f:
            lines = json.load(f)
    view = None
    got = []
    if image is not None:
        from . import viewlines
        view = viewlines.fit_view(original if original is not None else mesh, image)
    if view_lines is not None:
        # marks on a concept image (pixels) become 3D lines through the camera the image shows the mesh from
        if view is None:
            raise ValueError("view_lines (marks in pixels) need the image they were marked on")
        if isinstance(view_lines, (str, os.PathLike)):
            with open(view_lines) as f:
                view_lines = json.load(f)
        marks = [{"points_px": m.get("points_px", m.get("points")), "kind": m.get("kind", "crease"),
                  **({"closed": m["closed"]} if "closed" in m else {})} for m in view_lines]
        syms = kw.get("symmetry")
        if syms is None or syms == "auto":
            from .symmetry import find_symmetries
            syms = find_symmetries(mesh)
            kw["symmetry"] = syms
        got = viewlines.lines_from_view(mesh, view, marks, symmetry=syms)
        got = [viewlines.snap_to_crest(mesh, g) for g in got]
        lines = (list(lines) if lines else []) + got
    try:
        r = resurface(mesh, out=out, lines=lines, heatmap=heatmap, progress=progress, seal=seal, source=original, **kw)
    except SealLost as exc:                      # no result: the reason and the seal's numbers beside where the STEP would be
        with open(os.path.splitext(str(out))[0] + ".json", "w") as f:
            json.dump(dict(ok=False, error=str(exc), seal=exc.report), f, indent=1, default=float)
        raise
    rep = {k: v for k, v in r.items() if k not in ("surface", "shape")}
    if view is not None:
        rep["view"] = dict(view.to_dict(), lines=len(got), modes=sorted({g["mode"] for g in got}),
                           step=view.compare(r["surface"]),
                           note="One silhouette can match several poses. Both projections use the input camera. "
                                "Distances in mm refer to the image plane at the input centre depth.")
    try:                                         # the edit handles beside the STEP (surfedit.py); a result without them is still a result
        from .surfedit import write_handles
        rep["handles"] = write_handles(out, quality=rep.get("quality"))
    except Exception as exc:                     # noqa: BLE001
        rep["handles"], rep["handlesError"] = None, f"{type(exc).__name__}: {exc}"
    with open(os.path.splitext(str(out))[0] + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return rep
