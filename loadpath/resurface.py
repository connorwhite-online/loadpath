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
   needs;
5. fit (fairfit.py): least variation of curvature (what a highlight
   shows), the weight set by the measured lumps, exactly symmetric;
6. patches (subdlines.py, subdg2.py): bicubic rectangles along the cage's
   lines, curvature-continuous caps at star points; STEP;
7. gates: the Class-A check of the written faces (classa.check), the
   deviation to the mesh that came in (a result is NOT meant to sit on
   it: about the lumps' size away is right, several times that is a
   missed form), and the wall time.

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


def _coarse(mesh, sigma):
    """The mesh at the edge length the lumps leave readable, for the line
    read: a crest's place is known no better than the lumps (featurelines
    measures about 2.5 sigma of position error at typical lumps), and its
    curvature fits cost with the vertex count (a 310k-face bottle: 50 s on
    the mesh as given, 12 s at 2.5 sigma edges, the same lines). The mesh
    as given when it is already that coarse, sigma is not known, or
    fast_simplification (the render extra) is not installed."""
    if not sigma:
        return mesh
    h = 2.5 * float(sigma)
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


def _brep(cage, tolerance, g2=True, progress=None):
    """The fitted cage as sewn faces: rectangles along its lines, else face
    by face (subd.export_surface's two routes, without its density loop)."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    from . import subd

    Hp = subd.Hierarchy(subd.Cage(cage.V, cage.Q, sharp=cage.sharp), subd.LEVEL + 1)
    b, q = None, {}
    try:
        from .subdlines import lay_out
        b, q = lay_out(Hp, cage.V, tolerance, progress=progress, g2=g2)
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


def deviation(surface, mesh, n=30000, seed=0):
    """Signed distance from the result to the mesh that came in, mm (+
    outside it): {"rms", "p99", "max", "mean"} over samples of the result."""
    import trimesh

    P, fi = trimesh.sample.sample_surface(surface, n, seed=seed)
    q, d, tri = trimesh.proximity.closest_point(mesh, P)
    s = np.sign(np.einsum("ij,ij->i", P - q, mesh.face_normals[tri]))
    d = d * np.where(s == 0, 1.0, s)
    return dict(rms=float(np.sqrt((d ** 2).mean())), p99=float(np.percentile(np.abs(d), 99)),
                max=float(np.abs(d).max()), mean=float(d.mean()))


def resurface(mesh, out=None, lines=None, symmetry="auto", find_lines=True, sharpen=False, families=True,
              tolerance=None, g2=True, target="A", check=True, heatmap=None, progress=None):
    """A closed generated mesh (trimesh, mm) to a faired, symmetric,
    sparse B-spline solid. `lines`: marked character lines (`marked_lines`
    forms), held as creases/ridges. `symmetry`: "auto" (found and tested),
    None, or a list of symmetry.Symmetry. `out`: a .step path to write.
    `heatmap`: a .png path for the deviation to the input, six views.
    Returns a dict: "surface" (trimesh of the limit surface), "shape"
    (OpenCascade), "step", "faces", "valid", "freeEdges", "quads", "stars",
    "symmetry", "sigma", "lines", "regions", "deviation", "quality" (the
    Class-A check), "fit", "cage", "stages" (seconds each), "seconds",
    "withinTime"."""
    from . import fairfit, sparsecage, subd

    t0 = time.time()
    stages = {}

    def stage(name, t):
        stages[name] = round(time.time() - t, 2)
        if progress:
            progress(f"{name}: {stages[name]} s")

    t = time.time()
    if symmetry == "auto":
        from .symmetry import find_symmetries
        syms = find_symmetries(mesh)
    else:
        syms = list(symmetry or [])
    sigma = float(min(s.noise for s in syms)) if syms else None
    stage("symmetry", t)

    t = time.time()
    given = marked_lines(lines)
    found = []
    if find_lines:
        from .featurelines import feature_lines
        try:
            found = feature_lines(_coarse(mesh, sigma), noise=sigma, symmetry=syms or None)
        except Exception as e:
            if progress:
                progress(f"feature lines not read ({type(e).__name__}: {e})")
        if not sharpen:
            # a melted edge cannot be told from a tight blend (featurelines: a sharp edge blurred by s
            # reads as a radius of about 2 s), and the blend is the reading that is right to within the
            # melt either way: a found line guides the layout and stays smooth. Measured on the bench at
            # typical lumps, found lines taken sharp against taken as ridges: mouse 0.33 against 0.13 mm
            # to truth, with kinks of 3-5 degrees where a half-read crease met the fairing. Sharp is
            # said by a person (`lines=`) or asked for (`sharpen`).
            for f in found:
                f.kind = "ridge"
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
    if families:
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
    tol = float(tolerance) if tolerance else (sigma if sigma else subd.pick_tolerance(noise=subd.noise(mesh))[0])
    cage = sparsecage.sparse_cage(mesh, tol, symmetry=syms or None, lines=all_lines or None, families=fam, sigma=sigma)
    crep = dict(getattr(cage, "report", {}) or {})
    stage("cage", t)

    t = time.time()
    cage, H, frep = fairfit.fair_fit(cage, mesh, sigma, symmetry=syms or None, lines=all_lines or None, families=fam)
    # read fine enough that the facets are not the error measured (a 32-quad cage at the fit's level is
    # 500 facets: 0.1 mm of chord on a mouse): at least FINE facets, each level four times the last
    lv = int(np.clip(np.ceil(np.log(FINE / max(len(cage.Q), 1)) / np.log(4.0)), 2, 5))
    surface = fairfit.limit_mesh(subd.Hierarchy(subd.Cage(cage.V, cage.Q, sharp=cage.sharp), lv), cage.V)
    stage("fit", t)

    t = time.time()
    shape, faces, free, valid, q = _brep(cage, tol, g2=g2, progress=progress)
    step = None
    if out:
        from .step import write_step
        wrote = write_step(shape, str(out), verify=valid and not free, decimals=None)
        valid = bool(valid and wrote.get("readBackValid", valid))
        step = str(out)
    stage("patches", t)

    t = time.time()
    dev = deviation(surface, mesh)
    quality = None
    if check:
        from . import classa
        try:
            quality = classa.check(shape, target=target)
        except Exception as e:
            quality = {"pass": None, "error": f"{type(e).__name__}: {e}"}
    if heatmap:
        from .benchmarks.resurface_bench import heatmap as draw
        draw(surface, mesh, str(heatmap))
    stage("gates", t)

    sec = round(time.time() - t0, 2)
    val = np.bincount(np.asarray(cage.Q).ravel(), minlength=len(cage.V))
    return {
        "surface": surface, "shape": shape, "step": step, "faces": faces, "valid": valid, "freeEdges": free,
        "quads": int(len(cage.Q)), "stars": int((val != 4).sum()), "patches": q,
        "symmetry": [dict(kind=s.kind, point=np.asarray(s.point, float).tolist(), normal=np.asarray(s.normal, float).tolist(),
                          rms=round(float(s.rms), 4), noise=round(float(s.noise), 4),
                          coverage=round(float(s.coverage), 3)) for s in syms],
        "sigma": sigma, "tolerance": tol,
        "lines": [dict(kind=ln.kind, closed=bool(ln.closed), points=int(len(ln.points)),
                       marked=i < len(given)) for i, ln in enumerate(all_lines)],
        "regions": [dict(kind=r.kind, area=round(float(r.area), 1), rms=round(float(r.rms), 4))
                    for r in (fam.regions if fam is not None else [])],
        "deviation": {k: round(v, 4) for k, v in dev.items()}, "quality": quality,
        "fit": {k: v for k, v in frep.items() if k != "trail"}, "cage": crep,
        "stages": stages, "seconds": sec, "withinTime": bool(sec <= TIME_GATE),
    }


def resurface_file(source, out, lines=None, size=None, scale=None, up=None, heatmap=None, progress=None,
                   view_lines=None, image=None, **kw):
    """`loadpath resurface`: any mesh file in (exterior.load_exterior
    closes and scales it), `out` (.step) and a .json report beside it."""
    import json
    import os

    from .exterior import load_exterior

    ext = load_exterior(source, size=size, scale=scale, up=up)
    mesh = ext.mesh if hasattr(ext, "mesh") else ext
    if isinstance(lines, (str, os.PathLike)):
        with open(lines) as f:
            lines = json.load(f)
    view_rep = None
    if view_lines is not None:
        # marks on a concept image (pixels) become 3D lines through the camera the image shows the mesh from
        from . import viewlines
        if image is None:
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
        view = viewlines.fit_view(mesh, image)
        got = viewlines.lines_from_view(mesh, view, marks, symmetry=syms)
        got = [viewlines.snap_to_crest(mesh, g) for g in got]
        lines = (list(lines) if lines else []) + got
        view_rep = dict(view.to_dict(), lines=len(got), modes=sorted({g["mode"] for g in got}))
    r = resurface(mesh, out=out, lines=lines, heatmap=heatmap, progress=progress, **kw)
    rep = {k: v for k, v in r.items() if k not in ("surface", "shape")}
    if view_rep is not None:
        rep["view"] = view_rep
    with open(os.path.splitext(str(out))[0] + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return rep
