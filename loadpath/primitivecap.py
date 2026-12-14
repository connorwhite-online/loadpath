"""Replace a connected, shallow B-spline cap by one trimmed analytic plane.

Checked on the generated remote's crowned top, including all four rounded
shoulders after STEP readback. Assumes a single disk with each rim edge a
whole side of a different shoulder. The tolerance is relative to the input
STEP. This opt-in edit leaves meshing and automatic reconstruction alone.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import classa, families, step, stepedit as X, surfaceedit as E, surfacing as S


def _peak(delta):
    return float(np.linalg.norm(delta, axis=-1).max())


def _projection(plane, points):
    return plane.closest(points.reshape(-1, 3)).reshape(points.shape) - points


def _normals(surface, interior=False):
    def sites(axis):
        t = E._span_grid(surface.breaks(axis), 2 * surface._axis(axis)[1])
        return (t[1:] + t[:-1]) / 2 if interior else t

    u, v = sites("u"), sites("v")
    return np.cross(surface.derivative(u, v, 1, 0), surface.derivative(u, v, 0, 1))


def _cap(m, seed, plane, tolerance):
    """Flood only through faces whose entire positive-weight hull fits."""
    from OCP.TopAbs import TopAbs_REVERSED

    m.face(seed)
    orientation = None
    seen, cap, pending = set(), {}, [int(seed)]
    while pending:
        i = pending.pop()
        if i in seen:
            continue
        seen.add(i)
        g, spline = X._bspline_of(m.face(i))
        if not spline:
            continue
        s = S.Surface.from_geom(g)
        shift = _peak(_projection(plane, s.poles))
        if shift <= tolerance:
            # A shallow recess or thin wall can also fit in the band.
            # Avoid flattening an overhang or the far side of a thin part.
            dot = _normals(s, interior=True) @ plane.p["n"]
            if m.face(i).Orientation() == TopAbs_REVERSED:
                dot = -dot
            if orientation is None:
                orientation = np.sign(dot.flat[0])
            if not np.all(dot * orientation > 0):
                raise X.NotEditable("cap turns back in projection")
            cap[i] = shift
            pending.extend(X._other(row, i) for row in m.edges_of(i))
    if not cap:
        raise X.NotEditable("seed is not a B-spline within the plane band")

    rim = {}
    for i in cap:
        for row in m.edges_of(i):
            j = X._other(row, i)
            if j in cap:
                continue
            if j in rim:
                raise X.NotEditable("a shoulder shares multiple edges with the cap")
            surface = X._need_face(m, j)
            side = X.side_of(m.face(j), row[1])
            rim[j] = (surface, side)
    if not rim:
        raise X.NotEditable("no rim around the cap")
    return cap, rim


def _rows(surface, side, plane):
    """Six endpoint conditions and one degree of freedom across a blend.

    The first three rows lie on the plane, so the first and second normal
    derivatives vanish identically along the rim. Keep the opposite three
    rows fixed, preserving the far edge through second order.
    """
    g = surface.geom.Copy()
    g.IncreaseDegree(*(max(6, p) if axis == side[0] else p
                       for axis, p in zip("uv", (surface.udeg, surface.vdeg))))
    elevated = S.Surface.from_geom(g)
    delta = np.zeros_like(elevated.poles)
    rows = E._fwd(elevated.poles, side)[:4]
    E._fwd(delta, side)[:4] = _projection(plane, rows)
    return elevated, delta


def _comb(face, size, grid):
    row, = classa.face_metrics(face, grid=grid, size=size)
    return {k: row[k] for k in ("cvEnergy", "rate", "extrema", "singular")}


def _blend(rim, plane, tolerance, size):
    """Use the same normal correction factor all around the rim so that
    matching cross sections at a corner stay matched. Minimise the worst
    relative curvature variation and peak rate over the shoulders."""
    from scipy.optimize import minimize_scalar

    data = {}
    for i, (s, side) in rim.items():
        elevated, delta = _rows(s, side, plane)
        rows = E._fwd(delta, side)
        if _peak(rows[:3]) > tolerance:
            raise X.NotEditable("G2 rim rows would exceed the movement limit")
        data[i] = (elevated, delta, side)

    def patches(factor):
        result = {}
        for i, (s, delta, side) in data.items():
            d = delta.copy()
            E._fwd(d, side)[3] *= factor
            result[i] = s.with_poles(s.poles + d)
        return result

    def metrics(surfaces):
        rows = (_comb(s.face(), size, 24) for s in surfaces.values())
        return np.array([[row["cvEnergy"], row["rate"]] for row in rows])

    baseline = metrics({i: s for i, (s, _) in rim.items()})

    def score(factor):
        return float((metrics(patches(factor)) / np.where(baseline > 0, baseline, 1.)).max())

    # The fourth row also has to respect the distance band. Unchanged
    # weights make every surface displacement a convex sum of pole moves.
    peak = max(_peak(E._fwd(d, side)[3]) for _, d, side in data.values())
    factor = 0.
    if peak:
        bound = tolerance / peak
        opt = minimize_scalar(score, bounds=(-bound, bound), method="bounded")
        if opt.success and opt.fun < score(0.):
            factor = opt.x
    new = patches(factor)
    for i in rim:
        if not np.all((_normals(new[i]) * _normals(data[i][0])).sum(axis=-1) > 0):
            raise X.NotEditable(f"shoulder {i} folds under the reblend")
    move = max(_peak(new[i].poles - data[i][0].poles) for i in rim)
    return new, move


def _plane_face(faces, rim, plane):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
    from OCP.OCP.collections import List_TopoDS_Shape
    from OCP.gp import gp_Pln, gp_Pnt, gp_Dir

    edges = List_TopoDS_Shape()
    for i, (_, side) in rim.items():
        edge, = (e for e in S.boundary_edges(faces[i]) if X.side_of(faces[i], e) == side)
        edges.Append(edge)
    maker = BRepBuilderAPI_MakeWire()
    maker.Add(edges)
    if not maker.IsDone() or maker.Wire().NbChildren() != len(rim) or not maker.Wire().Closed():
        raise X.NotEditable("projected rim does not form one closed wire")
    pln = gp_Pln(gp_Pnt(*plane.p["c"]), gp_Dir(*plane.p["n"]))
    face = BRepBuilderAPI_MakeFace(pln, maker.Wire(), True).Face()
    if not step.shape_valid(face):
        raise X.NotEditable("invalid projected rim")
    return face


def _check(m, cap, rim, faces, new, back, size, tolerance, move):
    from OCP.Geom import Geom_Plane

    mapping = X._face_map(faces, back.faces)
    if (not mapping or back.solids != 1 or back.open
            or not isinstance(X._bspline_of(back.face(mapping[0]))[0], Geom_Plane)):
        raise X.NotEditable("STEP did not preserve the solid and planar cap")
    kept = [i for i in range(len(m.faces)) if i not in cap]
    fmap = dict(zip(kept, mapping[1:]))
    fmap.update(dict.fromkeys(cap, mapping[0]))
    expected = Counter(tuple(sorted((fmap[i], fmap[j]))) for *_, (i, j) in m.edges if i not in cap or j not in cap)
    if expected != Counter(tuple(sorted(row[4])) for row in back.edges):
        raise X.NotEditable("STEP changed a face adjacency")
    error = max(X._readback_error(new[i], back.face(fmap[i])) for i in rim)
    if move + error > tolerance:
        raise X.NotEditable("reopened shoulder exceeds the movement limit")

    # A fresh grid, including every affected seam (no crease exclusion).
    edges, _ = classa.edge_metrics(back.shape, samples=73, size=size)
    edited = {mapping[0], *(fmap[i] for i in rim)}
    live = [e for e in edges if edited.intersection(e["faces"])]
    tol = X._tolerance("A", size)
    if (any(classa._edge_failures(live, classa.thresholds("A", size)).values())
            or not all(E._within(e, 2, tol) for e in live)):
        raise X.NotEditable("an edited seam missed G2 or a Class A join limit")
    shoulders = []
    for i in rim:
        a, b = (_comb(face, size, 73) for face in (m.face(i), back.face(fmap[i])))
        if b["singular"] or any(b[k] > a[k] for k in ("extrema", "cvEnergy", "rate")):
            raise X.NotEditable(f"shoulder {i} became singular, less fair or gained a curvature turn")
        shoulders.append({"face": i, "newFace": fmap[i], "before": a, "after": b})

    def worst(rows):
        return {k: max(e[k] for e in rows) for k in ("G0", "G1", "G2", "stripeKink")}

    return {"removedFaces": sorted(cap), "planeFace": mapping[0], "shoulders": shoulders,
            "capPoleMove": max(cap.values()), "shoulderPoleMove": move, "readbackError": error,
            "rim": worst([e for e in live if mapping[0] in e["faces"]]), "allEditedJoins": worst(live)}


def snap_planar_cap(path, out, *, seed, samples, tolerance):
    """Write a new STEP only after checking the re-opened solid and seams.

    Pass measured XYZ samples of the nominally flat region and a seed face
    from stepedit.info. Raise on a failed edit. The returned metrics concern
    edited faces and joins, not the whole part's Class A grade.
    """
    if Path(path).resolve() == Path(out).resolve():
        raise ValueError("provide an output path different from the source")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a positive finite tolerance in mm")
    points = np.asarray(samples, float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all()
            or np.linalg.matrix_rank(points - points.mean(0)) < 2):
        raise ValueError("expected non-collinear XYZ samples")
    plane = families.fit_plane(points)
    delta = _projection(plane, points)
    if _peak(delta) > tolerance:
        raise X.NotEditable("samples exceed the plane band")
    m = X.Model.read(path)
    if m.solids != 1 or m.open or X._count(m.shape, "SHELL") != 1 or not step.shape_valid(m.shape):
        raise X.NotEditable("expected a valid single-shell solid")
    cap, rim = _cap(m, seed, plane, tolerance)
    before = classa.check(m.shape, faces=False, samples=73)
    if any(set(m.by_edge[e][4]).intersection(cap) for e in before["creases"] if e in m.by_edge):
        raise X.NotEditable("refusing to smooth a design crease")
    size = before["size"]
    new, move = _blend(rim, plane, tolerance, size)
    faces = X._replaced(m, new)
    kept = [_plane_face(faces, rim, plane)] + [f for i, f in enumerate(faces) if i not in cap]
    body = S.sew_solid(kept)
    with TemporaryDirectory(dir=Path(out).parent) as temp:
        candidate = Path(temp) / "candidate.step"
        with X._quiet():
            data = step.write_step(body, str(candidate), decimals=None, verify=True, keep_readback=True)
        if not data["readBackValid"]:
            raise X.NotEditable("invalid STEP readback")
        back = X.Model(data["readBackShape"])
        report = _check(m, cap, rim, kept, new, back, size, tolerance, move)
        candidate.replace(out)
    report["fit"] = {"peak": _peak(delta), "rms": float(np.sqrt(np.mean(np.sum(delta**2, axis=-1)))),
                     "point": plane.p["c"].tolist(), "normal": plane.p["n"].tolist()}
    return report
