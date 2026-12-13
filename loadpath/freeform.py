"""
Freeform surfacing from a document, and the audit of any exterior's joins:
what `loadpath freeform`, `loadpath joins` and the MCP tools of the same
names run. The work is surfacing.py's (docs/FREEFORM.md); this is the way in
for an agent that writes JSON, not Python.

A document names its surfaces (a loft, a grid fit, a flat, a NURBS patch
or a revolution) and then lists steps, each the thing a surfacing
artist does by hand: cut an opening, fillet two crossing surfaces, blend
across a gap, cap an open edge, pull a surface by a handle. Edges are never
numbered: an open edge is named by a point near it. Every join made is
measured (gap mm, tangent degrees, curvature 1/mm) and the result is read
back as a whole by `surfacequality.joins`. The exact construction path is
checked against circular sections on a STEP round trip.
"""
import json
import os

import numpy as np



def _load_mesh_file(source, **kw):
    from .exterior import load_mesh
    return load_mesh(source, **kw)

def _ring(d, n=96):
    """A closed section from {"centre", "radii": [a, b] | r, "x", "y",
    "exponent"}: a superellipse in the plane of x and y (exponent 2 an
    ellipse, more squarer)."""
    c = np.asarray(d["centre"], float)
    r = d["radii"]
    a, b = (float(r), float(r)) if np.isscalar(r) else map(float, r)
    x = np.asarray(d.get("x", [1.0, 0.0, 0.0]), float)
    y = np.asarray(d.get("y", [0.0, 1.0, 0.0]), float)
    x = x / np.linalg.norm(x)
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    e = 2.0 / float(d.get("exponent", 2.0))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + float(d.get("start", 0.0))
    ct, st = np.cos(t), np.sin(t)
    return c + (a * np.sign(ct) * np.abs(ct) ** e)[:, None] * x + (b * np.sign(st) * np.abs(st) ** e)[:, None] * y


def _loop(d, n=96):
    return _ring(d, n) if isinstance(d, dict) else np.asarray(d, float)


def _surface(d):
    from . import surfacing as S
    if sum(k in d for k in ("loft", "points", "flat", "nurbs", "revolve")) != 1:
        raise ValueError("choose one surface type from loft, points, flat, nurbs or revolve")
    if "peakSamples" in d and d.get("peakMethod") not in ("fair", "project"):
        raise ValueError("peakSamples requires peakMethod='fair' or 'project'")
    if "peakMethod" in d and "maxDeviation" not in d:
        raise ValueError("peakMethod requires maxDeviation")
    if "maxDeviation" in d and ("rmsTolerance" not in d or d.get("energy", "jerk") != "jerk"):
        raise ValueError("maxDeviation needs rmsTolerance and jerk energy on a points grid")
    if "rmsTolerance" in d and ("points" not in d or "fair" in d or "tolerance" in d):
        raise ValueError("rmsTolerance requires a points grid and cannot be combined with fair or tolerance")
    for key in ("tolerance", "degree", "energy"):
        if key in d and "points" not in d:
            raise ValueError(f"{key} applies only to a grid of points")
    if "nurbs" in d or "revolve" in d:
        if any(k in d for k in ("poles", "fair", "closed")):
            raise ValueError("exact surfaces take their controls inside nurbs or revolve.profile, without fit settings")
    if "nurbs" in d:
        n = d["nurbs"]
        return S.Surface(n["poles"], n.get("udeg", 3), n.get("vdeg", 3),
                         uknots=n.get("uknots"), vknots=n.get("vknots"), weights=n.get("weights"))
    if "revolve" in d:
        r = d["revolve"]
        p = r["profile"]
        if "poles" in p:
            if "centre" in p or "radii" in p:
                raise ValueError("revolve.profile needs either a pole list or an arc")
            profile = S.Curve(p["poles"], p.get("degree", 3), knots=p.get("knots"), weights=p.get("weights"))
        else:
            # The default meridian is in the xz plane for rotation about z.
            profile = S.arc(p["centre"], p["radii"], y=p.get("y", [0, 0, 1]),
                            **{k: p[k] for k in ("x", "start", "angle") if k in p})
        return S.revolve(profile, **{k: r[k] for k in ("origin", "axis", "angle") if k in r})
    if "loft" in d:
        secs = [_loop(s) for s in d["loft"]]
        closed = bool(d.get("closed", True))
        return S.loft(secs, closed=closed, poles=tuple(d.get("poles", (24, max(4, min(16, len(secs) + 2))))),
                      fair=float(d.get("fair", 1e-6)), start=(lambda i: secs[i][0]) if closed else None)
    if "points" in d:
        P = np.asarray(d["points"], float)
        if P.ndim != 3 or P.shape[2] != 3:
            raise ValueError("a patch's points are a grid: rows of [x, y, z] points, every row as long")
        poles = tuple(d.get("poles", (min(P.shape[0], 12), min(P.shape[1], 12))))
        rms = d.get("rmsTolerance")
        energy = d.get("energy", "jerk" if rms is not None else "bending")
        degree = int(d.get("degree", 3))
        if rms is not None and energy == "jerk":
            return S.fit_panel(P, float(rms), poles, degree=degree, max_deviation=d.get("maxDeviation"),
                               peak_method=d.get("peakMethod", "backoff"), peak_samples=d.get("peakSamples"))
        return S.fit_surface(P, poles, fair=float(d.get("fair", 1e-6)), degree=degree,
                             energy=energy, tolerance=d.get("tolerance"), rms_tolerance=rms)
    if "flat" in d:
        f = d["flat"]
        c = np.asarray(f["centre"], float)
        x, y = np.asarray(f["x"], float), np.asarray(f["y"], float)
        x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
        a, b = (0.5 * float(v) for v in f["size"])
        g = np.linspace(-1, 1, 6)
        return S.fit_surface(np.stack([c + u * a * x + v * b * y for u in g for v in g]).reshape(6, 6, 3), (4, 4), fair=0.0)


def _open_edges(face):
    """A face's open edges as loops: each opening's edges together, each
    outer free edge alone, with points along each."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    from . import surfacing as S
    holes = S.hole_edges(face)
    in_hole = [e for h in holes for e in h]
    loops = [h for h in holes] + [[e] for e in S.boundary_edges(face) if not any(e.IsSame(x) for x in in_hole)]
    out = []
    for es in loops:
        pts = []
        for e in es:
            c = BRepAdaptor_Curve(e)
            for t in np.linspace(c.FirstParameter(), c.LastParameter(), 24):
                p = c.Value(float(t))
                pts.append([p.X(), p.Y(), p.Z()])
        out.append((es, np.asarray(pts)))
    return out


def _edge_near(face, point, what):
    loops = _open_edges(face)
    if not loops:
        raise ValueError(f"{what}: the surface has no open edge")
    p = np.asarray(point, float)
    return min(loops, key=lambda l: np.linalg.norm(l[1] - p, axis=1).min())[0]


def _uv(s, p):
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt
    pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), s.geom)
    if pr.NbPoints() == 0:
        raise ValueError(f"edit: {list(p)} does not project onto the surface")
    return pr.LowerDistanceParameters()


def _num(d):
    def r(v):
        return round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v
    return {k: ([r(x) for x in v] if isinstance(v, (list, tuple)) else r(v)) for k, v in d.items()
            if isinstance(v, (int, float, np.floating, str, list, tuple))}


def build(spec, out_dir="freeform", base_dir=None):
    """Build a freeform document (schema 'freeform'). Writes
    out_dir/<name>.step, .stl, -joins.png and .json; returns the report:
    {"ok", "closed", "watertight", "faces", "steps": what each step
    measured, "joins": every join graded, "worst": the grade counts}."""
    from . import surfacequality as Q
    from . import surfacing as S
    from .schema import lint
    from .stepedit import _quiet
    if isinstance(spec, str):
        base_dir = base_dir or os.path.dirname(os.path.abspath(spec))
        with open(spec) as fh:
            spec = json.load(fh)
    issues = [i for i in lint(spec, "freeform") if i["level"] == "error"]
    if issues:
        return {"ok": False, "issues": issues}
    name = spec.get("name", "freeform")
    surf, fits = {}, {}
    for k, d in spec["surfaces"].items():
        try:
            surf[k] = _surface(d)
        except ValueError as exc:
            issues.append({"level": "error", "path": f"$.surfaces.{k}", "message": str(exc)})
            continue
        if "points" in d:
            fits[k] = surf[k].fit
            if "tolerance" in d and not fits[k]["withinTolerance"]:
                issues.append({"level": "error", "path": f"$.surfaces.{k}.tolerance",
                               "message": f"maximum fit error {fits[k]['maxDeviation']} mm exceeds "
                                          f"{d['tolerance']} mm at the supplied pole limits"})
    if issues:
        return {"ok": False, "issues": issues, "fits": fits}
    steps = []

    def face(k):
        if k not in surf:
            raise ValueError(f"no surface named {k!r} (have {sorted(surf)})")
        return surf[k].face() if isinstance(surf[k], S.Surface) else surf[k]

    def side(d, what):
        f = face(d["surface"])
        return f, _edge_near(f, d["edge"], what)

    for i, st in enumerate(spec.get("steps", [])):
        op, what = st["op"], f"steps[{i}] ({st['op']})"
        cont = st.get("continuity", "G2")
        if op == "cut":
            keep = st.get("keep", "outside")
            r = S.cut(face(st["surface"]), _loop(st["loop"]), keep)
            if keep == "both":
                surf[st["surface"]], surf[st["as"]] = r
            else:
                surf[st.get("as", st["surface"])] = r
            steps.append({"op": op})
        elif op == "fillet":
            a, b = st["surfaces"]
            keep = st.get("keep", [None, None])
            surf[a], bl, surf[b] = S.fillet(face(a), face(b), st["radius"], cont, st.get("lead", 1.0),
                                            tuple(None if k is None else np.asarray(k, float) for k in keep))
            surf[st.get("as", f"{a}-{b} fillet")] = bl
            steps.append({"op": op, **_num(bl.fit)})
        elif op == "blend":
            cont = tuple(cont) if isinstance(cont, list) else cont
            lead = st.get("lead", 1.0)
            bl = S.blend(side(st["from"], what), side(st["to"], what), cont, tuple(lead) if isinstance(lead, list) else lead)
            surf[st.get("as", f"blend {i}")] = bl
            steps.append({"op": op, **_num(bl.fit)})
        elif op == "cap":
            bnd = []
            for d in st["edges"]:
                f, es = side(d, what)
                bnd += [(e, f, d.get("continuity", cont)) for e in es]
            surf[st.get("as", f"cap {i}")], err = S.cap(bnd, lead=st.get("lead", 1.0))
            steps.append({"op": op, **_num({k: (list(err[k]) if k == "poles" else float(err[k]))
                                            for k in ("G0", "G1", "G2", "poles")})})
        elif op == "refine":
            s = surf.get(st.get("surface"))
            if not isinstance(s, S.Surface) or not ("u" in st or "v" in st):
                raise ValueError(f"{what}: supply an uncut surface name and interior knots in u or v")
            refined = s.insert_knots(st.get("u", ()), st.get("v", ()))
            surf[st["surface"]] = refined
            steps.append({"op": op, "poles": list(refined.poles.shape[:2])})
        elif op == "edit":
            from .surfaceedit import default_tolerances
            s = surf.get(st["surface"])
            if not isinstance(s, S.Surface):
                raise ValueError(f"{what}: edit a surface before it is cut, filleted or capped")
            mv = [(*_uv(s, m["at"]), m["by"]) for m in st["moves"]]
            hold = [_uv(s, p) for p in st.get("hold", [])]
            edited = S.edit(s, mv, hold, int(st.get("freeze", 2)), st.get("energy", "bending"))
            steps.append({"op": op, **edited.fit})
            # Same handle threshold as surfaceedit.move. A frozen control net
            # can leave no freedom to reach a target on a small rational patch.
            if edited.fit["openedSeams"] or not edited.fit["handleError"] <= default_tolerances()["g0"] * 1e-3:
                reason = "opened a closed seam" if edited.fit["openedSeams"] else "could not satisfy the handles"
                return {"ok": False, "error": f"{what} {reason} on {st['surface']}", "steps": steps, "fits": fits}
            surf[st["surface"]] = edited
        else:
            raise ValueError(f"{what}: op is cut, fillet, blend, cap, refine or edit")
    faces = [face(k) for k in surf]
    try:
        shape, closed = S.sew_solid(faces), True
    except RuntimeError as exc:
        reason = str(exc)
        shape, closed = S.sew(faces), False
    m = S.mesh(shape, 0.01, 0.05)
    if closed and not m.is_watertight:
        reason = "the tessellation is open"
        shape, closed = S.sew(faces), False
    out = os.path.join(base_dir or os.getcwd(), out_dir)
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, name)
    with _quiet():  # OpenCascade transfer statistics would corrupt the CLI/MCP JSON.
        S.write_step(shape, stem + ".step")
    m.export(stem + ".stl")
    js = Q.join_sheet(shape, stem + "-joins.png", mesh=m)
    worst = {}
    for j in js:
        worst[j["grade"]] = worst.get(j["grade"], 0) + 1
    rep = {"ok": bool(closed or not spec.get("closed", False)), "name": name, "closed": closed,
           "watertight": bool(m.is_watertight), "faces": len(faces), "names": list(surf), "steps": steps,
           "joins": [{k: j[k] for k in ("faces", "grade", "G0", "G1", "G2")} for j in js], "grades": worst,
           "step": stem + ".step", "stl": stem + ".stl", "sheet": stem + "-joins.png", "report": stem + ".json"}
    if fits:
        rep["fits"] = fits
    if spec.get("closed") and not closed:
        rep["error"] = f"expected one closed solid, got an open or invalid result ({reason})"
    with open(stem + ".json", "w") as fh:
        json.dump(rep, fh, indent=1)
    return rep


def audit(path, out=None, limit=12, min_radius=None):
    """Every join of an exterior, graded, with a zebra close-up of each
    (out, default beside the file as <name>-joins.png). A STEP file is read
    face by face (`surfacequality.joins`: crease | tangent | curvature at
    each shared edge, with the gap, the angle and the curvature jump). A
    mesh (STL, OBJ, 3MF, GLB) has no faces, so its creases and rounds are
    found and each round read across its width (`mesh_joins`: a constant
    radius is "tangent", one that eases in "curvature", too few facets to
    tell "unresolved"). Nothing is changed."""
    from . import surfacequality as Q
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    out = out or os.path.splitext(path)[0] + "-joins.png"
    ext = os.path.splitext(path)[1].lower()
    if ext in (".step", ".stp"):
        from .step import read_step
        js = Q.join_sheet(read_step(path), out, limit=limit)
        kind, rows = "brep", [{k: j[k] for k in ("faces", "grade", "G0", "G1", "G2", "centre")} for j in js]
    else:
        import trimesh
        m = _load_mesh_file(path)
        js = Q.mesh_join_sheet(m, out, limit=limit, min_radius=min_radius)
        kind = "mesh"
        rows = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in j.items() if k not in ("normal", "radius", "outward")}
                for j in js]
        for r in rows:
            r["centre"] = [round(float(x), 2) for x in r["centre"]]
    grades = {}
    for j in js:
        grades[j["grade"]] = grades.get(j["grade"], 0) + 1
    return {"ok": True, "kind": kind, "joins": rows, "grades": grades, "sheet": out}
