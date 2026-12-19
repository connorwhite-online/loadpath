"""
A SubD cage to STEP, and cage edits by region (the Alias path).

`cage_to_step` turns an all-quad cage (closed, manifold, optional crease
edges) into a STEP of B-spline patches lying on its Catmull-Clark limit
surface: the same layout, G2 star-point caps and sewing `loadpath surface`
uses after fitting a mesh, started from your cage instead of a mesh.

    cage = Cage(V, Q, sharp=crease_pairs)            # or read_obj("body.obj", sharp=...)
    rep = cage_to_step(cage, "body.step")            # rep["valid"], rep["freeEdges"], rep["stepFaces"]

Edits that keep all quads, by region:

- `faces_in(cage, outline, direction)`: the cage faces whose centres fall
  inside a closed outline seen along `direction` (a lamp or pillar outlined
  in a view), on the side of the cage facing the viewer;
- `inset_region(cage, outline, direction, shrink)`: ring-inset those faces
  (`subdedit.inset`), giving a patch with a border loop to crease or move;
- `insert_loop(cage, polyline)`: a loop of new edges along a curve on the
  surface: the polychord (strip of quads) the curve runs along is split, and
  the new vertices are moved until the limit surface passes through the
  curve (left at the strip's midpoints if that would reshape the surface).

The cage must be closed; an open cage raises `CageTopologyError`.
Assumptions: crease edges keep their sharpness through a loop insertion (a
crossed crease splits into two creases); the loop is placed by the limit
surface, `report["loopDeviation"]` says how close (mm) and
`report["shapeChange"]` how far the edit moved the surface (mm).
"""
from __future__ import annotations

import time

import numpy as np

from . import subd
from .subd import Cage, Hierarchy


def read_obj(path, sharp=None):
    """A Cage from a Wavefront OBJ of quads (`v`, `f` lines). `sharp`: vertex
    index pairs (0-based) of crease edges; OBJ has no standard crease tag."""
    V, Q = [], []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            V.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            idx = [int(x.split("/")[0]) - 1 for x in p[1:]]
            if len(idx) != 4:
                raise subd.CageTopologyError(f"face with {len(idx)} corners: the cage must be all quads")
            Q.append(idx)
    return Cage(V, Q, sharp=sharp)


def cage_to_step(cage, path, tolerance=0.02, progress=None, layout="auto", grade=False):
    """STEP of patches on the limit surface of `cage`. Returns a report:
    valid, freeEdges, stepFaces, layout, volume, seconds, path.

    `layout="cage"`: one STEP face per cage quad (the patch layout IS the cage's, so
    a designer's loops are the surface's lines). Away from extraordinary vertices a
    patch is the limit surface itself, bicubic, and neighbours meet G2 (to rounding);
    a quad at an extraordinary vertex is a degree-7 patch fitted to the limit points
    and tangent planes (G1 to the angle reported). Creased cage edges stay sharp
    (a patch never spans one). The report adds `deviation` (largest distance of any
    patch from the Catmull-Clark limit surface at its samples, mm, split regular /
    irregular), `edgeAngleDeg` (normal angle across shared edges: max, p99) and the
    patch counts. `"auto"` (default) tries the longer fitted rectangles with G2 star
    caps first (fewer, larger faces along the cage's own lines; G2 at star points too)
    and falls back to the cage's quads. A cage with fading creases (finite `sharp.levels`) is first subdivided until they have run out (`subdividedForFadingCreases` steps, 4x the faces a step; the surface is the same). `grade=True` adds `classA`: loadpath's class-A
    grade of the written STEP (pass, class, worst value per metric). Measured on a
    rounded cube cage (8 valence-3 corners, 384 quads): layout "cage" has G2 across
    the regular patches (deviation 4e-14), the star patches are G1 only (deviation
    0.001 mm, edge angle 0.0035 deg) and the grade's stripe kink there is 2.4 deg
    (limit 1), so it does not pass class A at the star points; "auto" caps them G2."""
    cage, nref = _settle_soft_creases(cage)
    rep = _cage_layout(cage, path, progress) if layout == "cage" else _auto_layout(cage, path, tolerance, progress)
    if nref:
        rep["subdividedForFadingCreases"] = nref
    if grade:
        from . import classa
        g = classa.check_file(str(path))
        rep["classA"] = {"pass": bool(g["pass"]), "class": g["class"], "worst": {k: round(float(v["value"]), 4) for k, v in g["worst"].items()}}
    return rep


def _settle_soft_creases(cage):
    """A cage with fading (finite-level) creases, subdivided until every level has run out: the
    same limit surface, now with only infinite creases, so every face is one exact bicubic patch
    (a face beside a semi-sharp edge is not). Returns (cage, steps). Faces grow 4x a step."""
    from .subd import subdivision_matrix
    lv = cage.level[cage.crease]
    fin = lv[np.isfinite(lv)]
    steps = int(fin.max()) if len(fin) else 0
    for _ in range(steps):
        S, Q2, sh = subdivision_matrix(cage)
        cage = Cage(S @ cage.V, Q2, sharp=sh)
    return cage, steps


def _auto_layout(cage, path, tolerance, progress):
    import os

    from OCP.BRepCheck import BRepCheck_Analyzer

    from .step import _volume, write_step
    from .subdlines import lay_out
    t0 = time.time()
    Hp = Hierarchy(Cage(cage.V, cage.Q, sharp=cage.sharp), subd.LEVEL + 1)
    C = cage.V
    layout, b, shape, free, valid = "lines", None, None, 1, False
    try:
        b, q = lay_out(Hp, C, tolerance, progress=progress, g2=True)
        if b is not None:
            b = [x for x in b if x[0] != "band"]
            shape, free = subd.to_brep(b)
            valid = bool(BRepCheck_Analyzer(shape).IsValid())
    except Exception as e:                                   # a layout that cannot be built: use faces
        if progress:
            progress(f"lines layout failed ({type(e).__name__}: {e}); patches face by face")
        b = None
    if b is None or free or not valid:
        layout = "faces"
        bs, lay = subd.patches(Hp, C, 3, irregular=7, refine=0)
        b = subd.pack(Hp, C, bs, lay)
        shape, free = subd.to_brep(b)
        valid = bool(BRepCheck_Analyzer(shape).IsValid())
    wrote = write_step(shape, path, verify=valid, decimals=None)
    dev = _limit_deviation(Hp, C, shape)
    return {"path": str(path), "bytes": os.path.getsize(path), "layout": layout, "deviation": dev, "stepFaces": int(len(b)),
            "freeEdges": int(free), "valid": bool(valid and not free and wrote.get("readBackValid", valid)),
            "volume": round(float(_volume(shape)), 3), "creases": int(cage.crease.sum()),
            "seconds": round(time.time() - t0, 1)}


def _limit_deviation(H, C, shape, n=3000, seed=0):
    """Distance from the cage's Catmull-Clark limit points to the STEP's surface
    (sampled limit points; the surface is its fine tessellation, so add ~0.01 mm)."""
    from .surfacing import mesh
    from scipy.spatial import cKDTree
    L = H.limit(C)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(L), min(n, len(L)), replace=False)
    m = mesh(shape, 0.005)
    d = trimesh_distance(m, L[pick])
    return {"max": round(float(d.max()), 4), "p99": round(float(np.percentile(d, 99)), 4), "samples": int(len(pick))}


def trimesh_distance(m, X):
    import trimesh
    return np.abs(trimesh.proximity.closest_point(m, X)[1])


def _cage_layout(cage, path, progress=None):
    import os

    from OCP.BRepCheck import BRepCheck_Analyzer

    from .step import _volume, write_step
    t0 = time.time()
    Hp = Hierarchy(Cage(cage.V, cage.Q, sharp=cage.sharp), subd.LEVEL + 1)
    C = cage.V
    bs, lay = subd.patches(Hp, C, 3, irregular=7, refine=0)
    q = subd.patch_quality(Hp, C, bs, lay)
    b = [("bezier", x) for x in bs]                           # not merged: one face per cage quad (the cage's loops stay the surface's lines)
    shape, free = subd.to_brep(b)
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    wrote = write_step(shape, path, verify=valid, decimals=None)
    return {"path": str(path), "bytes": os.path.getsize(path), "layout": "cage", "stepFaces": int(len(b)),
            "cageFaces": int(len(cage.Q)), "freeEdges": int(free),
            "valid": bool(valid and not free and wrote.get("readBackValid", valid)),
            "volume": round(float(_volume(shape)), 3), "creases": int(cage.crease.sum()),
            "deviation": q["patchToLimit"], "edgeAngleDeg": q["edgeAngle"],
            "regularPatches": int(q["patches"] - q["cornerPatches"]), "starPatches": int(q["cornerPatches"]),
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------ region edits

def _inside(poly2d, pts):
    """Even-odd point-in-polygon for (m, 2) points."""
    x, y = pts[:, 0], pts[:, 1]
    out = np.zeros(len(pts), bool)
    n = len(poly2d)
    for i in range(n):
        x0, y0 = poly2d[i]
        x1, y1 = poly2d[(i + 1) % n]
        cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-300) + x0)
        out ^= cross
    return out


def _view_frame(direction):
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return d, u, np.cross(d, u)


def faces_in(cage, outline, direction):
    """Indices of cage faces whose centres lie inside `outline` ((n, 3)
    closed polyline) seen along `direction`, on the side facing the viewer
    (normal against `direction`)."""
    d, u, v = _view_frame(direction)
    P = np.asarray(outline, float)
    cen = cage.V[cage.Q].mean(1)
    nrm = np.cross(cage.V[cage.Q[:, 2]] - cage.V[cage.Q[:, 0]], cage.V[cage.Q[:, 3]] - cage.V[cage.Q[:, 1]])
    ins = _inside(np.c_[P @ u, P @ v], np.c_[cen @ u, cen @ v])
    return np.flatnonzero(ins & ((nrm @ d) < 0))


def inset_region(cage, outline, direction, shrink=0.5):
    """A new Cage with the faces inside `outline` inset (see `subdedit.inset`),
    or None if no clean outline comes out. Creases are kept."""
    from .subdedit import inset
    sel = faces_in(cage, outline, direction)
    if not len(sel):
        return None
    out = inset(cage.V, cage.Q, sel, shrink=shrink)
    if out is None:
        return None
    V, Q, _ = out
    return Cage(V, Q, sharp=cage.sharp)


def _strip(cage, e0):
    """The polychord through edge e0: the edges the strip crosses (as one
    entry per quad, entering and leaving edge) and whether it closes."""
    qe = cage.QE
    owners = {}
    for f, row in enumerate(qe):
        for k, e in enumerate(row):
            owners.setdefault(int(e), []).append((f, k))
    edges, faces = [int(e0)], []
    e, closed = int(e0), False
    prev_face = -1
    for _ in range(len(cage.Q) + 1):
        nxt = [(f, k) for f, k in owners[e] if f != prev_face]
        if not nxt:
            break
        f, k = nxt[0]
        opp = int(qe[f][(k + 2) % 4])                        # the edge across the quad
        faces.append((f, k))
        edges.append(opp)
        prev_face, e = f, opp
        if opp == int(e0):
            closed = True
            edges.pop()
            break
    return edges, faces, closed


def insert_loop(cage, polyline, t=0.5, iterations=12):
    """A new Cage with a loop of edges along `polyline` (an (n, 3) curve on
    or near the surface). Returns (cage, report); report["loopDeviation"] is
    the largest distance (mm) from a new limit point to the curve."""
    P = np.asarray(polyline, float)
    H = Hierarchy(cage, 1)
    L = H.limit()
    # the cage edge nearest the curve's middle that the curve crosses most squarely
    mid = P[len(P) // 2]
    mids = cage.V[cage.E].mean(1)
    cand = np.argsort(np.linalg.norm(mids - mid, axis=1))[:8]
    tang = P[min(len(P) // 2 + 1, len(P) - 1)] - P[max(len(P) // 2 - 1, 0)]
    tang /= np.linalg.norm(tang) + 1e-300
    ed = cage.V[cage.E[cand, 1]] - cage.V[cage.E[cand, 0]]
    ed /= np.linalg.norm(ed, axis=1, keepdims=True) + 1e-300
    e0 = int(cand[np.argmax(np.abs(ed @ tang))])             # edge most along the curve: strip crosses it
    edges, faces, closed = _strip(cage, e0)
    V, Q = list(cage.V), []
    newv = {}
    for e in edges:
        a, b = cage.E[e]
        newv[e] = len(V)
        V.append((1 - t) * cage.V[a] + t * cage.V[b])
    split = {f: k for f, k in faces}
    sharp = [tuple(s) for s in cage.sharp.tolist()]
    for f, q in enumerate(cage.Q):
        if f not in split:
            Q.append(q.tolist())
            continue
        k = split[f]
        e_in, e_out = int(cage.QE[f][k]), int(cage.QE[f][(k + 2) % 4])
        a, b, c, d = [int(x) for x in np.roll(q, -k)]       # edge k is (a, b); the opposite edge is (c, d)
        m_in, m_out = newv[e_in], newv[e_out]
        Q.append([a, m_in, m_out, d])
        Q.append([m_in, b, c, m_out])
    # creases on crossed edges stay creases on both halves
    for e in edges:
        a, b = [int(x) for x in cage.E[e]]
        if cage.crease[e]:
            sharp = [s for s in sharp if set(s) != {a, b}] + [(a, newv[e]), (newv[e], b)]
    # new loop vertices move until the loop's limit points sit on the curve
    V = np.array(V)
    out = Cage(V, np.array(Q), sharp=sharp)
    allids = np.array(sorted(newv.values()))
    # a polychord is a whole ring; only its part near the curve is pulled onto it
    reach = 1.5 * float(np.median(np.linalg.norm(cage.V[cage.E[edges, 1]] - cage.V[cage.E[edges, 0]], axis=1)))
    L0 = Hierarchy(out, 1).limit()[allids]
    near = np.linalg.norm(_closest_on_polyline(P, L0) - L0, axis=1) <= reach
    ids = allids[near]
    plain, dev = out, 0.0 if not len(ids) else np.inf
    for _ in range(iterations if len(ids) else 0):
        Ln = Hierarchy(out, 1).limit()[ids]
        tgt = _closest_on_polyline(P, Ln)
        dev = float(np.linalg.norm(tgt - Ln, axis=1).max())
        if dev < 1e-6:
            break
        V = out.V.copy()
        V[ids] += tgt - Ln
        out = Cage(V, out.Q, sharp=sharp)
    # the pull must not reshape the surface: compare with the surface before the edit
    from scipy.spatial import cKDTree
    old = cKDTree(Hierarchy(cage, 3).limit())
    change = float(old.query(Hierarchy(out, 2).limit())[0].max())
    pulled = True
    if change > 0.25 * reach:
        out, pulled, dev = plain, False, float(np.linalg.norm(
            _closest_on_polyline(P, L0[near]) - L0[near], axis=1).max()) if len(ids) else 0.0
        change = float(old.query(Hierarchy(out, 2).limit())[0].max())
    return out, {"loopEdges": len(edges), "closedLoop": bool(closed), "pulledToCurve": int(len(ids)) if pulled else 0,
                 "loopDeviation": round(dev, 4), "shapeChange": round(change, 4),
                 "loopVertices": allids.tolist(), "nearVertices": ids.tolist() if pulled else []}


def crease_along(cage, polyline, t=0.5, iterations=12, fade=3):
    """A concept line made a crisp edge: `insert_loop` along `polyline`, then the loop's
    edges that lie along the curve are marked sharp (the rest of the ring stays smooth) and
    their vertices are pulled until the crease's limit points sit on the curve.
    Returns (cage, report); report["creaseDeviation"] is the largest distance (mm) from a
    creased vertex's limit point to the curve, ["creaseEdges"] the count, `fade` the number of edges over which the crease's sharpness tapers to nothing at an open end, plus `insert_loop`'s."""
    out, rep = insert_loop(cage, polyline, t, iterations)
    near = np.array(rep.pop("nearVertices"), int)
    rep.pop("loopVertices")
    P = np.asarray(polyline, float)
    mark = np.zeros(out.n, bool)
    mark[near] = True
    chain = out.E[mark[out.E[:, 0]] & mark[out.E[:, 1]]]
    if not len(chain):
        return out, {**rep, "creaseEdges": 0, "creaseDeviation": 0.0}
    from .cagecreases import taper
    old = out.sharp
    lev = np.r_[old.levels if old.levels is not None else np.full(len(old), np.inf), np.full(len(chain), np.inf)]
    sharp = taper(np.vstack([old.reshape(-1, 2), chain]), out.n, fade, lev)
    out = Cage(out.V, out.Q, sharp=sharp)
    ids = np.unique(chain)
    dev = np.inf
    for _ in range(iterations):
        Ln = Hierarchy(out, 1).limit()[ids]
        tgt = _closest_on_polyline(P, Ln)
        dev = float(np.linalg.norm(tgt - Ln, axis=1).max())
        if dev < 1e-6:
            break
        V = out.V.copy()
        V[ids] += tgt - Ln
        out = Cage(V, out.Q, sharp=sharp)
    return out, {**rep, "creaseEdges": int(len(chain)), "creaseDeviation": round(dev, 4)}


def _closest_on_polyline(P, X):
    best = np.full(len(X), np.inf)
    out = np.zeros_like(X)
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a
        s = np.clip(((X - a) @ ab) / (ab @ ab + 1e-300), 0, 1)
        pt = a + s[:, None] * ab
        d = np.linalg.norm(X - pt, axis=1)
        m = d < best
        best[m], out[m] = d[m], pt[m]
    return out
