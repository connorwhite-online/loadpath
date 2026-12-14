"""
Edit a resurface / class-A output by its handles: re-fit only the faces a handle touches.

A resurface run delivers a STEP of sewn B-spline faces and, beside it, a sidecar of edit handles
(`write_handles`; `<stem>.handles.json` next to a .step, `handles.json` inside a folder):

- faces      stable ids `F000...` (the id travels with the face through every edit; the same id is written
             as the face's STEP name), a hash of each face's geometry, its pole counts and centre;
- lines      character lines `L000...`: chains of the shared edges between faces, carried straight through a
             vertex (the most anti-parallel pair there, turn under 90 degrees); the faces either side;
- net        each face's light control net, 3 x 3 points on the surface (corners, side midpoints, crown):
             `P:F012:0.5:0.5` is the crown (`C:F012` is its short name), `P:F012:0:0.5` a side midpoint;
- sections   the middle iso-curves of each face, `S:F012:u:0.5` (u held, running along v) and `:v:0.5`.

`edit_surface(prev_out, edits, out)` moves handles and re-fits. An edit is a dict
`{"handle": id, "move": [dx, dy, dz]}` (mm), `{"handle": id, "offset": mm}` (along the surface normal there)
or, on a section, `{"handle": id, "radius": mm}` (the crest's radius of curvature, bending the way it does now).

How a face is re-fitted (nothing here is a tuned number; each rule is a continuity or a count a B-spline sets):

- Inside one face (a crown, a section, an interior net point): the least-bending displacement field through the
  handle (`surfacing.edit`) with ROWS_G3 = 4 pole rows at every side held, so every boundary keeps position,
  tangent plane, curvature and third derivative to the bit (class A+ grades G3; rows fix jets). No
  neighbour is touched. A face too coarse to leave a free pole is first refined by exact knot halving.
- On a boundary (a line, a net point at a side): the surface of the faces sharing the handle, plus a collar of
  `rings` neighbour rings, moves by the field `vec * w(d(x))`, d the distance of the surface point to the
  handle and w the smoothstep (flat to 4th order, 126 s^5 - 420 s^6 + ...) of a soft-min distance, from 1 on the handle to 0 at the nearest approach of the handle to a side
  shared with a face that stays. A smooth field of position keeps second-order contact across every seam
  (contact order is invariant under a C2 map), and w is flat at both ends, so G2 across the
  handle is that of a rigid move and the region's outer seam is untouched. Each face follows the field by
  least squares in its own basis, the three rows at its outer sides held, and is refined (exact knot
  halving) until it follows within half the class's G0 limit (two faces meeting add their misses). Seams inside
  the region are then graded by the repo's own `classa` edge check at its own limits; if any limit is crossed that
  the part did not cross before, the collar grows a ring (vertex adjacency) and the edit is tried again, up to the whole part,
  which is then said to be a full refit (`fullRefit`). Refinement is local (only spans meeting the moving
  region, at most MAX_POLES per axis, LEVELS halvings per ring). Refining alone shifts the classa probes
  near a singular vertex, so each edited face is compared with the same face refined and not moved (the
  control); only edges that fail in the edit and not in the control, beyond the move's own slope, count
  against it. If even the whole part fails, the move is halved by the readings (PARTIALS times) and the result
  says `partial` and the `applied` move; if that fails too `g2Held: false` and the files are still written.
  A line edit takes an optional `"span": [s0, s1]` (fractions along the line) to move only part of it.

Everything not in the region is the same B-spline face object going in and out: its poles, knots and weights
are equal bit for bit after the STEP round trip (`facesIdentical` counts them, from the written file).

Assumed: faces are non-periodic B-splines over their whole parameter rectangle (the resurface layouts are);
other faces are never moved (they stop a collar) and a handle on one is refused. A curve's radius change uses
the shallow-arc sag of its chord (kappa c^2 / 8) and the result reports the radius it measured, so any miss of
that approximation shows. The measured quantities are `classa.edge_metrics` / `classa.check`, unchanged limits.

Checked against: tests/test_surfedit.py (a split bicubic with exact G2 seams) and the concept car's resurface
STEP (docs/SURFACE-EDIT.md, "Editing a resurfaced part by its handles").
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import time

import numpy as np

VERSION = 1
NET = (0.0, 0.5, 1.0)                  # the light net: corners, side midpoints and crown
SIDES = ("u0", "u1", "v0", "v1")
MAX_POLES = 128                        # poles an axis may grow to by refinement (a refined face is still one B-spline face)
PARTIALS = 3                           # times the move is halved (by the readings) before the result says it did not hold
LEVELS = 3                             # extra halvings of the span rule tried before a ring is widened
ROWS_G3 = 4                            # rows that also fix the third derivative (class A+ grades G3): a one-face edit holds these
ROWS = 3                               # pole rows that fix position, tangent plane and curvature at a side (jets to order 2)
_STEP = (".step", ".stp")


# ---- files -------------------------------------------------------------------------------------------------

def handles_path(out) -> str:
    """The sidecar of a result: `<stem>.handles.json` beside a .step, `handles.json` in a folder."""
    out = str(out)
    if out.lower().endswith(_STEP):
        return os.path.splitext(out)[0] + ".handles.json"
    return os.path.join(out, "handles.json")


def _step_of(prev) -> str:
    prev = str(prev)
    if os.path.isfile(prev):
        return prev
    found = sorted(glob.glob(os.path.join(prev, "*.step")) + glob.glob(os.path.join(prev, "*.stp")))
    if not found:
        raise ValueError(f"no STEP file in {prev}")
    return found[0]


def _out_step(prev_step, out) -> str:
    out = str(out)
    if out.lower().endswith(_STEP):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        return out
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, os.path.basename(prev_step))


# ---- the model: faces, their neighbours, edges --------------------------------------------------------------

def _surface(face):
    from OCP.BRep import BRep_Tool

    from .surfacing import Surface
    return Surface.from_geom(BRep_Tool.Surface_s(face))


def _hash(surface) -> str:
    m = hashlib.sha1()
    for a in (surface.poles, surface.uknots, surface.vknots):
        m.update(np.ascontiguousarray(a, float).tobytes())
    m.update(f"{surface.udeg},{surface.vdeg}".encode())
    if surface.weights is not None:
        m.update(np.ascontiguousarray(surface.weights, float).tobytes())
    return m.hexdigest()[:16]


def _centre(face) -> np.ndarray:
    """A point of the face: its parameter-rectangle middle."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    g = BRep_Tool.Surface_s(face)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    p = g.Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    return np.array([p.X(), p.Y(), p.Z()])


def _is_spline(face) -> bool:
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_BSplineSurface
    g = BRep_Tool.Surface_s(face)
    return isinstance(g, Geom_BSplineSurface) and not (g.IsUPeriodic() or g.IsVPeriodic())


def _edge_points(edge, n) -> np.ndarray:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(edge)
    t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
    out = np.empty((n, 3))
    for i, x in enumerate(t):
        p = c.Value(float(x))
        out[i] = (p.X(), p.Y(), p.Z())
    return out


class _Model:
    """A sewn shape read for editing: faces (as classa numbers them), their edge neighbours, lazy surfaces."""

    def __init__(self, shape):
        from .classa import _topology
        self.shape = shape
        self.faces, self.edges, self.open = _topology(shape)
        self.n = len(self.faces)
        self.nbr = [set() for _ in range(self.n)]
        self.by_face = [[] for _ in range(self.n)]
        for e in self.edges:
            ia, ib = e[4]
            if ia != ib:
                self.nbr[ia].add(ib)
                self.nbr[ib].add(ia)
                self.by_face[ia].append(e)
                self.by_face[ib].append(e)
        self.spline = [_is_spline(f) for f in self.faces]
        self._s, self._side = {}, {}
        # faces that meet at a vertex only (the diagonal faces round a corner) also bound a region
        self.vnbr = [set(x) for x in self.nbr]
        if self.edges:
            from .surfaceedit import default_tolerances
            ends = np.array([p for e in self.edges for p in _edge_points(e[1], 2)])
            lab = _clusters(ends, default_tolerances()["g0"])
            at = {}
            for k, e in enumerate(self.edges):
                for j in (0, 1):
                    at.setdefault(int(lab[2 * k + j]), set()).update(e[4])
            for faces in at.values():
                for a in faces:
                    self.vnbr[a] |= faces - {a}

    def surface(self, i):
        if i not in self._s:
            self._s[i] = _surface(self.faces[i])
        return self._s[i]

    def centres(self):
        return np.array([_centre(f) for f in self.faces])

    def side_neighbours(self, i, surf):
        """{side: set of neighbouring face indices} of face i: each edge lies on the side of the face it is nearest."""
        if i in self._side:
            return self._side[i]
        out = {s: set() for s in SIDES}
        for (_, edge, _, _, (ia, ib)) in self.by_face[i]:
            other = ib if ia == i else ia
            mid = _edge_points(edge, 3)[1]
            out[_side_of(surf, mid)].add(other)
        self._side[i] = out
        return out


def _side_curves(surf, n=33):
    t = np.linspace(0, 1, n)
    z, o = np.zeros(n), np.ones(n)
    return {"u0": surf(z, t, grid=False), "u1": surf(o, t, grid=False),
            "v0": surf(t, z, grid=False), "v1": surf(t, o, grid=False)}


def _side_of(surf, pt) -> str:
    c = _side_curves(surf)
    return min(SIDES, key=lambda s: float(np.linalg.norm(c[s] - pt, axis=1).min()))


def _rows_mask(shape, side, rows=ROWS):
    m = np.zeros(shape, bool)
    r = min(rows, shape[0] if side[0] == "u" else shape[1])
    if side == "u0":
        m[:r] = True
    elif side == "u1":
        m[-r:] = True
    elif side == "v0":
        m[:, :r] = True
    else:
        m[:, -r:] = True
    return m


# ---- lines: chains of shared edges --------------------------------------------------------------------------

def _clusters(points, tol):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = np.array(sorted(cKDTree(points).query_pairs(tol)), int).reshape(-1, 2)
    n = len(points)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _chains(model, ids, tol, per=24):
    """Character lines: chains of the edges shared by two faces. [{"edges": [edge numbers], "points": (m, 3),
    "faces": [face indices on either side], "closed": bool}]."""
    segs = [(k, e) for k, e in enumerate(model.edges) if e[4][0] != e[4][1]]
    if not segs:
        return []
    pts = [_edge_points(e[1], per) for _, e in segs]
    ends = np.array([p[j] for p in pts for j in (0, -1)])
    lab = _clusters(ends, tol)
    inc = {}
    for s, p in enumerate(pts):
        for j, end in enumerate((0, 1)):
            v = int(lab[2 * s + j])
            q = p[1] if j == 0 else p[-2]
            d = q - p[0 if j == 0 else -1]
            inc.setdefault(v, []).append((s, end, d / max(np.linalg.norm(d), 1e-300)))
    link = {}                                   # (segment, end) -> (segment, end) it continues into
    for v, items in inc.items():
        pairs = sorted(((float(a[2] @ b[2]), i, j) for i, a in enumerate(items) for j, b in enumerate(items) if i < j))
        used = set()
        for c, i, j in pairs:
            if c >= 0 or i in used or j in used:
                continue
            used |= {i, j}
            a, b = items[i], items[j]
            link[(a[0], a[1])], link[(b[0], b[1])] = (b[0], b[1]), (a[0], a[1])
    seen, chains = set(), []
    order = sorted(range(len(segs)), key=lambda s: (min(ids[x] for x in segs[s][1][4]), s))
    for s0 in order:
        if s0 in seen:
            continue
        # walk to one end of the chain, then along it
        s, end, guard = s0, 0, 0
        while (s, end) in link and guard <= len(segs):
            s2, e2 = link[(s, end)]
            s, end = s2, 1 - e2
            guard += 1
            if s == s0:
                break
        closed = s == s0 and guard > 0
        chain, pl = [], []
        s, end = s0, end if not closed else 0
        # start at the free end (end = the end not linked): walk in the direction away from it
        cur, out_end = (s, 1 - end)
        for _ in range(len(segs) + 1):
            seen.add(cur)
            chain.append(cur)
            p = pts[cur] if out_end == 1 else pts[cur][::-1]
            pl.append(p if not pl else p[1:])
            nxt = link.get((cur, out_end))
            if nxt is None or nxt[0] in seen:
                break
            cur, out_end = nxt[0], 1 - nxt[1]
        faces = sorted({f for c in chain for f in segs[c][1][4]})
        pts_all = np.concatenate(pl)
        cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_all, axis=0), axis=1))]
        cum /= max(cum[-1], 1e-300)
        marks, at = [], 0
        for c, p_ in zip(chain, pl):
            n_ = len(p_)
            marks.append((float(cum[at]), float(cum[min(at + n_ - 1, len(cum) - 1)]), list(segs[c][1][4])))
            at += n_
        chains.append({"edges": [segs[c][0] for c in chain], "points": pts_all, "faces": faces,
                       "closed": bool(closed), "ranges": marks})
    chains.sort(key=lambda c: (tuple(ids[f] for f in c["faces"]), float(c["points"][0][0])))
    return chains


# ---- the sidecar --------------------------------------------------------------------------------------------

def _resample(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def build_handles(shape, ids=None, step=None, classa_summary=None) -> dict:
    """The handle set of a sewn shape. `ids`: face ids by classa index (default F000...)."""
    from .classa import part_size
    from .surfaceedit import default_tolerances
    m = _Model(shape)
    ids = list(ids) if ids is not None else [f"F{i:03d}" for i in range(m.n)]
    faces, net, sections = [], {}, []
    for i in range(m.n):
        rec = {"id": ids[i], "index": i, "centre": [round(float(x), 6) for x in _centre(m.faces[i])]}
        if m.spline[i]:
            s = m.surface(i)
            g = np.array(NET)
            P = s(g, g, grid=True)
            rec.update(hash=_hash(s), poles=[int(x) for x in s.poles.shape[:2]], degree=[s.udeg, s.vdeg],
                       net=[[[round(float(x), 6) for x in P[a, b]] for b in range(3)] for a in range(3)])
        else:
            rec.update(hash=None, poles=None, degree=None, net=None, editable=False)
        faces.append(rec)
    lines = []
    if all(m.spline):
        for k, c in enumerate(_chains(m, ids, default_tolerances()["g0"])):
            lines.append({"id": f"L{k:03d}", "faces": [ids[f] for f in c["faces"]], "closed": c["closed"],
                          "length": round(float(np.linalg.norm(np.diff(c["points"], axis=0), axis=1).sum()), 4),
                          "points": [[round(float(x), 5) for x in p] for p in _resample(c["points"], 17)]})
    out = {"version": VERSION, "step": os.path.basename(step) if step else None, "size": float(part_size(shape)),
           "faces": faces, "lines": lines,
           "handles": {"line": "L<k>", "point": "P:<face>:<u>:<v> (u, v in 0, 0.5, 1)", "crown": "C:<face>",
                       "section": "S:<face>:u|v:<t> (t in 0..1; the middle, 0.5, listed)"},
           "sections": [f"S:{r['id']}:{a}:0.5" for r in faces if r["hash"] for a in ("u", "v")]}
    if classa_summary is not None:
        out["classa"] = classa_summary
    return out


def write_handles(step_path, quality=None) -> str:
    """Write the sidecar beside a resurface STEP (the hook the run calls). `quality`: the run's own classa
    check, kept as the "before" of the first edit. Returns the sidecar's path."""
    from .step import read_step
    shape = read_step(step_path)
    h = build_handles(shape, step=step_path, classa_summary=_summary(quality) if quality else None)
    path = handles_path(step_path)
    with open(path, "w") as f:
        json.dump(h, f, indent=1)
    return path


def _summary(rep):
    """A classa.check report cut to what an edit compares."""
    if not rep:
        return None
    w = rep.get("worst", {})
    return {"class": rep.get("class"), "pass": rep.get("pass"), "fail": rep.get("counts", {}).get("fail"),
            "wiggleFaces": rep.get("counts", {}).get("wiggleFaces"), "edges": rep.get("counts", {}).get("edges"),
            "worst": {k: (v.get("value") if isinstance(v, dict) else v) for k, v in w.items()},
            "limits": {k: v.get("limit") for k, v in w.items() if isinstance(v, dict) and v.get("limit") is not None},
            "seconds": rep.get("seconds")}


def _percentiles(rep):
    """p99 over the graded edges of what an edge check measures (classa reports worst only)."""
    rows = rep.get("edges") or []
    out = {}
    for k in ("G0", "G1", "G2", "G2rel", "stripeKink"):
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = float(np.percentile(v, 99))
    return out


def _grade(shape, target="A"):
    from . import classa
    rep = classa.check(shape, target=target, detail=True)
    s = _summary(rep)
    s["p99"] = _percentiles(rep)
    return s


# ---- ids -----------------------------------------------------------------------------------------------------

def _assign(a, b):
    """Index into b for each row of a (nearest, one to one)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    r, c = linear_sum_assignment(cdist(a, b))
    out = np.empty(len(a), int)
    out[r] = c
    return out


def _face_ids(model, table):
    """Face id by index: by geometry hash where the sidecar knows the face, else by nearest centre."""
    if not table:
        return [f"F{i:03d}" for i in range(model.n)]
    recs = table["faces"]
    byhash = {r["hash"]: r["id"] for r in recs if r.get("hash")}
    ids = [None] * model.n
    for i in range(model.n):
        if model.spline[i]:
            ids[i] = byhash.get(_hash(model.surface(i)))
    if all(ids) and len(set(ids)) == model.n:
        return ids
    old = np.array([r["centre"] for r in recs])
    new = model.centres()
    pick = _assign(new, old) if len(new) <= len(old) else None
    if pick is None:
        raise ValueError("the sidecar names fewer faces than the STEP has: it is not this part's")
    return [recs[j]["id"] for j in pick]


# ---- resolving a handle -------------------------------------------------------------------------------------

def _parse(h):
    h = str(h)
    m = re.fullmatch(r"C:(F\d+)", h)
    if m:
        return ("point", m.group(1), 0.5, 0.5)
    m = re.fullmatch(r"P:(F\d+):([0-9.]+):([0-9.]+)", h)
    if m:
        return ("point", m.group(1), float(m.group(2)), float(m.group(3)))
    m = re.fullmatch(r"S:(F\d+):([uv]):([0-9.]+)", h)
    if m:
        return ("section", m.group(1), m.group(2), float(m.group(3)))
    m = re.fullmatch(r"(L\d+)", h)
    if m:
        return ("line", m.group(1))
    raise ValueError(f"unknown handle {h!r}: L<k>, C:<face>, P:<face>:<u>:<v>, S:<face>:u|v:<t>")


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-300)


def _normal(surf, u, v):
    du, dv = surf.derivative(u, v, 1, 0, grid=False), surf.derivative(u, v, 0, 1, grid=False)
    return _unit(np.cross(np.atleast_2d(du)[0], np.atleast_2d(dv)[0]))


def _curvature(surf, axis, t, s):
    """Curvature vector (1/mm) of the iso-curve (axis held at t) at parameter s along it, and the unit tangent."""
    if axis == "u":
        d1, d2 = surf.derivative(t, s, 0, 1, grid=False), surf.derivative(t, s, 0, 2, grid=False)
    else:
        d1, d2 = surf.derivative(s, t, 1, 0, grid=False), surf.derivative(s, t, 2, 0, grid=False)
    d1, d2 = np.atleast_2d(d1)[0], np.atleast_2d(d2)[0]
    T = _unit(d1)
    return (d2 - (d2 @ T) * T) / max(d1 @ d1, 1e-300), T


# ---- re-fitting ---------------------------------------------------------------------------------------------

def _refined(s, need=2 * ROWS_G3 + 3):
    """Exact knot halving until a face has `need` poles each way: four rows held at each side and three free
    (a degree-3 basis function's support)."""
    from .surfaceedit import refine
    for _ in range(6):
        a = [ax for ax, n in (("u", s.poles.shape[0]), ("v", s.poles.shape[1])) if n < need]
        if not a:
            break
        s = refine(s, "both" if len(a) == 2 else a[0])
    return s


def _pull(surf, moves):
    """One face: the least-bending displacement through `moves` [(u, v, xyz displacement)], three rows held
    at every side."""
    from . import surfacing as S
    s = _refined(surf)
    return S.edit(s, moves, freeze=dict.fromkeys(SIDES, ROWS_G3))


def _section_targets(surf, axis, t, disp):
    """Targets along the iso-curve: the Greville abscissae of the poles that are free along it."""
    from . import surfacing as S
    s = _refined(surf)
    n = s.poles.shape[1 if axis == "u" else 0]
    deg = s.vdeg if axis == "u" else s.udeg
    knots = s.vknots if axis == "u" else s.uknots
    g = np.array([knots[k + 1:k + deg + 1].mean() for k in range(n)])
    g = g[ROWS_G3:n - ROWS_G3]
    pts = [(t, x) if axis == "u" else (x, t) for x in g]
    return s, [(u, v, d) for (u, v), d in zip(pts, disp(g))], S


SLOPE = 630.0 / 256.0                  # the largest slope of _smooth


def _smooth(s):
    """Smoothstep 1 at s >= 1, 0 at s <= 0, flat to fourth order at both ends (s^5 (126 - 420 s + 540 s^2 -
    315 s^3 + 70 s^4)): a cubic span follows the fold where the field leaves zero better the flatter it is (the
    quintic step's third derivative jumps there and left a curvature step of 1e-4 /mm on the concept car)."""
    s = np.clip(s, 0.0, 1.0)
    return s ** 5 * (126 + s * (-420 + s * (540 + s * (-315 + 70 * s))))


def _dense(P, step):
    out = [P[0:1]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def _grow(model, E, rings):
    region = set(E)
    for _ in range(rings):
        region |= {j for i in region for j in model.vnbr[i] if model.spline[j]}
    return region


def _axes(s):
    """Parameters over a face on each axis: degree + 3 points a knot span (a span of degree p is fixed by p + 1)."""
    out = []
    for ax, deg in (("u", s.udeg), ("v", s.vdeg)):
        t = s.breaks(ax)
        per = deg + 3
        out.append(np.concatenate([np.linspace(a, b, per, endpoint=False) for a, b in zip(t[:-1], t[1:])] + [[1.0]]))
    return out


def _operator(s, U, V):
    """The sample points of a face on the grid U x V (u major, as meshgrid 'ij' ravels) and the operator from its
    flattened poles to them: a Kronecker product of the two axes' bases (the general rows() for a rational face)."""
    from scipy import sparse
    if s.weights is not None:
        u, v = np.meshgrid(U, V, indexing="ij")
        return s.rows(u.ravel(), v.ravel()), s(u.ravel(), v.ravel(), grid=False)
    A = sparse.kron(sparse.csr_matrix(s._basis("u", U, 0)), sparse.csr_matrix(s._basis("v", V, 0))).tocsr()
    return A, (A @ s.poles.reshape(-1, 3))


def _active_box(U, V, w):
    """Parameter box (u0, u1, v0, v1) where the wanted displacement is not zero (None: nowhere)."""
    on = (np.abs(w).max(axis=1) > 0).reshape(len(U), len(V))
    if not on.any():
        return None
    ui, vi = np.flatnonzero(on.any(axis=1)), np.flatnonzero(on.any(axis=0))
    return float(U[ui.min()]), float(U[ui.max()]), float(V[vi.min()]), float(V[vi.max()])


def _spans_in(s, axis, lo, hi):
    """Breaks of an axis that bound the knot spans meeting [lo, hi] and the widths of those spans in mm, measured
    along the face's middle line in the other direction."""
    t = s.breaks(axis)
    keep = np.flatnonzero((t[1:] >= lo) & (t[:-1] <= hi))
    if not len(keep):
        return t[:0], np.zeros(0)
    a, b = t[keep], t[keep + 1]
    if axis == "u":
        P0, P1 = (s(a, np.full(len(a), 0.5), grid=False), s(b, np.full(len(a), 0.5), grid=False))
    else:
        P0, P1 = (s(np.full(len(a), 0.5), a, grid=False), s(np.full(len(a), 0.5), b, grid=False))
    return np.stack([a, b], 1), np.linalg.norm(P1 - P0, axis=1)


def _refine_box(s, box, span):
    """Exact knot halving of only the spans (plus one each side, for the basis's reach) that meet the box and
    are wider than `span` mm. Returns (Surface, whether anything was inserted)."""
    u0, u1, v0, v1 = box
    ins = {}
    for ax, (lo, hi) in (("u", (u0, u1)), ("v", (v0, v1))):
        t = s.breaks(ax)
        spans, width = _spans_in(s, ax, lo, hi)
        if not len(spans):
            ins[ax] = []
            continue
        first = int(np.searchsorted(t, spans[0, 0]))
        last = int(np.searchsorted(t, spans[-1, 1]))
        lo_i, hi_i = max(first - 1, 0), min(last + 1, len(t) - 1)
        wide = width.max() > span if len(width) else False
        ins[ax] = [0.5 * (t[k] + t[k + 1]) for k in range(lo_i, hi_i)] if wide else []
    if not ins["u"] and not ins["v"]:
        return s, False
    return s.insert_knots(u=ins["u"], v=ins["v"]), True


def _fit_displacement(s, disp, frozen, tol, rounds=1, span=None):
    """The poles of `s` moved so its surface moves by `disp(points)` (a function of position) at every sample,
    least squares in the face's own basis, `frozen` sides' three rows held. Where the displacement is not zero
    the face is refined (exact knot halving, only the spans there) until those spans are no wider than `span` mm,
    and once more if the fit misses by more than `tol` mm, up to MAX_POLES an axis (then None). Returns
    (Surface, worst miss mm, the face refined the same way and not moved)."""
    from scipy.sparse.linalg import splu
    for rnd in range(rounds + 1):
        for _ in range(16):
            U, V = _axes(s)
            A, X = _operator(s, U, V)
            want = np.asarray(disp(X), float)
            box = _active_box(U, V, want)
            if box is None:
                return s, 0.0, s
            if rnd > 0 or span is None:
                break
            s2, did = _refine_box(s, box, span)
            if not did:
                break
            if max(s2.poles.shape[:2]) > MAX_POLES:
                return None
            s = s2
        free = np.flatnonzero(~_frozen_flat(s, frozen))
        Af = A[:, free].tocsc()
        lu = splu((Af.T @ Af).tocsc())
        dP = np.zeros((s.poles.size // 3, 3))
        dP[free] = lu.solve(Af.T @ want)
        miss = float(np.linalg.norm(A @ dP - want, axis=1).max())
        if miss <= tol or rnd == rounds:
            return s.with_poles(s.poles + dP.reshape(s.poles.shape)), miss, s
        s2, did = _refine_box(s, box, 0.0)                  # follow the field more closely: halve every span there
        if not did or max(s2.poles.shape[:2]) > MAX_POLES:
            return None
        s = s2
    raise AssertionError


def _span_min(s):
    """The narrowest knot span of a face in mm (pole polygon length over its spans, the smaller direction)."""
    out = np.inf
    for ax, deg in ((0, s.udeg), (1, s.vdeg)):
        n = s.poles.shape[ax]
        P = np.moveaxis(s.poles, ax, 0).reshape(n, -1, 3)
        out = min(out, float(np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max()) / max(n - deg, 1))
    return out


def _frozen_flat(s, frozen):
    f = np.zeros(s.poles.shape[:2], bool)
    for side in frozen:
        f |= _rows_mask(f.shape, side)
    return f.ravel()


def _refined_with(s, frozen):
    from .surfaceedit import refine
    return refine(s), frozen


def _soft_distance(x, C, sigma):
    """A smooth (C-infinity) distance to the dense points C: -sigma ln of the mean of exp(-d / sigma) over C. It
    never falls below the true distance (less its offset along the handle), and within about sigma of an end of the handle or a ridge of the true
    distance (where that is only C1) it rounds them, which a cubic span can follow (measured on the car body:
    a face missed the true-distance field by 0.03 mm and this one by 0.0002 mm)."""
    from scipy.special import logsumexp
    out = np.empty(len(x))
    step = max(1, int(2.0e6 // max(len(C), 1)))
    for k in range(0, len(x), step):
        D = np.linalg.norm(x[k:k + step, None, :] - C[None, :, :], axis=2)
        out[k:k + step] = -sigma * (logsumexp(-D / sigma, axis=1) - np.log(len(C)))
    return out


def _phi(model, cur, E, poly, vec, rings, tol, level=0):
    """The faces of E and `rings` collars moved by the field vec * w(x): w the quintic smoothstep of a smooth
    distance to the handle, 1 on it and 0 at the nearest approach to a side the region shares with a face that
    stays. A smooth field of position keeps second-order contact across every seam (contact order is invariant
    under a C2 map) and w is flat at both ends, so G2 across the handle is that of a rigid move
    and the region's outer sides are untouched. Each face follows the field by least squares in its own basis,
    the three rows at its outer sides held. The smoothing length sigma is a quarter of the true distance to the
    nearest outer side, and a face is refined until its widest span is a quarter of sigma, where measured on the
    car body (field 2 mm, sigma 12 to 50 mm) a cubic span follows the field to 2e-4 mm (span / sigma 0.2) and
    5e-3 (0.4); the miss is measured and refined once more if over half the G0 limit. Returns ({face: Surface} of the faces that moved,
    the same faces refined and not moved (the control), region, reach, plateau, worst miss mm) or None when the handle lies on an outer side or a face would need more
    than MAX_POLES poles to follow the field."""
    from scipy.spatial import cKDTree
    region = _grow(model, E, rings)
    surfs = {i: cur.get(i) or model.surface(i) for i in region}
    fine = _dense(poly, max(float(np.ptp(poly, axis=0).max()) / 400.0, 1e-3))
    tree = cKDTree(fine)
    outer, curves = {}, []
    for i in region:
        s = surfs[i]
        sides = [side for side, near in model.side_neighbours(i, s).items()
                 if near - region or any(not model.spline[j] for j in near)]
        outer[i] = sides
        c = _side_curves(s, 129)
        curves += [c[side] for side in sides]
    if curves:
        edge = np.concatenate(curves)
        R0 = float(tree.query(edge)[0].min())
    else:
        edge = None
        R0 = max(float(tree.query(x.poles.reshape(-1, 3))[0].max()) for x in surfs.values()) * (1 + 1e-9)
    if R0 <= 0:
        return None
    sigma = R0 / 4.0
    spacing = sigma / 3.0
    spacing = max(spacing, float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) / 2000.0)
    C = _dense(poly, spacing)
    offset = float(np.median(_soft_distance(C, C, sigma)))      # the mean's offset along the handle (~ sigma ln(length / 2 sigma))
    r0 = float(_soft_distance(C, C, sigma).max()) - offset
    R = float(_soft_distance(edge, C, sigma).min()) - offset if edge is not None else R0 + sigma
    if R <= r0:
        return None

    def field(x):
        return _smooth((R - (_soft_distance(x, C, sigma) - offset)) / (R - r0))

    touched = set()
    for i, s in surfs.items():
        U, V = _axes(s)
        if (field(_operator(s, U, V)[1]) > 0).any():
            touched.add(i)
    # a side next to a face the field never reaches stays exactly as it is, like a side next to a face outside
    # the region: the field is zero there to third order, and a held row cannot kink against the face it meets
    for i in touched:
        outer[i] = [side for side, near in model.side_neighbours(i, surfs[i]).items()
                    if (near - touched) or any(not model.spline[j] for j in near)]
    from .surfaceedit import default_tolerances
    g2 = default_tolerances()["g2"]
    out, base, worst = {}, {}, 0.0
    for i in sorted(touched):
        s = surfs[i]
        # the fit must follow within half the G0 limit (two faces meeting add their misses) and, on a small face,
        # within what keeps its curvature to the G2 limit: a miss e over a span h is a curvature error of ~ e / h^2
        h = float(min(_span_min(s), 1e9))
        got = _fit_displacement(s, lambda x: vec[None, :] * field(x)[:, None], outer[i], min(tol, g2 * h * h),
                                span=sigma / 4.0 / 2 ** level)
        if got is None:
            return None                                     # the face cannot follow a field this sharp: wider collar
        out[i], miss, base[i] = got
        worst = max(worst, miss)
    return out, base, region, R, r0, worst


def _swapped(faces, surfs):
    """A deep copy of `faces` (TopoDS faces of one shape, sharing their edges) as one shell, with the geometry of
    the faces in `surfs` {position: Surface} replaced. The topology, every other face and the face order are the
    originals', so no sewing has to find a T-junction again. What the swap leaves behind is mended by hand:
    each edge of a swapped face gets its 2-D curve registered on the new surface (the edge keeps the old
    surface's), the 3-D curve of an edge between two swapped faces is built again from that 2-D curve, a
    vertex that moved is put where the swapped faces now have it, and the tolerances are read again. An edge
    next to a face that stays keeps its curves: the swapped face's side there is held (the rows at an outer
    side), so it did not move. Returns (shell, faces of the shell in the order given)."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepLib import BRepLib
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Pnt
    from OCP.ShapeBuild import ShapeBuild_Edge
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Shell

    from .classa import _topology
    from .surfacing import _arr1, _edge_face_map
    bld = BRep_Builder()
    shell = TopoDS_Shell()
    bld.MakeShell(shell)
    for f in faces:
        bld.Add(shell, f)
    cp = BRepBuilderAPI_Copy(shell, True, False).Shape()
    mine = _topology(cp)[0]
    order = _assign(np.array([_centre(f) for f in mine]), np.array([_centre(f) for f in faces]))
    by_pos = [None] * len(faces)
    for k, p in enumerate(order):
        by_pos[p] = mine[k]
    if not surfs:
        return cp, by_pos
    geoms = {}
    for i, sf in surfs.items():
        f = by_pos[i]
        u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
        g = sf._build()
        if (u0, u1, v0, v1) != (0.0, 1.0, 0.0, 1.0):        # the face's own parameter domain, so its edges' 2-D curves stay valid
            g.SetUKnots(_arr1([u0 + g.UKnot(k) * (u1 - u0) for k in range(1, g.NbUKnots() + 1)]))
            g.SetVKnots(_arr1([v0 + g.VKnot(k) * (v1 - v0) for k in range(1, g.NbVKnots() + 1)]))
        geoms[i] = g
        pcs = []
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            e = TopoDS.Edge(ex.Current())
            pcs.append((e, BRep_Tool.CurveOnSurface_s(e, f, 0.0, 0.0)))
            ex.Next()
        bld.UpdateFace(f, g, TopLoc_Location(), 1e-6)
        for e, pc in pcs:
            bld.UpdateEdge(e, pc, g, TopLoc_Location(), 1e-6)
    BRepTools.RemoveUnusedPCurves_s(cp)                     # the edges' 2-D curves on the surfaces no face carries now
    swapped = [by_pos[i] for i in surfs]
    mp = _edge_face_map()
    TopExp.MapShapesAndAncestors_s(cp, TopAbs_EDGE, TopAbs_FACE, mp)
    sbe, done = ShapeBuild_Edge(), []
    for i in surfs:
        ex = TopExp_Explorer(by_pos[i], TopAbs_EDGE)
        while ex.More():
            e = TopoDS.Edge(ex.Current())
            ex.Next()
            if any(e.IsSame(d) for d in done):
                continue
            if all(any(a.IsSame(w) for w in swapped) for a in mp.FindFromKey(e)):
                done.append(e)
                sbe.RemoveCurve3d(e)
                BRepLib.BuildCurves3d_s(e, 1e-6)
    seen = []
    for i in surfs:
        f = by_pos[i]
        ex = TopExp_Explorer(f, TopAbs_VERTEX)
        while ex.More():
            v = TopoDS.Vertex(ex.Current())
            ex.Next()
            if any(v.IsSame(d) for d in seen):
                continue
            seen.append(v)
            pp = BRep_Tool.Parameters_s(v, f)
            q = surfs[i](np.array([pp.X()]), np.array([pp.Y()]), grid=False)[0]
            old = BRep_Tool.Pnt_s(v)
            if np.linalg.norm(q - np.array([old.X(), old.Y(), old.Z()])) > 1e-12:
                bld.UpdateVertex(v, gp_Pnt(*map(float, q)), 1e-6)
    BRepLib.SameParameter_s(cp, 1e-6, False)
    BRepLib.UpdateTolerances_s(cp, True)
    return cp, by_pos


def _local(model, surfs, region, tol_sew, th):
    """Grade the seams round a region: the faces of the region as edited, the ring of faces beside them as they
    were, in a shell with the original topology (`_swapped`). Returns {"rows": the classa edge rows, with
    "model" the face indices of each edge, "bad": the rows over a limit by metric}."""
    from . import classa
    ring = sorted(region | {j for i in region for j in model.nbr[i]})
    faces = [model.faces[i] for i in ring]
    shell, mine = _swapped(faces, {k: surfs[i] for k, i in enumerate(ring) if i in surfs and i in region})
    rows, info = classa.edge_metrics(shell, 12, size=th.get("size"), seams=True)
    sub_faces = classa._topology(shell)[0]
    pick = _assign(np.array([_centre(f) for f in sub_faces]), np.array([_centre(f) for f in mine]))
    for r in rows:
        r["model"] = [ring[pick[x]] for x in r["faces"]]
    return {"rows": rows, "bad": classa._edge_failures(rows, th)}


def _worst(rows):
    keys = ("G0", "G1", "G2", "G2rel", "stripeKink")
    return {k: float(max((r[k] for r in rows), default=0.0)) for k in keys}


_KEY = {"G0": "G0", "G1": "G1", "kink": "stripeKink"}


def _held(control, after, th, factor=1.0):
    """No limit crossed that the control (the same faces, refined the same way, not moved) did not cross, and an
    edge over a limit in both no worse than `factor` times the control's reading of it. The refinement alone
    moves classa's probes (they sit at the faces' knot spans) closer to a vertex where the source's normal is
    discontinuous at the point (measured on the concept car: a pair of faces reads 0.25 degrees as delivered,
    1.0 refined twice with no edit), so the unmoved refined faces are the baseline; `factor` is how far the field
    can turn two normals against each other, (1 + q) / (1 - q), q = |vec| max|grad w| (w's slope is at most SLOPE
    over its width and the smooth distance is 1-Lipschitz)."""
    for k, bad in after["bad"].items():
        for r in bad:
            same = [c for c in control["rows"] if sorted(c["model"]) == sorted(r["model"])]
            if not same:
                return False
            c = min(same, key=lambda c: float(np.linalg.norm(np.asarray(c["centre"]) - np.asarray(r["centre"]))))
            if c[_KEY[k]] <= th[k] or r[_KEY[k]] > c[_KEY[k]] * factor + 1e-12:
                return False
    return True


# ---- the edit -----------------------------------------------------------------------------------------------

def _resolve(model, ids, table, h, span=None):
    """(kind, faces E, polyline or point (m, 3), reference normal) of a handle id."""
    p = _parse(h)
    pos = {f: i for i, f in enumerate(ids)}
    if p[0] == "line":
        chains = _chains(model, ids, _tol_g0())
        k = int(p[1][1:])
        if k >= len(chains):
            raise ValueError(f"no line {h}: the part has {len(chains)} lines")
        c = chains[k]
        pts, faces = c["points"], list(c["faces"])
        if span is not None:
            s0, s1 = float(span[0]), float(span[1])
            if not 0.0 <= s0 < s1 <= 1.0:
                raise ValueError(f"span is [from, to] along the line, 0 <= from < to <= 1, got {list(span)}")
            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            cum /= max(cum[-1], 1e-300)
            keep = (cum >= s0) & (cum <= s1)
            at = np.linspace(s0, s1, max(int(keep.sum()), 2))
            pts = np.stack([np.interp(at, cum, pts[:, j]) for j in range(3)], 1)
            faces = sorted({f for a, b, fs in c["ranges"] if a <= s1 and b >= s0 for f in fs})
        n = np.mean([_normal(model.surface(f), 0.5, 0.5) for f in faces], axis=0)
        return "line", faces, pts, _unit(n)
    if p[1] not in pos:
        raise ValueError(f"no face {p[1]} in this part")
    i = pos[p[1]]
    if not model.spline[i]:
        raise ValueError(f"face {p[1]} is not a B-spline face: its handles cannot be moved")
    s = model.surface(i)
    if p[0] == "point":
        u, v = p[2], p[3]
        x = s(np.array([u]), np.array([v]), grid=False)[0]
        edge = u in (0.0, 1.0) or v in (0.0, 1.0)
        E = [i]
        if edge:                           # a point on a side belongs to every face the side's edges join
            E = sorted({i} | {j for (_, e, _, _, (a, b)) in model.by_face[i] for j in (a, b)
                              if float(np.linalg.norm(_edge_points(e, 9) - x, axis=1).min()) < _tol_g0()})
        return ("pointB" if edge else "point"), E, x[None, :], _normal(s, u, v)
    axis, t = p[2], p[3]
    g = np.linspace(0, 1, 33)
    P = s(np.full(33, t), g, grid=False) if axis == "u" else s(g, np.full(33, t), grid=False)
    return "section", [i], P, _normal(s, 0.5, 0.5)


def _tol_g0():
    from .surfaceedit import default_tolerances
    return default_tolerances()["g0"]


def edit_surface(prev_out, edits, out, *, target="A", measure="full") -> dict:
    """Move handles of a resurface / class-A output and re-fit the faces they touch.

    `prev_out`: a .step (sidecar beside it, built when missing) or a folder holding one. `edits`: a list of
    {"handle": id, "move": [dx, dy, dz]} | {"handle": id, "offset": mm} | {"handle": id, "radius": mm} (see the
    module docstring). `out`: a .step path or a folder. `measure`: "full" grades the whole result with
    `classa.check` (the cost scales with the part, and is reported apart in `gradeSeconds`), "local" only the
    seams the edit touched. Returns {"ok", "g2Held", "fullRefit", "handlesChanged": [{handle, moved mm, ...}],
    "facesRefit": [ids], "facesUntouched": n, "facesIdentical": n (bit equal in the written file), "rings",
    "seconds" (edit to written file, grading apart), "gradeSeconds", "classa": {"before", "after"}, "g2":
    {"seam" (between the region and what stayed), "inside", "before", "after"}, "out", "handles", "step"}."""
    from . import classa
    from .step import read_step, write_step
    t0 = time.perf_counter()
    if not edits:
        raise ValueError("edits is empty: give [{'handle': id, 'move': [dx, dy, dz]}, ...]")
    prev_step = _step_of(prev_out)
    sidecar = handles_path(prev_out if os.path.isdir(str(prev_out)) else prev_step)
    table = json.load(open(sidecar)) if os.path.exists(sidecar) else None
    shape = read_step(prev_step)
    model = _Model(shape)
    ids = _face_ids(model, table)
    rebuilt = table is None
    size = classa.part_size(shape)
    th = dict(classa.thresholds(target, size), size=size)
    tol = th["G0"]
    before_grade = (table or {}).get("classa")
    cur = {}                                        # face index -> edited Surface (poles replaced)
    changed, region_all, rings_used, full = [], set(), 0, False
    results = []
    for ed in edits:
        r = _apply(model, ids, cur, ed, th, tol)
        results.append(r)
        changed.append(r["changed"])
        region_all |= r["region"]
        rings_used = max(rings_used, r["rings"])
        full = full or r["full"]
    refit = sorted(i for i, s in cur.items() if not np.array_equal(s.poles, model.surface(i).poles)
                   or s.poles.shape != model.surface(i).poles.shape)
    surfs = {i: cur[i] for i in refit}
    # the region as a whole, graded once against its own before
    reg = set(refit)
    local_after = _local(model, surfs, reg | {j for i in reg for j in model.nbr[i]}, tol, th) if reg else None
    local_before = _local(model, {}, reg | {j for i in reg for j in model.nbr[i]}, tol, th) if reg else None
    held = all(r["held"] for r in results)
    solid, sf = _swapped(model.faces, surfs)
    step_out = _out_step(prev_step, out)
    expect = np.array([_centre(f) if i not in surfs else surfs[i](np.array([0.5]), np.array([0.5]), grid=False)[0]
                       for i, f in enumerate(model.faces)])
    new_ids = ids
    wrote = write_step(solid, step_out, verify=True, decimals=None, keep_readback=True,
                       face_names=list(zip(sf, new_ids)))
    back = read_step(step_out)
    mb = _Model(back)
    mb_ids = [None] * mb.n
    pick = _assign(mb.centres(), expect)
    for i, p in enumerate(pick):
        mb_ids[i] = ids[p]
    old_hash = {}
    for i in range(model.n):
        if model.spline[i]:
            old_hash[ids[i]] = _hash(model.surface(i))
    same = sum(1 for i in range(mb.n) if mb.spline[i] and old_hash.get(mb_ids[i]) == _hash(mb.surface(i)))
    seconds = time.perf_counter() - t0
    # grading
    t1 = time.perf_counter()
    if before_grade is None:
        before_grade = _grade(shape, target) if measure == "full" else None
    after_grade = _grade(back, target) if measure == "full" else None
    handles = build_handles(back, mb_ids, step_out, after_grade)
    hp = handles_path(out if not str(out).lower().endswith(_STEP) else step_out)
    with open(hp, "w") as f:
        json.dump(handles, f, indent=1)
    reg_idx = {i for i in range(model.n) if ids[i] in {ids[j] for j in reg}}
    seam = [r for r in (local_after["rows"] if local_after else []) if len({x in reg for x in r["model"]}) == 2]
    inside = [r for r in (local_after["rows"] if local_after else []) if all(x in reg for x in r["model"])]
    seam0 = [r for r in (local_before["rows"] if local_before else []) if len({x in reg for x in r["model"]}) == 2]
    inside0 = [r for r in (local_before["rows"] if local_before else []) if all(x in reg for x in r["model"])]
    return {"ok": bool(held and wrote.get("readBackValid", True)), "g2Held": bool(held), "fullRefit": bool(full),
            "partial": any("applied" in c for c in changed),
            "rings": rings_used, "handlesChanged": changed, "facesRefit": [ids[i] for i in refit],
            "facesRegion": sorted(ids[i] for i in reg_idx | reg),
            "facesUntouched": model.n - len(refit), "facesIdentical": int(same), "faces": model.n,
            "seconds": round(seconds, 3), "gradeSeconds": round(time.perf_counter() - t1, 3),
            "classa": {"before": before_grade, "after": after_grade},
            "g2": {"seam": {"before": _worst(seam0), "after": _worst(seam)},
                   "inside": {"before": _worst(inside0), "after": _worst(inside)},
                   "limits": {k: th[k] for k in ("G0", "G1", "kink")}},
            "rebuiltHandles": rebuilt, "out": step_out, "handles": hp, "step": step_out,
            "valid": bool(wrote.get("readBackValid"))}


def _apply(model, ids, cur, ed, th, tol):
    """One edit into `cur`. Returns {"changed", "region", "rings", "full"}."""
    h = ed.get("handle")
    if h is None:
        raise ValueError(f"an edit names its handle: {ed!r}")
    kind, E, poly, nrm = _resolve(model, ids, None, h, ed.get("span"))
    ops = [k for k in ("move", "offset", "radius") if k in ed]
    if len(ops) != 1:
        raise ValueError(f"edit {h}: give exactly one of move, offset, radius")
    op = ops[0]
    if op == "radius" and kind != "section":
        raise ValueError(f"edit {h}: a radius is changed on a section curve (S:<face>:u|v:<t>)")
    if op == "move":
        vec = np.asarray(ed["move"], float)
        if vec.shape != (3,):
            raise ValueError(f"edit {h}: move is [dx, dy, dz]")
    elif op == "offset":
        vec = float(ed["offset"]) * nrm
    if kind in ("point", "section"):
        i = E[0]
        s = cur.get(i) or model.surface(i)
        if kind == "point":
            p = _parse(h)
            vec_ = vec
            new = _pull(s, [(p[2], p[3], vec_)])
        else:
            axis, t = _parse(h)[2], _parse(h)[3]
            if op == "radius":
                R = float(ed["radius"])
                if R <= 0:
                    raise ValueError(f"edit {h}: radius must be positive")
                k0, _ = _curvature(s, axis, t, 0.5)
                n0 = float(np.linalg.norm(k0))
                bend = k0 / n0 if n0 > 1e-12 else nrm
                chord = _free_chord(s, axis, t)
                amp = (n0 - 1.0 / R) * chord * chord / 8.0     # a parabola of height amp along the bend over the free chord lowers the curvature by 8 amp / chord^2
                slope, last = -8.0 / (chord * chord), None        # curvature per unit sag; then the secant of what was measured
                for _ in range(8):
                    new = _section_edit(s, axis, t, bend * amp, lambda g: 4.0 * g * (1 - g))
                    kb = float(_curvature(new, axis, t, 0.5)[0] @ bend)
                    if abs(kb - 1.0 / R) * chord * chord / 8.0 < tol:
                        break
                    if last is not None and abs(amp - last[0]) > 1e-12:
                        slope = (kb - last[1]) / (amp - last[0])
                    last = (amp, kb)
                    amp -= (kb - 1.0 / R) / slope
                vec = bend * amp
            else:
                new = _section_edit(s, axis, t, vec, lambda g: np.ones_like(g))
        cur[i] = new
        info = {"handle": h, "faces": [ids[i]], "move": [round(float(x), 6) for x in vec]}
        if op == "radius":
            kb = float(_curvature(new, axis, t, 0.5)[0] @ bend)
            info["radius"] = {"asked": float(ed["radius"]), "was": (1.0 / n0 if n0 > 1e-12 else None),
                              "got": (1.0 / kb if kb > 1e-12 else None)}
        return {"changed": info, "region": {i}, "rings": 0, "full": False, "held": True}
    # a line or a point on a side: collar rings until the seams hold; if even the whole part cannot hold the
    # asked move, the move the readings say it can (they grow with the move: the representation error of the
    # field is proportional to it), told as `applied`
    scale, partial = 1.0, False
    for attempt in range(PARTIALS + 1):
        held, surfs, base, region, rings, full, R, miss, ratio = _collar(model, cur, E, poly, vec * scale, th, tol, h)
        if held or attempt == PARTIALS:
            break
        scale *= 0.5 / max(ratio, 1.0)                     # half what the readings predict holds the limit
        partial = True
    cur.update(surfs)
    info = {"handle": h, "faces": [ids[i] for i in E], "move": [round(float(x), 6) for x in vec * scale],
            "reach": round(R, 4), "fitMiss": miss}
    if partial:
        info["applied"] = {"asked": [round(float(x), 6) for x in vec], "scale": round(scale, 4), "held": bool(held)}
    return {"changed": info, "region": region, "rings": rings, "full": full, "held": held}


def _collar(model, cur, E, poly, vec, th, tol, h):
    """Grow the collar a ring at a time (and the fit finer at each) until the seams hold or the whole part is
    in. Returns (held, surfaces, controls, region, rings, whole part, reach, fit miss, worst reading / limit)."""
    rings, full, held, got, ratio = 1, False, False, None, 1.0
    last = None
    for rings in range(1, model.n + 1):
        region = _grow(model, E, rings)
        full = region >= {i for i in range(model.n) if model.spline[i]}
        for level in range(LEVELS):
            got = _phi(model, cur, E, vec=vec, poly=poly, rings=rings, tol=tol / 2.0, level=level)
            if got is None:
                break
            surfs, base, region, R, r0, miss = got
            q = float(np.linalg.norm(vec)) * SLOPE / (R - r0)
            factor = (1 + q) / (1 - q) if q < 1 else np.inf
            control = _local(model, base, region, tol, th)
            after = _local(model, surfs, region, tol, th)
            held = _held(control, after, th, factor)
            ratio = _ratio(control, after, th, factor)
            last = (held, surfs, base, region, rings, full, R, miss, ratio)
            if held:
                return last
        if full:
            break
    if last is None:
        raise ValueError(f"edit {h}: no collar of faces can follow it within {MAX_POLES} poles an axis")
    return last


def _ratio(control, after, th, factor):
    """How far over what is allowed the worst edge reads: its reading over the larger of the limit and the
    control's reading times `factor` (1 or less: the seams hold)."""
    worst = 0.0
    for k, bad in after["bad"].items():
        for r in bad:
            same = [c for c in control["rows"] if sorted(c["model"]) == sorted(r["model"])]
            c = min(same, key=lambda c: float(np.linalg.norm(np.asarray(c["centre"]) - np.asarray(r["centre"])))) if same else None
            allowed = max(th[k], (c[_KEY[k]] * factor) if c is not None else 0.0)
            worst = max(worst, r[_KEY[k]] / allowed)
    return worst


def _free_chord(s, axis, t):
    """The distance between the ends of the stretch of a section the edit can move (the Greville abscissae of its
    free poles): the chord a parabolic bump of the section stands on."""
    s2, mv, _ = _section_targets(s, axis, t, lambda g: [np.zeros(3)] * len(g))
    a, b = mv[0], mv[-1]
    p = [s2(np.array([x[0]]), np.array([x[1]]), grid=False)[0] for x in (a, b)]
    return float(np.linalg.norm(p[1] - p[0]))


def _section_edit(s, axis, t, vec, profile):
    """The section curve displaced by vec * profile(0..1 along its free stretch), the face's sides held."""
    s2, mv, _ = _section_targets(s, axis, t, lambda g: [vec * x for x in profile(_free_norm(g))])
    return _pull_with(s2, mv)


def _free_norm(g):
    """Parameter along the free span, 0..1 (g is the Greville abscissae of the free poles)."""
    g = np.asarray(g, float)
    return (g - g.min()) / max(np.ptp(g), 1e-300)


def _pull_with(s, moves):
    from . import surfacing as S
    return S.edit(s, moves, freeze=dict.fromkeys(SIDES, ROWS_G3))
