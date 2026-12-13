"""
Surface edits on STEP files: the intent-level tools of `surfaceedit` for an
agent that holds a file, not a `surfacing.Surface`.

    info(path)                       which faces can be edited, and why not
    edit(path, "match", face=.., edge=.. | side=..)    G0 / G1 / G2 to a neighbour
    edit(path, "fair", face=.., max_move=..)           remove wobble, bounded
    edit(path, "move", face=.., targets=[..])          pull points, exactly
    edit(path, "match-all", faces=[[..], [..]])        a rectangular patch grid

Numbering is `classa`'s, so a failure of `surface-check` feeds straight in:
faces are the 0-based indices `classa.check` reports in "faces" / "face",
edges the 1-based `edge` index it reports (the order of
`TopExp.MapShapesAndAncestors(edge, face)` over the file's shape). Give
`edge` and the side of the face it runs along, and the neighbour on its other
side, are read off the B-rep; or name `side` ("u0": u = 0, "u1", "v0", "v1")
and, for a match, the face to match to.

Editing accepts clamped non-periodic NURBS with a single boundary wire
along the four sides of the parameter rectangle. Each edge's UV bounds
must stay on one side, checked on a STEP with a local spline notch.
Uneven knot spacing, interior multiplicities and rational weights survive
conversion, checked against a STEP quarter-cylinder and a degree-six cap
in test_stepedit.
The face it is matched to can be any face (plane, cone, trimmed
B-spline, ...): it is only read. Parameters of the face are renormalised to
0..1 (the geometry is unchanged); a `move` target given as [u, v] means that.

The file. The edited face replaces the old one, every other face is passed on
as it is (its surface, bit for bit), and all faces are sewn again
(`surfacing.sew`, `sew_solid` for a file that holds one solid); STEP names,
colours and assembly structure are not carried (the file is read as one
shape, as everywhere in loadpath). The result is read back from disk and
graded: `classa.check` before and after (its pass and class), and for each
neighbour of the edited face its worst G0 / G1 / G2 before and after, so an
edit that fixed one edge and spoilt another shows. Sides of the face that
stay as they are are held at the continuity they had (G2 where the file has
it, else G1, else G0: `hold` "auto"), so the neighbours are not disturbed;
`hold` can name the level per side instead.

Assumptions (said once, here): the side of a face is matched whole, so a side
shared with several faces (a T-junction) is refused for `match`. `ok` requires
the edit's own verdict (surfaceedit), a valid result as closed as the input,
and positions preserved on STEP readback. Class A is reported separately.
"""
from __future__ import annotations

import contextlib
import os
import sys
import time

import numpy as np

from . import surfaceedit as E
from . import surfacing as S

SIDES = E.SIDES
OPS = ("info", "match", "match-all", "fair", "move")
_LEVELS = ("G0", "G1", "G2")
_REL = 1e-9


class NotEditable(ValueError):
    """The face cannot be turned into a surfaceedit Surface; the message says why."""


# ---- the file ---------------------------------------------------------------

class Model:
    """A STEP's shape with classa's face and edge numbering."""

    def __init__(self, shape):
        from . import classa
        self.shape = shape
        self.faces, self.edges, self.open = classa._topology(shape)
        self.by_edge = {r[0]: r for r in self.edges}
        solids = _count(shape, "SOLID")
        self.solids = solids

    @classmethod
    def read(cls, path):
        from .step import read_step
        if not os.path.isfile(str(path)):
            raise FileNotFoundError(f"no such file: {path}")
        return cls(read_step(path))

    def face(self, i):
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.faces):
            raise ValueError(f"face {i!r}: this file has faces 0..{len(self.faces) - 1}")
        return self.faces[int(i)]

    def edges_of(self, i):
        return [r for r in self.edges if i in r[4]]


def _count(shape, kind):
    from OCP.TopAbs import TopAbs_SOLID, TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    ex = TopExp_Explorer(shape, {"SOLID": TopAbs_SOLID, "SHELL": TopAbs_SHELL}[kind])
    n = 0
    while ex.More():
        n += 1
        ex.Next()
    return n


# ---- which faces can be edited ----------------------------------------------

def _bspline_of(face):
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_BSplineSurface
    g = BRep_Tool.Surface_s(face)
    return g, isinstance(g, Geom_BSplineSurface)


def _edge_side(face, edge, bounds):
    """Which side contains the entire pcurve, if any. An inward trim can
    fit between samples even when the face has four edges and a full UV box."""
    from OCP.BRepTools import BRepTools
    u0, u1, v0, v1 = bounds
    a, b, c, d = BRepTools.UVBounds_s(face, edge)
    dist = {"u0": max(abs(a - u0), abs(b - u0)) / (u1 - u0),
            "u1": max(abs(a - u1), abs(b - u1)) / (u1 - u0),
            "v0": max(abs(c - v0), abs(d - v0)) / (v1 - v0),
            "v1": max(abs(c - v1), abs(d - v1)) / (v1 - v0)}
    side = min(dist, key=dist.get)
    return side if dist[side] <= 1e-6 else None


def _trim_reason(face, bounds):
    """None when the face's boundary is the whole parameter rectangle, else why not."""
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.BRep import BRep_Tool
    from OCP.TopoDS import TopoDS
    u0, u1, v0, v1 = bounds
    fu0, fu1, fv0, fv1 = BRepTools.UVBounds_s(face)
    du, dv = u1 - u0, v1 - v0
    if max(abs(fu0 - u0), abs(fu1 - u1)) > 1e-7 * du or max(abs(fv0 - v0), abs(fv1 - v1)) > 1e-7 * dv:
        return "trimmed: the face covers only part of its surface's parameter rectangle"
    wires = TopExp_Explorer(face, TopAbs_WIRE)
    nw = 0
    while wires.More():
        nw += 1
        wires.Next()
    if nw != 1:
        return f"trimmed: the face has {nw} boundary wires (a hole), not one"
    ex = TopExp_Explorer(face, TopAbs_EDGE)
    ne = 0
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        ne += 1
        if not BRep_Tool.Degenerated_s(e) and _edge_side(face, e, bounds) is None:
            return "trimmed: a boundary edge does not run along a side of the parameter rectangle"
        ex.Next()
    if ne != 4:
        return f"trimmed: the boundary has {ne} edges, not the four sides of the rectangle"
    return None


def to_surface(face, *, nurbs=False):
    """(Surface, None) or (None, [reasons]). Pass nurbs=True for the full
    file editor basis. The default keeps the uniform polynomial contract
    for callers that only carry poles and degrees forward."""
    g, is_bs = _bspline_of(face)
    if not is_bs:
        return None, [f"not a B-spline: the surface is a {g.DynamicType().Name().replace('Geom_', '')}"]
    reasons = []
    if g.IsUPeriodic() or g.IsVPeriodic():
        reasons.append("periodic: the surface wraps round (a tube or a ring), which surfaceedit does not edit")
    if not nurbs and (g.IsURational() or g.IsVRational()):
        reasons.append("rational: pass nurbs=True to keep the weights")
    u0, u1, v0, v1 = g.Bounds()
    pu, pv, nu, nv = g.UDegree(), g.VDegree(), g.NbUPoles(), g.NbVPoles()
    if not nurbs and not reasons:
        for name, kn, p, n, a, b in (("u", g.UKnotSequence(), pu, nu, u0, u1), ("v", g.VKnotSequence(), pv, nv, v0, v1)):
            flat = np.array([kn.Value(i) for i in range(kn.Lower(), kn.Upper() + 1)])
            want = a + (b - a) * S._flat_knots(n, p, False)
            if len(flat) != len(want) or np.abs(flat - want).max() > _REL * (b - a):
                reasons.append(f"non-uniform knots in {name} (degree {p}, {n} poles): pass nurbs=True to keep the knots")
    tr = _trim_reason(face, (u0, u1, v0, v1))
    if tr:
        reasons.append(tr)
    if reasons:
        return None, reasons
    try:
        return S.Surface.from_geom(g), None
    except ValueError as exc:
        return None, [f"unsupported B-spline: {exc}"]


def load_json(x):
    """A JSON value from a file path or JSON text (None stays None)."""
    import json
    if x is None or not isinstance(x, str):
        return x
    s = x.strip()
    if s and s[0] not in "[{":
        if not os.path.isfile(s):
            raise ValueError(f"no such file: {s}")
        s = open(s).read()
    try:
        return json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not JSON: {exc}") from exc


def parse_grid(x):
    """"3,4;7,8" -> [[3, 4], [7, 8]] (a list passes through)."""
    if x is None or not isinstance(x, str):
        return x
    try:
        return [[int(c) for c in r.split(",")] for r in x.split(";")]
    except ValueError as exc:
        raise ValueError(f"faces is rows split by ';', entries by ',' of face indices, e.g. 3,4;7,8: {exc}") from exc


def _category(reason):
    return reason.split(":")[0] if ":" in reason else reason


def info(path, faces=False):
    """Which faces of a STEP can be edited: {"faces", "editable", "share",
    "reasons": {reason: count} (a face counts under each reason it has),
    "degrees": {"3x3": count} of the editable faces, "list" (with `faces`):
    one row per face}. The reasons are the refusals `edit` gives."""
    m = Model.read(path) if not isinstance(path, Model) else path
    rows, reasons, degs = [], {}, {}
    ok = 0
    for i, f in enumerate(m.faces):
        s, why = to_surface(f, nurbs=True)
        if s is not None:
            ok += 1
            k = f"{s.udeg}x{s.vdeg}"
            degs[k] = degs.get(k, 0) + 1
        else:
            for w in why:
                reasons[_category(w)] = reasons.get(_category(w), 0) + 1
        if faces:
            detail = {"reasons": why} if s is None else {
                "poles": list(s.poles.shape[:2]), "degree": [s.udeg, s.vdeg],
                "rational": s.weights is not None, "uniform": bool(s.uniform),
                "spans": [len(s.breaks(axis)) - 1 for axis in ("u", "v")],
            }
            rows.append({"face": i, "editable": s is not None, **detail})
    out = {"ok": True, "op": "info", "faces": len(m.faces), "editable": ok, "share": ok / max(len(m.faces), 1),
           "reasons": reasons, "degrees": degs, "edges": len(m.edges), "shape": _kind(m.shape)}
    if faces:
        out["list"] = rows
    return out


def _kind(shape):
    return str(shape.ShapeType()).split(".")[-1].replace("TopAbs_", "").lower()


# ---- sides ------------------------------------------------------------------

def _bounds(face):
    g, _ = _bspline_of(face)
    return g.Bounds()


def side_of(face, edge):
    """The side ("u0", "u1", "v0", "v1") of a B-spline face that `edge` runs
    along, from the edge's curve in the face's parameter rectangle."""
    side = _edge_side(face, edge, _bounds(face))
    if side is None:
        raise NotEditable("the edge does not run along a side of the face")
    return side


def _sides(m, i):
    """{side: [edge rows]} of face i's shared edges."""
    out = {}
    for r in m.edges_of(i):
        out.setdefault(side_of(m.faces[i], r[1]), []).append(r)
    return out


def _other(r, i):
    a, b = r[4]
    return b if a == i else a


# ---- holds ------------------------------------------------------------------

def _auto_hold(m, i, rows_by_edge, skip, tol):
    """Level per side of face i (but `skip`) to keep: the continuity the file
    has there with its neighbour (G2, G1, else G0: the edge curve itself);
    a side with no neighbour is free."""
    out = {}
    for sd, rs in _sides(m, i).items():
        if sd == skip:
            continue
        lv = 2
        for r in rs:
            q = rows_by_edge.get(r[0])
            if q is None:
                lv = min(lv, 0)
            elif q["G1"] > tol["g1"]:
                lv = min(lv, 0)
            elif q["G2"] > tol["g2"]:
                lv = min(lv, 1)
        out[sd] = _LEVELS[lv]
    return out


def parse_hold(h):
    """"auto" (default), "none", "G0" / "G1" / "G2" (every other side), or
    "u1=G1,v0=G0" / a dict by side."""
    if h is None or h == "auto":
        return "auto"
    if isinstance(h, dict):
        d = dict(h)
    elif str(h).lower() == "none":
        return {}
    elif "=" in str(h):
        d = dict(kv.split("=") for kv in str(h).split(","))
    elif str(h) in _LEVELS:
        return str(h)
    else:
        raise ValueError(f"hold is auto, none, G0, G1, G2 or a list like u1=G1,v0=G0; got {h!r}")
    for k, v in d.items():
        if k not in SIDES or v not in _LEVELS:
            raise ValueError(f"hold {k}={v}: sides are {SIDES}, levels {_LEVELS}")
    return d


def _free_poles(s, hold, matched=None, level=None):
    rows, free = E._hold_masks(s, hold, skip=matched)
    if matched is not None:
        free = free & E._Side.free_rows(E._Shim(s, matched), level + 1)
    return int(free.sum())


def _resolve_hold(m, i, s, spec, rows_by_edge, tol, matched=None, level=None):
    """The `hold` to hand surfaceedit and the note on what was done: auto holds
    are relaxed one level at a time until some pole is free to move."""
    if spec != "auto":
        h = dict.fromkeys(SIDES, spec) if isinstance(spec, str) else dict(spec)
        if matched:
            h.pop(matched, None)
        if _free_poles(s, h, matched, level) == 0:
            raise ValueError(f"hold {spec!r} leaves no pole free to move on face {i} "
                             f"({s.poles.shape[0]} x {s.poles.shape[1]} poles): ask for less (G0 keeps only the edges' curves)")
        return h, None
    h = _auto_hold(m, i, rows_by_edge, matched, tol)
    relaxed = 0
    while _free_poles(s, h, matched, level) == 0 and any(v != "G0" for v in h.values()):
        h = {k: _LEVELS[max(_LEVELS.index(v) - 1, 0)] for k, v in h.items()}
        relaxed += 1
    if _free_poles(s, h, matched, level) == 0:
        h = {}
        relaxed = -1
    note = None if not relaxed else (
        "holds relaxed " + (f"{relaxed} level(s)" if relaxed > 0 else "to none") + ": the face's poles are too few to "
        "keep every neighbour's continuity and still move; the neighbours are re-graded under gate.touched")
    return h, note


# ---- writing ----------------------------------------------------------------

def _replace(m, new_surfaces):
    """The file's faces with `new_surfaces` {index: Surface} in place of the
    old ones, sewn again."""
    from . import classa
    faces = _replaced(m, new_surfaces)
    sew = S.sew_solid if m.solids == 1 and _count(m.shape, "SHELL") == 1 else S.sew
    last, why = None, None
    for tol in (1e-4, 1e-3):
        try:
            shape = sew(faces, tol)
        except RuntimeError as exc:
            why = str(exc)
            continue
        sewn, _, free = classa._topology(shape)
        if len(sewn) != len(faces):
            why = f"sewing changed the face count from {len(faces)} to {len(sewn)}"
            continue
        last = (shape, tol, free)
        if free <= m.open:
            break
    if last is None:
        raise NotEditable(f"could not sew the edited faces: {why}. No file written")
    return last


@contextlib.contextmanager
def _quiet():
    """OpenCascade's STEP writer prints a transfer report on the process's
    stdout (fd 1): off while it runs, so the JSON a CLI prints, and an MCP
    server's protocol stream, stay clean."""
    import ctypes
    # When stdout is a pipe OpenCascade buffers its report in C until
    # process exit. Drain it while fd 1 is still redirected.
    flush = getattr(ctypes.CDLL(None), "fflush", None)
    sys.stdout.flush()
    if flush:
        flush(None)
    keep, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        try:
            yield
        finally:
            sys.stdout.flush()
            if flush:
                flush(None)
    finally:
        os.dup2(keep, 1)
        os.close(keep)
        os.close(null)


def _in_order(shape, order):
    """`shape` (a closed or open shell, or one solid) with its faces in the
    order `order` (indices into its own face order): sewing reorders them, and
    a face index an agent was given must still name the same face after."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Shell
    from . import classa
    faces = classa._topology(shape)[0]
    sh = TopoDS_Shell()
    b = BRep_Builder()
    b.MakeShell(sh)
    for k in order:
        b.Add(sh, faces[k])
    if shape.ShapeType() == TopAbs_SOLID:
        fx = ShapeFix_Solid(BRepBuilderAPI_MakeSolid(sh).Solid())
        fx.Perform()
        return fx.Solid()
    return sh


def _valid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    return bool(BRepCheck_Analyzer(shape).IsValid())


def _signature(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    p = BRepAdaptor_Surface(face).Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    return np.array([p.X(), p.Y(), p.Z()])


def _face_map(old_faces, new_faces):
    """new index of each old face by where its middle lies (None when two
    faces are not told apart)."""
    A = np.array([_signature(f) for f in old_faces])
    B = np.array([_signature(f) for f in new_faces])
    if len(A) != len(B):
        return None
    from scipy.spatial import cKDTree
    d, k = cKDTree(B).query(A)
    if d.max() > 1e-6 or len(set(k.tolist())) != len(k):
        return None
    return k.tolist()


def _readback_error(s, face):
    """Largest sampled position change in mm from writing and reading a
    patch. Include every span, however narrow, and check the values with
    OpenCascade's own evaluator in the file's parameter domain."""
    from OCP.BRepTools import BRepTools

    def sites(axis):
        k = s.breaks(axis)
        return np.unique(np.r_[k, (k[:-1] + k[1:]) / 2, s.greville(axis).clip(0, 1)])

    u, v = sites("u"), sites("v")
    g, _ = _bspline_of(face)
    a, b, c, d = BRepTools.UVBounds_s(face)
    xyz = np.array([[g.Value(x, y).Coord() for y in c + (d - c) * v] for x in a + (b - a) * u])
    return float(np.linalg.norm(s(u, v) - xyz, axis=-1).max())


# ---- the gate ---------------------------------------------------------------

def _readback_pole_bound(new, back, fmap):
    """Bound any further movement from STEP serialization in the same
    polynomial basis. A changed basis would invalidate this comparison."""
    bound = 0.
    for i, s in new.items():
        other, _ = to_surface(back.faces[fmap[i]], nurbs=True)
        if (other is None or other.weights is not None or s.udeg != other.udeg or s.vdeg != other.vdeg
                or not np.array_equal(s.uknots, other.uknots) or not np.array_equal(s.vknots, other.vknots)):
            return None
        bound = max(bound, float(np.linalg.norm(s.poles - other.poles, axis=2).max()))
    return bound


def _gate_summary(rep):
    return {"pass": rep["pass"], "class": rep["class"], "target": rep["target"], "fail": rep["counts"]["fail"],
            "graded": rep["counts"]["graded"], "creases": rep["counts"]["creases"], "openEdges": rep["counts"]["openEdges"]}


_JOIN_METRICS = ("G0", "G1", "G2", "stripeKink", "G3", "combKink")


def _pairs(rep, faces):
    """Worst geometric and highlight breaks per neighbour face of `faces`."""
    out = {}
    for r in rep.get("edges", ()):
        a, b = r["faces"]
        for f, o in ((a, b), (b, a)):
            if f in faces:
                q = out.setdefault((f, o), {"edges": [], **dict.fromkeys(_JOIN_METRICS, 0.0)})
                q["edges"].append(r["edge"])
                for k in _JOIN_METRICS:
                    q[k] = max(q[k], r[k])
    return out


def _gate(before, after, touched, fmap):
    inv = {i: i for i in touched} if fmap is None else {i: fmap[i] for i in touched}
    nb = _pairs(before, set(touched))
    na = _pairs(after, set(inv.values()))
    rows = []
    for (f, o), q in sorted(nb.items()):
        if o in inv and f > o:  # one report per pair, in input face order
            continue
        o2 = o if fmap is None else fmap[o]
        a = na.get((inv[f], o2))
        rows.append({"face": f, "neighbour": o, "edges": q["edges"],
                     "before": {k: q[k] for k in _JOIN_METRICS},
                     "after": None if a is None else {k: a[k] for k in _JOIN_METRICS},
                     "afterEdges": None if a is None else a["edges"]})
    rows.sort(key=lambda r: -(r["after"] or r["before"])["G1"])
    fails = [x for x in after["failures"] if set(x.get("faces", [x.get("face")])) & set(inv.values())]
    return {"before": _gate_summary(before), "after": _gate_summary(after), "touched": rows,
            "failures": fails[:8], "thresholds": {k: v for k, v in after["thresholds"].items() if k != "sources"}}


def _check_grid_joins(after, fmap, grid):
    """Check the actual adjacencies after STEP, regardless of whether
    another edge in the part is meant to be sharp."""
    from . import classa
    expected = set()
    for i, row in enumerate(grid):
        for j, f in enumerate(row):
            if i:
                expected.add(tuple(sorted((fmap[f], fmap[grid[i-1][j]]))))
            if j:
                expected.add(tuple(sorted((fmap[f], fmap[row[j-1]]))))
    rows = [r for r in after["edges"] if tuple(r["faces"]) in expected]
    seen = {tuple(r["faces"]) for r in rows}
    bad = classa._edge_failures(rows, classa.thresholds("A+", after["size"]))
    return {"pass": seen == expected and len(rows) == len(expected) and not any(bad.values()),
            "expected": len(expected), "found": len(rows), "missing": sorted(expected - seen),
            "failures": {k: [r["edge"] for r in v] for k, v in bad.items() if v}}


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items() if not isinstance(v, S.Surface) and k not in ("surface", "surfaces")}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x if not isinstance(v, S.Surface)]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ---- the edit ---------------------------------------------------------------

def _tolerance(target, size):
    from . import classa
    th = classa.thresholds(target, size)
    d = E.default_tolerances()
    return {"g0": min(d["g0"], th["G0"]), "g1": min(d["g1"], th["G1"]), "g2": d["g2"]}


def _need_face(m, i):
    f = m.face(i)
    s, why = to_surface(f, nurbs=True)
    if s is None:
        raise NotEditable(f"face {i} cannot be edited: " + "; ".join(why))
    return s


def edit(path, op, out=None, face=None, edge=None, side=None, to_face=None, to_side=None, continuity="G1",
         max_move=None, targets=None, keep=(), hold="auto", faces=None, target="A", crease_deg=10.0,
         creases=None, overwrite=False, max_poles=48, c3_widths=None, c3_refine=0):
    """Run `op` ("match", "fair", "move", "match-all") on a STEP and write the
    edited STEP to `out` (default <path>-edit.step; the input is never
    overwritten unless `overwrite`). Returns a JSON-ready report:

        {"ok", "op", "out", "face"/"faces", "side", "edit": {the surfaceedit
         result: "before", "after", "moved", "ok", "seconds", ...},
         "file": {"valid", "shape", "faces", "openEdges", "sewTol", "faceMap"},
         "gate": {"before"/"after": classa pass and class, "touched": per
         neighbour worst G0/G1/G2 before and after, "failures": the gate's
         failures at the edited faces}, "seconds"}

    `ok` requires the edit's own verdict (measured by surfaceedit), a valid
    file as closed as the input and the touched surfaces read back within
    G0. C3 also requires the grid joins to pass A+ on readback. For
    C3 with max_move, c3_refine permits that many rounds of exact span
    halving after degree elevation, subject to max_poles. The
    whole-part Class A verdict is in "gate". Raises ValueError
    (NotEditable is one) when the request cannot be done, naming why."""
    from . import classa
    t0 = time.perf_counter()
    if op not in OPS or op == "info":
        raise ValueError(f"op is one of {OPS[1:]}, got {op!r}")
    c3 = op == "match-all" and continuity == "C3"
    if c3_widths is not None and not c3:
        raise ValueError("c3_widths apply only to C3 match-all")
    if c3_refine and not c3:
        raise ValueError("c3_refine requires C3 match-all with max_move")
    src = os.path.abspath(str(path))
    dst = os.path.abspath(str(out)) if out else os.path.splitext(src)[0] + "-edit.step"
    if dst == src and not overwrite:
        raise ValueError(f"out is the input file {src}: pass a different out, or overwrite=true")
    m = Model.read(src)
    size = classa.part_size(m.shape)
    tol = _tolerance(target, size)
    before = classa.check(m.shape, target=target, crease_deg=crease_deg, creases=creases, detail=True, faces=True,
                          samples=64 if c3 else 12, limit=50)
    rows_by_edge = {r["edge"]: r for r in before["edges"]}
    new, res, meta, note = {}, None, {}, None
    if op == "match-all":
        res, new, meta, note = _match_all(m, faces, continuity, tol, max_poles, c3_widths, max_move, c3_refine)
        touched = sorted(new)
    else:
        if face is None:
            raise ValueError(f"{op}: face (the index surface-check reports) is required")
        i = int(face)
        s = _need_face(m, i)
        touched = [i]
        sides = _sides(m, i)
        spec = parse_hold(hold)
        if op == "match":
            res, meta, note = _match(m, i, s, sides, edge, side, to_face, to_side, continuity, tol, spec, rows_by_edge, max_poles)
        else:
            nbrs = _neighbours(m, i, sides)
            if op == "fair":
                if max_move is None or not float(max_move) > 0:
                    raise ValueError("fair: max_move (mm) is required: how far any point of the face may move")
                h, note = _resolve_hold(m, i, s, spec, rows_by_edge, tol)
                res = E.fair(s, float(max_move), hold_edges=h or None, neighbours=_neigh_args(nbrs), tol=tol)
            else:
                if not targets:
                    raise ValueError("move: targets is required: [{\"at\": [u, v] or [x, y, z], \"to\": [x, y, z]}]")
                h, note = _resolve_hold(m, i, s, spec, rows_by_edge, tol)
                res = E.move(s, [(t["at"], t["to"]) for t in targets], hold=h or None, keep=[tuple(k) for k in keep],
                             neighbours=_neigh_args(nbrs), tol=tol)
            meta = {"hold": res["held"], "neighbours": {k: _desc(v) for k, v in nbrs.items()}}
        new = {i: res["surface"]}
    shape, sew_tol, free = _replace(m, new)
    plain = (m.solids == 1 and _count(m.shape, "SHELL") == 1) or m.shape.ShapeType().name.endswith("SHELL")
    fm0 = _face_map(_replaced(m, new), classa._topology(shape)[0])
    if plain and fm0 is not None and fm0 != list(range(len(fm0))):
        shape = _in_order(shape, fm0)           # fm0[i] is the sewn index of the input's face i
    with _quiet():
        S.write_step(shape, dst, full_precision=c3)
    back = Model.read(dst)
    fmap = _face_map(_replaced(m, new), back.faces)
    after = classa.check(back.shape, target=target, crease_deg=crease_deg, creases=creases, detail=True, faces=True,
                         samples=64 if c3 else 12, limit=50)
    valid = _valid(back.shape)
    closed = back.open <= m.open and back.solids == m.solids
    ordered = fmap is not None and fmap == list(range(len(fmap)))
    err = None if fmap is None else max(_readback_error(sf, back.faces[fmap[i]]) for i, sf in new.items())
    ok = bool(res["ok"] and valid and closed and err is not None and err <= tol["g0"])
    rep = {"ok": ok, "op": op, "source": src, "out": dst, **meta,
           "edit": _plain({k: v for k, v in res.items() if k not in ("surfaces",)}),
           "file": {"valid": valid, "shape": _kind(back.shape), "faces": len(back.faces), "openEdges": back.open,
                    "solids": back.solids, "solidsBefore": m.solids,
                    "openEdgesBefore": m.open, "sewTol": sew_tol, "faceOrderKept": bool(ordered),
                    "faceMap": None if ordered else fmap, "readbackMax": err, "readbackTol": tol["g0"]},
           "gate": _gate(before, after, touched, fmap), "seconds": round(time.perf_counter() - t0, 3)}
    if c3 and fmap is not None:
        joins = _check_grid_joins(after, fmap, faces)
        rep["file"]["joinCheck"] = joins
        rep["ok"] = ok and joins["pass"]
        if max_move is not None:
            extra = _readback_pole_bound(new, back, fmap)
            total = None if extra is None else res["moved"]["max_pole"] + extra
            rep["file"]["movementBound"] = total
            if total is None or total > max_move:
                rep["ok"] = False
                note = (note or "") + " Cannot certify max_move after STEP readback."
    if note:
        rep["note"] = note
    if before["pass"] and not after["pass"]:
        rep["note"] = (rep.get("note", "") + f" The edit lost Class {target}. Check gate.failures.").strip()
    rep["face" if len(touched) == 1 else "faces"] = touched[0] if len(touched) == 1 else touched
    if fmap is None:
        rep["note"] = (rep.get("note", "") + " Cannot identify every face in the reopened file. "
                       "Edited positions and neighbour indices are unverified.").strip()
    elif not ordered:
        rep["note"] = (rep.get("note", "") + " The sewn file numbers its faces differently from the input: face "
                       "indices in `gate` are the input's, `file.faceMap` gives the new index of each; run "
                       "surface-check on the output for the new numbering.").strip()
    return rep


def _replaced(m, new):
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopoDS import TopoDS
    faces = list(m.faces)
    for i, sf in new.items():
        nf = sf.face()
        faces[i] = TopoDS.Face_s(nf.Reversed()) if m.faces[i].Orientation() == TopAbs_REVERSED else nf
    return faces


def _desc(v):
    return {"face": v[2], "edge": v[3]}


def _neighbours(m, i, sides):
    """{side: (neighbour face, edge)} for the sides that have exactly one."""
    out = {}
    for sd, rs in sides.items():
        if len(rs) == 1:
            r = rs[0]
            out[sd] = (m.faces[_other(r, i)], r[1], _other(r, i), r[0])
    return {k: (v[0], v[1], v[2], v[3]) for k, v in out.items()}


def _neigh_args(nb):
    return {k: (v[0], v[1]) for k, v in nb.items()}


def _match(m, i, s, sides, edge, side, to_face, to_side, continuity, tol, spec, rows_by_edge, max_poles):
    lv = E._level(continuity)
    if edge is not None:
        r = m.by_edge.get(int(edge))
        if r is None or i not in r[4]:
            near = [x[0] for x in m.edges_of(i)]
            raise ValueError(f"edge {edge} is not a shared edge of face {i}: its shared edges are {near}")
        sd = side_of(m.faces[i], r[1])
        if side and side != sd:
            raise ValueError(f"edge {edge} runs along side {sd} of face {i}, not {side}")
        side = sd
        if to_face is None:
            to_face = _other(r, i)
        b_edge = r[1]
    else:
        if side not in SIDES:
            raise ValueError(f"match: give edge (an index surface-check reports) or side, one of {SIDES}")
        b_edge = None
    rs = sides.get(side, [])
    if len(rs) > 1:
        raise NotEditable(f"side {side} of face {i} is shared with {len(rs)} edges {[x[0] for x in rs]} (faces "
                          f"{sorted({_other(x, i) for x in rs})}): matching a whole side to one neighbour is not "
                          "possible there")
    if to_face is None:
        if not rs:
            raise ValueError(f"side {side} of face {i} has no neighbour: give to_face")
        to_face = _other(rs[0], i)
    to_face = int(to_face)
    if edge is None and rs and to_side is None and _other(rs[0], i) == to_face:
        b_edge = rs[0][1]
    b = m.face(to_face)
    if b_edge is None and to_side is not None:
        _, ok = _bspline_of(b)
        if not ok:
            raise ValueError("to_side names a side of a B-spline face; face %d is not one: give edge" % to_face)
        cand = [x for x in m.edges_of(to_face) if side_of(b, x[1]) == to_side]
        if len(cand) != 1:
            raise ValueError(f"face {to_face} has {len(cand)} shared edges on side {to_side}")
        b_edge = cand[0][1]
    h, note = _resolve_hold(m, i, s, spec, rows_by_edge, tol, matched=side, level=lv)
    ref = E._ref(b, b_edge, s, side)
    now = E._measure_ref(s, side, ref)
    if E._within(now, lv, tol) and now["alpha_min"] > 0:        # nothing to do: say so, change nothing
        z = {"max": 0.0, "rms": 0.0, "max_pole": 0.0}
        res = {"kind": "match", "continuity": continuity, "side": side, "surface": s, "moved": z, "before": now,
               "after": now, "ok": True, "tol": tol, "unchanged": True, "seconds": 0.0}
        note = ((note + "; ") if note else "") + f"already {continuity} within the tolerances: the face is not changed"
    else:
        while True:
            try:
                res = E.match(s, side, b, b_edge, continuity, tol=tol, hold=h or None, max_poles=max_poles, verify=False)
                break
            except RuntimeError as exc:          # the held rows leave fewer poles than the join has conditions
                if spec != "auto" or not any(v != "G0" for v in h.values()):
                    raise ValueError(f"face {i} has too few free poles to match side {side} to {continuity} with "
                                     f"its other sides held ({h or 'none'}): hold less (hold=G0 keeps only the "
                                     f"edges' curves) [{exc}]") from exc
                h = {k: _LEVELS[max(_LEVELS.index(v) - 1, 0)] for k, v in h.items()}
                note = (note + "; " if note else "") + f"holds relaxed to {h}: too few poles to keep them and match"
    return res, {"side": side, "to": {"face": to_face, "edge": None if b_edge is None else _edge_index(m, b_edge)},
                 "continuity": continuity, "hold": h}, note


def _edge_index(m, e):
    for r in m.edges:
        if r[1].IsSame(e):
            return r[0]
    return None


def _match_all(m, grid, continuity, tol, max_poles, c3_widths, max_move, c3_refine=0):
    if not grid or not all(grid) or len({len(r) for r in grid}) != 1:
        raise ValueError("match-all: faces is a rectangular grid of face indices, e.g. [[3, 4], [7, 8]] (rows run "
                         "along u, columns along v)")
    ni, nj = len(grid), len(grid[0])
    flat = [int(x) for r in grid for x in r]
    if len(set(flat)) != len(flat):
        raise ValueError("match-all: a face appears twice in the grid")
    surf = {i: _need_face(m, i) for i in flat}
    for a in range(ni):
        for b in range(nj):
            for da, db, sa, sb in ((1, 0, "u1", "u0"), (0, 1, "v1", "v0")):
                if a + da >= ni or b + db >= nj:
                    continue
                f, g = grid[a][b], grid[a + da][b + db]
                rs = [x for x in m.edges_of(f) if g in x[4]]
                if not rs:
                    raise ValueError(f"match-all: faces {f} and {g} are neighbours in the grid but share no edge")
                got = {(side_of(m.faces[f], x[1]), side_of(m.faces[g], x[1])) for x in rs}
                if got != {(sa, sb)}:
                    raise NotEditable(f"match-all needs face {f}'s {sa} to meet face {g}'s {sb} (parameter "
                                      f"directions agreeing across the grid); in this file the shared edge is "
                                      f"{sorted(got)}: the faces' parametrisations are turned against each other, "
                                      "and match-all does not re-orient them")
    res = E.match_all([[surf[x] for x in r] for r in grid], continuity, tol=tol, max_poles=max_poles,
                      c3_widths=c3_widths, max_move=max_move, c3_refine=c3_refine)
    new = {grid[a][b]: res["surfaces"][a][b] for a in range(ni) for b in range(nj)}
    return res, new, {"faces": flat, "grid": grid, "continuity": continuity}, (
        "match-all moves the poles of the shared corners of the grid, so a grid's outer edges can come off the "
        "faces round it: read gate.touched")
