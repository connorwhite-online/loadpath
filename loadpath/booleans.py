"""
Safe booleans for B-rep shapes: `fuse`, `cut`, `common`.

Raw OpenCascade booleans fail quietly in two ways an agent cannot see until a
later step breaks: a repair pass (ShapeFix) edits the shapes it is given, and
near-coincident faces give a "valid" solid that every later boolean then
refuses (one bake-off SUV came out as 19 solids because a union failed).
These wrappers never touch the inputs (every boolean runs on copies), check
what came out, and return the result with a short report instead of raising:

    body, rep = fuse(body, lamp)                 # one tool
    body, rep = fuse(body, [flare, bumper, lamp])  # several, one at a time
    body, rep = cut(body, window_tool)
    if not rep["ok"]: print(rep["failed"])

A result is accepted only if it is valid, has the expected number of solids
(`expect_solids`, default 1; None skips), has a volume that fits the operation
(fuse between the larger input and the sum, cut at most `a`, common at most
the smaller), does not claim that two shapes which overlap never met (OpenCascade
returned a jug uncut, and valid, when the tool ended flush with its rim; points inside
both decide), and a later boolean still works on it (a probe slice through
the middle: the two halves' volumes must add to the whole). Strategies are
tried in order until one is accepted: plain, fuzzy values 1e-6..1e-3 of the
part size, then ShapeFix on copies of the inputs. When none is, the shape
returned is the unchanged `a` (never a half-broken result) and
`report["ok"]` is False with every attempt listed. With a list of tools a
failing one is skipped and named in `report["skipped"]`; the rest still apply.

`keep_largest=True` keeps the biggest piece when a cut splits a sliver off;
`scale` (non-uniform too) and `inset` are checked the same way and fail cleanly.

`fast=True` is for big skins (a 22 x 56-pole skin took minutes): two strategies (plain, then
fuzzy 1e-5), a coarse tessellation for the volume bands (5e-4 of the size) and no
probe slice, so the later-boolean check is skipped. `budget=` seconds stops trying
further strategies or tools once spent (one OpenCascade call itself cannot be
interrupted) and says so in the report.

Assumption: volumes come from the mesh (`volume`), since GProp volumes are
unreliable on trimmed B-spline solids; the sanity band is 0.5 % of the larger
input's volume. Checked on boxes with coincident and near-coincident faces,
disjoint inputs, and inputs left bit-identical (tests/test_booleans.py).
"""
from __future__ import annotations

import numpy as np

_FUZZ = (1e-6, 1e-5, 1e-4, 1e-3)      # fractions of the part's size
_BAND = 5e-3                          # volume sanity, fraction of the larger input


def _shape(x):
    """A TopoDS_Shape from a shape, a surfacing.Surface or a build123d shape."""
    if hasattr(x, "face") and callable(x.face):
        return x.face()
    if hasattr(x, "wrapped"):
        return x.wrapped
    return x


def _copy(s):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    return BRepBuilderAPI_Copy(s, True, False).Shape()


def solids(shape):
    """The solids in a shape."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    ex, out = TopExp_Explorer(shape, TopAbs_SOLID), []
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def is_valid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    return (not shape.IsNull()) and BRepCheck_Analyzer(shape).IsValid()


def volume(shape, tolerance=0.02):
    """Volume in mm^3 from the tessellation (signed divergence sum), the
    value to trust on B-spline solids."""
    from .surfacing import mesh
    m = mesh(shape, tolerance)
    if len(m.faces) == 0:
        return 0.0
    V = np.asarray(m.vertices, float)
    F = np.asarray(m.faces)
    return float(np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) / 6.0)


def box(shape, tolerance=False):
    """The exact bounding box (lo, hi), mm (`tolerance`: grown by the faces' own tolerances). The box
    OpenCascade's AddOptimal gives, asked only of faces that can set it: that search runs over every
    spline face (14.4 s on a 310-face organic skin, 2026-12-22, for the same box in 2.7 s here), but no face passes the
    box round its poles, so one whose poles stay inside the box found so far has nothing to add."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    def read(b):
        if b.IsVoid():
            return None
        p, q = b.CornerMin(), b.CornerMax()
        return np.array([-p.X(), -p.Y(), -p.Z(), q.X(), q.Y(), q.Z()])

    faces, reach = [], []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        b = Bnd_Box()
        BRepBndLib.Add_s(ex.Current(), b, False)
        r = read(b)
        if r is not None:
            faces.append(ex.Current())
            reach.append(r)
        ex.Next()
    if not faces:                             # wires, edges, points
        b = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, b, tolerance, tolerance)
        best = read(b)
        return (np.zeros(3), np.zeros(3)) if best is None else (-best[:3], best[3:])
    reach, best, left = np.array(reach), np.full(6, -np.inf), np.ones(len(faces), bool)
    for side in range(6):
        for k in np.argsort(-reach[:, side]):
            if reach[k, side] <= best[side]:
                break
            if left[k]:
                b = Bnd_Box()
                BRepBndLib.AddOptimal_s(faces[k], b, tolerance, tolerance)
                r = read(b)
                left[k] = False
                if r is not None:
                    best = np.maximum(best, r)
    return -best[:3], best[3:]


def size(shape):
    """Diagonal of the exact bounding box, mm."""
    lo, hi = box(shape, True)
    return float(np.linalg.norm(hi - lo))


def _heal(s):
    from OCP.ShapeFix import ShapeFix_Shape
    fx = ShapeFix_Shape(s)
    fx.Perform()
    return fx.Shape()


def _run(op, a, b, fuzzy):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.OCP.collections import List_TopoDS_Shape
    algo = {"fuse": BRepAlgoAPI_Fuse, "cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common}[op]()
    A, B = List_TopoDS_Shape(), List_TopoDS_Shape()
    A.Append(a)
    for t in b if isinstance(b, (list, tuple)) else [b]:
        B.Append(t)
    algo.SetArguments(A)
    algo.SetTools(B)
    algo.SetRunParallel(True)
    if fuzzy:
        algo.SetFuzzyValue(float(fuzzy))
    algo.Build()
    if not algo.IsDone():
        return None
    return algo.Shape()


def _probe(shape, vol):
    """A later boolean still works: slice through the middle, the halves add up."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    lo, hi = box(shape, True)
    ax = int(np.argmax(hi - lo))
    mid = 0.5 * (lo[ax] + hi[ax]) + 0.0137 * (hi[ax] - lo[ax])       # off any symmetry plane
    pad = 0.1 * float(np.max(hi - lo)) + 1.0
    p0, p1 = lo - pad, hi + pad
    p0[ax] = mid
    slab = BRepPrimAPI_MakeBox(gp_Pnt(*p0), gp_Pnt(*p1)).Shape()
    try:
        part_in = _run("common", _copy(shape), slab, 0)
        part_out = _run("cut", _copy(shape), slab, 0)
        if part_in is None or part_out is None:
            return False
        if not (is_valid(part_in) and is_valid(part_out)):
            return False
        return abs(volume(part_in) + volume(part_out) - vol) <= _BAND * max(vol, 1e-9)
    except Exception:
        return False


def _shared(a, b, n=6):
    """Volume two solids share, from points on an n x n x n grid over the overlap of their boxes: coarse, and never near nothing for a real overlap."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    (la, ha), (lb, hb) = box(a), box(b)
    lo, hi = np.maximum(la, lb), np.minimum(ha, hb)
    if (hi <= lo).any():
        return 0.0
    at = (np.arange(n) + 0.5) / n
    P = lo + np.stack(np.meshgrid(at, at, at, indexing="ij"), -1).reshape(-1, 3) * (hi - lo)
    for s in (a, b):
        cl, inside = BRepClass3d_SolidClassifier(_shape(s)), []
        for q in P:
            cl.Perform(gp_Pnt(*map(float, q)), 1e-7)
            inside.append(cl.State() == TopAbs_IN)
        P = P[np.array(inside, bool)]
        if not len(P):
            return 0.0
    return float(len(P) / n ** 3 * np.prod(hi - lo))


def _accept(op, res, va, vb, expect_solids, fast=False, vtol=0.02, shared=None):
    """(ok, why, volume) for a boolean's result."""
    if res is None or res.IsNull():
        return False, "no result", 0.0
    if not is_valid(res):
        return False, "invalid", 0.0
    n = len(solids(res))
    if expect_solids is not None and n != expect_solids:
        return False, f"{n} solids, expected {expect_solids}", 0.0
    v = volume(res, vtol)
    tol = _BAND * max(abs(va), abs(vb), 1e-9)
    lo, hi = {"fuse": (max(va, vb), va + vb),
              "cut": (max(va - vb, 0.0), va),
              "common": (0.0, min(va, vb))}[op]
    if not (lo - tol <= v <= hi + tol):
        return False, f"volume {v:.4g} outside [{lo:.4g}, {hi:.4g}]", v
    apart = {"fuse": va + vb - v, "cut": va - v, "common": v}[op]     # what the result says the two share
    if shared is not None and apart <= tol and shared() > 2 * tol:
        return False, "it says the two shapes never meet, and they overlap", v
    if v > 0 and n and not fast and not _probe(res, v):
        return False, "a later boolean fails on it", v
    return True, "ok", v


def _largest(res):
    """(the largest solid of `res`, [volumes of the others])."""
    sol = solids(res)
    vols = [abs(volume(x)) for x in sol]
    k = int(np.argmax(vols))
    return sol[k], sorted((v for i, v in enumerate(vols) if i != k), reverse=True)


def _one(op, a, b, expect_solids, keep_largest=False, fast=False, deadline=None):
    """One boolean, strategies in order. (shape or None, report)."""
    import time
    sz = max(size(a), size(b), 1e-9)
    vtol = 5e-4 * sz if fast else 0.02                         # fast: a coarse tessellation for the volume checks
    va, vb = volume(a, vtol), volume(b, vtol)
    plan = [("plain", 0.0, False)] + [(f"fuzzy {f:g}", f * sz, False) for f in _FUZZ] \
        + [("healed inputs", 0.0, True), ("healed inputs, fuzzy 1e-5", 1e-5 * sz, True)]
    if fast:
        plan = [("plain", 0.0, False), ("fuzzy 1e-05", 1e-5 * sz, False)]
    tries, known = [], []

    def shared():
        if not known:
            known.append(_shared(a, b))
        return known[0]

    for name, fz, heal in plan:
        if deadline is not None and time.time() > deadline:
            tries.append({"strategy": name, "ok": False, "why": "time budget used up"})
            break
        ca, cb = _copy(a), _copy(b)           # the boolean (and ShapeFix) only ever see copies
        try:
            if heal:
                ca, cb = _heal(ca), _heal(cb)
            res = _run(op, ca, cb, fz)
            dropped = []
            if keep_largest and res is not None and not res.IsNull() and len(solids(res)) > 1:
                res, dropped = _largest(res)                  # a sliver the cut split off is dropped, not fatal
            ok, why, v = _accept(op, res, va, vb, expect_solids, fast, vtol, shared)
        except Exception as e:                # OpenCascade raises on some bad input
            res, ok, why, v = None, False, f"{type(e).__name__}: {e}", 0.0
        tries.append({"strategy": name, "ok": ok, "why": why})
        if ok:
            return res, {"ok": True, "strategy": name, "solids": len(solids(res)),
                         "volume": v, "attempts": tries, "dropped": dropped}
    return None, {"ok": False, "failed": tries[-1]["why"] if tries else "no strategy",
                  "attempts": tries}


def _apply(op, a, tools, expect_solids, keep_largest=False, fast=False, budget=None):
    a = _shape(a)
    if not isinstance(tools, (list, tuple)):
        tools = [tools]
    import time
    deadline = None if budget is None else time.time() + float(budget)
    cur, steps, skipped = a, [], []
    for i, t in enumerate(tools):
        if deadline is not None and time.time() > deadline:
            steps.append({"ok": False, "failed": "time budget used up", "tool": i})
            skipped.append(len(steps) - 1)
            continue
        res, rep = _one(op, cur, _shape(t), expect_solids, keep_largest, fast, deadline)
        rep["tool"] = i
        steps.append(rep)
        if rep["ok"]:
            cur = res
        else:
            skipped.append(i)
    report = {"ok": not skipped, "operation": op, "tools": len(tools), "skipped": skipped,
              "solids": len(solids(cur)), "steps": steps}
    if skipped:
        report["failed"] = "; ".join(f"tool {i}: {steps[i]['failed']}" for i in skipped)
    return cur, report


def fuse(a, b, expect_solids=1, keep_largest=False, fast=False, budget=None):
    """Union of `a` with `b` (one shape or a list). Returns (shape, report)."""
    return _apply("fuse", a, b, expect_solids, keep_largest, fast, budget)


def cut(a, b, expect_solids=1, keep_largest=False, fast=False, budget=None):
    """`a` minus `b` (one shape or a list). Returns (shape, report).
    `keep_largest=True` keeps the biggest piece when the cut splits one off
    (the dropped volumes are in each step's `dropped`) instead of skipping the
    step for "2 solids"; it works the same on fuse and common."""
    return _apply("cut", a, b, expect_solids, keep_largest, fast, budget)


def sure(made):
    """The shape of a `(shape, report)`, for a caller that cannot go on without the step: raises where it was skipped."""
    shape, report = made
    if not report["ok"]:
        raise RuntimeError(f"{report['operation']} failed: {report['failed']}")
    return shape


def cut_together(a, tools, expect_solids=1):
    """`a` minus every tool in one operation, checked once (`fast` checks); one tool at a time (`cut`)
    where that fails, so a bad tool costs only itself. Returns (shape, report); the report's `skipped`
    names the tools left out. Tools may overlap one another."""
    a, tools = _shape(a), [_shape(t) for t in tools]
    if len(tools) > 1:
        vtol = 5e-4 * size(a)
        try:
            res = _run("cut", _copy(a), [_copy(t) for t in tools], 0.0)
            ok, why, v = _accept("cut", res, volume(a, vtol), sum(volume(t, vtol) for t in tools), expect_solids, True, vtol)
        except Exception as e:                # OpenCascade raises on some bad input
            ok, why = False, f"{type(e).__name__}: {e}"
        if ok:
            return res, {"ok": True, "operation": "cut", "tools": len(tools), "skipped": [], "solids": len(solids(res)),
                         "steps": [{"ok": True, "strategy": "together", "volume": v}]}
    return cut(a, tools, expect_solids, fast=True)


def common(a, b, expect_solids=1, keep_largest=False, fast=False, budget=None):
    """Intersection of `a` with `b` (one shape or a list). Returns (shape, report)."""
    return _apply("common", a, b, expect_solids, keep_largest, fast, budget)


def _checked(res, expect_volume, tol, expect_solids=1):
    if res is None or res.IsNull():
        return False, "no result"
    if not is_valid(res):
        return False, "invalid"
    n = len(solids(res))
    if expect_solids is not None and n != expect_solids:
        return False, f"{n} solids, expected {expect_solids}"
    v = volume(res)
    if expect_volume is not None and abs(v - expect_volume) > tol * max(abs(expect_volume), 1e-9):
        return False, f"volume {v:.4g}, expected about {expect_volume:.4g}"
    if v > 0 and not _probe(res, v):
        return False, "a later boolean fails on it"
    return True, "ok"


def scale(shape, factors, about=None):
    """The shape scaled by `factors` (one number, or x, y, z) about `about`
    (default its centre of bounds). Non-uniform scaling turns analytic faces
    into B-splines, which can come out invalid: the result is checked (valid,
    solid count, volume = volume x product of the factors within 1 %, a later
    boolean works) and the unchanged shape returned with ok False otherwise."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
    from OCP.gp import gp_GTrsf, gp_Mat, gp_Pnt, gp_Trsf, gp_XYZ
    s = _shape(shape)
    f = np.broadcast_to(np.asarray(factors, float), (3,)).copy()
    if np.any(f <= 0):
        return s, {"ok": False, "failed": "scale factors must be positive"}
    if about is None:
        from .brepcheck import bbox
        lo, hi = bbox(s)
        about = (lo + hi) / 2
    c = np.asarray(about, float)
    try:
        if np.allclose(f, f[0]):
            t = gp_Trsf()
            t.SetScale(gp_Pnt(*map(float, c)), float(f[0]))
            res = BRepBuilderAPI_Transform(_copy(s), t, True).Shape()
        else:
            g = gp_GTrsf()
            g.SetVectorialPart(gp_Mat(f[0], 0, 0, 0, f[1], 0, 0, 0, f[2]))
            g.SetTranslationPart(gp_XYZ(*map(float, c * (1 - f))))
            res = BRepBuilderAPI_GTransform(_copy(s), g, True).Shape()
        v0 = volume(s)
        ok, why = _checked(res, v0 * float(np.prod(f)), 1e-2, expect_solids=len(solids(s)) or None)
    except Exception as e:
        return s, {"ok": False, "failed": f"{type(e).__name__}: {e}"}
    if not ok:
        return s, {"ok": False, "failed": why}
    return res, {"ok": True, "operation": "scale", "factors": f.tolist(), "volume": volume(res)}


def inset(shape, distance):
    """The solid shrunk inward by `distance` mm (a constant-thickness offset of
    its skin), checked like `scale`. Fails cleanly (unchanged shape, ok False)
    where the offset would collapse a feature thinner than 2 x distance."""
    from OCP.BRepOffset import BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.GeomAbs import GeomAbs_Intersection
    s = _shape(shape)
    if distance <= 0:
        return s, {"ok": False, "failed": "distance must be positive"}
    try:
        mk = BRepOffsetAPI_MakeOffsetShape()
        mk.PerformByJoin(_copy(s), -float(distance), 1e-4, BRepOffset_Skin, False, False, GeomAbs_Intersection)
        if not mk.IsDone():
            return s, {"ok": False, "failed": "the offset did not finish (a feature thinner than twice the distance?)"}
        res = mk.Shape()
        v0 = volume(s)
        ok, why = _checked(res, None, 0, expect_solids=len(solids(s)) or None)
        v = volume(res) if ok else 0.0
        if ok and not (0 < v < v0):
            ok, why = False, f"volume {v:.4g} is not below the original {v0:.4g}"
    except Exception as e:
        return s, {"ok": False, "failed": f"{type(e).__name__}: {e}"}
    if not ok:
        return s, {"ok": False, "failed": why}
    return res, {"ok": True, "operation": "inset", "distance": float(distance), "volume": v, "removed": v0 - v}
