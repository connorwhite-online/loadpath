"""
Class-A surface quality: loadpath's analytic check against OpenCascade's own
tools, and loadpath's surfacing against what OpenCascade builds for the
same job, all measured by the same check (loadpath.classa).

1. Check speed and agreement, on STEP files: `surfacequality.edge_continuity`
   as it was (one OpenCascade call per sample), the batched check, and
   OpenCascade's LocalAnalysis_SurfaceContinuity at the same samples (the
   tool CAD kernels ship for this). Agreement of G0, G1 and G2.
2. Holes in a known smooth surface (sphere, torus, saddle; 3- and 5-sided),
   filled by loadpath's `surfacing.cap` (G2), OpenCascade's BRepFill_Filling
   (G2 constraints from the surrounding face; the engine under GeomPlate)
   and, as a third route, by interpolating the same surface in two halves
   with GeomAPI_PointsToBSplineSurface. True G1, G2, G3 across the old
   boundary are all zero, so every number is an error. Also the largest
   departure of the fill from the true surface, the curvature error and the
   time.
3. The grade of loadpath's current outputs (STEP files given on the command
   line, or the defaults below).

Run:  python -m loadpath.benchmarks.classa [--out DIR] [--quick] [step ...]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .. import classa as C
from .. import surfacequality as Q
from .. import surfacing as S

DEFAULT_STEPS = [
    "/mnt/project-files/surface/faster/pebble-new.step",
    "/mnt/project-files/surface/inplace/arm-link-inplace.step",
]


def _read(path):
    from ..step import read_step
    return read_step(path)


def _best(fn, repeat=3):
    """Seconds of the fastest of `repeat` calls (the first warms caches), and the last result."""
    best, out = 1e30, None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


# ---- 1. speed and agreement ---------------------------------------------------

def occt_local_analysis(shape, samples=12):
    """OpenCascade's LocalAnalysis_SurfaceContinuity at every sample of every shared edge, as the
    worst per edge: {"edge": (G0 mm, G1 deg, G2 gap)} and the number of samples it failed on."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.LocalAnalysis import LocalAnalysis_SurfaceContinuity as LA
    Sm = C.edge_samples(shape, samples)
    faces, edges = Sm["faces"], Sm["edges"]
    surf = {}
    out, failed = {}, 0
    for r, (idx, e, fa, fb, ids) in enumerate(edges):
        for k in ids:
            if k not in surf:
                surf[k] = BRep_Tool.Surface_s(faces[k])
        g0 = g1 = g2 = 0.0
        for s in range(samples):
            n = r * samples + s
            la = LA(surf[ids[0]], float(Sm["UV"][0][n, 0]), float(Sm["UV"][0][n, 1]),
                    surf[ids[1]], float(Sm["UV"][1][n, 0]), float(Sm["UV"][1][n, 1]), GeomAbs_Shape.GeomAbs_G2,
                    1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 0.01, 1e9)
            if not la.IsDone():
                failed += 1
                continue
            g0 = max(g0, la.C0Value())
            g1 = max(g1, np.degrees(min(la.G1Angle(), np.pi - la.G1Angle())))
            g2 = max(g2, abs(la.G2CurvatureGap()))
        out[idx] = (g0, g1, g2)
    return out, failed


def speed_agreement(path, samples=12):
    shape = _read(path)
    t_slow, slow = _best(lambda: Q.edge_continuity_slow(shape, samples)[0], 1)
    t_fast, fast = _best(lambda: Q.edge_continuity(shape, samples)[0], 3)
    t_occ, (occ, failed) = _best(lambda: occt_local_analysis(shape, samples), 1)
    t_all, rep = _best(lambda: C.check(shape), 2)
    A = {r["edge"]: r for r in fast}
    d = {"G0": 0.0, "G1": 0.0, "G2": 0.0}
    for r in slow:
        for k in d:
            d[k] = max(d[k], abs(A[r["edge"]][k] - r[k]))
    o = {"G0": 0.0, "G1": 0.0, "G2": 0.0}
    rel2 = []
    for idx, (g0, g1, g2) in occ.items():
        a = A[idx]
        o["G0"] = max(o["G0"], abs(a["G0"] - g0))
        o["G1"] = max(o["G1"], abs(a["G1"] - g1))
        if a["G2"] > 1e-6 or g2 > 1e-6:
            rel2.append(abs(a["G2"] - g2) / max(a["G2"], g2))
    ne = len(fast)
    return {"file": os.path.basename(path), "edges": ne, "faces": rep["counts"]["faces"], "samples": samples,
            "secondsSlowPath": t_slow, "secondsBatched": t_fast, "secondsOcctLocalAnalysis": t_occ,
            "secondsFullCheck": t_all, "speedupVsSlowPath": t_slow / t_fast, "speedupVsOcct": t_occ / t_fast,
            "msPerKiloEdgeBatched": 1000 * t_fast / ne * 1000, "maxDiffVsSlowPath": d, "maxDiffVsOcct": o,
            "G2agreementVsOcctMedianRel": float(np.median(rel2)) if rel2 else 0.0, "occtFailedSamples": failed}


# ---- 2. holes in a known surface ---------------------------------------------

def _truth(kind):
    """(face, geom, centre, e1, e2, curvature scale): the face the holes are cut in (a B-spline fit of the
    analytic surface to ~1e-6 mm, as the repo's tests do), the exact Geom surface, a point of it and the
    tangent frame there, 1 / the smallest principal radius."""
    face, geom, c, e1, e2, ks, exact = _exact(kind)
    if exact is None:
        return face, geom, c, e1, e2, ks
    u, v, n = exact
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    ad = BRepAdaptor_Surface(face)
    us = np.linspace(ad.FirstUParameter(), ad.LastUParameter(), 61)
    vs = np.linspace(ad.FirstVParameter(), ad.LastVParameter(), 61)
    P = np.array([[[ad.Value(a, b).X(), ad.Value(a, b).Y(), ad.Value(a, b).Z()] for b in vs] for a in us])
    fit = S.fit_surface(P, (24, 24), fair=1e-9)
    return fit.face(), geom, c, e1, e2, ks


def _exact(kind):
    """The analytic face; the last item is non-None when it must be fitted (not a B-spline already)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_SphericalSurface, Geom_ToroidalSurface
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
    if kind == "sphere":
        R = 50.0
        # the patch's middle (u = v = 0) on top, the way the cap lays itself over a plane z = const
        g = Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0), gp_Dir(0, 0, 1)), R)
        f = BRepBuilderAPI_MakeFace(g, -0.6, 0.6, -0.6, 0.6, 1e-7).Face()
        c = np.array([0, 0, R])
        return f, g, c, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.0 / R, (0, 0, 0)
    if kind == "torus":
        R, r = 40.0, 14.0
        g = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0), gp_Dir(0, 0, 1)), R, r)
        f = BRepBuilderAPI_MakeFace(g, -0.45, 0.45, -0.9, 0.9, 1e-7).Face()
        c = np.array([0, 0, R + r])
        return f, g, c, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.0 / r, (0, 0, 0)
    R = 40.0                                        # saddle z = (x^2 - y^2) / (2 R): a bicubic Bezier, exact
    xs = np.linspace(-30, 30, 4)
    t = np.linspace(0, 1, 4)
    Bm = np.array([[(1 - a) ** 3, 3 * a * (1 - a) ** 2, 3 * a * a * (1 - a), a ** 3] for a in t])
    Z = np.array([[(x * x - y * y) / (2 * R) for y in xs] for x in xs])
    P = np.linalg.solve(Bm, np.linalg.solve(Bm, Z.T).T)
    pts = np.array([[[xs[i], xs[j], P[i, j]] for j in range(4)] for i in range(4)])
    sf = S.Surface(pts)
    return sf.face(), sf.geom, np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.0 / R, None


def _loop(c, e1, e2, n, r0=9.0, lobe=0.18, m=120):
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    r = r0 * (1 + lobe * np.cos(n * th))
    return c + np.outer(r * np.cos(th), e1) + np.outer(r * np.sin(th), e2)


def _hk(D):
    Su, Sv = D[(1, 0)], D[(0, 1)]
    n = C._unit(np.cross(Su, Sv))
    E, F, G = C._dot(Su, Su), C._dot(Su, Sv), C._dot(Sv, Sv)
    L, M, N = C._dot(D[(2, 0)], n), C._dot(D[(1, 1)], n), C._dot(D[(0, 2)], n)
    det = E * G - F * F
    return (E * N - 2 * F * M + G * L) / (2 * det), (L * N - M * M) / det


def _interior(fill, truth_geom, truth_face):
    """Largest distance of the fill from the true surface and the largest error in mean and Gauss
    curvature, over the fill's mesh vertices (relative to the true surface's curvature scale)."""
    from OCP.BRep import BRep_Tool
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt
    m = S.mesh(fill, 0.05, 0.2)
    V = np.asarray(m.vertices)
    sel = np.linspace(0, len(V) - 1, min(len(V), 300)).astype(int)
    fe, te = C._face_eval(fill), C._face_eval(truth_face)
    fs = BRep_Tool.Surface_s(fill)
    dev, dH, dK = [], [], []
    for p in V[sel]:
        a = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), truth_geom)
        b = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), fs)
        if a.NbPoints() == 0 or b.NbPoints() == 0:
            continue
        dev.append(a.LowerDistance())
        Hf, Kf = _hk(fe.derivs(np.array([b.LowerDistanceParameters()])))
        Ht, Kt = _hk(te.derivs(np.array([a.LowerDistanceParameters()])))
        dH.append(min(abs(Hf[0] - Ht[0]), abs(Hf[0] + Ht[0])))      # either normal direction
        dK.append(abs(Kf[0] - Kt[0]))
    return float(np.max(dev)), float(np.max(dH)), float(np.max(dK))


def _join_numbers(outer, fill, size):
    rows, _ = C.edge_metrics(S.sew([outer, fill], tol=1e-3), 12, size=size)
    # the edges between the two faces: those that join the new face to the old one
    cross = rows                  # sewn, the only edge two faces share is the old boundary
    assert cross, "the fill did not sew to the face"
    return {"G0": max(r["G0"] for r in cross), "G1": max(r["G1"] for r in cross), "G2": max(r["G2"] for r in cross),
            "G3": max(r["G3"] for r in cross), "stripeKink": max(r["stripeKink"] for r in cross),
            "edges": len(cross)}


def hole_fill(kind, sides, quick=False):
    from OCP.BRepFill import BRepFill_Filling
    from OCP.GeomAbs import GeomAbs_Shape
    face, geom, c, e1, e2, kscale = _truth(kind)
    truth_face = _exact(kind)[0]
    size = 110.0
    outer = S.cut(face, _loop(c, e1, e2, sides), keep="outside")
    holes = S.hole_edges(outer)
    edges = holes[0]
    out = {"surface": kind, "sides": sides, "faceFitDeviation": _interior(face, geom, truth_face)[0]}
    # loadpath
    t = time.perf_counter()
    fc, err = S.cap([(e, outer, "G2") for e in edges], poles=(16, 16))
    out["loadpath cap G2"] = {"seconds": time.perf_counter() - t, **_join_numbers(outer, fc, size),
                              **dict(zip(("deviation", "dH", "dK"), _interior(fc, geom, truth_face)))}
    # OpenCascade BRepFill_Filling, constraints taken from the surrounding face. The enum GeomAbs_G2 is
    # refused by this build ("The continuity is not G0 G1 or G2"); GeomAbs_C1 (value 2) is what reaches order 2
    # (it reports a G2 error), so that is run as the kernel's G2.
    for label, order in (("OCCT BRepFill_Filling G1", GeomAbs_Shape.GeomAbs_G1),
                         ("OCCT BRepFill_Filling G2 (order 2)", GeomAbs_Shape.GeomAbs_C1)):
        t = time.perf_counter()
        try:
            bf = BRepFill_Filling(3, 30, 3, False, 1e-5, 1e-4, 1e-2, 1e-1, 8, 9)
            for e in edges:
                bf.Add(e, outer, order, True)             # edge, support face, order, bound
            bf.Build()
            ff = bf.Face()
            sec = time.perf_counter() - t
            out[label] = {"seconds": sec, **_join_numbers(outer, ff, size),
                          **dict(zip(("deviation", "dH", "dK"), _interior(ff, geom, truth_face)))}
        except Exception as exc:                                 # a kernel failure is a result
            out[label] = {"error": f"{type(exc).__name__}: {exc}"}
    for v in out.values():
        if isinstance(v, dict) and "dH" in v:
            v["curvatureError"] = v.pop("dH") / kscale
            v["gaussError"] = v.pop("dK") / kscale ** 2
    return out


def two_halves(kind):
    """The same patch interpolated in two halves sharing one row of points by
    GeomAPI_PointsToBSplineSurface (a designer's 'surface through points', done in two pieces)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.OCP.collections import Array2_gp_Pnt
    from OCP.gp import gp_Pnt
    face, geom, c, e1, e2, kscale = _truth(kind)
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    n = 13
    g = np.linspace(-14, 14, n)
    P = np.zeros((n, n, 3))
    for i, x in enumerate(g):
        for j, y in enumerate(g):
            q = c + x * e1 + y * e2
            pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, q)), geom)
            p = pr.NearestPoint()
            P[i, j] = (p.X(), p.Y(), p.Z())
    t = time.perf_counter()
    faces = []
    for lo, hi in ((0, n // 2 + 1), (n // 2, n)):
        a = Array2_gp_Pnt(1, hi - lo, 1, n)
        for i in range(hi - lo):
            for j in range(n):
                a.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[lo + i, j])))
        s = GeomAPI_PointsToBSplineSurface(a, 3, 8)
        faces.append(BRepBuilderAPI_MakeFace(s.Surface(), 1e-7).Face())
    sec = time.perf_counter() - t
    rows, _ = C.edge_metrics(S.sew(faces, tol=1e-3), 12, size=110.0)
    seam = rows
    return {"surface": kind, "seconds": sec, "G0": max(r["G0"] for r in seam), "G1": max(r["G1"] for r in seam),
            "G2": max(r["G2"] for r in seam), "G3": max(r["G3"] for r in seam),
            "stripeKink": max(r["stripeKink"] for r in seam)}


# ---- 3. current outputs -------------------------------------------------------

def grade(path):
    rep = C.check_file(path)
    w = rep["worst"]
    return {"file": os.path.basename(path), "class": rep["class"], "pass": rep["pass"], "counts": rep["counts"],
            "worst": {k: v.get("value") for k, v in w.items()}, "seconds": rep["seconds"]}


# ---- run ----------------------------------------------------------------------

def _table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        body += "| " + " | ".join(r.get(c, "") if isinstance(r.get(c, ""), str) else f"{r.get(c):.3g}" for c in cols) + " |\n"
    return head + body


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("steps", nargs="*")
    ap.add_argument("--out", default=".")
    ap.add_argument("--quick", action="store_true", help="skip the slow OpenCascade loop on big files")
    a = ap.parse_args(argv)
    steps = a.steps or [p for p in DEFAULT_STEPS if os.path.exists(p)]
    os.makedirs(a.out, exist_ok=True)
    res = {"speed": [speed_agreement(p) for p in steps], "fill": [], "halves": [], "grades": [grade(p) for p in steps]}
    for kind in ("sphere", "torus", "saddle"):
        for sides in (3, 5):
            res["fill"].append(hole_fill(kind, sides))
        res["halves"].append(two_halves(kind))
    with open(os.path.join(a.out, "classa-benchmark.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
