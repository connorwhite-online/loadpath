"""Bound mesh-to-STEP distance throughout the four Porsche panel windows.

python bench/porsche_network_bound.py porsche.glb results/ --suffix=-bounded

Requires the surface and render extras and DracoPy. Read four named STEP
networks of untrimmed polynomial patches. Exit 0 only when every clipped
source triangle is within the limit. This floating-point upper bound uses
corresponding points. An inconclusive result need not imply a violation
at the nearest point. The reverse distance and Class A grade are separate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
import shapely
import trimesh

from loadpath import classa, step, surfacing
from loadpath.benchmarks.porsche import _WINDOWS

SHA256 = "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa"


def window(scene, node, width, front, rear):
    """Check the union before clipping. Summed area can hide a hole under overlap."""
    transform, key = scene.graph[node]

    def world(points):
        return trimesh.transform_points(points, transform)[:, [0, 2, 1]] * [1000, -1000, 1000]

    mesh = scene.geometry[key]
    lo, hi = world([[-width, front, 0], [width, rear, 0]])[:, :2]
    t = world(mesh.vertices)[mesh.faces]
    if not np.isfinite(t).all() or not np.isfinite([lo, hi]).all() or not np.all(hi > lo):
        raise ValueError(f"{node} has invalid coordinates")
    xy = t[:, :, :2]
    t = t[((xy.max(1) >= lo) & (xy.min(1) <= hi)).all(1)]
    if not len(t) or not shapely.union_all(shapely.polygons(t[:, :, :2])).covers(shapely.box(*lo, *hi)):
        raise ValueError(f"{node} does not cover the window")
    return t, lo, hi


def clip(triangles, lo, hi):
    """Clip in XY, linearly interpolating source Z at each crossing."""
    out = []
    for triangle in triangles:
        polygon = list(triangle)
        for axis, bound, sign in ((0, lo[0], 1), (1, lo[1], 1), (0, hi[0], -1), (1, hi[1], -1)):
            inside = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                u, v = sign * (a[axis] - bound), sign * (b[axis] - bound)
                if u >= 0:
                    inside.append(a)
                if (u < 0 < v) or (v < 0 < u):
                    inside.append(a + (b - a) * (u / (u - v)))
            polygon = inside
        for j in range(1, len(polygon) - 1):
            out.append([polygon[0], polygon[j], polygon[j+1]])
    if not out:
        raise ValueError("empty patch window")
    return np.asarray(out)


def hessian_bound(s, extent):
    """Bound any unit directional second derivative in projected millimetres.

    Each partial derivative is a convex combination of its derivative poles.
    Applying their norm bounds to the absolute direction components gives
    a symmetric quadratic form whose largest eigenvalue bounds the norm.
    """
    if s.weights is not None or s.uperiodic or s.vperiodic or min(s.udeg, s.vdeg) < 2:
        raise ValueError("expected a nonperiodic polynomial spline of degree at least two")
    u = BSpline(s.uknots, s.poles, s.udeg)
    v = BSpline(s.vknots, s.poles.transpose(1, 0, 2), s.vdeg)
    du = BSpline(s.vknots, u.derivative().c.transpose(1, 0, 2), s.vdeg)
    xx = np.linalg.norm(u.derivative(2).c, axis=-1).max() / extent[0]**2
    yy = np.linalg.norm(v.derivative(2).c, axis=-1).max() / extent[1]**2
    xy = np.linalg.norm(du.derivative().c, axis=-1).max() / np.prod(extent)
    return np.linalg.eigvalsh([[xx, xy], [xy, yy]])[-1]


def certify(s, triangles, lo, hi, limit, max_evaluations):
    """Map projected XY linearly into UV. Bound the full 3D residual.

    The source is affine on each triangle. For barycentric coordinates b,
    Taylor's theorem bounds the norm of the interpolation error by
    K/2 sum b_i ||p-p_i||² = K/2 sum_{i<j} b_i b_j ||p_i-p_j||²
    in projected coordinates. The pair weights sum to at most 1/3,
    hence K h²/6 for longest projected edge h. Refine only uncertain cells.
    """
    if not np.isfinite(triangles).all() or not np.isfinite([lo, hi]).all() or not np.all(hi > lo):
        raise ValueError("invalid triangle coordinates or window")
    k = hessian_bound(s, hi - lo)
    bu = BSpline(s.uknots, np.eye(len(s.poles)), s.udeg)
    bv = BSpline(s.vknots, np.eye(s.poles.shape[1]), s.vdeg)
    t = clip(triangles, lo, hi)
    report = dict(triangleCount=len(t), hessianBoundPerMm=k, bounded=False)
    upper = worst = 0.
    count = depth = 0
    while True:
        p = t.reshape(-1, 3)
        if count + len(p) > max_evaluations:
            return dict(report, reason="evaluation budget exhausted")
        uv = np.clip((p[:, :2] - lo) / (hi - lo), 0, 1)
        q = np.einsum("pi,ijk,pj->pk", bu(uv[:, 0]), s.poles, bv(uv[:, 1]), optimize=True)
        err = np.linalg.norm(q - p, axis=1).reshape(-1, 3).max(1)
        edges = np.diff(t[:, [0, 1, 2, 0], :2], axis=1)
        bound = err + k * np.max(np.sum(edges**2, axis=2), axis=1) / 6
        if not np.isfinite(bound).all():
            raise ValueError("nonfinite triangle bound")
        count += len(p)
        worst = max(worst, err.max())
        report.update(sampledMaxMm=worst, evaluations=count, depth=depth)
        if worst > limit:
            return dict(report, reason="corresponding point exceeds limit")
        done = bound <= limit
        upper = max(upper, bound[done].max(initial=0.))
        if done.all():
            return dict(report, bounded=True, upperMm=upper)
        a, b, c = t[~done].transpose(1, 0, 2)
        d, e, f = (a + b) / 2, (b + c) / 2, (c + a) / 2
        t = np.concatenate([np.stack(vertices, axis=1) for vertices in
                            ((a, d, f), (d, b, e), (f, e, c), (d, e, f))])
        depth += 1


def panel(path, triangles, lo, hi, limit, max_evaluations):
    from OCP.BRep import BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer

    shape = step.read_step(str(path))
    faces, joins, rim = classa._topology(shape)
    if (len(faces), len(joins), rim) != (4, 4, 8) or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError(f"{path} needs a valid 2 by 2 network")
    results = {}
    half = (hi - lo) / 2
    for face in faces:
        geom = BRep_Tool.Surface_s(face)
        if not classa._uv_rectangle(face, *geom.Bounds()):
            raise ValueError(f"{path} needs complete rectangular faces without holes")
        s = surfacing.Surface.from_geom(geom)
        ij = np.rint((s.poles[0, 0, :2] - lo) / half).astype(int)
        key = f"{ij[0]},{ij[1]}"
        if (ij < 0).any() or (ij > 1).any() or key in results:
            raise ValueError(f"{path} has missing or repeated quadrants")
        results[key] = certify(s, triangles, lo + ij*half, lo + (ij+1)*half, limit, max_evaluations)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--suffix", default="-bounded")
    parser.add_argument("--limit", type=float, default=.5, help="maximum distance in mm")
    parser.add_argument("--max-evaluations", type=int, default=1_000_000, help="vertex evaluations per patch")
    args = parser.parse_args()
    if not np.isfinite(args.limit) or args.limit <= 0 or args.max_evaluations <= 0:
        parser.error("expected a positive finite limit and positive evaluation budget")
    paths = {name: args.directory / f"{name}{args.suffix}.step" for name, *_ in _WINDOWS}
    for path in [args.glb, *paths.values()]:
        if not path.is_file():
            parser.error(f"missing file {path}")
    if hashlib.sha256(args.glb.read_bytes()).hexdigest() != SHA256:
        parser.error("expected the pinned PlayCanvas Carrera GLB")
    scene = trimesh.load_scene(args.glb, process=False, skip_materials=True)
    results = {}
    for name, *spec in _WINDOWS:
        try:
            results[name] = panel(paths[name], *window(scene, *spec), args.limit, args.max_evaluations)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            parser.error(f"{name} could not be bounded ({exc})")
    ok = all(p["bounded"] for patches in results.values() for p in patches.values())
    print(json.dumps(dict(sha256=SHA256, limitMm=args.limit, bounded=ok, panels=results),
                     indent=2, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
