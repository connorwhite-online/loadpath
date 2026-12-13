"""Fit one rectangular window of visible skin without sealing an assembly.

Assumes a single height field viewed along a coordinate axis. The first
hit wins even when there is another sheet immediately behind it. Check
the STEP on staggered rays, independently of the fit and curvature comb.
Checked on overlapping sheets and the Carrera roof and hood (RESURFACE.md).
"""
import os
import time

import numpy as np


def _grid(a, b):
    return np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1).reshape(-1, 2)


def _visible_mesh(source, scale, frame, x, y):
    """Ray queries need triangles only, with neither materials nor a topology weld."""
    import trimesh

    if isinstance(source, (str, os.PathLike)):
        mesh = trimesh.load(source, force="mesh", process=False, skip_materials=True)
    else:
        mesh = source
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise ValueError("expected a triangle mesh")
    vertices = (np.asarray(mesh.vertices) @ frame.T) * scale
    # Reject a triangle only if all three vertices lie beyond the same
    # side. A triangle can cover the entire window with no vertex inside.
    u, v = vertices[:, :2].T
    code = ((u < x[0]).astype(np.uint8) | ((u > x[-1]).astype(np.uint8) << 1)
            | ((v < y[0]).astype(np.uint8) << 2) | ((v > y[-1]).astype(np.uint8) << 3))
    a, b, c = np.asarray(mesh.faces).T
    faces = mesh.faces[(code[a] & code[b] & code[c]) == 0]
    if not len(faces):
        raise ValueError("window missed the mesh")
    return trimesh.Trimesh(vertices, faces, process=False)


def _heights(mesh, xy):
    origins = np.column_stack((xy, np.full(len(xy), mesh.bounds[1, 2] + mesh.scale)))
    hit, ids, _ = mesh.ray.intersects_location(origins, np.tile([0., 0., -1.], (len(xy), 1)),
                                               multiple_hits=False)
    if len(ids) != len(xy):
        raise ValueError(f"{len(xy) - len(ids)} rays missed the mesh; choose a window inside the panel")
    z = np.empty(len(xy))
    z[ids] = hit[:, 2]
    return z


def panel_step(source, out, *, view, window, tolerance, scale=1., grid=49):
    """View from signed axis, window (lo, hi, lo, hi) on remaining XYZ axes in mm.
    Output stays in the source frame scaled to mm. One open face, no seam grade.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from . import classa, step, turned
    from .panelfit import fit_panel

    start = time.perf_counter()
    if view not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError("view must be a signed axis, e.g. +y")
    if not np.isfinite([scale, tolerance, *window]).all() or min(scale, tolerance) <= 0:
        raise ValueError("finite window and positive scale and tolerance required")
    a, b, c, d = window
    if a >= b or c >= d or grid < 4:
        raise ValueError("expected two increasing intervals and at least four samples per axis")
    # Permute axes so u x v points towards the viewer, even from below.
    depth = "xyz".index(view[1])
    axes = np.delete(np.eye(3), depth, axis=0)
    normal = np.eye(3)[depth] * (1 if view[0] == "+" else -1)
    x, y = np.linspace(a, b, grid), np.linspace(c, d, grid)
    if np.dot(np.cross(*axes), normal) < 0:
        axes, x, y = axes[::-1], y, x
    frame = np.vstack((axes, normal))
    mesh = _visible_mesh(source, scale, frame, x, y)
    transform = np.eye(4)
    transform[:3, :3] = frame
    loaded = time.perf_counter()
    train = _grid(x, y)
    test = _grid((x[:-1] + x[1:])/2, (y[:-1] + y[1:])/2)
    h = _heights(mesh, np.vstack((train, test)))
    sampled = time.perf_counter()
    face, fit = fit_panel(x, y, h[:len(train)].reshape(grid, grid), tolerance)
    tr = gp_Trsf()
    tr.SetValues(*transform.T[:3].ravel())
    world = BRepBuilderAPI_Transform(face, tr, True).Shape()
    fitted = time.perf_counter()
    saved = step.write_step(world, str(out), decimals=None, verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise RuntimeError("panel STEP failed validation on readback")
    back = saved["readBackShape"]
    quality = turned.grade(back, "A")
    counts = quality["counts"]
    if counts["faces"] != 1 or counts["openEdges"] != 4 or counts["singularFaces"]:
        raise RuntimeError("expected one regular four-sided open face after STEP readback")
    surface = classa._face_eval(classa._topology(back)[0][0])
    uv = (test - [x[0], y[0]]) / [np.ptp(x), np.ptp(y)]
    points = surface.derivs(uv)[0, 0] @ frame.T
    error = np.linalg.norm(points - np.column_stack((test, h[len(train):])), axis=1)
    p99 = float(np.percentile(error, 99))
    check = {"samples": len(error), "rms": float(np.sqrt(np.mean(error**2))), "p99": p99,
             "max": float(error.max()), "pass": p99 <= tolerance}
    times = np.diff([start, loaded, sampled, fitted, time.perf_counter()])
    return dict(ok=bool(fit["pass"] and check["pass"] and quality["pass"]), view=view,
                window=list(window), scale=scale, grid=grid, tolerance=tolerance, fit=fit,
                validation=check, quality=quality, seconds=float(times.sum()),
                stages=dict(zip(("load", "sample", "fit", "exportAndCheck"), times.tolist())))
