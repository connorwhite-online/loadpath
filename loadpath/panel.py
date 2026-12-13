"""Fit one rectangular window of visible skin without sealing an assembly.

Assumes a single height field viewed along a coordinate axis. The first
hit wins even when there is another sheet immediately behind it. Check
the STEP on staggered rays, independently of the fit and curvature comb.
Optional joins are knots of one C3 fit. Check the uncut comb as well so
a ripple cannot disappear by straddling a seam. Checked on overlapping
sheets, narrow trim and the Carrera roof and hood (RESURFACE.md).
"""
import os
import time

import numpy as np


def _grid(a, b):
    return np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1).reshape(-1, 2)


def load_panel_mesh(source):
    """Decode a file or place a scene's instances once for repeated panel_step calls.

    Keep the original axes and units. Ray queries need neither materials nor
    a topology weld. A supplied Trimesh is returned unchanged.
    """
    import trimesh
    from .exterior import _scene_mesh

    if isinstance(source, (str, os.PathLike)):
        source = trimesh.load_scene(source, process=False, skip_materials=True)
    if isinstance(source, trimesh.Scene):
        source = _scene_mesh(source)
    if not isinstance(source, trimesh.Trimesh) or source.is_empty:
        raise ValueError("expected a triangle mesh")
    return source


def _visible_mesh(source, scale, frame, x, y):
    import trimesh

    mesh = load_panel_mesh(source)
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


def _layout(view, window, seams):
    """Order the two visible axes so u cross v faces the viewer."""
    if view not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError("view must be a signed axis, e.g. +y")
    depth = "xyz".index(view[1])
    indices = [i for i in range(3) if i != depth]
    normal = np.eye(3)[depth] * (1 if view[0] == "+" else -1)
    axes = np.eye(3)[indices]
    limits = np.array(window, float).reshape(2, 2)
    cuts = [[], []]
    for axis, value in seams:
        if axis not in ("x", "y", "z") or axis == view[1]:
            raise ValueError("a seam needs a visible axis, e.g. --seam x 0 for view +y")
        i = indices.index("xyz".index(axis))
        value = float(value)
        if not limits[i, 0] < value < limits[i, 1] or value in cuts[i]:
            raise ValueError("seams must be distinct and strictly inside the window")
        cuts[i].append(value)
    lines = [np.array([lo, *sorted(c), hi]) for (lo, hi), c in zip(limits, cuts)]
    if np.dot(np.cross(*axes), normal) < 0:
        axes, lines = axes[::-1], lines[::-1]
    return np.vstack((axes, normal)), lines


def _split(face, lines):
    """Extract the fitted spans at their actual knots, preserving the jets."""
    from OCP.BRep import BRep_Tool
    from . import surfacing as sf

    geom = BRep_Tool.Surface_s(face)
    u, v = [(a - a[0]) / np.ptp(a) for a in lines]
    pieces = []
    for u0, u1 in zip(u, u[1:]):
        for v0, v1 in zip(v, v[1:]):
            patch = geom.Copy()
            patch.Segment(u0, u1, v0, v1)
            pieces.append(sf.face(patch))
    return sf.sew(pieces)


def _grade(shape, lines):
    """Every internal edge is meant to be smooth. Never exempt a fold as a crease."""
    from . import classa

    m, n = [len(a) - 1 for a in lines]
    joins = (m - 1)*n + (n - 1)*m
    for count in (12, 36):
        report = classa.check(shape, crease_deg=180., samples=count, grid=count)
        c = report["counts"]
        if (c["faces"] != m*n or c["openEdges"] != 2*(m+n) or c["singularFaces"]
                or c["graded"] != joins or c["edges"] != joins):
            raise RuntimeError("panel STEP did not preserve the regular faces and all requested joins")
        if not report["pass"]:
            break
    return report


class _PanelMap:
    """Locate each STEP face from its projected corners, independent of export order."""

    def __init__(self, shape, frame, lines):
        from OCP.Precision import Precision
        from . import classa

        self.frame = frame
        self.lines = lines
        self.faces = {}
        for face in classa._topology(shape)[0]:
            ev = classa._face_eval(face)
            bounds = np.array([[ev.umin, ev.vmin], [ev.umax, ev.vmax]])
            corners = ev.derivs(bounds)[0, 0] @ frame[:2].T
            cell = tuple(np.searchsorted(a[1:-1], p) for a, p in zip(lines, corners.mean(0)))
            expected = np.array([a[i:i+2] for a, i in zip(lines, cell)]).T
            if cell in self.faces or not np.allclose(corners, expected, rtol=0, atol=Precision.Confusion_s()):
                raise RuntimeError("STEP face does not match the panel grid")
            self.faces[cell] = ev, bounds, expected
        if len(self.faces) != (len(lines[0])-1)*(len(lines[1])-1):
            raise RuntimeError("missing STEP panel face")

    def deviation(self, xy, heights, tolerance, groups=None):
        """Compare corresponding positions after STEP import, including lateral drift."""
        points = self.evaluate(xy)[0]
        source = np.column_stack((xy, heights)) @ self.frame
        error = np.linalg.norm(points - source, axis=1)
        worst = int(np.argmax(error))
        report = {"samples": len(error), "rms": float(np.sqrt(np.mean(error**2))),
                  "p99": float(np.percentile(error, 99)), "max": float(error[worst]),
                  "maxAt": source[worst].tolist(), "stepPoint": points[worst].tolist()}
        if groups is not None:
            # Keep the centre check independent. Pooling all samples can
            # hide a local failure in the tail of one sampling pattern.
            checks = {}
            start = 0
            for name, group in groups.items():
                section = error[start:start + len(group)]
                p99 = float(np.percentile(section, 99))
                checks[name] = {"samples": len(group), "p99": p99, "pass": p99 <= tolerance}
                start += len(group)
            report["groups"] = checks
            report["p99"] = max(c["p99"] for c in checks.values())
        report["pass"] = report["p99"] <= tolerance
        return report

    def evaluate(self, xy):
        """Points and normals in the source frame from positions in the view plane."""
        i, j = [np.searchsorted(a[1:-1], p) for a, p in zip(self.lines, xy.T)]
        points = np.empty((len(xy), 3))
        normals = np.empty_like(points)
        for (r, c), (ev, bounds, limits) in self.faces.items():
            mask = (i == r) & (j == c)
            if not mask.any():
                continue
            uv = bounds[0] + (xy[mask] - limits[0]) * (bounds[1] - bounds[0]) / (limits[1] - limits[0])
            D = ev.derivs(uv)
            points[mask] = D[0, 0]
            normals[mask] = np.cross(D[1, 0], D[0, 1])
        return points, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def panel_step(source, out, *, view, window, tolerance, scale=1., grid=49, seams=()):
    """View from signed axis, window (lo, hi, lo, hi) on remaining XYZ axes in mm.
    Output stays in the source frame scaled to mm. Each (axis, mm) in seams
    requests a full join at that coordinate, for example [("x", 0)].
    For multiple windows, pass the same load_panel_mesh(source) to each call.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from OCP.TopoDS import TopoDS
    from . import step, turned
    from .panelfit import fit_panel, _refair

    start = time.perf_counter()
    if not np.isfinite([scale, tolerance, *window]).all() or min(scale, tolerance) <= 0:
        raise ValueError("finite window and positive scale and tolerance required")
    seams = list(seams)
    frame, lines = _layout(view, window, seams)
    if grid < 4 or any(a[0] >= a[-1] for a in lines):
        raise ValueError("expected two increasing intervals and at least four samples per axis")
    x, y = [np.linspace(a[0], a[-1], grid) for a in lines]
    cuts = [a[1:-1] for a in lines]
    joined = any(len(c) for c in cuts)
    for a, t in zip(lines, (x, y)):
        mids = (t[:-1] + t[1:]) / 2
        if any(not np.any((mids > lo) & (mids < hi)) for lo, hi in zip(a, a[1:])):
            raise ValueError("each panel span needs validation rays; increase grid or separate the seams")
    mesh = _visible_mesh(source, scale, frame, x, y)
    loaded = time.perf_counter()
    train = _grid(x, y)
    # Complete the half-step lattice. Centres alone can miss a feature
    # aligned with a fitting row but lying between two columns.
    xm, ym = (x[:-1] + x[1:])/2, (y[:-1] + y[1:])/2
    groups = {"centres": _grid(xm, ym), "uMidpoints": _grid(xm, y), "vMidpoints": _grid(x, ym)}
    test = np.vstack(list(groups.values()))
    h = _heights(mesh, np.vstack((train, test)))
    sampled = time.perf_counter()
    z = h[:len(train)].reshape(grid, grid)
    tr = gp_Trsf()
    tr.SetValues(*np.column_stack((frame.T, np.zeros(3))).ravel())

    def place(face):
        return TopoDS.Face(BRepBuilderAPI_Transform(face, tr, True).Shape())

    face, fit = fit_panel(x, y, z, tolerance, seams=cuts)
    world = place(face)
    whole = turned.grade(world, "A")
    if not whole["pass"] or not fit["pass"]:
        for candidate, stats in _refair(x, y, z, tolerance, cuts):
            trial = place(candidate)
            grade = turned.grade(trial, "A")
            if grade["pass"]:
                world, fit, whole = trial, stats, grade
                break
    if joined:
        world = _split(world, lines)
    fitted = time.perf_counter()
    saved = step.write_step(world, str(out), decimals=None, verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise RuntimeError("panel STEP failed validation on readback")
    back = saved["readBackShape"]
    quality = _grade(back, lines)
    check = _PanelMap(back, frame, lines).deviation(test, h[len(train):], tolerance, groups)
    times = np.diff([start, loaded, sampled, fitted, time.perf_counter()])
    report = dict(ok=bool(fit["pass"] and check["pass"] and quality["pass"]), view=view,
                  window=list(window), scale=scale, grid=grid, tolerance=tolerance, fit=fit,
                  validation=check, quality=quality, seconds=float(times.sum()),
                  stages=dict(zip(("load", "sample", "fit", "exportAndCheck"), times.tolist())))
    if joined:
        report["wholePanel"] = whole
        report["seams"] = [[str(axis), float(value)] for axis, value in seams]
        report["ok"] = report["ok"] and whole["pass"]
    return report
