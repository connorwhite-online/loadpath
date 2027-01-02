"""Fit one rectangular window of visible skin without sealing an assembly.

Assumes a single height field viewed along a coordinate axis. The first
hit wins even when there is another sheet immediately behind it. When
isolating a material, require its projected triangles to cover the window
between rays too (the Carrera clearcoat has sub-grid gaps). Check
the STEP on staggered rays, independently of the fit and curvature comb.
Optional joins are knots of one C3 fit. Check the uncut comb as well so
a ripple cannot disappear by straddling a seam. Checked on overlapping
sheets, narrow trim and the Carrera roof and hood (RESURFACE.md).
Checked indexed triangle projection and lattice order against full-scene
first hits and the batched NumPy projection on the joined Carrera windows.
Checked reuse of the reopened faces against independent seam grades
and deviation maps on the same windows.
Checked rectangular grid writes against indexed evaluation on repeated
and shuffled seam hits and the full Carrera zebra grids.
Checked staggered distances against explicit XYZ differences in all
six axis views and on the reopened Carrera windows.
Checked scattered probes against face masks on repeated seams, shuffled
samples and the 50,000 independent rays on each reopened Carrera window.
Checked file instance placement against trimesh on shared meshes with
unused vertices, sheared reflections and the complete Carrera scene.
Checked skipping discarded GLB normals against the ordinary scene loader
on plain and attributed instances and the Draco-compressed Carrera.
Checked early comb rejection against full grades on the trial blends
of the joined Carrera windows.
Checked direct grid sampling against indexed first hits on irregular
axes and all fitting and withheld grids of the joined Carrera windows.
Checked ordered window selection against the mask on sparse and dense
views of the full Carrera assembly and crossing triangles on the rim.
"""
import math
import os
import time

import numpy as np

from .raster import njit


_GRADE_GRIDS = (12, 36)


def _grid(a, b):
    return np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1).reshape(-1, 2)


def _material_scene(source, name):
    """Select faces before flattening instances, without packing their textures."""
    import trimesh

    scene = source if isinstance(source, trimesh.Scene) else trimesh.Scene(source)
    selected = trimesh.Scene()
    choices = set()
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        part = scene.geometry[key]
        if not isinstance(part, trimesh.Trimesh):
            continue
        mat = getattr(part.visual, "material", None)
        materials = getattr(mat, "materials", [mat])
        names = [getattr(m, "name", None) for m in materials]
        choices.update(n for n in names if n)
        if name not in names:
            continue
        faces = part.faces
        if len(names) > 1:
            ids = getattr(part.visual, "face_materials", None)
            if ids is None or len(ids) != len(faces):
                raise ValueError("missing per-face material assignments")
            faces = faces[np.isin(ids, [i for i, n in enumerate(names) if n == name])]
        if len(faces):
            mesh = trimesh.Trimesh(part.vertices, faces, process=False)
            mesh.remove_unreferenced_vertices()
            selected.add_geometry(mesh, transform=transform)
    if not selected.geometry:
        raise ValueError(f"no triangles with material {name!r}, available: {', '.join(sorted(choices)) or 'none'}")
    return selected


def _panel_file_mesh(scene):
    """Bake plain triangle instances in scene order without copying whole meshes."""
    import trimesh
    from .exterior import _check_scene_triangles, _scene_mesh

    # Keep trimesh's full concatenation for mixed scenes and attributes.
    if not scene.geometry or any(
            not isinstance(m, trimesh.Trimesh) or not len(m.faces) or m.visual.defined
            or m.vertex_attributes or m.face_attributes for m in scene.geometry.values()):
        return _scene_mesh(scene)
    _check_scene_triangles(scene)
    # Count instances, including every copy of an unused vertex. Offsets
    # follow scene order even when several nodes share the same geometry.
    instances, metadata = [], {}
    nv = nf = 0
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        part = scene.geometry[key]
        instances.append((transform, part, nv, nf))
        nv += len(part.vertices)
        nf += len(part.faces)
        metadata.update(part.metadata, name=key, node=node)

    # Write directly into the final mesh. Only the current instance
    # needs temporary transformed coordinates.
    xyz = np.empty((nv, 3), dtype=np.float64)
    triangles = np.empty((nf, 3), dtype=np.int64)
    for transform, part, v, f in instances:
        points = np.asarray(part.vertices)
        xyz[v:v + len(points)] = trimesh.transform_points(points, transform)
        indices = np.asarray(part.faces)
        if trimesh.transformations.flips_winding(transform):
            indices = indices[:, ::-1]
        np.add(indices, v, out=triangles[f:f + len(indices)])
    return trimesh.Trimesh(xyz, triangles, metadata=metadata, process=False)


def _panel_glb(path):
    """Skip caching vertex normals only where placement discards them."""
    import trimesh
    from trimesh.exchange.gltf import load_glb

    with open(path, "rb") as stream:
        data = load_glb(stream, resolver=trimesh.resolvers.FilePathResolver(path),
                        process=False, skip_materials=True)
    # One attributed or non-triangle primitive can send the entire scene
    # through full concatenation. Keep every part's normals in that case.
    parts = data["geometry"].values()
    plain = {"vertices", "faces", "vertex_normals", "metadata", "process"}
    if all(part.keys() <= plain and len(part.get("faces", ())) for part in parts):
        for part in parts:
            part.pop("vertex_normals", None)
    scene = trimesh.load_scene(data)
    # The scene retains its input dictionary as the file source. Release
    # the decoded arrays before allocating the placed mesh.
    data.clear()
    return scene


def load_panel_mesh(source, *, material=None):
    """Decode a file or place a scene's instances once for repeated panel_step calls.

    Keep the original axes and units. With no material filter, a supplied
    Trimesh is returned unchanged. Otherwise select by exact material name.
    """
    import trimesh
    from .exterior import _scene_mesh

    if isinstance(source, (str, os.PathLike)):
        path = os.path.expanduser(source) if isinstance(source, str) else os.fsdecode(source)
        if material is None and path.lower().endswith(".glb") and os.path.isfile(path):
            source = _panel_glb(os.path.abspath(path))
        else:
            source = trimesh.load_scene(source, process=False, skip_materials=material is None)
        if material is None:
            source = _panel_file_mesh(source)
    if material is not None:
        if isinstance(source, trimesh.Trimesh) and source.metadata.get("loadpath_material") == material:
            return source
        source = _material_scene(source, material)
    if isinstance(source, trimesh.Scene):
        source = _scene_mesh(source)
    if not isinstance(source, trimesh.Trimesh) or source.is_empty:
        raise ValueError("expected a triangle mesh")
    if material is not None:
        source.metadata["loadpath_material"] = material
    return source


@njit(cache=True, boundscheck=True)
def _window_indices(vertices, faces, scale, iu, iv, x, y, dtype):
    """Collect surviving face indices in order while testing their corners."""
    code = np.empty(len(vertices), np.uint8)
    for i in range(len(vertices)):
        u, v = vertices[i, iu] * scale, vertices[i, iv] * scale
        code[i] = (u < x[0]) | ((u > x[-1]) << 1) | ((v < y[0]) << 2) | ((v > y[-1]) << 3)
    # A small window can miss almost the entire assembly. Write only
    # survivors instead of building and rescanning a full face mask.
    keep = np.empty(len(faces), dtype)
    n = 0
    for k in range(len(faces)):
        if (code[faces[k, 0]] & code[faces[k, 1]] & code[faces[k, 2]]) == 0:
            keep[n] = k
            n += 1
    return keep[:n]


def _visible_mesh(source, scale, frame, x, y):
    """Cull in the two positive coordinate axes selected by _layout."""
    import trimesh

    mesh = load_panel_mesh(source)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if hasattr(_window_indices, "py_func"):
        # Scale before comparing so a hit on the window rim rounds the
        # same way as in the final frame.
        iu, iv = frame[:2].argmax(axis=1)
        dtype = np.int32 if len(faces) <= np.iinfo(np.int32).max else np.intp
        keep = _window_indices(vertices, faces, float(scale), iu, iv, x, y, dtype)
        if len(keep) != len(faces):
            faces = faces.take(keep, axis=0)
        del keep
        # Transform only referenced vertices. Preserve face order and sharing.
        used = np.zeros(len(vertices), bool)
        used[faces] = True
        ids = np.flatnonzero(used)
        index = np.empty(len(vertices), np.intp)
        index[ids] = np.arange(len(ids))
        vertices, faces = (vertices.take(ids, axis=0) @ frame.T) * scale, index[faces]
    else:
        vertices = (vertices @ frame.T) * scale
        u, v = vertices[:, :2].T
        code = ((u < x[0]).astype(np.uint8) | ((u > x[-1]).astype(np.uint8) << 1)
                | ((v < y[0]).astype(np.uint8) << 2) | ((v > y[-1]).astype(np.uint8) << 3))
        a, b, c = faces.T
        faces = faces[(code[a] & code[b] & code[c]) == 0]
    if not len(faces):
        raise ValueError("window missed the mesh")
    return trimesh.Trimesh(vertices, faces, process=False)


def _edge_areas(a, b, c, d, e, f):
    # Use the same two endpoints on both faces. Rounding a shared edge
    # cannot reject both sides. Keep the signed products free of fastmath.
    A, B, C = b*f - c*e, c*d - a*f, a*e - b*d
    area = A + B + C
    hit = (((A >= 0) & (B >= 0) & (C >= 0) & (area > 0)) |
           ((A <= 0) & (B <= 0) & (C <= 0) & (area < 0)))
    return A, B, C, area, hit


_scalar_areas = njit(cache=True)(_edge_areas)


@njit(cache=True, boundscheck=True)
def _project_grid(heights, x, y, vertices, faces):
    """Project one indexed triangle at a time. Both ends of each box count."""
    for k in range(len(faces)):
        v0, v1, v2 = faces[k, 0], faces[k, 1], faces[k, 2]
        x0, x1, x2 = vertices[v0, 0], vertices[v1, 0], vertices[v2, 0]
        lo = np.searchsorted(x, min(x0, x1, x2))
        hi = np.searchsorted(x, max(x0, x1, x2), side="right")
        if lo == hi:
            continue
        y0, y1, y2 = vertices[v0, 1], vertices[v1, 1], vertices[v2, 1]
        left = np.searchsorted(y, min(y0, y1, y2))
        right = np.searchsorted(y, max(y0, y1, y2), side="right")
        if left == right:
            continue
        p, q, r = vertices[v0, 2], vertices[v1, 2], vertices[v2, 2]
        for i in range(lo, hi):
            a, b, c = x0 - x[i], x1 - x[i], x2 - x[i]
            for j in range(left, right):
                d, e, f = y0 - y[j], y1 - y[j], y2 - y[j]
                A, B, C, area, hit = _scalar_areas(a, b, c, d, e, f)
                if hit:
                    z = (A*p + B*q + C*r) / area
                    heights[i, j] = np.maximum(heights[i, j], z)


def _lattice_axis(values):
    # Requesting first occurrences selects a stable sort in NumPy. It
    # can merge the ordered runs in the fitting and midpoint grids.
    stations, _, index = np.unique(values, return_index=True, return_inverse=True)
    return stations, index


def _heights(mesh, xy):
    """Project triangles onto a lattice of vertical rays, in caller order.

    Both windings count. Compare with independent first hits on the full
    Carrera scene in bench/porsche_panels.py. Scattered queries still use
    the ray accelerator rather than building a mostly empty lattice.
    """
    # A prefix already gives a lower bound on the product size. The
    # smallest square larger than the ray count can rule out a lattice
    # on scattered points before sorting and indexing both full axes.
    prefix = xy[:math.isqrt(len(xy)) + 1]
    if len(np.unique(prefix[:, 0])) * len(np.unique(prefix[:, 1])) > len(xy):
        return _ray_heights(mesh, xy)
    x, row = _lattice_axis(xy[:, 0])
    y, col = _lattice_axis(xy[:, 1])
    if len(x)*len(y) > len(xy):
        return _ray_heights(mesh, xy)
    return _grid_heights(mesh, x, y, indices=(row, col))


def _grid_heights(mesh, x, y, *, indices=None):
    """Sample sorted axes directly, optionally gathering rays in caller order."""
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    heights = np.full((len(x), len(y)), -np.inf)
    fast = (hasattr(_project_grid, "py_func") and x.dtype == y.dtype == vertices.dtype == np.float64
            and faces.dtype == np.int64 and vertices.shape[1:] == faces.shape[1:] == (3,))
    project = _project_grid if fast else _project_batches
    project(heights, x, y, vertices, faces)
    # Count only requested rays, including repetitions.
    h = heights if indices is None else heights[indices]
    missed = np.count_nonzero(~np.isfinite(h))
    if missed:
        raise ValueError(f"{missed} rays missed the mesh; choose a window inside the panel")
    return h


def _project_batches(heights, x, y, vertices, faces):
    """Vectorized fallback for other dtypes and runs without JIT."""
    u, v, w = vertices[faces].transpose(2, 1, 0)
    # Enumerate just the grid points inside each projected bounding box.
    lo = x.searchsorted(u.min(axis=0))
    hi = x.searchsorted(u.max(axis=0), side="right")
    left = y.searchsorted(v.min(axis=0))
    right = y.searchsorted(v.max(axis=0), side="right")
    width = right - left
    counts = (hi - lo) * width
    ends = counts.cumsum()
    # Bound temporary storage independently of grid size and occlusion.
    block = 100_000
    for start in range(0, int(counts.sum()), block):
        sample = np.arange(start, min(start + block, ends[-1]))
        face = ends.searchsorted(sample, side="right")
        di, dj = np.divmod(sample - (ends[face] - counts[face]), width[face])
        i, j = lo[face] + di, left[face] + dj
        a, b, c = u[:, face] - x[i]
        d, e, f = v[:, face] - y[j]
        A, B, C, area, hit = _edge_areas(a, b, c, d, e, f)
        p, q, r = w[:, face]
        z = (A*p + B*q + C*r)[hit] / area[hit]
        np.maximum.at(heights, (i[hit], j[hit]), z)


def _ray_heights(mesh, xy):
    origins = np.column_stack((xy, np.full(len(xy), mesh.bounds[1, 2] + mesh.scale)))
    hit, ids, _ = mesh.ray.intersects_location(origins, np.tile([0., 0., -1.], (len(xy), 1)),
                                               multiple_hits=False)
    if len(ids) != len(xy):
        raise ValueError(f"{len(xy) - len(ids)} rays missed the mesh; choose a window inside the panel")
    z = np.empty(len(xy))
    z[ids] = hit[:, 2]
    return z


def _check_coverage(mesh, x, y, material):
    """Union projected triangles of either winding so overlaps cannot cancel."""
    from .m3dcompat import cross_section

    tri = mesh.triangles[:, :, :2].copy()
    a, b, c = tri.transpose(1, 0, 2)
    flip = (b[:, 0]-a[:, 0]) * (c[:, 1]-a[:, 1]) < (c[:, 0]-a[:, 0]) * (b[:, 1]-a[:, 1])
    tri[flip] = tri[flip, ::-1]
    window = cross_section([[(x[0], y[0]), (x[-1], y[0]), (x[-1], y[-1]), (x[0], y[-1])]])
    gap = window - cross_section(tri)
    if not gap.is_empty():
        raise ValueError(f"material {material!r} leaves {gap.area():.6g} mm² uncovered in the window")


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
    for count in _GRADE_GRIDS:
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
        evaluators = (shape.evaluators if isinstance(shape, classa._Inspection)
                      else map(classa._face_eval, classa._topology(shape)[0]))
        for ev in evaluators:
            bounds = np.array([[ev.umin, ev.vmin], [ev.umax, ev.vmax]])
            corners = ev.derivs(bounds, order=0)[0, 0] @ frame[:2].T
            cell = tuple(np.searchsorted(a[1:-1], p) for a, p in zip(lines, corners.mean(0)))
            expected = np.array([a[i:i+2] for a, i in zip(lines, cell)]).T
            if cell in self.faces or not np.allclose(corners, expected, rtol=0, atol=Precision.Confusion_s()):
                raise RuntimeError("STEP face does not match the panel grid")
            self.faces[cell] = ev, bounds, expected
        if len(self.faces) != (len(lines[0])-1)*(len(lines[1])-1):
            raise RuntimeError("missing STEP panel face")

    def _distances(self, points, coords, total, scratch):
        """Accumulate distances from chart coordinates without building an XYZ copy."""
        # _layout is a signed permutation. Sum squares in world XYZ order
        # as in np.linalg.norm, since even one ulp can change a pass.
        for k, axis in enumerate(np.abs(self.frame).argmax(axis=0)):
            d = total if k == 0 else scratch
            difference = np.subtract if self.frame[axis, k] > 0 else np.add
            difference(points[..., k], coords[axis], out=d)
            np.square(d, out=d)
            if k:
                total += d
        np.sqrt(total, out=total)

    def deviation(self, xy, heights, tolerance):
        """Return a summary and per-ray distances including lateral drift after STEP import."""
        points = self.evaluate(xy, normals=False)[0]
        error = np.empty(len(points))
        heights = np.asarray(heights).reshape(len(points))
        self._distances(points, (*xy.T, heights), error, np.empty_like(error))
        worst = int(np.argmax(error))
        source = np.array([*xy[worst], heights[worst]]) @ self.frame
        return self._deviation(error, tolerance, source, points[worst])

    def staggered_deviation(self, x, y, heights, tolerance):
        """Check the three withheld groups in their original row-major order."""
        grid = self.evaluate_grid(x, y, normals=False)[0]
        # Even/even is the fitting grid. Each other parity pair has
        # its own p99 check, even if the pooled distances would pass.
        sites = {"centres": np.s_[1::2, 1::2], "uMidpoints": np.s_[1::2, ::2],
                 "vMidpoints": np.s_[::2, 1::2]}
        error = np.empty(heights.size - heights[::2, ::2].size)
        scratch = np.empty(max(heights[ij].size for ij in sites.values()))
        groups = {}
        start = 0
        for name, (i, j) in sites.items():
            h = heights[i, j]
            section = slice(start, start + h.size)
            total = error[section].reshape(h.shape)
            coords = x[i, None], y[j], h
            self._distances(grid[i, j], coords, total, scratch[:h.size].reshape(h.shape))
            groups[name] = section
            start = section.stop

        # Recover only the first worst pair, preserving ties between groups.
        worst = int(np.argmax(error))
        name = next(key for key, group in groups.items() if worst < group.stop)
        i, j = sites[name]
        u, v = divmod(worst - groups[name].start, len(y[j]))
        sample = np.array([x[i][u], y[j][v], heights[i, j][u, v]], float) @ self.frame
        return self._deviation(error, tolerance, sample, grid[i, j][u, v], groups)

    @staticmethod
    def _deviation(error, tolerance, max_at, step_point, groups=None):
        if groups is None:
            p99 = float(np.percentile(error, 99))
        else:
            # Keep the centre check independent. Pooling all samples can
            # hide a local failure in the tail of one sampling pattern.
            checks = {}
            for name, group in groups.items():
                section = error[group]
                p99 = float(np.percentile(section, 99))
                checks[name] = {"samples": len(section), "p99": p99, "pass": p99 <= tolerance}
            p99 = max(c["p99"] for c in checks.values())
        report = {"samples": len(error), "rms": float(np.sqrt(np.mean(error**2))),
                  "p99": p99, "max": float(error.max()),
                  "overTolerance": int(np.count_nonzero(error > tolerance)),
                  "maxAt": max_at.tolist(), "stepPoint": step_point.tolist()}
        if groups is not None:
            report["groups"] = checks
        report["pass"] = p99 <= tolerance
        return report, error

    def evaluate_grid(self, x, y, *, normals=True):
        """Return points and optional unit normals on the row-major product of x and y."""
        from .classa import _BSplineFace, _grid_unit_normals, _jit_errors_ok

        axes = np.asarray(x), np.asarray(y)
        # Group each axis once. The default left insertion gives a point
        # on a join to the preceding face, including repeated hits.
        groups = []
        for a, p in zip(self.lines, axes):
            cells = np.searchsorted(a[1:-1], p)
            groups.append([np.flatnonzero(cells == k) for k in range(len(a) - 1)])
        points = np.empty((len(x), len(y), 3))
        normals = np.empty_like(points) if normals else None
        fast = normals is not None and hasattr(_grid_unit_normals, "py_func") and _jit_errors_ok()
        for (r, c), (ev, bounds, limits) in self.faces.items():
            i, j = groups[0][r], groups[1][c]
            if not len(i) or not len(j):
                continue
            u, v = [lo + (a[idx] - start) * (hi - lo) / (end - start)
                    for a, idx, (lo, hi), (start, end) in zip(axes, (i, j), bounds.T, limits.T)]
            order = int(normals is not None)
            D = (ev.grid_derivs(u, v, order=order) if isinstance(ev, _BSplineFace)
                 else ev.derivs(_grid(u, v), order=order))
            # Only basic slices give a writable view. Interleaved hits
            # still need a scatter in their original row and column order.
            block = i[-1] - i[0] + 1 == len(i) and j[-1] - j[0] + 1 == len(j)
            region = (slice(i[0], i[-1]+1), slice(j[0], j[-1]+1)) if block else np.ix_(i, j)
            shape = len(i), len(j), 3
            points[region] = D[0, 0].reshape(shape)
            if normals is not None:
                if not (fast and block and _grid_unit_normals(D[1, 0], D[0, 1], normals[region])):
                    n = np.cross(D[1, 0], D[0, 1]).reshape(shape)
                    normals[region] = n / np.linalg.norm(n, axis=2, keepdims=True)
            del D
        return points, normals

    def _probe_groups(self, xy):
        """Yield each occupied face and the indices of its scattered probes."""
        if not len(xy):
            return
        if len(self.faces) == 1:
            yield self.faces[0, 0], slice(None), len(xy)
            return
        # Group once in row-major cell order. Left insertion keeps exact
        # seam hits on the lower face and a stable sort preserves probe
        # order within each call, independent of STEP face enumeration.
        cols = len(self.lines[1]) - 1
        cells = np.searchsorted(self.lines[0][1:-1], xy[:, 0])
        cells *= cols
        cells += np.searchsorted(self.lines[1][1:-1], xy[:, 1])
        order = np.argsort(cells, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(cells, minlength=len(self.faces)))]
        del cells
        for (r, c), face in self.faces.items():
            cell = r*cols + c
            start, stop = offsets[cell:cell+2]
            if start != stop:
                yield face, order[start:stop], stop - start

    def evaluate(self, xy, *, normals=True):
        """Points and normals in the source frame from positions in the view plane."""
        # Match promotion against the float64 bounds even on NumPy versions
        # that would downcast scalar bounds to the probe dtype.
        xy = np.asarray(xy, dtype=np.result_type(xy, float))
        points = np.empty((len(xy), 3))
        normals = np.empty_like(points) if normals else None
        for (ev, bounds, limits), idx, count in self._probe_groups(xy):
            # Keep the multiply before the division. Rounding a scale
            # in advance can move a parameter to the other side of a knot.
            uv = np.empty((count, 2))
            for k in range(2):
                uv[:, k] = (bounds[0, k] + (xy[idx, k] - limits[0, k]) * (bounds[1, k] - bounds[0, k])
                            / (limits[1, k] - limits[0, k]))
            D = ev.derivs(uv, order=int(normals is not None))
            points[idx] = D[0, 0]
            if normals is not None:
                normals[idx] = np.cross(D[1, 0], D[0, 1])
            del D, uv
        if normals is not None:
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        return points, normals


def _blend_wiggles(trial):
    """Reject an uncut blend only on a measured turn excess.

    Use the same forward walks as turned.grade. Defer incomplete
    measurements to the full grade, including its coverage errors.
    """
    from . import classa

    for grid in _GRADE_GRIDS:
        rows = classa._comb_metrics(trial.shape, grid, trial.panels)
        if len(rows) != 1 or not all(rows[0]["combSections"].values()):
            return False
        if rows[0]["wiggle"]:
            return True
    return False


def panel_step(source, out, *, view, window, tolerance, scale=1., grid=49, seams=(), material=None, polish=False):
    """View from signed axis, window (lo, hi, lo, hi) on remaining XYZ axes in mm.
    Output stays in the source frame scaled to mm. Each (axis, mm) in seams
    requests a full join at that coordinate, for example [("x", 0)].
    For multiple windows, pass the same load_panel_mesh(source, material=...)
    to each call. An explicit material must cover the entire window.
    With polish=True, try to reduce training peaks on a faired patch.
    leastSquaresFraction describes the initial blend. If present,
    projectedFraction is the subsequent step toward the constrained fit,
    before any turnCorrection or subcellCorrection. The latter refits
    an accepted step against interior rays. Both corrections can sample
    quarter cells and subdivide them once. If all candidates fail,
    subcellRefit tries the same knots with quarter stations on each
    axis. On this refit, projectedFraction marks a further step that
    reduced jerk and lowered RMS, p99 and peak on both grids.
    subcellMax covers the expanded grid. If a passing initial fit
    survives the band search, degreeElevated marks a successful
    constrained polish in a quintic basis with the same seams.
    The usual fit statistics still describe the original grid.
    This does not turn the p99 tolerance into a maximum-error bound.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    from OCP.TopoDS import TopoDS
    from . import classa, step, turned
    from .panelfit import fit_panel, _refair, _polish_elevated, _POLISH_GRID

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
    axes = []
    for a, t in zip(lines, (x, y)):
        mids = (t[:-1] + t[1:]) / 2
        if any(not np.any((mids > lo) & (mids < hi)) for lo, hi in zip(a, a[1:])):
            raise ValueError("each panel span needs validation rays; increase grid or separate the seams")
        # Keep the exact fitting stations and rounded midpoints. A new
        # linspace at half pitch can shift a ray across a triangle edge.
        axis = np.empty(2 * len(t) - 1)
        axis[::2], axis[1::2] = t, mids
        axes.append(axis)
    source = load_panel_mesh(source, material=material)
    material = source.metadata.get("loadpath_material")
    mesh = _visible_mesh(source, scale, frame, x, y)
    loaded = time.perf_counter()
    if material is not None:
        _check_coverage(mesh, x, y, material)
    h = _grid_heights(mesh, *axes)
    z = h[::2, ::2].copy()
    sampled = time.perf_counter()
    tr = gp_Trsf()
    tr.SetValues(*np.column_stack((frame.T, np.zeros(3))).ravel())

    def place(face):
        return TopoDS.Face(BRepBuilderAPI_Transform(face, tr, True).Shape())

    face, fit = fit_panel(x, y, z, tolerance, seams=cuts)
    world = place(face)
    whole = turned.grade(world, "A")
    accepted = whole["pass"] and fit["pass"]
    if not accepted or (polish and fit["max"] > tolerance):
        def polished_grade(trial, *, blend=False):
            # Grade all three grids on one unchanged world-space face.
            trial = classa._Inspection(trial)
            if blend and _blend_wiggles(trial):
                return None
            grade = turned.grade(trial, "A+")
            if grade["pass"] and classa.check(trial, target="A+", grid=_POLISH_GRID)["pass"]:
                return grade
            return None

        def sample(u, v):
            return _grid_heights(mesh, u, v)

        def graded_projection(patch, projected):
            trial = place(patch)
            grade = polished_grade(trial)
            if grade is not None:
                return trial, projected, grade

        initial = fit
        candidates = _refair(x, y, z, tolerance, cuts, polish=polish, sample=None if accepted else sample)
        for candidate, stats, improve in candidates:
            if accepted and (stats["max"] >= fit["max"] or stats["p99"] >= fit["p99"]):
                if improve is not None:
                    continue
                break
            trial = place(candidate)
            if improve is not None or accepted or stats.get("subcellRefit"):
                grade = polished_grade(trial, blend="leastSquaresFraction" in stats)
            else:
                grade = turned.grade(trial, "A")
            if grade is None or not grade["pass"]:
                continue
            world, fit, whole = trial, stats, grade
            result = improve(select=graded_projection, sample=sample, refine=True) if improve is not None else None
            if result is not None:
                world, fit, whole = result
            break
        if accepted and fit is initial:
            result = _polish_elevated(face, x, y, z, tolerance, fit, select=graded_projection)
            if result is not None:
                world, fit, whole = result
    if joined:
        world = _split(world, lines)
    fitted = time.perf_counter()
    saved = step.write_step(world, str(out), decimals=None, verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise RuntimeError("panel STEP failed validation on readback")
    # Both grades and the deviation map use the same immutable STEP faces.
    back = classa._Inspection(saved["readBackShape"])
    quality = _grade(back, lines)
    check, _ = _PanelMap(back, frame, lines).staggered_deviation(*axes, h, tolerance)
    times = np.diff([start, loaded, sampled, fitted, time.perf_counter()])
    report = dict(ok=bool(fit["pass"] and check["pass"] and quality["pass"]), view=view,
                  window=list(window), scale=scale, grid=grid, tolerance=tolerance, fit=fit,
                  validation=check, quality=quality, seconds=float(times.sum()),
                  stages=dict(zip(("load", "sample", "fit", "exportAndCheck"), times.tolist())))
    if material is not None:
        report["material"] = material
    if joined:
        report["wholePanel"] = whole
        report["seams"] = [[str(axis), float(value)] for axis, value in seams]
        report["ok"] = report["ok"] and whole["pass"]
    return report
