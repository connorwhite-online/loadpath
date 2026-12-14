"""Exact source triangles of the six rectangular Carrera reflection scans.

Assume a single sheet with positive projected orientation in each window.
Only the two XY corners of a scan enter clipping. Checked against fresh
first-hit rays through the pinned PlayCanvas mesh.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh

if __package__:
    from .porsche_network_bound import SHA256, clip
else:
    from porsche_network_bound import SHA256, clip


def _window(mesh, lo, hi):
    t = mesh.triangles
    xy = t[:, :, :2]
    t = t[((xy.max(axis=1) >= lo) & (xy.min(axis=1) <= hi)).all(axis=1)]
    vertices, inverse = np.unique(clip(t, lo, hi).reshape(-1, 3), axis=0, return_inverse=True)

    # An edge clipped in opposite directions can differ by a few ulps.
    # Keep one actual intersection, never average the two sheet heights.
    tol = 64 * np.finfo(float).eps * np.abs(vertices).max()
    xy = vertices[:, :2]
    for bound in (lo, hi):
        np.copyto(xy, bound, where=np.abs(xy-bound) <= tol)
    groups = cKDTree(xy).query_ball_point(xy, tol)
    rep = np.array([min(group) for group in groups])
    if np.max(np.abs(vertices[rep] - vertices)) > tol or not np.array_equal(rep, rep[rep]):
        raise ValueError("ambiguous crossing or multiple heights at one XY point")
    keep, indices = np.unique(rep[inverse.ravel()], return_inverse=True)
    vertices, faces = vertices[keep], indices.reshape(-1, 3)

    # Union detects holes even when overlap would cancel their area.
    tri = vertices[faces, :2]
    a, b = (tri[:, 1:] - tri[:, :1]).transpose(1, 0, 2)
    areas = (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) / 2
    if not np.all(areas > 0):
        raise ValueError("folded, reversed or degenerate source triangle")
    box = shapely.box(*lo, *hi)
    if not shapely.union_all(shapely.polygons(tri)).equals(box):
        raise ValueError("source triangles do not cover exactly the window")
    if abs(areas.sum() - box.area) > tol * (hi-lo).sum():
        raise ValueError("overlapping source triangles")
    return vertices, faces


def meshes(path, grids):
    """Map names from porsche_reflection.six_faces to (XYZ mm, triangles)."""
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected the pinned PlayCanvas Carrera")
    scene = trimesh.load_scene(path, process=False, skip_materials=True)

    def world(node):
        transform, key = scene.graph[node]
        return scene.geometry[key].copy().apply_transform(transform)

    paint = world("boot.008_0").split(only_watertight=False, repair=False)
    hood, roof, a, b = sorted(paint, key=lambda m: -m.area)[:4]
    left, right = sorted((a, b), key=lambda m: m.centroid[0])
    parts = {"hood": hood, "roof": roof, "door-X": left, "door+X": right,
             "windshield": world("windshield_0"), "rear_glass": world("window_rear_0")}
    result = {}
    for name, grid in grids.items():
        mesh = parts[name]
        xyz = np.asarray(mesh.vertices) * 1000
        if name.startswith("door"):
            sign = 1 if name == "door+X" else -1
            mesh.vertices = xyz[:, [1, 2, 0]] * [1, sign, sign]
        else:
            mesh.vertices = xyz[:, [0, 2, 1]] * [1, -1, 1]
        result[name] = _window(mesh, grid[0, 0, :2], grid[-1, -1, :2])
    return result
