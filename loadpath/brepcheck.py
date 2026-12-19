"""
Cheap checks on a B-rep shape: `check`, `bbox`, `feature_preview`.

- `check(shape)`: one call, one dict: valid, solid/shell/face counts, free
  edges, inside-out solids, mesh volume, exact bounding box and size, plus a
  `problems` list and a one-line `summary`, so an agent can print it after
  every build step.
- `bbox(shape)`: the exact box. `Bnd_Box` from `BRepBndLib.Add` is the loose
  box round a B-spline face's control points (CarBody.step: z 1.7..116.6
  against the true 8.4..114.7); `AddOptimal` matches the tessellation to
  0.01 mm there.
- `volume` (from `booleans`): signed mesh volume. GProp volumes are unreliable
  on trimmed B-spline solids, so every check here uses the mesh.
- `feature_preview(shape, path, views)`: a hidden-line drawing of silhouette
  and crease lines in named views, so detail work can be judged without a
  full render. Views: "front" (camera at -Y, +X right, +Z up), "back",
  "side" (camera at +X, +Y right), "left", "top" (camera at +Z, +X right,
  +Y up), "iso", or your own `{name: (view_direction, up)}`. Creases are
  mesh edges whose faces meet at more than `crease` degrees (default 30).
  Hidden lines come from painting triangles far to near, so a line is as
  visible as the nearer of the two triangles it borders.

Views are by axis, not by the object's own front: a car whose length runs
along X is seen from the side in "front". Checked on boxes (12 creases, inside-out detection, exact box) and CarBody.
"""
from __future__ import annotations

import numpy as np

from .booleans import is_valid, solids, volume  # noqa: F401  (volume re-exported)

VIEWS = {
    "front": ((0, 1, 0), (0, 0, 1)),
    "back": ((0, -1, 0), (0, 0, 1)),
    "side": ((-1, 0, 0), (0, 0, 1)),
    "left": ((1, 0, 0), (0, 0, 1)),
    "top": ((0, 0, -1), (0, 1, 0)),
    "iso": ((-1, 1, -0.9), (0, 0, 1)),
}


def _shape(x):
    from .booleans import _shape as s
    return s(x)


def bbox(shape):
    """Exact bounding box (lo, hi) as two 3-vectors, mm."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(_shape(shape), b, False, False)
    lo, hi = b.CornerMin(), b.CornerMax()
    return np.array([lo.X(), lo.Y(), lo.Z()]), np.array([hi.X(), hi.Y(), hi.Z()])


def _count(shape, kind):
    from OCP.TopExp import TopExp_Explorer
    ex, n = TopExp_Explorer(shape, kind), 0
    while ex.More():
        n += 1
        ex.Next()
    return n


def check(shape, fast=False):
    """Validity, counts, free edges, inside-out solids, volume and size.
    `fast=True` (big B-spline skins): OpenCascade's geometry-level validity pass
    is skipped (topology and free edges still checked) and the volume comes from
    a tessellation 25x coarser; the report says `fast`."""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL
    from .booleans import volume as vol
    from .surfacing import boundary_edges
    s = _shape(shape)
    sol = solids(s)
    if fast:
        from OCP.BRepCheck import BRepCheck_Analyzer
        valid = (not s.IsNull()) and BRepCheck_Analyzer(s, False).IsValid()
    else:
        valid = is_valid(s)
    free = len(boundary_edges(s)) if not s.IsNull() else 0
    lo, hi = bbox(s)
    vt = 5e-4 * float(np.linalg.norm(hi - lo)) if fast else 0.02
    inside_out = sum(1 for x in sol if vol(x, vt) < 0)
    v = vol(s, vt)
    problems = []
    out_free = None
    if not valid:
        problems.append("OpenCascade says the shape is invalid")
    if not sol:
        problems.append("no solids (a shell or faces only)")
    if free:
        from .surfacing import free_edge_report
        fr = free_edge_report(s, limit=10)
        out_free = fr
        at = fr["edges"][0]["at"] if fr["edges"] else None
        problems.append(f"{free} free edges (open shell), worst gap {fr['worstGap']} mm, longest at {at}")
    if inside_out:
        problems.append(f"{inside_out} inside-out solids")
    if len(sol) > 1:
        problems.append(f"{len(sol)} separate solids")
    out = {"ok": not problems, "valid": valid, "solids": len(sol), "shells": _count(s, TopAbs_SHELL),
           "faces": _count(s, TopAbs_FACE), "edges": _count(s, TopAbs_EDGE), "free_edges": free,
           "inside_out": inside_out, "volume": v, "bbox": [lo.tolist(), hi.tolist()],
           "size": (hi - lo).tolist(), "diagonal": float(np.linalg.norm(hi - lo)), "problems": problems, "free_edge_report": out_free, "fast": bool(fast)}
    out["summary"] = ("OK" if out["ok"] else "PROBLEMS: " + "; ".join(problems)) + \
        f" | {out['solids']} solid(s), {out['faces']} faces, volume {v:.4g} mm3, " \
        f"size {out['size'][0]:.1f} x {out['size'][1]:.1f} x {out['size'][2]:.1f}"
    return out


def view_from(azimuth, elevation=0.0, up=(0, 0, 1)):
    """A view spec (direction, up) for a camera `azimuth` degrees round from
    the front (positive toward +x) and `elevation` degrees above the horizon."""
    a, e = np.radians(azimuth), np.radians(elevation)
    cam = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    return tuple(-cam), tuple(up)


def _named(view):
    """A VIEWS name, or "az30el20" / "az-45" (degrees), or a (direction, up) pair."""
    if isinstance(view, str):
        if view in VIEWS:
            return VIEWS[view]
        import re
        m = re.fullmatch(r"az(-?[\d.]+)(?:el(-?[\d.]+))?", view)
        if not m:
            raise ValueError(f"unknown view {view!r}: one of {sorted(VIEWS)} or 'az30el20'")
        return view_from(float(m.group(1)), float(m.group(2) or 0.0))
    return view


def _basis(view, frame=None):
    d, up = _named(view)
    if frame is not None:                    # the object's own front (pointing out of it) and up replace the world's
        f, fu = (np.asarray(x, float) for x in frame)
        f, fu = f / np.linalg.norm(f), fu / np.linalg.norm(fu)
        right = np.cross(fu, f)
        turn = lambda w: w[0] * right - w[1] * f + w[2] * fu
        d, up = turn(np.asarray(d, float)), turn(np.asarray(up, float))
    d = np.asarray(d, float)
    d /= np.linalg.norm(d)
    up = np.asarray(up, float)
    right = np.cross(d, up)
    right /= np.linalg.norm(right)
    return d, right, np.cross(right, d)


def feature_preview(shape, path, views=("front", "side", "top"), *, crease=30.0, size=700, tolerance=None, frame=None):
    """Draw silhouette (thick) and crease (thin) lines for each view into one
    PNG, views side by side. Returns {view: (silhouette edges, crease edges)}
    counted in the mesh, before hiding. A view is a name ("front", "side",
    "top", "back", "left", "iso"), "az30el20" (camera 30 degrees round from
    the front, 20 above), or a (direction, up) pair. `frame=(front, up)` gives
    the object's own front (the world vector pointing out of its front) and
    up, so "front" and "az30" are relative to it, not to the world axes."""
    from PIL import Image, ImageDraw
    from .surfacing import mesh
    s = _shape(shape)
    lo, hi = bbox(s)
    m = mesh(s, tolerance or 0.001 * float(np.linalg.norm(hi - lo)))
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    N = np.asarray(m.face_normals, float)
    adj, ae = m.face_adjacency, m.face_adjacency_edges
    ang = np.degrees(m.face_adjacency_angles)
    crease_e = ae[ang > crease]
    crease_f = adj[ang > crease]
    names, tiles, counts = [], [], {}
    for view in (views.items() if isinstance(views, dict) else [(v, v) for v in views]):
        name, spec = view
        d, right, up = _basis(spec, frame)
        side = N[adj] @ d                                   # per adjacent pair
        sil = (side[:, 0] * side[:, 1]) < 0
        P = np.c_[V @ right, V @ up]
        lo2, hi2 = P.min(0), P.max(0)
        k = (size - 40) / float((hi2 - lo2).max())
        XY = (P - lo2) * k + 20
        XY[:, 1] = size - XY[:, 1]
        depth = (V @ d)[F].mean(1)                          # larger = farther along the view
        img = Image.new("L", (size, size), 255)
        dr = ImageDraw.Draw(img)
        front = (N @ d) < 1e-9                              # facing the camera (or edge-on)
        # edges to draw, keyed by their triangle: (a, b, width)
        lines = {}
        for (a, b), fs in zip(ae[sil], adj[sil]):
            lines.setdefault(int(fs[int(np.argmin(depth[fs]))]), []).append((a, b, 3))
        for (a, b), fs in zip(crease_e, crease_f):
            lines.setdefault(int(fs[int(np.argmin(depth[fs]))]), []).append((a, b, 1))
        for t in np.argsort(-depth):
            if not front[t] and t not in lines:
                continue
            dr.polygon([tuple(XY[i]) for i in F[t]], fill=255)
            for a, b, w in lines.get(int(t), ()):
                dr.line([tuple(XY[a]), tuple(XY[b])], fill=0, width=w)
        tiles.append(img)
        names.append(name)
        counts[name] = (int(sil.sum()), int(len(crease_e)))
    sheet = Image.new("L", (size * len(tiles), size + 24), 255)
    dr = ImageDraw.Draw(sheet)
    for i, (img, name) in enumerate(zip(tiles, names)):
        sheet.paste(img, (i * size, 24))
        dr.text((i * size + 8, 6), name, fill=0)
    sheet.save(path)
    return counts
