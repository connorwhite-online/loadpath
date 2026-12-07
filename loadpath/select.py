"""
Named selectors: pick a CAD solid's faces by what they are, not by index.

A B-rep face index changes whenever the drawing is edited (add a fillet and
every later face moves one place), and a coordinate window is a guess at where
the face will be. An agent that writes "the top face", "the holes under 3 mm"
or "the boss at the highest z" survives both. This reads each face from the
CAD kernel (surface type, axis, radius, which way it faces, whether it is
concave) and answers a selector string with face indices:

    select(brep, "plane top largest")        # the biggest face looking up
    select(brep, "hole r<3 axis:z")          # concave cylinders under 3 mm radius along z
    select(brep, ["boss", "name:top"])       # a list is a union

Tokens in one string are ANDed; a token is one of

    kind     plane cylinder cone sphere torus bspline bezier revolution
             extrusion; curved (any but plane); hole (concave cylinder, the
             material is outside the axis); boss (convex cylinder)
    facing   top bottom left right front back, or +x -x +y -y +z -z: the
             face's outward normal points that way (a plane: its normal; a
             curved face: its mean outward normal). CAD convention: +z top,
             +x right, -y front (build123d's own).
    axis:z   a cylinder or cone about an axis parallel to x, y or z
    r<3      radius of the surface (cylinder, sphere, cone's mean, torus
             tube; for other curved faces the kernel's tightest radius of
             curvature); also r<=, r>, r>=, r=, within the solid's own
             tessellation tolerance for r=
    area>20  face area, mm2 (same comparisons)
    max:z    among the faces left, those whose centre is highest along an
             axis (ties kept); min:z, max:x ... likewise
    largest  smallest: by area (ties kept)
    name:... a stable name (`face_names`), or index:N for the kernel's index

`face_names` gives every face a name that survives edits that leave it where
it is: planes by the way they face (`top`, the outermost one, then `top-2`
inward), the rest by role and position (`hole-1` is the lowest z, then y,
then x). `face_table` is what the selectors read. `rim` returns the edges
around a face set (where it meets the rest), for a window along a mouth.

A selection becomes a region anywhere a shape is taken with the `faces`
shape (shapes.py): the solid's faces chosen by a selector, thickened by `pad`
mm, so a load, a support, a keep-out window or an assert's `near` can name
"the port's top face" and not a box round it. Needs a kernel solid (a STEP
file or a build123d / CadQuery object); a bare mesh has no faces to name.

Assumed, in one line: a face's outward normal is read from its own tessellation
(area-weighted), the surface's axis and radius from the kernel; nothing here
has a tuned threshold except `facing` for a curved face, which takes the axis
its mean outward normal is most aligned with.
"""
from __future__ import annotations

import re

import numpy as np

from .shapes import Shape

__all__ = ["face_table", "face_names", "select", "rim_points", "face_points", "FaceWindow", "describe"]

_KINDS = {"plane", "cylinder", "cone", "sphere", "torus", "bspline", "bezier", "revolution", "extrusion"}
_FACING = {"top": (2, 1), "bottom": (2, -1), "right": (0, 1), "left": (0, -1), "back": (1, 1), "front": (1, -1)}
_AX = {"x": 0, "y": 1, "z": 2}
_CMP = re.compile(r"^(r|area)(<=|>=|<|>|=)(-?[0-9.]+)$")


def _need_kernel(brep):
    if not getattr(brep, "exact", False):
        raise ValueError("selectors name faces of a CAD solid (a STEP file or a build123d / CadQuery object); "
                         "this one is a bare mesh with no faces")


def face_table(brep) -> list:
    """Per B-rep face: {index, type, area, center, normal (mean outward, unit), axis (cylinder / cone, unit
    or None), radius (mm or None), concave (cylinder: True for a hole), minRadius}."""
    cache = getattr(brep, "_select_rows", None)
    if cache is not None:
        return cache
    _need_kernel(brep)
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    base = {r["index"]: r for r in brep.faces()}
    m = brep.mesh
    V = np.asarray(m.vertices)
    F = np.asarray(m.faces)
    area = np.asarray(m.area_faces)
    nrm = np.asarray(m.face_normals)
    cen = V[F].mean(axis=1)
    rows = []
    for i, f in enumerate(brep.occ_faces):
        b = base[i]
        ad = BRepAdaptor_Surface(f)
        tri = np.flatnonzero(brep.owner == i)
        a = area[tri]
        n = (nrm[tri] * a[:, None]).sum(axis=0) if len(tri) else np.zeros(3)
        n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-12 else np.zeros(3)
        row = {"index": i, "type": b["type"], "area": b["area"], "center": b["center"], "normal": n.tolist(),
               "axis": None, "radius": None, "concave": None, "minRadius": b["minRadius"]}
        kind = b["type"]
        axis = origin = None
        if kind == "cylinder":
            cy = ad.Cylinder()
            row["radius"] = float(cy.Radius())
            axis, origin = cy.Axis().Direction(), cy.Axis().Location()
        elif kind == "cone":
            co = ad.Cone()
            axis, origin = co.Axis().Direction(), co.Axis().Location()
            row["radius"] = float(abs(co.RefRadius()))
        elif kind == "sphere":
            row["radius"] = float(ad.Sphere().Radius())
        elif kind == "torus":
            row["radius"] = float(ad.Torus().MinorRadius())
        elif b["minRadius"] is not None:
            row["radius"] = float(b["minRadius"])
        if axis is not None:
            ax = np.array([axis.X(), axis.Y(), axis.Z()])
            o = np.array([origin.X(), origin.Y(), origin.Z()])
            row["axis"] = ax.tolist()
            if kind == "cylinder" and len(tri):
                p = cen[tri] - o
                radial = p - (p @ ax)[:, None] * ax
                out = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
                row["concave"] = bool((((nrm[tri] * out).sum(axis=1)) * a).sum() < 0)
        rows.append(row)
    brep._select_rows = rows
    return rows


def _facing_axis(n):
    k = int(np.argmax(np.abs(n)))
    return k, (1 if n[k] > 0 else -1)


def face_names(brep) -> dict:
    """{index: name}: planes by the way they face, the outermost bare and the
    rest numbered inward (`top`, `top-2`); holes, bosses and the other curved
    faces `role-1...` in z, y, x order of their centres."""
    rows = face_table(brep)
    tol = brep.tolerance
    names, groups = {}, {}
    for r in rows:
        if r["type"] == "plane":
            k, s = _facing_axis(np.asarray(r["normal"]))
            role = next(n for n, (a, sg) in _FACING.items() if a == k and sg == s)
            groups.setdefault(role, []).append((-s * r["center"][k], r))
        else:
            role = ("hole" if r["concave"] else "boss") if r["type"] == "cylinder" else r["type"]
            c = r["center"]
            groups.setdefault(role, []).append(((round(c[2] / max(tol, 1e-6)), round(c[1] / max(tol, 1e-6)),
                                                 round(c[0] / max(tol, 1e-6))), r))
    for role, items in groups.items():
        items.sort(key=lambda t: t[0])
        for j, (_, r) in enumerate(items, 1):
            bare = role in _FACING and j == 1
            names[r["index"]] = role if bare else f"{role}-{j}"
    return names


def _cmp(op, a, b, tol):
    if a is None:
        return False
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "=": abs(a - b) <= tol}[op]


def _one(brep, rows, names, text):
    keep = list(rows)
    tol = brep.tolerance
    for tok in text.split():
        t = tok.lower() if not tok.startswith(("name:", "index:")) else tok
        if t in _KINDS:
            keep = [r for r in keep if r["type"] == t]
        elif t == "curved":
            keep = [r for r in keep if r["type"] != "plane"]
        elif t == "hole":
            keep = [r for r in keep if r["type"] == "cylinder" and r["concave"]]
        elif t == "boss":
            keep = [r for r in keep if r["type"] == "cylinder" and r["concave"] is False]
        elif t in _FACING or re.fullmatch(r"[+-][xyz]", t):
            if t in _FACING:
                k, s = _FACING[t]
            else:
                k, s = _AX[t[1]], (1 if t[0] == "+" else -1)
            keep = [r for r in keep if np.linalg.norm(r["normal"]) > 0
                    and _facing_axis(np.asarray(r["normal"])) == (k, s)]
        elif t.startswith("axis:"):
            k = _AX.get(t[5:])
            if k is None:
                raise ValueError(f"selector {tok!r}: axis is x, y or z")
            keep = [r for r in keep if r["axis"] is not None and abs(r["axis"][k]) > 1.0 - 1e-6]
        elif _CMP.match(t):
            key, op, v = _CMP.match(t).groups()
            keep = [r for r in keep if _cmp(op, r["radius"] if key == "r" else r["area"], float(v),
                                            tol if key == "r" else 1e-6 * max(1.0, float(v)))]
        elif t in ("largest", "smallest"):
            if keep:
                ext = (max if t == "largest" else min)(r["area"] for r in keep)
                keep = [r for r in keep if abs(r["area"] - ext) <= 1e-6 * max(ext, 1.0)]
        elif re.fullmatch(r"(max|min):[xyz]", t):
            k = _AX[t[4]]
            if keep:
                ext = (max if t[:3] == "max" else min)(r["center"][k] for r in keep)
                keep = [r for r in keep if abs(r["center"][k] - ext) <= max(tol, 1e-6)]
        elif tok.startswith("name:"):
            keep = [r for r in keep if names[r["index"]] == tok[5:]]
        elif tok.startswith("index:"):
            keep = [r for r in keep if r["index"] == int(tok[6:])]
        else:
            raise ValueError(f"selector token {tok!r} not understood (kinds {sorted(_KINDS)}, curved, hole, boss, "
                             "top/bottom/left/right/front/back or +x.., axis:z, r<3, area>20, max:z, min:z, "
                             "largest, smallest, name:..., index:N)")
    return [r["index"] for r in keep]


def select(brep, query) -> list:
    """Face indices answering the selector (a string, or a list of strings
    taken as a union), in index order. Raises ValueError when nothing matches
    or a token is not understood: a selector that selects nothing is a typo."""
    rows = face_table(brep)
    names = face_names(brep)
    parts = [query] if isinstance(query, str) else list(query)
    if not parts or not all(isinstance(p, str) for p in parts):
        raise ValueError("a selector is a string, or a list of strings")
    got = sorted({i for p in parts for i in _one(brep, rows, names, p)})
    if not got:
        have = ", ".join(sorted(set(names.values())))
        raise ValueError(f"selector {query!r} matches no face; the faces are named: {have}")
    return got


def describe(brep) -> list:
    """One readable row per face for an agent to choose from: name, kind, size,
    facing and where. What `loadpath faces` prints."""
    names = face_names(brep)
    out = []
    for r in face_table(brep):
        row = {"index": r["index"], "name": names[r["index"]], "type": r["type"], "area": round(r["area"], 3),
               "center": [round(x, 3) for x in r["center"]]}
        if r["type"] == "plane":
            row["normal"] = [round(x, 3) for x in r["normal"]]
        if r["radius"] is not None:
            row["radius"] = round(r["radius"], 4)
        if r["axis"] is not None:
            row["axis"] = [round(x, 3) for x in r["axis"]]
        if r["concave"] is not None:
            row["concave"] = r["concave"]
        out.append(row)
    return out


# ---- geometry of a selection -------------------------------------------------

def face_points(brep, faces, spacing: float):
    """Points about `spacing` apart on the chosen faces (area-weighted samples
    of their own triangles, deterministic) and their outward normals."""
    P, N, _ = brep.samples(spacing=spacing, faces=list(faces))
    return P, N


def rim_points(brep, faces, spacing: float):
    """Points along the edges that bound the chosen faces: the mesh edges
    with one side on a chosen face and the other on a face that is not
    chosen (where the set meets the rest of the solid), `spacing` apart."""
    m = brep.mesh
    adj = np.asarray(m.face_adjacency)
    sel = np.isin(brep.owner, np.asarray(list(faces), int))
    cut = sel[adj[:, 0]] != sel[adj[:, 1]]
    e = np.asarray(m.face_adjacency_edges)[cut]
    V = np.asarray(m.vertices)
    if not len(e):
        return np.zeros((0, 3))
    a, b = V[e[:, 0]], V[e[:, 1]]
    n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / max(spacing, 1e-6)).astype(int), 1)
    t = np.concatenate([(np.arange(k) + 0.5) / k for k in n])
    i = np.repeat(np.arange(len(e)), n)
    return a[i] + (b[i] - a[i]) * t[:, None]


class FaceWindow(Shape):
    """The region within `pad` mm of a selection (a shape: its sdf is the
    distance to the selected faces, or to their rim, less `pad`). Built on a
    k-d tree of points `pad`/2 apart on the faces, so the edge of the window
    is exact to about pad/4 (the points are denser when the faces are small
    than `maxPoints` allows). A window is a selection to read and load
    through, not a solid: it has no volume to cut."""

    kind = "faces"
    _MAX_POINTS = 400_000

    def __init__(self, brep, faces, pad: float, rim: bool = False, spec: dict | None = None):
        from scipy.spatial import cKDTree

        if pad <= 0:
            raise ValueError("faces window needs pad > 0 (mm thick on each side of the faces)")
        self.pad = float(pad)
        self.faces = list(faces)
        self._spec = spec
        spacing = 0.5 * self.pad
        area = sum(face_table(brep)[i]["area"] for i in self.faces)
        spacing = max(spacing, (area / self._MAX_POINTS) ** 0.5)
        P = rim_points(brep, self.faces, spacing) if rim else face_points(brep, self.faces, spacing)[0]
        if not len(P):
            raise ValueError("the selected faces have no " + ("rim" if rim else "surface") + " to window")
        self._P = P
        self._tree = cKDTree(P)

    def sdf(self, p):
        p = np.asarray(p, float)
        d, _ = self._tree.query(p.reshape(-1, 3))
        return (d - self.pad).reshape(p.shape[:-1])

    def contains(self, p):
        return self.sdf(p) <= 0.0

    def bounds(self):
        return self._P.min(axis=0) - self.pad, self._P.max(axis=0) + self.pad

    def to_manifold(self):
        raise ValueError("a faces window selects a region to read or load through; it is not a solid to cut or add")

    def to_spec(self):
        return dict(self._spec or {})
