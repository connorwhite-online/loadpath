"""Make a part milled along one axis machinable by construction.

A part cut from one side, in one setup, is a stack of depth levels, each an
exact 2D profile: at every level the void must be a union of cutter disks
(its corners rounded to the cutter radius), and the void at a lower level
must lie inside the void above it (no undercut). Both are exact in 2D:

    V_top = open(void)                       open(A) = A eroded, then dilated, by r
    V_k   = open(void_k  intersect  V_{k+1}) going down

so the material at each level only grows (V_k is inside void_k) and every
concave corner of the material has the cutter's radius. The part is the
stack of its levels, each extruded between its heights, so its walls are
exact vertical faces and the reach reads the same on any grid; the voxel
fill this replaces left sub-cell crescents next to its box faces.

The opening uses the radius times `margin` (the cutter clears every corner
by that slack, so a grid read's noise is far inside it). Bores, seats and
keep-outs stay exact: the caller cuts the keep-outs and adds the drawn
shapes after this, and the opening is allowed to fill a bore the cutter
could not make, which the cut then restores.

The profiles are cut from a faceted mesh, so nearly every wall comes back
from the opening a few microns off itself. Filled as they stood, those films
covered the part in sheets and pinches: a 100 x 60 x 15 mm plate of 30k
triangles left with 547k and 19,686 pinched edges, and building the
stretched plate passed 6 GB until the kernel stopped it. A strip of fill
narrower than FILM is within the tolerance the wall is milled to, so it is
left out, and neighbouring levels whose fills differ by less become one wall
(65k triangles, 7 pinched edges; the same plate then reads 38 mm^3
unreachable on its worst grid, where the films had filled all but 16, and
the limit is 100).

Used for 2.5-axis parts; every other milled part is shaped by `cutterfield`,
whose slopes come out smooth where these levels are terraces. Only for access
along one axis and one direction; `applies` says whether a
study qualifies, and the caller keeps the voxel path (and its honest
reading) for the rest."""
from __future__ import annotations

import numpy as np

from .tolstack import ISO_2768

MARGIN = 1.3
FILM = ISO_2768["f"][0]     # mm: the finest linear tolerance of a general milled drawing (ISO 2768-f, up to 6 mm)


def applies(study) -> bool:
    acc = getattr(study, "access", None)
    return (acc is not None and acc.kind == "milling" and len(acc.directions) == 1
            and bool(acc.tool_radius))


def closure(part, study, envelope, margin: float = MARGIN, dz: float | None = None, film: float = FILM):
    """(part with every level closed to the cutter, added volume mm^3, info)."""
    import manifold3d as m3d
    import trimesh
    from shapely.geometry import Polygon, box

    from .shapes import manifold_from_trimesh, trimesh_from_manifold

    acc = study.access
    axis, sign = acc.directions[0]
    r = float(acc.tool_radius) * margin
    mesh = trimesh_from_manifold(part)
    b = np.asarray(mesh.bounds, float)
    u, v = [i for i in range(3) if i != axis]
    # slice heights, from the cutter's side inward
    lo, hi = b[0][axis], b[1][axis]
    dz = float(dz) if dz else min(0.25 * float(acc.tool_radius), 0.5)
    n = max(int(np.ceil((hi - lo) / dz)), 1)
    dz = (hi - lo) / n
    mids = lo + (np.arange(n) + 0.5) * dz
    order = np.argsort(-mids) if sign > 0 else np.argsort(mids)
    normal = np.zeros(3)
    normal[axis] = 1.0
    reach = box(b[0][u] - 3 * r, b[0][v] - 3 * r, b[1][u] + 3 * r, b[1][v] + 3 * r)
    stock = box(b[0][u], b[0][v], b[1][u], b[1][v])

    def material(z):
        o = np.zeros(3)
        o[axis] = z
        sec = mesh.section(plane_origin=o, plane_normal=normal)
        if sec is None:
            return Polygon()
        # the slice's own 2D frame: take the two in-plane coordinates directly
        polys = []
        for ent in sec.discrete:
            pts = np.asarray(ent)[:, [u, v]]
            if len(pts) >= 4:
                polys.append(Polygon(pts).buffer(0))
        # holes come as nested loops: even-odd combine
        out = Polygon()
        for p in sorted(polys, key=lambda q: -q.area):
            out = out.symmetric_difference(p)
        return out

    def opened(a):
        if a.is_empty:
            return a
        return a.buffer(-r, quad_segs=24).buffer(r, quad_segs=24)

    def clean(a):
        """No strip narrower than a film left, or added by leaving it."""
        return a.buffer(-0.5 * film).buffer(0.5 * film)

    void_above = reach
    levels = []                                      # [first, last, the fill between them]
    for k in order:
        mat = material(mids[k])
        void_above = opened(reach.difference(mat).intersection(void_above))
        solid = stock.difference(void_above)         # the level's material, closed
        fill = clean(solid.difference(mat))
        if fill.is_empty:
            continue
        # a film's width into the material, so the two fuse
        fill = fill.buffer(film).intersection(solid).simplify(0.1 * film)
        if levels and abs(levels[-1][1] - k) == 1:
            both = levels[-1][2].union(fill)
            if clean(both.difference(fill)).is_empty and clean(both.difference(levels[-1][2])).is_empty:
                levels[-1][1:] = [k, both]           # one wall, not a step a film deep
                continue
        levels.append([k, k, fill])
    prisms = []
    for i, j, fill in levels:
        z0, z1 = mids[min(i, j)] - 0.5 * dz, mids[max(i, j)] + 0.5 * dz
        for p in getattr(fill, "geoms", [fill]):
            if not isinstance(p, Polygon) or p.area < 1e-6:
                continue
            solid = trimesh.creation.extrude_polygon(p, z1 - z0)   # in (u, v, w), w from 0
            vtx = np.zeros_like(solid.vertices)
            vtx[:, u] = solid.vertices[:, 0]
            vtx[:, v] = solid.vertices[:, 1]
            vtx[:, axis] = z0 + solid.vertices[:, 2]
            faces = solid.faces
            if (u, v, axis) not in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                faces = faces[:, ::-1]                # an odd permutation flips the handedness
            prisms.append(manifold_from_trimesh(trimesh.Trimesh(vtx, faces, process=True)))
    added_levels = len(levels)
    if not prisms:
        return part, 0.0, {"levels": n, "levelsAdded": 0}
    # prisms of neighbouring levels share faces: grow each a hair along the axis so they fuse
    stack = m3d.Manifold.batch_boolean(prisms, m3d.OpType.Add)
    added = (stack ^ envelope)
    out = m3d.Manifold.batch_boolean([part, added], m3d.OpType.Add)
    # air trapped behind a fill (decompose lists it as a body of negative
    # volume): a milled part has no enclosed void
    bodies = out.decompose()
    solids = [b for b in bodies if b.volume() > 0]
    if len(solids) != len(bodies):
        out = solids[0] if len(solids) == 1 else m3d.Manifold.batch_boolean(solids, m3d.OpType.Add)
    return out, float(out.volume() - part.volume()), {"levels": n, "levelsAdded": added_levels,
                                                      "dz": dz, "radius": r}
