"""Handles narrower than a quad cage can carry: found, filled for the cage, cut back after.

A quad cage keeps a handle (a slot or hole through the part) only where its edges are short enough to
go round it: a closed hole opens once four or so edges go round it, an edge under 0.7 of its width
(subd.surface_mesh's rule: pi d / 4). The quad_cage route's densest cage has edges of
h = sqrt(area / QUADS_DENSE); a handle narrower than h / 0.7 is not carried, so every lay over it
bridges it or tears (a Flipper One hull, genus 4: two underside slots 3 mm wide and 58-66 mm long,
a 2 mm gap; cages at 4.2 mm edges came out genus 0 to 2, and a lay sized 2 mm along each slot came out
2100-2800 quads with 300-340 star points and still not genus 4). Such a handle is filled in the skin
the cage is laid on (the cage then has the genus of the handles it can carry), and its gap is cut back
out of the finished solid as a trimmed hole (`cut`): the skin's face is trimmed exactly where it meets
the gap, the gap's own walls come from the voxel field (to its pitch).

Width of a handle: the smallest ball (envelope.LADDER, in pitches of the solid's grid) whose
unreachable region outside the solid changes the solid's topology there (bodyparts.close_handles'
test, one gap at a time): the gap is twice that radius across. The grid's pitch is set from the width
being decided, a twelfth of h / 0.7, so the ladder's steps (sqrt 2) bracket it. Checked against a
plate with a 3 mm slot and a ring with a thick handle (tests/test_handles.py) and the Flipper hull,
the all-purpose cleaner and the drill (RESURFACE.md).
"""
from __future__ import annotations

import numpy as np

RULE = 0.7          # a cage edge under 0.7 x a hole's width goes round it (subd.surface_mesh)


def carried_width(area, quads):
    """The narrowest gap (mm) a cage of `quads` even quads over `area` mm^2 keeps open."""
    return float(np.sqrt(area / max(int(quads), 1))) / RULE


def find(vertices, faces, width, pitch=None):
    """The handles of a closed mesh narrower than `width` mm: [{width (mm), centre, voxels (the gap's
    nodes, (n, 3) int), rung}], with the grid: (handles, F, lo, pitch), F the solid's signed distance
    (bodyparts.solid). A handle is listed at the narrowest rung that fills it (the same gap at a
    wider ball is the same handle)."""
    from scipy import ndimage

    from . import edtjit
    from . import envelope as E
    from .bodyparts import solid

    pitch = float(pitch) if pitch else width / 12.0
    F, lo, pitch, _ = solid(vertices, faces, pitch)
    ins = F < 0
    if E._euler(F) == 2:
        return [], F, lo, pitch
    seen = np.zeros(ins.shape, bool)
    out = []
    for r in E.LADDER:
        if 2.0 * r * pitch >= width:
            break
        pad = int(np.ceil(r)) + 3
        insp = np.pad(ins, pad)
        lab, _ = ndimage.label(edtjit.distance(insp) > r)
        dc = edtjit.distance(lab == lab[0, 0, 0])
        closed = dc > r + 0.5
        new = (closed & ~insp)[pad:-pad, pad:-pad, pad:-pad]
        lab2, _ = ndimage.label(new)
        for j, sl in enumerate(ndimage.find_objects(lab2), 1):
            c = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
            P = lab2[c] == j
            if (seen[c] & P).any():
                continue                    # a gap found at a narrower ball, grown
            if E._topology(ins[c]) == E._topology(ins[c] | P):
                continue                    # a groove the ball bridges, not a handle
            idx = np.argwhere(P) + [s.start for s in c]
            seen[tuple(idx.T)] = True
            out.append(dict(width=2.0 * r * pitch, rung=float(r), voxels=idx,
                            centre=lo + idx.mean(0) * pitch))
        if E._topology(closed) == (1, 2):
            break
    return out, F, lo, pitch


def fill(F, lo, pitch, handles):
    """The skin with `handles` filled: (trimesh, F filled). Each gap's nodes are made solid at the
    distance the ball left them (close_handles' fill), so the skin runs across the gap's mouths."""
    from scipy import ndimage

    from .benchmarks.generated import _march

    G = F.copy()
    gap = np.zeros(F.shape, bool)
    for h in handles:
        gap[tuple(h["voxels"].T)] = True
    if gap.any():
        # inside the gap: as deep as the node is from the gap's own rim (no node on the skin itself)
        depth = ndimage.distance_transform_edt(gap) * pitch
        G = np.where(gap, -np.maximum(depth, 1e-3 * pitch), G)
    return _march(G, lo, pitch), G


def tools(F, lo, pitch, handles, reach):
    """Closed triangle meshes of each gap to cut back: the gap's nodes, grown `reach` mm into the
    air round its mouths (never into the solid), so the tool passes through the resurfaced skin
    wherever it spans the gap (the skin is within `reach` of the filled one)."""
    from scipy import ndimage

    from .benchmarks.generated import _march

    air = F >= 0
    out = []
    steps = max(1, int(np.ceil(reach / pitch)))
    for h in handles:
        g = np.zeros(F.shape, bool)
        g[tuple(h["voxels"].T)] = True
        grown = g.copy()
        for _ in range(steps):
            grown |= ndimage.binary_dilation(grown) & air
        S = ndimage.distance_transform_edt(~grown) - ndimage.distance_transform_edt(grown)
        out.append(_march(S * pitch, lo, pitch))
    return out


def cut(shape, meshes, progress=None):
    """`shape` (an OCC solid) with each closed triangle mesh cut out of it (BRepAlgoAPI_Cut): the skin's
    faces are trimmed where they meet the gap. Returns (shape, cut count)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    done = 0
    for m in meshes:
        sew = BRepBuilderAPI_Sewing(1e-6)
        V = np.asarray(m.vertices, float)
        for t in np.asarray(m.faces):
            poly = BRepBuilderAPI_MakePolygon()
            for i in t:
                poly.Add(gp_Pnt(*V[i]))
            poly.Close()
            sew.Add(BRepBuilderAPI_MakeFace(poly.Wire(), True).Face())
        sew.Perform()
        ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
        if not ex.More():
            continue
        shell = getattr(TopoDS, "Shell_s", None) or TopoDS.Shell
        tool = BRepBuilderAPI_MakeSolid(shell(ex.Current())).Solid()
        op = BRepAlgoAPI_Cut(shape, tool)
        if op.IsDone():
            shape = op.Shape()
            done += 1
        elif progress:
            progress("handles: a gap's cut failed; the gap stays filled")
    return shape, done
