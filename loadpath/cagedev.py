"""How far a SubD cage's surface drifted from a reference, face by face.

`by_face(cage, mesh=..., views=[...])` samples each cage quad's Catmull-Clark limit surface
(a 2^level grid per quad) and measures it against
  * a reference mesh: signed distance (positive = the cage is outside the reference; unsigned
    when the mesh is not watertight), and the other way round, how far the reference lies
    from the cage near each face (a feature the cage missed shows there);
  * depth pictures (`depthskin.View`): the signed gap along the view ray, only where the
    surface faces the camera and the picture sees skin (positive = the cage is nearer the camera).
Returns per-face arrays (one row per cage quad, so a painting tool can colour the faces) and a
summary naming the worst faces and where they are.

    rep = by_face(cage, mesh=concept_mesh)          # or views=[View, ...]
    rep["faces"]["max"][i]      # largest |gap| on quad i, mm
    rep["worst"]                # [{"face", "max", "at"}...]

Assumption: the limit grid is the sample, so a gap narrower than a quarter of a cage edge
(level 3) can fall between samples.
"""
from __future__ import annotations

import numpy as np


def _normals(L, Q):
    n = np.zeros_like(L)
    fn = np.cross(L[Q[:, 2]] - L[Q[:, 0]], L[Q[:, 3]] - L[Q[:, 1]])
    for k in range(4):
        np.add.at(n, Q[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def by_face(cage, mesh=None, views=None, level=3, worst=8):
    import trimesh
    from scipy.spatial import cKDTree
    from .subd import Hierarchy
    if mesh is None and not views:
        raise ValueError("give a reference mesh or depth views")
    H = Hierarchy(cage, level)
    L = H.limit()
    fq = H.fine.Q
    root = H.root                                  # per fine quad
    m = len(cage.Q)
    out = {"max": np.zeros(m), "mean": np.zeros(m), "signed": np.zeros(m), "n": np.zeros(m, int)}
    per_vertex = {}

    def accumulate(vals, mask, key):
        """vals per fine vertex -> per cage face via the fine quads' corners."""
        r = np.repeat(root, 4)
        v = fq.ravel()
        ok = mask[v]
        absv = np.zeros(m)
        np.maximum.at(absv, r[ok], np.abs(vals[v][ok]))
        s = np.bincount(r[ok], weights=vals[v][ok], minlength=m)
        c = np.bincount(r[ok], minlength=m)
        return absv, s / np.maximum(c, 1), c

    rep = {"cageFaces": int(m), "level": level}
    gap = np.zeros(len(L))
    seen = np.zeros(len(L), bool)
    if mesh is not None:
        d = np.abs(trimesh.proximity.closest_point(mesh, L)[1])
        if mesh.is_watertight:
            d = -trimesh.proximity.signed_distance(mesh, L)         # positive: outside the reference
        gap, seen = d, np.ones(len(L), bool)
        rep["reference"] = "mesh" + (" (signed)" if mesh.is_watertight else " (unsigned)")
        # the reference's own samples: how far each is from the cage, filed under the nearest face's quad
        S = mesh.sample(min(20000, max(2000, 20 * len(L) // 10)))
        tree = cKDTree(L)
        dd, j = tree.query(S)
        rv = np.repeat(root, 4)
        vert_root = np.zeros(len(L), int)
        vert_root[fq.ravel()] = rv
        miss = np.zeros(m)
        np.maximum.at(miss, vert_root[j], dd)
        out["referenceMiss"] = miss
    else:
        N = _normals(L, fq)
        res = np.full(len(L), np.nan)
        for w in views:
            d_, u, v = w.axes()
            q = L - np.asarray(w.origin, float)
            jj = np.rint((q @ u) / w.pixel).astype(int)
            ii = np.rint((q @ v) / w.pixel).astype(int)
            Hh, Ww = w.depth.shape
            inside = (ii >= 0) & (ii < Hh) & (jj >= 0) & (jj < Ww)
            z = w.depth[np.clip(ii, 0, Hh - 1), np.clip(jj, 0, Ww - 1)]
            ok = inside & ~np.isnan(z) & ((N @ d_) < -0.3)           # the surface faces this camera
            r = (q @ d_) - z                                          # beyond the picture's skin = farther from the camera
            take = ok & np.isnan(res)
            res[take] = -r[take]                                      # positive: the cage is nearer the camera than the picture
        seen = ~np.isnan(res)
        gap = np.where(seen, res, 0.0)
        rep["reference"] = f"{len(views)} depth view(s) (signed along the ray)"
    a, s, c = accumulate(gap, seen, "gap")
    out["max"], out["signed"], out["n"] = a, s, c
    _, mean, _ = accumulate(np.abs(gap), seen, "abs")
    out["mean"] = mean
    cent = L[fq].mean(1)
    fc = np.zeros((m, 3))
    np.add.at(fc, root, cent)
    fc /= np.maximum(np.bincount(root, minlength=m), 1)[:, None]
    order = np.argsort(-out["max"])[:worst]
    rep["faces"] = {k: v for k, v in out.items()}
    rep["centres"] = fc
    rep["worst"] = [{"face": int(i), "max": round(float(out["max"][i]), 4), "at": fc[i].round(3).tolist()} for i in order]
    rep["max"] = float(out["max"].max())
    rep["p99"] = float(np.percentile(np.abs(gap[seen]), 99)) if seen.any() else 0.0
    return rep
