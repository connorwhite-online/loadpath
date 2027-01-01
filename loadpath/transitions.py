"""Does the grown body meet the kept regions cleanly? `verify` proves a kept pad, boss or ring is there; this reads the joint round it.

    python -m loadpath.transitions study.json part.stl     exit 1 if a joint fails

Three readings fail a region (`transitions`):

- ragged: walk every edge of the drawn region and measure how far in from it the grown cover starts (its land). A drawn joint is flush,
  or keeps one land, or stops at a rib. Where the land wanders by more than DETAIL within SPAN the cover's edge is torn: a row of
  small steps on a face that takes a bearing or a washer, each one a notch and a place powder or a support stays.
- torn: grown surface broken into chips, faces smaller than the thinnest wall the process forms, squared, joined to one another in a patch.
  No process makes them as drawn, so what comes out there is not the part that was checked.
- bare plate: a flat kept plate standing past the body, with nothing on its back, further than it can carry its own load as a
  cantilever: t sqrt(strength / (3 SF p)), the rule that sizes a steel column's base plate (EN 1993-1-8, 6.2.5). p is the load the study puts
  on the region, spread evenly. Every bare plate is reported with its grams, because the pad could have been drawn smaller.

What is not failed, because good designers do it: a sharp inside corner (verify reports crease length), a flat bolt or sealing face, a flange
that stands bare, a body wider than its pad, a rim thinner than the process's safe wall (`thinRim`, reported in mm2). On 16 designers' parts
(the open sources of evals/truth, up to three mounting faces of each declared kept) backs stood 0 to 100% bare and thin rims ran to 29 mm2,
so neither says a joint is bad. Reach against load does.

Checked on 2026-12-31 against those parts and 32 readings of our own, every failure looked at in close-up. Ragged share of a region's edges:
designers' 0 to 5%; ours up to 58% (a bell crank's pivot). From 0.17 up the edge is plainly torn or stepped in the picture. Between 0.10 and
0.17 most are a crescent where the cover runs out thin onto the face, which is worth a look and may be acceptable. Biggest patch of chips:
designers' 8 (a hinge's details), ours 5, and 18 on a handlebar mount cut by a scanned keep-out: TORN rests on that one bad part. A
seventeenth designer's part read 23%: the split into kept and grown had cut its screw thread, so its drawn edge was the ragged thing.

Assumed: room for a body beside an edge means 1 mm off the face is inside the design space and outside every keep-out, and a load that
is put on a bore through a plate, not on the plate, sets no pressure (the reach is then reported, not judged).
"""
from __future__ import annotations

import numpy as np

STEP = 0.5               # mm between readings on a kept face
WALK = 0.25              # mm between readings along an edge
OFF = 0.25               # mm off a drawn face a reading starts: past the mesh's own error there
SAME_FACE = 30.0         # degrees between neighbouring facets of one face
REACH = 3.0              # mm: a land wider than this is a face left clear, not an edge
SPAN = 1.5               # mm along the edge a land is judged over
DETAIL = 0.3             # mm: three SLS or FDM layers; a mesh facet's own chord stays under it
RAGGED = 0.10            # share of a region's edges: twice the worst designer's part
LEAST = 5.0              # mm of ragged edge below which a share means nothing (a small boss's whole rim is about 20)
TORN = 10                # chips in one patch: the most on a designer's part is 8
WALL = 0.8               # mm, for a study with no process: the thinnest wall powder beds make


class _Rays:
    """First surface met by rays through a closed mesh."""

    def __init__(self, mesh):
        from embreex import mesh_construction as mc
        from embreex import rtcore_scene as rs

        self.n, self.scene = mesh.face_normals, rs.EmbreeScene()
        mc.TriangleMesh(self.scene, mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32))

    def __call__(self, origin, along):
        """(distance to the surface, whether the ray started inside)"""
        r = self.scene.run(np.asarray(origin, np.float32), np.asarray(along, np.float32), output=True)
        f = np.asarray(r["primID"]).astype(int)
        out = np.einsum("ij,ij->i", self.n[np.maximum(f, 0)], along) > 0
        return np.where(f >= 0, np.asarray(r["tfar"], float), np.inf), (f >= 0) & out


def _groups(pairs, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    return connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]


def _faces(mesh):
    """Which face of the solid (facets joined by gentle steps) each facet is on."""
    return _groups(mesh.face_adjacency[mesh.face_adjacency_angles < np.radians(SAME_FACE)], len(mesh.faces))


def _nearest(study, points):
    """(index of the nearest kept region, distance to its surface)"""
    d = np.array([np.abs(r.shape.sdf(points)) for r in study.preserve])
    return d.argmin(0), d.min(0)


def _room(study, points):
    ok = np.min([s.sdf(points) for s in study.design_space], axis=0) < 0
    for r in study.keep_out:
        k = np.flatnonzero(ok)
        ok[k] = ~_inside(r.shape, points[k])
    return ok


def _inside(shape, points):
    """Which points are in a keep-out. A mesh on its way in (`shapes.Sweep`) passes a point if it is met from there, looking back along
    the way, within its length, or the point is in the part: as drawn, where the sweep's distance grid is up to 0.07 mm off and took most of
    the time this reading needs on a product of many parts."""
    mesh, off = shape._mesh_base() if hasattr(shape, "_mesh_base") else (None, None)
    if mesh is None:
        return shape.sdf(points) <= 0
    far, within = _Rays(mesh.mesh)(points - off, np.tile(-shape.direction, (len(points), 1))) if len(points) else (np.zeros(0), np.zeros(0, bool))
    return within | (far <= shape.length)


def _edges(study, kept, face, part):
    """Every edge of the kept faces read from both sides: point, normal, inward sense, face, length, land."""
    from scipy.spatial import cKDTree

    adj = kept.face_adjacency
    k = face[adj[:, 0]] != face[adj[:, 1]]
    rows = []
    V, up_, mid = np.asarray(kept.vertices), np.asarray(kept.face_normals), np.asarray(kept.triangles_center)
    for pair, (v0, v1) in zip(adj[k], kept.face_adjacency_edges[k]):
        q0, d = V[v0], V[v1] - V[v0]
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        n = max(1, int(round(L / WALK)))
        q = q0 + ((np.arange(n) + 0.5) / n)[:, None] * d
        for f in pair:
            up = up_[f]
            into = np.cross(up, d / L)
            into = into if (mid[f] - q0) @ into > 0 else -into
            rows.append((q, np.tile(up, (n, 1)), np.tile(into, (n, 1)), np.full(n, face[f]), np.full(n, L / n)))
    if not rows:
        return None
    Q, N, D, F, W = (np.concatenate(x) for x in zip(*rows))
    ok = _room(study, Q + 0.8 * D + 1.0 * N)
    Q, N, D, F, W = Q[ok], N[ok], D[ok], F[ok], W[ok]
    land, todo = np.full(len(Q), REACH + 0.1), np.arange(len(Q))
    for w in np.arange(0.1, REACH + 0.01, 0.1):
        _, inside = part(Q[todo] + w * D[todo] + OFF * N[todo], N[todo])
        land[todo[inside]] = w
        todo = todo[~inside]
    land[land < 0.15] = 0.0
    ragged = np.zeros(len(Q), bool)
    for f in np.unique(F):
        k = np.flatnonzero(F == f)
        near = cKDTree(Q[k]).query_pairs(SPAN, output_type="ndarray")
        near = near[np.einsum("ij,ij->i", D[k][near[:, 0]], D[k][near[:, 1]]) > 0.95]      # the same side, not round a corner
        lo = land[k].copy()
        hi = np.where(lo > REACH, -np.inf, lo)           # covered to clear at one step is where a rib or the body ends, so clear does not count
        for a, b in (near.T, near.T[::-1]):
            np.minimum.at(lo, a, land[k][b])
            np.maximum.at(hi, a, np.where(land[k][b] > REACH, -np.inf, land[k][b]))
        ragged[k] = (land[k] > 0) & (land[k] <= REACH) & (hi - lo > DETAIL)
    return Q, N, F, W, ragged


def _chips(study, mesh, wall):
    """Facets of the part within REACH of a kept region that belong to a chip, and the chips in the patch each is in."""
    face = _faces(mesh)
    n = face.max() + 1
    area = np.bincount(face, mesh.area_faces, n)
    chip = area < wall ** 2
    pairs = face[mesh.face_adjacency]
    patch = _groups(pairs[(pairs[:, 0] != pairs[:, 1]) & chip[pairs].all(1)], n)
    size = np.bincount(patch, chip & (area > DETAIL ** 2), n)[patch]      # specks a fine mesh leaves join chips but are none
    rid, d = _nearest(study, mesh.triangles_center)
    k = np.flatnonzero(chip[face] & (d < REACH))
    return k, rid[k], size[face[k]].astype(int)


def _thin(study, mesh, wall, seed=0):
    """mm2 of grown surface within REACH of each kept region with less than `wall` between it and the surface behind."""
    import trimesh

    P, fi = trimesh.sample.sample_surface(mesh, int(min(200_000, mesh.area / 0.1)), seed=seed)
    P, N = np.asarray(P), mesh.face_normals[fi]
    rid, d = _nearest(study, P)
    k = (d < REACH) & (d > 0.05)                         # off the drawn faces themselves
    r = _Rays(mesh).scene.run(np.asarray(P[k] - 0.01 * N[k], np.float32), np.asarray(-N[k], np.float32), output=True)
    f, t = np.asarray(r["primID"]).astype(int), np.asarray(r["tfar"], float)
    back = np.einsum("ij,ij->i", mesh.face_normals[np.maximum(f, 0)], N[k]) < -0.9      # a wall, not the edge of a wedge
    thin = (f >= 0) & back & (t > 0.02) & (t < 0.9 * wall)
    return np.bincount(rid[k][thin], minlength=len(study.preserve)) * mesh.area / len(P)


def _pressure(study, region, n, area):
    """MPa the worst load case puts on a kept face, along its normal, from the loads placed on the region itself."""
    return max((abs(sum(float(np.dot(q.force, n)) for q in c.loads if q.region == region.id)) / area
                for c in study.load_cases), default=0.0)


def _plates(study, kept, face, part, seed=0):
    """Flat kept faces whose plate is thinner than half its width: how much of the back stands bare, how far out, and how far it may."""
    import trimesh
    from scipy.spatial import cKDTree

    n = int(min(150_000, kept.area / STEP ** 2))
    P, fi = trimesh.sample.sample_surface(kept, n, seed=seed)
    P, N, F = np.asarray(P), kept.face_normals[fi], face[fi]
    each = kept.area / n
    thick = _Rays(kept)(P - OFF * N, -N)[0] + OFF
    covered = part(P + OFF * N, N)[1]
    room, rid = _room(study, P + N), _nearest(study, P)[0]
    sf, mat, out = study.goal.safety_factor or 1.0, study.material, []
    for f in np.unique(F):
        k = np.flatnonzero(F == f)
        nn, area, t = N[k].mean(0), len(k) * each, float(np.median(thick[k]))
        if np.abs(N[k] - nn).max() > 0.02 or 4 * t * t > area or room[k].mean() < 0.5:
            continue
        k = k[room[k]]
        b, c = k[~covered[k]], k[covered[k]]
        if len(b) * each < t * t or not len(c):          # all covered, or a plate held only by its edges, which this rule does not size
            continue
        r = study.preserve[np.bincount(rid[k]).argmax()]
        if r.id == "skin":                               # a shell is the body, held all round: not a pad standing out past one
            continue
        p = _pressure(study, r, nn, area)
        d, far = cKDTree(P[c]).query(P[b])[0], None
        if p > 0:
            far = t * float(np.sqrt(mat.strength / (3 * sf * p)))
        out.append({"region": r.id, "thickness": round(t, 2), "bareArea": round(len(b) * each, 1), "bareShare": round(len(b) / len(k), 2),
                    "bareGrams": round(len(b) * each * t * mat.density / 1000, 2), "reach": round(float(d.max()), 1),
                    "carries": None if far is None else round(far, 1), "at": P[b[d.argmax()]].round(2).tolist()})
    return out


def transitions(study, mesh) -> dict:
    """The joint round every kept region of `study` on the finished `mesh`: {"ok", "regions": [...], "worst"}. `at` is where
    a region reads worst: point a close-up there."""
    from scipy.spatial import cKDTree

    from .shapes import trimesh_from_manifold
    from .verify import drawn_kept

    kept = drawn_kept(study)
    if kept is None or kept.is_empty():
        return {"ok": True, "regions": [], "worst": None, "note": "the study keeps no region"}
    kept = trimesh_from_manifold(kept)
    kept.merge_vertices()
    mesh = mesh.copy()
    mesh.merge_vertices()
    wall = float(getattr(study.process, "min_feature", None) or WALL)
    face, part = _faces(kept), _Rays(mesh)
    edges = _edges(study, kept, face, part)
    ck, crid, csize = _chips(study, mesh, wall)
    plates, thin = _plates(study, kept, face, part), _thin(study, mesh, wall)
    erid = _nearest(study, edges[0])[0] if edges is not None and len(edges[0]) else None
    out = []
    for i, r in enumerate(study.preserve):
        total = bad = 0.0
        where = np.zeros((0, 3))
        if erid is not None:
            Q, _, _, W, ragged = edges
            k = erid == i
            total, bad, where = float(W[k].sum()), float(W[k & ragged].sum()), Q[k & ragged]
        c = ck[(crid == i) & (csize >= TORN)]
        row = {"region": r.id, "edge": round(total, 1), "ragged": round(bad, 1), "raggedShare": round(bad / total, 3) if total else 0.0,
               "tornArea": round(float(mesh.area_faces[c].sum()), 1), "tornPatch": int(csize[crid == i].max(initial=0)),
               "thinRim": round(float(thin[i]), 1),
               "barePlates": [{k: v for k, v in p.items() if k != "region"} for p in plates if p["region"] == r.id]}
        why = []
        if row["raggedShare"] > RAGGED and bad > LEAST:
            why.append(f"ragged edge: {bad:.0f} of {total:.0f} mm where the body's edge on the drawn face wanders by over {DETAIL} mm")
        if len(c):
            why.append(f"torn surface: {row['tornArea']:.0f} mm2 of joined chips, each smaller than the {wall:g} mm wall the process forms")
        for p in row["barePlates"]:
            if p["carries"] is not None and p["reach"] > p["carries"]:
                why.append(f"bare plate: {p['thickness']:g} mm thick, {p['reach']:g} mm past the body, and carries its load over {p['carries']:g}")
        row["ok"], row["why"] = not why, why
        q = np.concatenate([where, mesh.triangles_center[c]])
        row["at"] = q[np.argmax([len(x) for x in cKDTree(q).query_ball_point(q, 6.0)])].round(1).tolist() if len(q) else None
        out.append(row)
    worst = max(out, key=lambda x: (not x["ok"], x["raggedShare"] + x["tornArea"] / max(x["edge"], 1.0)))
    return {"ok": all(x["ok"] for x in out), "regions": out, "worst": worst["region"]}


def main(argv=None) -> int:
    import argparse
    import json
    import os

    import trimesh

    from .spec import study_from_dict

    a = argparse.ArgumentParser(prog="python -m loadpath.transitions", description=__doc__.splitlines()[0])
    a.add_argument("study")
    a.add_argument("part")
    a = a.parse_args(argv)
    with open(a.study) as fh:
        study = study_from_dict(json.load(fh), base_dir=os.path.dirname(a.study))
    rep = transitions(study, trimesh.load(a.part, force="mesh"))
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
