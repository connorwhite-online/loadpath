"""How even the generated surface of a finished part is, and where it is not.

A surface that runs on smoothly keeps, at every point, the direction its
neighbourhood averages to; a ripple, a chip, a torn edge or a sudden change
of curvature turns it off that direction. `read` measures the turn, in
degrees, over a length of half the thinnest member, everywhere further than
that from a drawn face, a keep-out or the limit of the design space (drawn
edges are meant; the seams at them are transitions.py's to read).

`reconstruct` reads every part it makes, and the spots are findings in a run's
surface block (surfaceread.py). Read 2026-12-31 on four eval parts, before and after
fairform.py: unevenness 4.3 to 2.7, 7.6 to 6.0, 5.2 to 3.2 and 3.5 to 1.9
degrees, spots 1 to 0, 5 to 5 (pits behind the arm link's boss), 3 to 0 and 2
to 0. A designer's part reads 4 to 19: its own edges count, so this is for
generated surface only.

`facets` reads what that leaves out, on any mesh: raw facets, bare triangles that meet
at sharp angles, as on a stub's end or a torn edge beside a keep-out. Nobody
draws those: a drawn edge parts two smooth faces or flats, a raw patch is
all edge. Read 2027-01-01 on 25 designers' files (evals/truth, meshed to 0.01 mm
and 0.1 rad): none, and under the limits at most 14 triangles in 0.03 mm^2 or 5 in
0.07. Seven of them meshed ten and twenty times coarser: a lens holder's fine thread
and one corner of a robot arm then read raw, as they look. Our coarse parts: none on
ten bell cranks, hooks and brackets, 17 to 53 triangles in one patch on the arm links
and motor mounts.
"""
from __future__ import annotations

import numpy as np

from .fairform import _averaging, cotan, normals


ROUGH = 8.0    # degrees: seen as a wobble in a reflection; what a smooth form's own changes of curvature seldom pass
SPOT = 15.0    # degrees: a pinch, a chip or a torn edge (the surface folds by about twice this)

SHARP = 20.0   # degrees between two facets: over what a tessellated round turns, so an edge
RAW = 4        # bare triangles that touch: a raw patch (twice the most on a designer's part)
SEEN = 0.1     # mm^2: a patch smaller than this is under a nozzle's width across
ONE = 4.0      # mm^2: a larger triangle is a face somebody may have drawn
ON = 0.03      # mm from a drawn shape: the facets are that shape's own (a knurl, a low-poly outside)


def tilt(V, F, length):
    """(degrees each vertex normal stands off the average of those within about `length`, vertex areas)"""
    K, m = cotan(V, F)
    n = normals(V, F)
    a = _averaging(K, m[:, None], length)(n)
    a /= np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n, a), -1.0, 1.0))), m


def read(study, mesh, member, worst=5):
    """{"unevenness": rms degrees over the generated surface, "rough": share
    of it past ROUGH, "area": mm^2 read, "spots": [{at, degrees}] worst first,
    each past SPOT}, or {} where nothing of the part is generated. `member`:
    the thinnest member, mm."""
    from .meshfair import free_distance

    m = mesh.copy()
    m.merge_vertices()
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    length = 0.5 * float(member)
    drawn = [r.shape for r in list(study.preserve) + list(study.keep_out)] + list(study.design_space)
    free = free_distance(V, drawn) > 2.0 * length
    if not free.any():
        return {}
    t, area = tilt(V, F, length)
    t, area = np.where(free, t, 0.0), np.where(free, area, 0.0)
    total = area.sum()
    out = {"unevenness": round(float(np.sqrt((area * t ** 2).sum() / total)), 2),
           "rough": round(float(area[t > ROUGH].sum() / total), 4), "area": round(float(total), 1), "spots": []}
    while len(out["spots"]) < worst and t.max() > SPOT:
        i = int(t.argmax())
        out["spots"].append({"at": np.round(V[i], 2).tolist(), "degrees": round(float(t[i]), 1)})
        t[np.linalg.norm(V - V[i], axis=1) < 6.0 * length] = 0.0
    return out


def _groups(pairs, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    return connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]


def facets(mesh, drawn=()):
    """Raw patches of a mesh with merged vertices, largest first: [{"at", "facets": how many bare triangles touch there,
    "area": mm^2, "degrees": the sharpest angle between two}]. `drawn`: shapes whose own facets don't count."""
    from .shapes import MeshShape

    pairs, turn = np.asarray(mesh.face_adjacency), np.degrees(np.asarray(mesh.face_adjacency_angles))
    A, n = np.asarray(mesh.area_faces), len(mesh.faces)
    if not len(pairs):
        return []
    face = _groups(pairs[turn < SHARP], n)               # what runs on without an edge
    count, area = np.bincount(face), np.bincount(face, A)
    bent = np.zeros(len(count), bool)                    # (two triangles in one plane are a drawn four-sided face)
    bent[face[pairs[(turn < SHARP) & (turn > 0.5), 0]]] = True
    bare = (((count == 1) | (count <= 3) & bent) & (area > 1e-3) & (area < ONE))[face]
    touch = bare[pairs].all(1)
    patch, out = _groups(pairs[touch], n), []
    for p in np.flatnonzero(np.bincount(patch[bare], minlength=1) >= RAW):
        i = np.flatnonzero(bare & (patch == p))
        P = np.concatenate([mesh.triangles[i], mesh.triangles_center[i][:, None]], axis=1).reshape(-1, 3)      # corners and middles
        for shape in drawn if A[i].sum() >= SEEN else ():
            # (a mesh: to its faces. Its grid is a fraction of a cell off, and only the side is not wanted here)
            d = shape.exact_sdf(P, grid_sign=np.full(len(P), 1e9)) if isinstance(shape, MeshShape) else shape.sdf(P)
            own = np.abs(d).reshape(-1, 4).max(1) <= ON
            i, P = i[~own], P[np.repeat(~own, 4)]
            if len(i) < RAW:
                break
        some = len(np.unique(face[i]))
        if some >= RAW and A[i].sum() >= SEEN:
            at = mesh.triangles_center[i]
            mid = at[np.linalg.norm(at - at.mean(0), axis=1).argmin()]
            out.append({"at": np.round(mid, 2).tolist(), "facets": some, "area": round(float(A[i].sum()), 2),
                        "degrees": round(float(turn[touch & (patch[pairs[:, 0]] == p)].max()))})
    return sorted(out, key=lambda r: -r["facets"])
