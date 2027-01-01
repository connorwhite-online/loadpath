"""Which triangles of a mesh lie on a real flat face (a coplanar region wider than 1% of the part), cached beside it. Those
shade with their own plane's normal; everything else keeps the mesh's smooth normals. No vertex moves."""
import os, numpy as np, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def flat_mask(path):
    c = path + '.flat.npy'
    if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(path): return np.load(c)
    raw = trimesh.load(path, process=False); n = len(raw.faces); m = trimesh.Trimesh(*_weld(raw), process=False)
    a = m.area_faces; P = m.triangles; N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
    A = m.face_adjacency; E = m.face_adjacency_edges; opp = m.face_adjacency_unshared; size = m.extents.max()
    d = np.abs(((m.vertices[opp[:, 1]] - m.vertices[E[:, 0]]) * N[A[:, 0]]).sum(1)); d2 = np.abs(((m.vertices[opp[:, 0]] - m.vertices[E[:, 0]]) * N[A[:, 1]]).sum(1))
    dot = (N[A[:, 0]] * N[A[:, 1]]).sum(1); thin = np.minimum(a[A[:, 0]], a[A[:, 1]]) < 1e-9 * size ** 2
    ok = ((dot > 1 - 2e-7) | (thin & (np.minimum(d, d2) < 2e-6 * size))) & (np.minimum(d, d2) < 2e-5 * size)
    k, lab = connected_components(coo_matrix((np.ones(ok.sum()), A[ok].T), (n, n)), directed=False)
    area = np.bincount(lab, a, k); L = np.linalg.norm(m.vertices[E[:, 0]] - m.vertices[E[:, 1]], axis=1); b = lab[A[:, 0]] != lab[A[:, 1]]
    per = np.bincount(lab[A[b, 0]], L[b], k) + np.bincount(lab[A[b, 1]], L[b], k)
    r = (4 * area / np.maximum(per, 1e-9) > .008 * size) & (area > 2e-4 * size ** 2); mask = r[lab]
    for g in np.nonzero(r)[0]:                             # every other sliver lying in the same plane belongs to that face too
        i = np.nonzero(lab == g)[0][np.argmax(a[lab == g])]; near = (np.abs((P - P[i, 0]) @ N[i]) < 2e-6 * size).all(1); mask |= near
    np.save(c, mask); return mask
def _weld(raw):
    v, i = np.unique(raw.vertices, axis=0, return_inverse=True); return v, i.reshape(-1)[raw.faces]
