"""Crease pairs for a SubD cage from the hard edges of the mesh it was made from.

An automatic quad remesh knows nothing about sharp edges, so the cage rounds them
(1.65 mm off on a mouse shell). `sharp_pairs(cage, mesh)` finds the source mesh's
hard edges (dihedral angle over `angle` degrees) and returns the cage edges that run
along them, as vertex pairs for `Cage(V, Q, sharp=pairs)`:

    pairs, rep = sharp_pairs(cage, mesh)
    cage = Cage(cage.V, cage.Q, sharp=pairs)

A cage edge qualifies when its midpoint lies within `reach` x its length of a hard
edge, both its ends within 1.5 x that, and it runs within `parallel` degrees of that
hard edge (a neighbouring row across it, or an edge crossing it, does not). Chains of
a single qualifying edge are dropped (a crease is a line, not a speck). Then
`min_chain` drops chains shorter than that many edges (fragments); `snap=True` also returns the cage with the crease vertices moved onto the hard edges
(`snapped`): without it a creased cage still sits where the remesher left it.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _hard_samples(mesh, angle, step):
    """Points along the mesh's hard edges every `step` mm, with each edge's direction."""
    ang = np.degrees(mesh.face_adjacency_angles)
    e = mesh.face_adjacency_edges[ang > angle]
    if not len(e):
        return np.zeros((0, 3)), np.zeros((0, 3))
    A, B = mesh.vertices[e[:, 0]], mesh.vertices[e[:, 1]]
    L = np.linalg.norm(B - A, axis=1)
    n = np.maximum(np.ceil(L / step).astype(int), 1) + 1
    t = np.concatenate([np.linspace(0, 1, k) for k in n])
    i = np.repeat(np.arange(len(e)), n)
    P = A[i] + (B - A)[i] * t[:, None]
    D = (B - A)[i] / L[i][:, None]
    return P, D


def sharp_pairs(cage, mesh, angle=30.0, reach=0.4, parallel=30.0, snap=False, min_chain=1):
    """(pairs, report[, snapped cage]). `cage`: subd.Cage; `mesh`: trimesh of the source."""
    E = cage.E
    P0, P1 = cage.V[E[:, 0]], cage.V[E[:, 1]]
    el = np.linalg.norm(P1 - P0, axis=1)
    h = float(np.median(el))
    S, D = _hard_samples(mesh, angle, h / 6)
    rep = {"hardEdgePoints": int(len(S)), "edgeLength": h}
    if not len(S):
        return np.zeros((0, 2), np.int64), {**rep, "pairs": 0}
    tr = cKDTree(S)
    M = (P0 + P1) / 2
    dm, im = tr.query(M)
    d0, _ = tr.query(P0)
    d1, _ = tr.query(P1)
    u = (P1 - P0) / np.maximum(el, 1e-300)[:, None]
    par = np.abs(np.einsum("ij,ij->i", u, D[im])) >= np.cos(np.radians(parallel))
    ok = (dm <= reach * el) & (d0 <= 1.5 * reach * el) & (d1 <= 1.5 * reach * el) & par
    # single edges that touch no other qualifying edge are specks
    deg = np.bincount(E[ok].ravel(), minlength=cage.n)
    ok &= (deg[E[:, 0]] > 1) | (deg[E[:, 1]] > 1)
    pairs = E[ok]
    if min_chain > 1 and len(pairs):
        # chains shorter than `min_chain` edges are fragments of a fillet's dihedral, not a crease line
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(cage.n, cage.n))
        _, lab = connected_components(A, directed=False)
        edges_per = np.bincount(lab[pairs[:, 0]])
        pairs = pairs[edges_per[lab[pairs[:, 0]]] >= min_chain]
    rep.update({"pairs": int(len(pairs)), "worstOffset": float(np.max(dm[ok])) if ok.any() else 0.0})
    if not snap:
        return pairs, rep
    from .subd import Cage
    V = cage.V.copy()
    vs = np.unique(pairs)
    if len(vs):
        _, j = tr.query(V[vs])
        V[vs] = S[j]
    return pairs, rep, Cage(V, cage.Q, sharp=pairs)
