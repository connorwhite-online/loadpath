"""The smooth surface a CAD mesh's flat facets were cut from.

A tessellated CAD part has its corner points on the designer's surface and its facets inside it, by up to the exporter's
chord error. A surface fitted to the facets copies them: on the Ploopy mouse's shells that error is only 0.01 mm RMS, but
in zebra stripes every triangle showed. So before anything is fitted, each point of the remeshed skin moves along its
normal to where

- the CAD mesh's own corner points are met (to `MET`),
- it has moved no more than the facet it lay on can sag, as that facet's turn to the next ones says (three times that at the
  very most: without the limit 2526 of the button cover's points went further, one of them 0.18 mm off the designer's surface), and
- the curvature changes as slowly as it can, relative to the curvature there.

Each is a square of a number near one, so none is weighted against another. Flats stay. Sharp lines are curves cut into
chords just the same, and go back onto those first (`bowed`): a skin held to the chords ripples in from its edge. On the
mouse's three shells the chords' middles then lie 0.0049, 0.0070 and 0.0016 mm RMS off the designer's edges in place of
0.0115, 0.0114 and 0.0022. The rest was checked against the designer's own surfaces of that mouse's cover and top shell,
over 1 mm from any edge: the skins' median error in direction goes from 0.20 to 0.10 degrees and in place from 0.012 to
0.007 mm RMS (docs/development-notes/TRUTH-EVALS.md); and against a sphere's in tests/test_creasedread.py. Tried and worse: a quadric through each point's two rings in place of the cotangent
mean curvature (0.17 degrees), and one vote a facet in place of one a point (0.06 mm off at p99).
"""
from __future__ import annotations

import numpy as np

MET = 1e-3           # mm: how near the CAD mesh's corner points lie to the surface (files are rounded to about that)
SLIVER = 0.1         # of an even triangle's area for its sides: below it the cotangents drown out the neighbours'


def normals(V, F):
    n, f = np.zeros(V.shape), np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def sag(m, sharp):
    """How far each facet of the CAD mesh m may lie inside the surface, and the curvature there: it turns by the angle to
    the next facet over its own height above that side, an arc on that chord."""
    on = np.flatnonzero(~sharp & (m.length > 0))
    deep, bent, over = (np.zeros(len(m.F)) for _ in range(3))
    apart = np.maximum(m.area[m.f[on]].sum(1) / m.length[on], 1e-9)
    for f in m.f[on].T:
        np.maximum.at(deep, f, 2 * m.area[f] / m.length[on] * m.angle[on] / 8)
        np.add.at(bent, f, m.length[on] * m.angle[on] ** 2 / apart)
        np.add.at(over, f, m.length[on] * apart)
    return np.maximum(deep, MET), np.sqrt(bent / np.maximum(over, 1e-30))


def bowed(cad, sharp, corner, sigma, X):
    """Points X of the CAD mesh's sharp lines moved off their chords onto the curves they were cut from. Where two chords
    meet they turn by half of what each one's arc does, corners (a turn over `corner`, a fork) aside: that leaves one number
    a line free, set by the least change in how far they bow out. So a straight side between two arcs stays straight. No
    exporter lets a chord bow out over three times as far as the next ones, or all on the whole (`sigma`, RMS): it ends in a corner;
    and so has a line that turns at one point more than twice what it does at the next ones (an arc's ends turn half)."""
    import igl
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    e = cad.u[sharp & (cad.length > 0)].astype(np.int64)
    if not len(e) or not len(X):
        return X
    way = cad.V[e[:, 1]] - cad.V[e[:, 0]]
    long = np.linalg.norm(way, axis=1)
    way /= long[:, None]
    by = np.argsort(e.ravel(), kind="stable")
    _, first, count = np.unique(e.ravel()[by], return_index=True, return_counts=True)
    a, b = by[first[count == 2]], by[first[count == 2] + 1]                  # the two chords' ends at each point of a line
    into, out = way[a // 2] * np.where(a % 2, 1, -1)[:, None], way[b // 2] * np.where(b % 2, -1, 1)[:, None]
    on = (into * out).sum(1) > np.cos(corner)
    on_a, on_b = a[on] % 2, b[on] % 2
    a, b, turn, i = a[on] // 2, b[on] // 2, (out - into)[on], np.arange(on.sum())
    turn *= 1 / np.sinc(np.arcsin(np.linalg.norm(turn, axis=1, keepdims=True) / 2) / np.pi)        # the arc, not its chord
    near = np.minimum(long[a], long[b]) ** 2 / 8

    def rows(p, q):
        return sp.csr_matrix((np.r_[p, q], (np.r_[i, i], np.r_[a, b])), (len(i), len(e)))

    T, S = rows(long[a] / 2, long[b] / 2), rows(near, -near)
    most = np.linalg.norm(turn, axis=1)
    beside = np.zeros((len(e), 2))                       # the turns at a chord's two ends
    beside[a, on_a], beside[b, on_b] = most, most
    lone = most > 2 * np.maximum(beside[a, 1 - on_a], beside[b, 1 - on_b]) + MET
    line = np.where(lone, 0.0, 1.0)
    for _ in range(len(i) + 1):
        T1, S1 = sp.diags(line / MET) @ T, sp.diags(line) @ S
        bend = spsolve((T1.T @ T1 + S1.T @ S1 + sp.diags(long ** 4 / 64)).tocsc(), T1.T @ turn / MET).reshape(-1, 3)
        bow, next_ = np.linalg.norm(bend, axis=1) * long ** 2 / 8, np.zeros(len(e))
        np.maximum.at(next_, np.r_[a, b], np.r_[bow[b], bow[a]])
        far = (bow > 3 * np.minimum(next_, sigma)) & (bow > MET)
        sharpest = np.zeros(len(e))
        by = line * most
        np.maximum.at(sharpest, np.r_[a, b], np.r_[by, by])
        new = (line > 0) & ((far[a] & (by == sharpest[a])) | (far[b] & (by == sharpest[b])))
        if not new.any():
            break
        line[new] = 0
    _, k, at = igl.point_mesh_squared_distance(X, cad.V, e)
    s = np.linalg.norm(at - cad.V[e[k, 0]], axis=1)
    return X - (s * (long[k] - s) / 2)[:, None] * bend[k]


def unfacet(cad, sharp, V, F, held, flat, rounds=3):
    """Points V of the remeshed skin (faces F) moved off the facets of the CAD mesh `cad` (its edges `sharp`) onto the
    surface they were cut from, and how far off its facet each may lie. `held`: points on its sharp lines; `flat`: faces read as
    planes; both stay."""
    import igl
    import scipy.sparse as sp

    from .nonlinear import _have_pardiso

    F, n = F.astype(np.int64), len(V)
    deep, bent = sag(cad, sharp)
    d2, on, _ = igl.point_mesh_squared_distance(V, cad.V, cad.F.astype(np.int64))
    s = np.hypot(deep[on], np.sqrt(d2))
    most = 3 * s                                         # a curvature misread asks for more than a facet can sag: `bowed`'s limit
    A = igl.adjacency_matrix(F).astype(float)
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    curve = np.maximum(bent[on], 1 / np.linalg.norm(np.ptp(V, 0)))
    for _ in range(10):                                  # one facet's own turn is a poor reading of the curvature
        curve = (curve + A @ curve) / 2
    free = ~held
    free[F[flat]] = False
    e = np.unique(np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
    W = V
    for _ in range(rounds):
        T, N = W[F], normals(W, F)
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
        told = ~held                                     # where the mesh says what the curvature is
        told[F[4 * np.sqrt(3) * area < SLIVER * ((T - np.roll(T, 1, 1)) ** 2).sum((1, 2))]] = False
        round_ = np.maximum(np.bincount(F.ravel(), np.repeat(area / 3, 3), n), MET ** 2)
        C = igl.cotmatrix(W, F).tocsr()
        C.data = np.nan_to_num(C.data, posinf=0, neginf=0)
        per = sp.diags(told / round_)
        H = per @ sum(sp.diags(N[:, k]) @ C @ sp.diags(N[:, k]) for k in range(3))
        u = e[told[e].all(1)]
        w = np.sqrt(np.maximum(np.asarray(C[u[:, 0], u[:, 1]]).ravel(), MET)) / curve[u].max(1)
        D = sp.csr_matrix((np.r_[w, -w], (np.tile(np.arange(len(u)), 2), u.T.ravel())), (len(u), n))
        R, r = D @ H, D @ (per @ ((C @ W) * N).sum(1))

        d2, f, at = igl.point_mesh_squared_distance(cad.V, W, F)
        q = igl.barycentric_coordinates(at, *(T[f, k].copy(order="C") for k in range(3)))
        g = np.flatnonzero((d2 < (3 * deep.max()) ** 2) & free[F[f]].any(1) & np.isfinite(q).all(1))
        p, q = F[f[g]], np.clip(q[g], 0, 1)
        m = (q[..., None] * N[p]).sum(1)
        m /= np.maximum(np.linalg.norm(m, axis=1), 1e-30)[:, None]
        B = sp.csr_matrix(((q * (N[p] * m[:, None]).sum(2)).ravel(), (np.repeat(np.arange(len(p)), 3), p.ravel())), (len(p), n))
        off = ((cad.V[g] - at[g]) * m).sum(1)

        K = (R.T @ R + B.T @ B / MET ** 2 + sp.diags(1 / s ** 2)).tocsr()[free][:, free]
        b = (B.T @ off / MET ** 2 - R.T @ r - ((W - V) * N).sum(1) / s ** 2)[free]
        K.sort_indices()
        if _have_pardiso():
            from .nonlinear import _Pardiso

            x = _Pardiso(K).solve(b)
        else:
            from scipy.sparse.linalg import spsolve

            x = spsolve(K.tocsc(), b)
        W = W.copy()
        W[free] += x[:, None] * N[free]
        z = ((W - V) * N).sum(1)
        far = free & (np.abs(z) > most)
        W[far] -= (z - most * np.sign(z))[far, None] * N[far]
        free &= ~far
    return W, most


def surface(V, F, sharp_at):
    """Where points lie on the smooth surface the mesh (V, F) approximates: the nearest point of its triangle, lifted half
    way to its corners' tangent planes there, which is exact for a quadric (Boubekeur and Alexa 2008 blend likewise).
    Corners' normals stop at edges that turn more than `sharp_at`."""
    import igl

    F = F.astype(np.int64)
    N = igl.per_corner_normals(V, F, float(np.degrees(sharp_at))).reshape(-1, 3, 3)

    def onto(X):
        _, f, p = igl.point_mesh_squared_distance(np.asarray(X, float).reshape(-1, 3), V, F)
        T = V[F[f]]
        q = np.clip(np.nan_to_num(igl.barycentric_coordinates(p, *(T[:, k].copy(order="C") for k in range(3)))), 0, 1)
        q /= np.maximum(q.sum(1, keepdims=True), 1)      # of a triangle with no area they are any number at all
        up = ((T - p[:, None]) * N[f]).sum(2)
        return p + 0.5 * ((q * up)[..., None] * N[f]).sum(1)

    return onto
