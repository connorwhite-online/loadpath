"""The generated surface as the zero level of one spline field: curvature
that is continuous by construction (G2), and a way to read that it is.

`fairform` evens the curvature of a mesh; what it leaves is still a set of
points. Here the signed distance to that mesh, low-passed over about a
triangle's length, becomes the coefficients of a tricubic B-spline (`fit`).
Such a field has continuous second derivatives, and a level set of it with a
gradient that does not vanish has continuous curvature. The mesh's vertices
are put onto that level (`Field.project`), so triangles and topology stay and
only the surface they lie on changes.

A low-pass takes something off anything curved. What it took is put back
once (f + G(d - f), G the average), which leaves a rod's radius short by the
fourth order of width over radius. The width is a third of the thinnest half
thickness at most, so the average does not reach over a member's middle,
where a distance field has a crease.

`read` proves the claim instead of assuming it: normal curvature along random
directions at two points a step apart, for a step, half and a quarter of it.
On a G2 surface the difference goes down with the step; what is left when it
is taken to no step at all is a jump. The method is the hero arm's (g2.py and
curv.py by the arm renders, 2026-12-31), without its drawn shapes: here the
fillets to those are in the mesh already and the exact cuts come after.

Half of what looked rough was the triangles themselves: a strut a few cells
thick had some twelve round it. So `settle` also cuts the edges the surface
turns along, and the new vertices are points of the field, not of the old
facets.

Checked 2027-01-01 on one saved field each, off and on: safety factor bell
crank 4.74 and 4.71, motor mount 7.04 and 7.02, arm link 7.03 and 7.10, GE's
engine bracket (12% of its box, 25,000 elements) 2.98 and 3.02, mass within
0.1%; 99% of the free surface moved under 0.03 mm on the arm link; the jump
left in curvature 0.001 to 0.002 per mm. Assumed: what the low-pass takes off
a rounded edge thinner than the thinnest 1% of the surface's half thickness is
not missed.

A cast part is put on its field after its walls are leaned, and where a wall
would lean less than its mould asks it stays as it was. Cast arm link, 2.9 mm
cells, off and on: safety factor 9.30 and 9.33, mass 45.1 g both, wall under
draft 53 and 57 mm^2 of 8,630 (98 without that rule).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

REACH = 5          # cells either side of the surface where the field is needed


def _weights(t):
    """Cubic B-spline weights of the four nodes round each t in [0, 1), with first and second derivatives."""
    s = 1.0 - t
    w = np.stack([s**3, 3 * t**3 - 6 * t * t + 4, 3 * s**3 - 6 * s * s + 4, t**3], -1) / 6.0
    d = np.stack([-0.5 * s * s, 1.5 * t * t - 2 * t, -1.5 * s * s + 2 * s, 0.5 * t * t], -1)
    dd = np.stack([s, 3 * t - 2, 3 * s - 2, t], -1)
    return w, d, dd


class Field:
    """A tricubic B-spline on a grid: coefficients `c`, first node `lo`, spacing `h`."""

    def __init__(self, c, lo, h):
        self.c, self.lo, self.h = c, np.asarray(lo, float), float(h)

    def __call__(self, P, order=0):
        """(value,), with the gradient at order 1 and the Hessian at order 2, at points P."""
        q = (np.asarray(P, float) - self.lo) / self.h
        i = np.clip(np.floor(q).astype(np.int64), 1, np.array(self.c.shape) - 3)
        W = [_weights(q[:, a] - i[:, a]) for a in range(3)]
        n1, n2 = self.c.shape[1:]
        base = ((i[:, 0] - 1) * n1 + i[:, 1] - 1) * n2 + i[:, 2] - 1
        k = np.arange(4)
        off = ((k[:, None, None] * n1 + k[None, :, None]) * n2 + k[None, None, :]).ravel()
        C = self.c.ravel()[base[:, None] + off].reshape(-1, 4, 4, 4)

        def at(a, b, c):
            x = np.einsum("nijk,nk->nij", C, W[2][c])
            return np.einsum("nij,nj,ni->n", x, W[1][b], W[0][a])
        out = [at(0, 0, 0)]
        if order:
            out.append(np.stack([at(1, 0, 0), at(0, 1, 0), at(0, 0, 1)], 1) / self.h)
        if order > 1:
            xy, xz, yz = at(1, 1, 0), at(1, 0, 1), at(0, 1, 1)
            H = np.stack([at(2, 0, 0), xy, xz, xy, at(0, 2, 0), yz, xz, yz, at(0, 0, 2)], 1)
            out.append(H.reshape(-1, 3, 3) / self.h**2)
        return tuple(out)

    def project(self, P, rounds=4, most=np.inf):
        """P moved onto the zero level along the gradient, no further than `most` from where it was."""
        P0 = np.asarray(P, float)
        P = P0.copy()
        for _ in range(rounds):
            f, g = self(P, 1)
            P -= (f / np.maximum((g * g).sum(1), 0.05))[:, None] * g
            d = P - P0
            size = np.linalg.norm(d, axis=1)
            P = P0 + d * np.minimum(1.0, most / np.maximum(size, 1e-30))[:, None]
        return P


def distance(mesh, h):
    """(signed distance on a grid of h mm, exact within REACH cells of the surface and held at that past it, first node)"""
    from .closestjit import Grid
    from .verify import voxelize

    solid, lo = voxelize(mesh, h)
    pad = REACH + 2
    solid = np.pad(solid, pad)
    lo = np.asarray(lo, float) + (0.5 - pad) * h
    near = ndimage.binary_dilation(solid, iterations=REACH) & ~ndimage.binary_erosion(solid, iterations=REACH)
    d = np.full(solid.shape, REACH * h)
    at = np.argwhere(near)
    tri = np.asarray(mesh.triangles, float)
    P = lo + at * h
    q, _, _ = Grid(tri, 2.0 * h).closest(P)
    d[near] = np.minimum(np.linalg.norm(P - q, axis=1), REACH * h)
    return np.where(solid, -d, d), lo


def fit(mesh, h, width):
    """The spline field of a closed mesh on a grid of h mm, low-passed over `width` mm."""
    d, lo = distance(mesh, h)

    def G(a):
        return ndimage.gaussian_filter(a, width / h, mode="nearest", truncate=4.0)
    f = G(d)
    f += G(d - f)
    return Field(ndimage.spline_filter(f, order=3, mode="nearest"), lo, h)


def read(field, P, step, seed=0):
    """How continuous the curvature is at points P: {"jump": the 99.9th percentile of what is left of the change in
    normal curvature (1/mm) between two points when the distance between them, from `step` mm down, goes to none,
    "change": the 99.9th percentile of the change per mm, "points"}."""
    P = field.project(P, 6)
    rng = np.random.default_rng(seed)
    f, g = field(P, 1)
    P, g = P[np.abs(f) < 1e-6], g[np.abs(f) < 1e-6]
    n = g / np.linalg.norm(g, axis=1)[:, None]
    T = np.cross(n, rng.normal(size=P.shape))
    T /= np.linalg.norm(T, axis=1)[:, None]

    def bend(Q):
        _, g, H = field(Q, 2)
        size = np.linalg.norm(g, axis=1)
        n = g / size[:, None]
        t = T - (T * n).sum(1)[:, None] * n
        t /= np.linalg.norm(t, axis=1)[:, None]
        return np.einsum("ni,nij,nj->n", t, H, t) / size
    k = bend(P)
    J = [np.abs(bend(field.project(P + s * T, 4)) - k) for s in (step, 0.5 * step, 0.25 * step)]
    jump = np.clip(2.0 * J[2] - J[1], 0.0, None)
    return {"jump": float(np.percentile(jump, 99.9)), "change": float(np.percentile(J[2] / (0.25 * step), 99.9)),
            "points": int(len(P))}


TURN = 6.0         # degrees the surface may turn along one edge: past it the facets show (a rod of 60 sides)


def split(V, F, marked):
    """(vertices, faces) with every edge in `marked` (rows of vertex pairs) cut at its middle: a triangle becomes two, three
    or four, and the mesh stays closed."""
    m = len(V)
    E = np.sort(np.asarray(marked, np.int64), axis=1)
    key = np.unique(E[:, 0] * m + E[:, 1])
    if not len(key):
        return V, F
    mids = 0.5 * (V[key // m] + V[key % m])
    e = np.sort(np.stack([F, np.roll(F, -1, axis=1)], -1), axis=-1).astype(np.int64)
    k = e[..., 0] * m + e[..., 1]                                  # of the edges a b, b c, c a
    at = np.searchsorted(key, k).clip(max=len(key) - 1)
    cut = key[at] == k
    mid = at + m
    n = cut.sum(1)
    out = [F[n == 0]]
    f, q = F[n == 3], mid[n == 3]
    out += [np.stack(t, 1) for t in ((f[:, 0], q[:, 0], q[:, 2]), (f[:, 1], q[:, 1], q[:, 0]), (f[:, 2], q[:, 2], q[:, 1]),
                                     (q[:, 0], q[:, 1], q[:, 2]))]
    r = np.flatnonzero(n == 1)                                     # turned so the cut edge comes first
    s = np.argmax(cut[r], axis=1)
    a, b, c = (F[r, (s + j) % 3] for j in range(3))
    p = mid[r, s]
    out += [np.stack([a, p, c], 1), np.stack([p, b, c], 1)]
    r = np.flatnonzero(n == 2)                                     # turned so the whole edge comes last
    s = (np.argmin(cut[r], axis=1) + 1) % 3
    a, b, c = (F[r, (s + j) % 3] for j in range(3))
    p, q = mid[r, s], mid[r, (s + 1) % 3]
    out += [np.stack([p, b, q], 1), np.stack([a, p, q], 1), np.stack([a, q, c], 1)]
    return np.vstack([V, mids]), np.concatenate(out)


def _unfold(P, Q, F, rings=3, rounds=5, wrong=None):
    """(the vertices `P` with no face through another, how many stand where they were). Where a wall or an opening is under
    a few cells of the field across, the level of one side lies within reach of the other's vertices and faces pass through
    each other (a pierced web of a motor mount, 327 of them). There the surface stays the faired one it was, `Q`, which
    has none, and runs over to the field's in `rings` rings; twice as far each time it is not enough. (None, how many faces
    still cross) if it never is. `wrong` (X -> mask of faces): what a face that was not so may not become either; `rings` rings
    each time are enough for that, and what few are left after the last are let be."""
    from .selfx import crossing_faces

    was = wrong(Q) if wrong is not None else None
    n, every = len(P), np.arange(len(F))
    E = np.unique(np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    share, X = np.ones(n), P                                # of the way from Q to P
    for k in range(rounds + 1):
        bad = crossing_faces(X, F, every)
        worse = np.flatnonzero(wrong(X) & ~was) if was is not None else bad[:0]
        if not len(bad) and (not len(worse) or k == rounds):
            return X, int((share < 1.0).sum())
        if k == rounds:
            return None, len(bad)
        for faces, wide in ((bad, rings * 2 ** k), (worse, rings)):
            if not len(faces):
                continue
            far = np.full(n, np.inf)
            far[F[faces].ravel()] = 0.0
            for _ in range(2 * wide):
                near = far.copy()
                np.minimum.at(near, E[:, 0], far[E[:, 1]] + 1.0)
                np.minimum.at(near, E[:, 1], far[E[:, 0]] + 1.0)
                far = near
            t = np.clip(far / wide - 1.0, 0.0, 1.0)
            share = np.minimum(share, t * t * (3.0 - 2.0 * t))
        X = Q + share[:, None] * (P - Q)


def settle(iso, step, most=np.inf, within=(), lean=None):
    """Put reconstruct's faired isosurface, in place, onto its spline field: grid and low-pass a field step wide, less where
    the thinnest members ask it. Edges the surface turns more than TURN along are cut, their middles on the field too, while
    that keeps to `most` triangles and the surface is in the part (not past `within`, which cuts it after this). `lean` (axis,
    sign, sides, parting, least angle) is a mould's: a wall that leans that much still does. Returns {"width", "moved": the
    99.9th percentile, mm, "curvature": what `read` finds}."""
    import trimesh

    from .fairform import half_thickness, lay_edges

    V, F = np.asarray(iso.vertices, float), np.asarray(iso.faces)
    half = half_thickness(V, F, 9.0 * step)
    width = float(np.clip(np.percentile(half, 1.0) / 3.0, 0.5 * step, step))
    field = fit(iso, width, width)
    Q, P = V, field.project(V, most=0.5 * step)               # where each vertex was, and is
    moved = float(np.percentile(np.linalg.norm(P - V, axis=1), 99.9))

    def inside(X):
        if not within:
            return np.ones(len(X), bool)
        return np.min([s.sdf(X) for s in within], axis=0) < 0.0
    stays = inside(P - step * np.asarray(iso.vertex_normals))      # (just under the surface: one flush with the limit counts)
    for _ in range(2):
        g = field(P, 1)[1]
        g /= np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]
        E = np.unique(np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        bent = E[(np.einsum("ij,ij->i", g[E[:, 0]], g[E[:, 1]]) < np.cos(np.radians(TURN))) & stays[E].any(axis=1)]
        if not len(bent) or len(F) + 2 * len(bent) > most:
            break
        m = len(P)
        Q = np.r_[Q, 0.5 * (Q[bent[:, 0]] + Q[bent[:, 1]])]
        P, F = split(P, F, bent)
        P[m:] = field.project(P[m:], most=0.5 * step)
        stays = np.r_[stays, np.ones(len(P) - m, bool)]
    F = lay_edges(P, F)
    wrong = None
    if lean is not None:
        a, sgn, sides, parting, least = lean

        def wrong(X):
            T = X[F]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            up = np.where(T[:, :, a].mean(axis=1) >= parting, sgn, -sgn) if sides == 2 else sgn
            return n[:, a] * up < np.sin(np.radians(least)) * np.linalg.norm(n, axis=1)
    P, back = _unfold(P, Q, F, wrong=wrong)
    if P is None:
        return {"width": round(width, 3), "folded": back}
    X = P[:: max(1, len(P) // 20000)]
    X = X[inside(X + step * field(X, 1)[1])]      # (none where the part is the drawn shapes throughout: nothing was grown)
    new = trimesh.Trimesh(P, F, process=False)
    iso.vertices, iso.faces = new.vertices, new.faces
    return {"width": round(width, 3), "moved": round(moved, 4), **({"left": back} if back else {}),
            "curvature": read(field, X, 0.1 * width) if len(X) else None}
