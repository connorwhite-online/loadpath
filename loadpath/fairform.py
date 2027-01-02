"""Fair the generated surface: curvature that runs on smoothly (G2), where
the optimizer's grid left dimples, ripples and nearly-flat patches.

The surface that comes off a density grid carries the grid: a member a few
degrees off an axis keeps a staircase, a flat wall comes out dimpled. Those
are a tenth or two of a cell high, so no position filter that is allowed to
move the surface far enough to take them off leaves thin members alone:
smoothing positions is curvature flow, and shrinks a rod.

So it is the curvature that is smoothed, not the position (`fair`). The mean
curvature is read at every vertex, low-passed along the surface over `length`
(a rod's, a ball's and a flat's are constant, and pass unchanged), and the
surface with that curvature nearest the old one is solved for:

    min_x  | M^-1 (K x) - h~ n |^2_M  +  | w (x - x0) |^2_M

K the cotangent stiffness, M the vertex areas, n the normals. h~ is smooth,
so the normal curvature is continuous across the whole free surface. Then an
area that reads as flat is put on one true plane (`flats`), and the rest
solved for again round it.

Checked 2026-12-31: a slab and a rod tilted off a one-cell-stepped grid (slab
0.14 cell of dimples to 0.001, normals 7.7 to 0.0 degrees; rod radius -2%),
and four eval parts re-meshed from one saved field each, before and after:
safety factor bell crank 8.98 to 9.71, arm link 7.83 to 7.90, motor mount 6.48
to 6.50, printed hook 3.30 to 3.02 (at its bearing edge, a drawn face), mass
within 2.5%. And two with struts one to two cells thick: gripper finger 2.50
to 2.47, sensor mount 1.90 to 1.76 (2.15 and 1.66 when the averaging went by
the cell and not by the strut: it pinched them where they run into something
wider). Assumed: a
member's thickness is read off the mesh (`half_thickness`), which on a strut
that thin reads up to a fifth low.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def cotan(V, F):
    """(stiffness, vertex areas) of a triangle mesh; needle angles are held to 3 degrees."""
    e = [V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]] for k in range(3)]
    n = np.cross(e[0], e[1])
    a2 = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    I, J, W = [], [], []
    for k in range(3):
        c = -np.einsum("ij,ij->i", e[(k + 1) % 3], e[(k + 2) % 3]) / a2
        c = np.clip(c, -0.9, 19.0) * 0.5
        I.append(F[:, (k + 1) % 3]); J.append(F[:, (k + 2) % 3]); W.append(c)
    I, J, W = map(np.concatenate, (I, J, W))
    m = len(V)
    A = sp.coo_matrix((np.r_[W, W], (np.r_[I, J], np.r_[J, I])), shape=(m, m)).tocsr()
    K = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    area = np.bincount(F.ravel(), weights=np.repeat(a2 / 6.0, 3), minlength=m)
    K = K.tocsr()
    K.sort_indices()
    return K, np.maximum(area, 1e-9)


def normals(V, F):
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def _factor(A):
    """The factors of a mesh Laplacian plus a diagonal: next to no fill, 0.15 s on 38k vertices."""
    from scipy.sparse.linalg import splu

    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})


def _bent(K, m, a, b, x):
    """x with (K M^-1 K + diag(a)) x = b, three columns at once, from a first
    guess x: conjugate gradients preconditioned by (K + g) M^-1 (K + g), g =
    sqrt(a m), which differs from it only by the cross term. K + g has a plain
    Laplacian's fill, and about ten steps do."""
    lu = _factor(K + sp.diags(np.sqrt(a * m)))
    m, a = m[:, None], a[:, None]
    times = lambda y: K @ ((K @ y) / m) + a * y
    pre = lambda r: lu.solve(m * lu.solve(r))
    r = b - times(x)
    z = pre(r)
    p, rz = z, (r * z).sum()
    stop = TOL ** 2 * max((b * pre(b)).sum(), 1e-300)
    for _ in range(200):
        if rz <= stop:
            break
        q = times(p)
        f = rz / (p * q).sum()
        x = x + f * p
        r = r - f * q
        z = pre(r)
        new = (r * z).sum()
        p = z + (new / rz) * p
        rz = new
    return x


def _averaging(K, m, length):
    """f -> f averaged over the surface, over about `length` (one, or one per
    vertex); twice over, so that it comes out smooth."""
    if np.ndim(length):
        W = K.tocoo()
        w = W.data * 0.5 * (length[W.row] ** 2 + length[W.col] ** 2) * (W.row != W.col)
        K = sp.coo_matrix((w, (W.row, W.col)), shape=K.shape).tocsr()
        K = K - sp.diags(np.asarray(K.sum(1)).ravel())
        length = 1.0
    lu = _factor(sp.diags(np.ravel(m)) + (0.5 * length ** 2) * K)
    return lambda f: lu.solve(m * lu.solve(m * f))


def _spread(V, F, length, t, along):
    """The stiffness of an averaging over `length` across the unit directions
    `t` and over `along` down them, all per vertex; for `_averaging(.., 1.0)`."""
    g = np.stack([V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]] for k in range(3)], 1)
    nf = np.cross(g[:, 0], g[:, 1])
    a2 = np.maximum(np.linalg.norm(nf, axis=1), 1e-12)
    g = np.cross((nf / a2[:, None])[:, None], g) / a2[:, None, None]    # gradient of each corner's hat
    across = (length[F] ** 2).mean(1)
    # directions have no sign: the faces' share of each corner's t t'
    down = sum((along[F[:, k]] ** 2 - length[F[:, k]] ** 2)[:, None, None]
               * np.einsum("fid,fd->fi", g, t[F[:, k]])[:, :, None]
               * np.einsum("fid,fd->fi", g, t[F[:, k]])[:, None, :] for k in range(3)) / 3.0
    W = 0.5 * a2[:, None, None] * (across[:, None, None] * np.einsum("fid,fjd->fij", g, g) + down)
    i, j = np.repeat(F, 3, axis=1).ravel(), np.tile(F, (1, 3)).ravel()
    return sp.coo_matrix((W.ravel(), (i, j)), shape=(len(V),) * 2).tocsr()


def rims(V, F, half, most, enough=np.inf):
    """(t, deep): at each vertex the direction the surface runs straightest in,
    and half the depth of the member behind its cross-section there: a plate's
    edge is as thin as the plate one way and as deep as the plate is wide the
    other, and may be smoothed along by that. Not read where the member is
    `enough` thick already."""
    from scipy.spatial import cKDTree

    n, thin = normals(V, F), np.flatnonzero(half < enough)
    t, deep = np.zeros_like(V), half.copy()
    t[:, 0] = 1.0
    if not len(thin):
        return t, deep

    def near(tree, at, r):
        L = tree.query_ball_point(at, r, workers=-1)
        return np.repeat(np.arange(len(at)), [len(i) for i in L]), np.concatenate([np.asarray(i, int) for i in L])

    k, q = near(cKDTree(V), V[thin], 1.5 * half[thin])
    m = np.bincount(F.ravel(), np.repeat(np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1), 3), len(V))
    S = np.zeros((len(thin), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            S[:, a, b] = S[:, b, a] = np.bincount(k, m[q] * n[q, a] * n[q, b], len(thin))
    e, U = np.linalg.eigh(S)
    t[thin] = U[:, :, 0]
    # straight behind the vertex, facing it: not the plate's two sides. (One
    # vertex a sixth of the reach and side of the six is enough of what is behind.)
    ax = np.abs(n).argmax(1)
    cell = np.floor(V / (most / 6.0)).astype(np.int64)
    cell -= cell.min(0)
    size = cell.max(0) + 1
    key = (((cell[:, 0] * size[1] + cell[:, 1]) * size[2] + cell[:, 2]) * 6
           + 2 * ax + (n[np.arange(len(V)), ax] > 0))
    some = np.unique(key, return_index=True)[1]
    tree = cKDTree(V[some])
    r = np.full(len(V), float(most))
    want = np.unique(q)
    for i in range(0, len(want), 2000):
        s = want[i:i + 2000]
        a, b = near(tree, V[s] - most * n[s], most)
        a, b = s[a], some[b]
        ok = np.einsum("ij,ij->i", n[a], n[b]) < -0.7
        a, b = a[ok], b[ok]
        to = V[a] - V[b]
        np.minimum.at(r, a, (to ** 2).sum(1) / (2.0 * np.maximum(np.einsum("ij,ij->i", n[a], to), 1e-9)))
    same = np.abs(np.einsum("ij,ij->i", V[q] - V[thin[k]], t[thin[k]])) < 0.5 * half[thin[k]]
    np.maximum.at(deep, thin[k[same]], r[q[same]])
    deep[thin] = np.where(e[:, 0] < 0.1 * e.sum(1), deep[thin], half[thin])
    return t, deep


def half_thickness(V, F, most, rounds=8):
    """Half the member's thickness at each vertex, up to `most`: the largest
    ball inside that touches it there and nothing across from it (a ball
    stopped by the vertex's own surroundings, a ridge of a ripple, is not
    stopped by the member), and the least of its neighbours' two rings on."""
    from scipy.spatial import cKDTree

    n, tree = normals(V, F), cKDTree(V)
    r = np.full(len(V), float(most))
    todo = np.arange(len(V))
    for _ in range(rounds):
        c = V[todo] - r[todo, None] * n[todo]
        d, q = tree.query(c)
        to = V[todo] - V[q]
        across = np.einsum("ij,ij->i", n[todo], n[q]) < 0.5    # facing 60 degrees or more away
        hit = (d < 0.99 * r[todo]) & across
        todo, to = todo[hit], to[hit]
        if not len(todo):
            break
        r[todo] = np.minimum(r[todo], (to ** 2).sum(1) / (2.0 * np.maximum(np.einsum("ij,ij->i", n[todo], to), 1e-9)))
    for _ in range(2):
        near = r[F].min(1)
        for k in range(3):
            np.minimum.at(r, F[:, k], near)
    return r


def fair(V, F, free, length, band, rounds=6, flat=None, onto=None, within=(), start=None, along=None):
    """The fairest surface near (V, F): `free` in 0..1 per vertex (0: stays),
    `length` mm the curvature is averaged over, `band` mm it may move.
    Vertices `flat` go to their place in `onto` (`flats`). What would pass out
    of the shapes `within` lies on their surface instead, and the rest eases
    onto it: cut off there afterwards, it would end on a sawn edge. (Not where
    the surface already ran out of them: that is material carried on through a
    face the part ends on, for the exact cut to finish.)"""
    x0 = V = np.asarray(V, float)
    free = np.clip(np.asarray(free, float), 0, 1)
    # Stiffness and areas stay those of the surface as it came. Measured again
    # on each round's surface they run away on a rod: a thinner one reads as
    # more curved, and is pulled thinner still to answer.
    K, m = cotan(x0, F)
    n = n0 = normals(x0, F)
    KV = (K @ V) / m[:, None]
    h = np.einsum("ij,ij->i", KV, n)
    if flat is not None:
        # the plane's own curvature, before the averaging: what surrounds it eases to none
        x0 = np.where(flat[:, None], onto, x0)
        h = np.where(flat, 0.0, h)
    if along is None:
        near, wide = _averaging(K, m, length), _averaging(K, m, WIDE * length)
    else:
        t, length_t = along
        D = _spread(V, F, length, t, length_t)
        near, wide = _averaging(D, m, 1.0), _averaging(D, m, WIDE)
        length = length_t
    ht = free * near(h) + (1 - free) * h
    # The anchor: a ripple `length` long is let go, a form several times longer
    # is kept.
    w = (1.0 / (2.0 * length)) ** 2
    held = free <= 0 if flat is None else (free <= 0) | flat
    hold = np.where(held, 1e8, w ** 2 * (1.0 + 1e3 * (1 - free) ** 2))
    more = np.ones(len(x0))
    d = np.zeros_like(x0) if start is None else start - V
    x, back = x0, np.zeros(len(x0))
    if start is not None:
        n = normals(start, F)
    if within:
        from scipy.spatial import cKDTree

        gone = np.min([sh.sdf(V) for sh in within], axis=0) > 1e-6
        kept = ~gone if not gone.any() else cKDTree(V[gone]).query(V)[0] > 2.0 * length
    for _ in range(rounds):
        a = m * hold * more
        # for the shift d from V: (K M^-1 K + a) d = K (ht n - M^-1 K V) + a (x0 - V + back n0)
        b = K @ (ht[:, None] * n - KV) + a[:, None] * (x0 - V + back[:, None] * n0)
        d = _bent(K, m, a, b, d)
        x = V + d
        n = normals(x, F)
        r = np.linalg.norm(x - x0, axis=1)
        # A rippled rod's mean curvature is more than a smooth one's of the
        # same section, so by curvature alone it comes out thinner: what the
        # surface moved on average over a few lengths is asked back.
        moved = np.einsum("ij,ij->i", x - x0, n0)
        back = np.where(held, 0.0, back - wide(moved))
        # Past the band the anchor stiffens instead of stopping the vertex dead: a clamp is a crease.
        if within:
            out = np.flatnonzero(~held & kept)
            s = np.min([sh.sdf(x[out]) for sh in within], axis=0)
            out, s = out[s > 1e-6], s[s > 1e-6]
            if len(out):    # sdf's gradient
                g = np.stack([np.min([sh.sdf(x[out] + e) for sh in within], axis=0) - s
                              for e in 1e-3 * np.eye(3)], axis=1)
                g /= np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]
                x0 = x0.copy()
                x0[out] = x[out] - s[:, None] * g
                held[out], hold[out], back[out] = True, 1e8, 0.0
        more = np.maximum(1.0, more * np.maximum(r / band, 0.25) ** 2)
        more = near(more).clip(1.0)
    return x


def flats(V, F, free, pitch, band):
    """(flat, onto): the vertices of areas that read as flat, and their places
    on one true plane each.

    A plane is grown from the least bent place left: refitted to the connected
    area round it that lies within `band` of it and FLAT_TURN of its normal,
    until that settles, and kept if the area is more than FLAT_SPAN cells
    across. Where a plane square to the axes, or one found before, holds the
    area as well, it is that one: two patches of a wall end up on one plane.
    """
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = len(V)
    K, m = cotan(V, F)
    N = normals(V, F)
    span = FLAT_SPAN * pitch
    A = sp.diags(K.diagonal()) - K
    # integral of |dN|^2 = k1^2 + k2^2 at each vertex, averaged over a cell
    one = (N ** 2).sum(1)
    bend = 0.5 * (A @ one + K.diagonal() * one) - np.einsum("ij,ij->i", N, A @ N)
    k = _averaging(K, m, 0.5 * pitch)(bend / m)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    turn = np.cos(np.radians(FLAT_TURN))
    left = free > 0
    seed = left & (0.125 * np.sqrt(np.maximum(k, 0.0)) * span ** 2 < band)    # bent more, no flat holds it
    flat, onto, planes = np.zeros(n, bool), np.array(V, float), []

    def round_(v, a, b):
        """The connected area at v lying on the plane a.x = b."""
        on = left & (np.abs(V @ a - b) < band) & (N @ a > turn)
        if not on[v]:
            return None
        e = E[on[E].all(1)]
        lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)),
                                   directed=False)[1]
        return np.flatnonzero(on & (lab == lab[v]))

    while True:
        ok = left & seed
        if not ok.any():
            return flat, onto
        v = np.flatnonzero(ok)[np.argmin(k[ok])]
        a, b, q = N[v], N[v] @ V[v], None
        for _ in range(6):
            got = round_(v, a, b)
            if got is None or len(got) < 4 or (q is not None and len(got) <= len(q)):
                break
            q = got
            c = np.average(V[q], axis=0, weights=m[q])
            u = np.linalg.svd((V[q] - c) * np.sqrt(m[q])[:, None], full_matrices=False)[2][2]
            a = u * np.sign(u @ N[v])
            b = a @ c
        if q is not None and m[q].sum() > span ** 2:
            c = np.average(V[q], axis=0, weights=m[q])
            for a2, b2 in planes + [(e, e @ c) for e in np.vstack([np.eye(3), -np.eye(3)])]:
                got = round_(v, a2, b2)
                if got is not None and m[got].sum() > 0.9 * m[q].sum():
                    a, b, q = a2, b2, got
                    break
            left[q] = False
            # The rim, a cell wide, is let go to ease into what is round it.
            out = np.ones(n, bool)
            out[q] = False
            rim = np.unique(E[out[E].any(1) & ~out[E].all(1)])
            if len(rim):
                # A tongue of it with no middle left goes too: a row of vertices held to the plane dents what eases round it.
                off = cKDTree(V[rim]).query(V[q])[0]
                core, q = q[off > 2.0 * pitch], q[off > pitch]
                q = q[cKDTree(V[core]).query(V[q])[0] < 1.5 * pitch] if len(core) else core
            # Dimples tilt a flat this way and that; a wide curve tilts it
            # outward all round, and a plane there would be a facet.
            if len(q) > 3 and m[q].sum() > 0.25 * span ** 2:
                X = V[q] - V[q].mean(0)
                S = np.linalg.lstsq(X - np.outer(X @ a, a), N[q] - N[q].mean(0), rcond=None)[0]
                if np.linalg.norm(S, 2) * np.sqrt(m[q].sum() / np.pi) < np.radians(FLAT_BOW):
                    planes.append((a, b))
                    flat[q] = True
                    onto[q] = V[q] - np.outer(V[q] @ a - b, a)
        seed[np.linalg.norm(V - V[v], axis=1) < 0.5 * span] = False


FLAT_SPAN = 3.0    # design cells: a flat narrower than this is a member's side, not a face
WIDE = 3.0    # lengths the moved material is balanced over: longer than the ripples
FLAT_TURN = 8.0    # degrees: what the dimples of a flat tilt it by, and a rounded edge soon passes
TOL = 1e-5         # of the bent surface's solves
FLAT_BOW = 3.0     # degrees a flat turns from its middle out, as a whole (2 at most on dimpled plates, 4 or more on curves)
LENGTH = 1.0    # design cells the curvature is averaged over: at 1.5 the arm link loses 12% of its strength for no smoother a look
BAND = 1.0 / 3  # design cell: about what the density field settles the surface's place to
THIN = 0.25    # of a member's half-thickness: the most its surface moves
PLATE = 3.0    # times deeper than thick: a plate's edge, which can give way without the member losing its section
NECK = 0.85    # a strut that comes out thinner than this of what it was is put back (a mesh reads a tenth either way)
HOLD = (0.3, 1.3)    # cells from a drawn shape: held inside the first, free beyond the second


def fair_iso(iso, pitch, shapes=(), unsmooth=None, within=()):
    """Fair reconstruct's smoothed isosurface in place, away from the drawn `shapes`,
    and inside the design space, `within`."""
    from scipy.spatial import cKDTree

    from .meshfair import free_distance
    from .reconstruct import _umbrella, _unfold_smoothing

    v0 = np.asarray(iso.vertices, float).copy()
    d = free_distance(v0, shapes) / pitch
    if unsmooth is not None and len(unsmooth):
        d = np.minimum(d, cKDTree(np.asarray(unsmooth, float)).query(v0)[0] / pitch - 5.0)
    t = np.clip((d - HOLD[0]) / (HOLD[1] - HOLD[0]), 0.0, 1.0)
    free = t * t * (3.0 - 2.0 * t)
    if not free.any():
        return
    f = np.asarray(iso.faces)
    length, band = np.full(len(v0), LENGTH * pitch), np.full(len(v0), BAND * pitch)
    # A strut's curvature averaged over more than its own radius takes in the
    # junctions at its ends, and it pinches there (a sensor mount's struts,
    # 1.2 cells thick: safety factor 2.20 to 1.60).
    half = np.maximum(half_thickness(v0, f, 3.0 * pitch), 0.25 * pitch)
    # A plate's edge is smoothed along by the plate's width, or the ragged
    # outline of an opening in a thin wall stays: its waves are longer than the
    # wall is thick.
    t, deep = rims(v0, f, half, 3.0 * pitch, enough=LENGTH * pitch)
    along = (t, np.minimum(length, deep))
    length, band = np.minimum(length, half), np.minimum(band, THIN * np.where(deep > PLATE * half, deep, half))
    v = fair(v0, f, free, length, band, rounds=2, within=within, along=along)
    flat, onto = flats(v, f, free, pitch, BAND * pitch)
    v = fair(v0, f, free, length, band, rounds=4, flat=flat, onto=onto, within=within, start=v, along=along)
    # Where a member still came out thinner than it was, a neck above all, it
    # carries less: there, and as far round as it is thick, it stays as it came.
    for _ in range(2):
        thin = (half_thickness(v, f, 3.0 * pitch) < NECK * half) & (deep <= PLATE * half) & (half < LENGTH * pitch) & (free > 0)
        if not thin.any():
            break
        far = cKDTree(v0[thin]).query(v0)[0] / half
        free = free * np.clip(far - 1.0, 0.0, 1.0)
        v = fair(v0, f, free, length, band, rounds=2, flat=flat, onto=onto, within=within, start=v, along=along)
    if not np.isfinite(v).all():
        return
    iso.vertices = v
    _unfold_smoothing(iso, v0, _umbrella(iso))



def lay_edges(V, F, rounds=20):
    """The faces with their edges turned to run the way the surface bends least:
    of a quad's two diagonals, the one its end normals say stays closer to the
    surface. Marching cubes lays them by its table, and over a rib's round top,
    a few cells across, those that run over the ridge stand out as teeth.
    No vertex moves."""
    F, n = np.array(F), normals(V, F)
    m = len(V)

    def rise(a, b):
        return np.abs(np.einsum("ij,ij->i", n[a] - n[b], V[a] - V[b]))

    for _ in range(rounds):
        he = np.concatenate([F[:, [0, 1, 2]], F[:, [1, 2, 0]], F[:, [2, 0, 1]]])      # edge a b, opposite c
        face = np.tile(np.arange(len(F)), 3)
        key = he[:, 0].astype(np.int64) * m + he[:, 1]
        order = np.argsort(key)
        back = np.searchsorted(key, he[:, 1].astype(np.int64) * m + he[:, 0], sorter=order).clip(max=len(key) - 1)
        twin = order[back]
        ok = (he[:, 0] < he[:, 1]) & (key[twin] == he[:, 1].astype(np.int64) * m + he[:, 0])
        e = np.flatnonzero(ok)
        a, b, c, d = he[e, 0], he[e, 1], he[e, 2], he[twin[e], 2]
        gain = rise(a, b) - rise(c, d)
        # only a turn that leaves two good triangles, both facing the surface's way
        up = n[a] + n[b] + n[c] + n[d]
        t1, t2 = np.cross(V[a] - V[c], V[d] - V[c]), np.cross(V[d] - V[c], V[b] - V[c])
        t1, t2 = np.einsum("ij,ij->i", t1, up), np.einsum("ij,ij->i", t2, up)
        q = ((V[a] - V[b]) ** 2).sum(1)
        size = np.linalg.norm(up, axis=1) * np.maximum(q, ((V[c] - V[d]) ** 2).sum(1))
        good = (gain > 1e-3 * np.sqrt(q)) & (np.minimum(t1, t2) > 0.2 * size)
        lo, hi = np.minimum(c, d).astype(np.int64), np.maximum(c, d)
        good &= ~np.isin(lo * m + hi, key) & ~np.isin(hi.astype(np.int64) * m + lo, key)
        pick = np.flatnonzero(good)
        if not len(pick):
            break
        # one turn a face, and one a vertex pair, the best first
        pick = pick[np.argsort(-gain[pick], kind="stable")]
        f1, f2 = face[e[pick]], face[twin[e[pick]]]
        rank = np.arange(len(pick))
        first = np.full(len(F), len(pick))
        np.minimum.at(first, f1, rank)
        np.minimum.at(first, f2, rank)
        keep = (first[f1] == rank) & (first[f2] == rank)
        _, once = np.unique((lo * m + hi)[pick[keep]], return_index=True)
        k = pick[keep][once]
        f1, f2 = face[e[k]], face[twin[e[k]]]
        F[f1] = np.stack([a[k], d[k], c[k]], 1)
        F[f2] = np.stack([d[k], b[k], c[k]], 1)
    return F
