"""
Organic surfaces as a few smooth, editable patches.

A topology-optimized body, a scan or an AI-generated mesh (Tripo, Meshy) is
a few hundred thousand triangles and no surface a CAD user can pick,
fillet or offset. step.py's smooth route (brep.py) covers it with a
thousand or two Bezier patches that meet with a corner between them; this
module covers it the way a surfacing artist would: a coarse quad cage
whose Catmull-Clark limit surface is fitted to the mesh, written as
bicubic B-spline patches.

1. cage: Instant Meshes (Jakob et al. 2015, BSD; `pyinstantmeshes`) lays a
   field-aligned all-quad mesh over the surface, its edges following the
   principal curvature directions;
2. fit: the cage's control points move so its limit surface lies on the
   mesh: least squares between limit points (exact, through the
   subdivision matrices) and their closest points on the mesh, both ways
   (surface to mesh, mesh to surface), with a small membrane term on the
   cage so it stays fair where the mesh says nothing;
3. density from the deviation: the cage is laid again finer until the
   two-way deviation is within the tolerance (the noise the input already
   carries, or the process's own scatter: a printed part cannot show a
   smaller difference, and finer patches would only fit the noise);
4. patches: every cage face is one bicubic Bezier patch. Where the face's
   corners are all regular (four edges each) the limit surface *is* a
   bicubic, so the patch is exact and its neighbours meet it with C2
   continuity; around an extraordinary vertex the patch is fitted to the
   exact limit samples with the shared edge curves fixed, so neighbours
   still share their edges exactly (G1 to within a small, reported angle);
5. sew into one closed solid (OpenCascade), check it, write STEP.

The surface is a subdivision surface: the cage (`Cage.V`, `Cage.Q`) is the
editable design, written alongside the STEP as an OBJ an agent or a SubD
modeller can move and re-export.

Batched crease stencils checked against mixed darts, chains and pinned
corners, and against the previous STEP data on six closed cages made
from the Carrera window samples.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time

import numpy as np

__all__ = ["Cage", "quad_cage", "fit_cage", "surface_mesh", "patches", "to_brep", "export_surface"]

LEVEL = 3            # subdivision levels the fit and the patches sample (8 x 8 cells per face)
SMOOTH = 1e-3        # membrane weight on the cage, relative to the data rows
STIFFEST = 1e3       # the bending ladder's end: past it the bending outweighs the data everywhere
PLACED = 6           # rounds that place the bending weight (`_place_bending`): the ladder's first rung can reach STIFFEST
ITERATIONS = 12      # closest-point / least-squares rounds per fit
SEW = 1e-4           # mm: sewing tolerance; shared edges are identical, so this only absorbs rounding


# ------------------------------------------------------------------ cage

class Pairs(np.ndarray):
    """(k, 2) vertex pairs with an optional `levels` array (semi-sharp creases)."""

    def __new__(cls, pairs, levels=None):
        o = np.asarray(pairs, np.int64).reshape(-1, 2).view(cls)
        o.levels = None if levels is None else np.asarray(levels, float)
        return o

    def __array_finalize__(self, obj):
        self.levels = getattr(obj, "levels", None)


class CageTopologyError(ValueError):
    """The extracted faces cannot form a closed, oriented quad cage."""


class Cage:
    """A closed, consistently oriented all-quad mesh: V (n, 3), Q (m, 4).
    `sharp`: (k, 2) vertex pairs, the cage edges that are creases (the
    surface turns a corner across them: Catmull-Clark's infinitely sharp
    rules); pairs that are not edges of this cage are dropped."""

    def __init__(self, V, Q, sharp=None):
        self.V = np.asarray(V, float)
        self.Q = np.asarray(Q, np.int64)
        Q = self.Q
        # Cleanup may remove the last doublet or repeated corner. Hand
        # that draw back to the layout search before building edge keys.
        if not Q.size:
            raise CageTopologyError("no quads remain in the cage")
        m = len(Q)
        a = Q.ravel()
        b = np.roll(Q, -1, axis=1).ravel()
        nv = max(len(self.V), int(Q.max()) + 1)
        # an edge as one integer (lo n + hi): the same order as unique rows, a fraction of the time
        key = np.minimum(a, b) * nv + np.maximum(a, b)
        # sorted once (np.unique hashes int keys: seconds on a subdivided cage)
        o = np.argsort(key)
        ks = key[o]
        head = np.r_[True, ks[1:] != ks[:-1]]
        u = ks[head]
        inv = np.empty(len(key), np.int64)
        inv[o] = np.cumsum(head) - 1
        cnt = np.diff(np.r_[np.flatnonzero(head), len(ks)])
        E = np.stack([u // nv, u % nv], 1)
        if (cnt != 2).any():
            raise CageTopologyError(f"cage is not closed and manifold: {int((cnt != 2).sum())} edges with "
                                    f"{sorted(set(cnt.tolist()) - {2})} faces")
        self.E = E
        self.QE = inv.reshape(m, 4)
        n = len(self.V)
        self.valence = np.bincount(E.ravel(), minlength=n)
        # each directed half-edge once (orientation consistent)
        d = np.sort(a * n + b)
        if (d[1:] == d[:-1]).any():
            raise CageTopologyError("cage faces are not consistently oriented")
        self.crease = np.zeros(len(E), bool)
        self.level = np.zeros(len(E))                       # subdivision steps a crease stays sharp (inf: always)
        if sharp is not None and len(sharp):
            sh = np.asarray(sharp, np.int64).reshape(-1, 2)
            lev = getattr(sharp, "levels", None)
            lev = np.full(len(sh), np.inf) if lev is None else np.asarray(lev, float)
            ok = (sh >= 0).all(1) & (sh < nv).all(1)
            sk = np.minimum(sh[ok, 0], sh[ok, 1]) * nv + np.maximum(sh[ok, 0], sh[ok, 1])
            i = np.searchsorted(u, sk)
            hit = (i < len(u)) & (u[np.minimum(i, len(u) - 1)] == sk)
            self.crease[i[hit]] = lev[ok][hit] > 0
            self.level[i[hit]] = np.maximum(lev[ok][hit], 0)

    @property
    def sharp(self):
        """The crease edges as vertex pairs; `.levels` is how many subdivision steps each stays
        sharp (infinity: always). A finite level is a semi-sharp crease (DeRose et al. 1998): the
        surface rounds the edge off after that many steps, so a chain can taper to nothing."""
        return Pairs(self.E[self.crease], self.level[self.crease])

    @property
    def sharpness(self):
        """Crease edges at each vertex: 0 or 1 smooth, 2 on a crease, 3 or
        more a corner."""
        return np.bincount(self.E[self.crease].ravel(), minlength=len(self.V))

    @property
    def n(self):
        return len(self.V)

    def irregular_faces(self):
        return (self.valence[self.Q] != 4).any(axis=1)


def carry(old_V, old_sharp, new_V):
    """Crease pairs carried onto an edited cage by position (subdcrease.carry)."""
    from .subdcrease import carry as c
    return c(old_V, old_sharp, new_V)


def cage_laplacian(cage):
    """Each control point less the mean of its neighbours (the membrane and
    bending terms of the fit). A crease point's neighbours are the two along
    its crease and a corner has none: the fairing smooths along a crease
    and never across it."""
    sp = _sp()
    E, n = cage.E, cage.n
    W = sp.csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    if cage.crease.any():
        sh = cage.sharpness
        ce = E[cage.crease]
        Wc = sp.csr_matrix((np.ones(2 * len(ce)), (np.r_[ce[:, 0], ce[:, 1]], np.r_[ce[:, 1], ce[:, 0]])), shape=(n, n))
        keep = sp.diags((sh < 2).astype(float))
        W = (keep @ W + sp.diags((sh == 2).astype(float)) @ Wc).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    return (sp.diags((deg > 0).astype(float)) - sp.diags(1.0 / np.maximum(deg, 1.0)) @ W).tocsr()


def cage_bending(cage, Lap):
    """The bending operator (the Laplacian twice) without rows on a crease:
    a curved crease bent toward straight along itself shortens like a
    string pulled tight (a 4 mm hole's rim drew in 0.6-1.7 mm at the
    bending the 99th percentile allowed), and the crease line is the
    part's own, held by the data. The membrane keeps its spacing even."""
    if not cage.crease.any():
        return Lap @ Lap
    # no crease row, outside or inside: a smooth point's bending reads its
    # crease neighbours' Laplacian too, and through it would bend the crease
    keep = _sp().diags((cage.sharpness < 2).astype(float))
    return (keep @ Lap @ keep @ Lap).tocsr()


def bending_energy(LL, fair, points):
    """The bending term of a fit with `points` limit points: `fair` is one
    weight for the whole cage, or one per control point."""
    n = LL.shape[0]
    return LL.T @ _sp().diags(np.broadcast_to(fair, n) * (points / n)) @ LL


def _place_bending(cage, H, mesh, fair, data, check, tol, level, holds, progress=None, read=None):
    """The bending weight raised where the surface has tolerance to spare.

    One weight for the whole part stops at the tightest rim: the first
    hundredth of the surface to reach the tolerance ends the ladder in
    `surface_mesh`, and everywhere else the control points are left to
    alternate from one to the next, a wave of two cage edges that
    `facewiggle` reads and the bicubic's own ripple (`span_ripple`) does not
    explain. So each control point's weight goes by the square of what the
    faces round it have left, a factor of 8 a round at most (the ladder's
    step), aiming a little under the tolerance, as the cage's own density is.
    Stiffer places are not paid for by a looser fit: a round counts only with
    the 99th percentile where the ladder left it (to a hundredth of the
    tolerance) and the worst point no more than a tenth of the tolerance
    further out, and the aim drops after one that is over. No weight falls
    below `fair`, the ladder's: what misses there is a rim or a gap narrower
    than the faces, which a softer cage does not reach but rings beside (the
    strip under a speaker's port, its weights down to 4e-5 from 0.032).

    A round is one closest-point iteration, so the weights, the closest points
    and the surface settle together. Six a round, each settled before the
    weights move again, took six times as long and came out no smoother.

    `read`: the deviation of the cage as it comes, where the caller has it.
    The last round that held, and that `holds` (no printable hole closed), is
    kept. Returns (positions, weights, deviation, rounds), or None when no
    round held."""
    from scipy.spatial import cKDTree
    # with no bending from the ladder its first rung, 4e-3, has just missed: start a rung under it
    weight = np.full(cage.n, float(fair) or 4e-3 / 8)
    V, kept, rounds, aim = cage.V.copy(), None, [], 0.9 * tol
    for r in range(PLACED + 1):
        if r:                           # round 0 only reads what the ladder left
            c2, _ = fit_cage(Cage(V.copy(), cage.Q, sharp=cage.sharp), mesh, level=level, data=data, fair=weight, iterations=1,
                             H=H)
            V = c2.V
        dx = read if read and not r else deviation(H, V, mesh, data=check)
        dev, (d1, d2, _) = dx
        if r:
            rounds.append({"bending": [float(f"{w:.3g}") for w in np.percentile(weight, [5, 50, 95])], "p99": dev["p99"],
                           "max": dev["max"]})
            if progress:
                progress(f"bending by place, round {r}: median {np.median(weight):.2g}, p99 {dev['p99']:.4f} mm")
            if dev["p99"] <= limit and dev["max"] <= far and holds(V, dx):
                kept = V.copy(), weight.copy(), dev
            elif kept:
                break                   # the next round is stiffer still
        else:
            limit, far = min(dev["p99"] + 0.01 * tol, tol), dev["max"] + 0.1 * tol
        if dev["p99"] > limit:
            aim *= limit / dev["p99"]
        # the worst miss on each cage face, both ways, then round each control point
        near = np.zeros(len(d1))
        np.maximum.at(near, cKDTree(H.M @ V).query(check[0], workers=-1)[1], d2)
        worst = np.zeros(len(cage.Q))
        np.maximum.at(worst, H.root, np.maximum(d1, near)[H.fine.Q].max(axis=1))
        miss = np.zeros(cage.n)
        np.maximum.at(miss, cage.Q.ravel(), np.repeat(worst, 4))
        was = weight
        weight = np.clip(was * np.clip((aim / np.maximum(miss, 1e-12)) ** 2, 1 / 8, 8.0), float(fair), STIFFEST)
        if np.mean(np.abs(np.log2(weight / was)) > 1) < 0.01:
            break                       # the weights are placed: another fit would be this one again
    return None if kept is None else (*kept, rounds)


def _sp():
    import scipy.sparse as sp
    return sp


def _replace_rows(A, replace, rows, cols, weights):
    """Replace selected stencil rows in bulk, keeping the sorted column
    order of the per-row edits so limit samples round the same way."""
    sp = _sp()
    smooth = sp.diags((~replace).astype(float)) @ A
    out = smooth + sp.csr_matrix((weights, (rows, cols)), shape=A.shape)
    out.sort_indices()
    return out


def _crease_vertices(cage, A, centre, side):
    """A dart keeps its smooth row. Two sharp edges give a cubic crease
    stencil and three or more pin the vertex. Visit each sharp edge once."""
    sharp = cage.sharpness
    replace = sharp >= 2
    v = np.flatnonzero(replace)
    edges = cage.E[cage.crease]
    src, dst = edges.ravel(), edges[:, ::-1].ravel()
    along = sharp[src] == 2
    weights = np.r_[np.where(sharp[v] == 2, centre, 1.0), np.full(along.sum(), side)]
    return _replace_rows(A, replace, np.r_[v, src[along]], np.r_[v, dst[along]], weights)


def subdivision_matrix(cage):
    """Catmull-Clark: the new vertices (old vertices first, then one per
    edge, then one per face) as a sparse (n + e + m, n) matrix of the old,
    and the new quads (face q's child k is 4q + k, at corner k)."""
    sp = _sp()
    V, Q, E, QE = cage.V, cage.Q, cage.E, cage.QE
    n, m, e = len(V), len(Q), len(E)
    Af = sp.csr_matrix((np.full(4 * m, 0.25), (np.repeat(np.arange(m), 4), Q.ravel())), shape=(m, n))
    EV = sp.csr_matrix((np.ones(2 * e), (np.repeat(np.arange(e), 2), E.ravel())), shape=(e, n))
    EF = sp.csr_matrix((np.ones(4 * m), (QE.ravel(), np.repeat(np.arange(m), 4))), shape=(e, m))
    Ae = 0.25 * EV + 0.25 * (EF @ Af)
    val = cage.valence.astype(float)
    VV = (EV.T @ EV).tocsr()
    VV = (VV - sp.diags(VV.diagonal())).tocsr()
    VV.eliminate_zeros()
    VF = sp.csr_matrix((np.ones(4 * m), (Q.ravel(), np.repeat(np.arange(m), 4))), shape=(n, m))
    D = sp.diags(1.0 / val ** 2)
    Av = sp.diags((val - 2.0) / val) + D @ VV + D @ (VF @ Af)
    cr = cage.crease
    if cr.any():
        # infinitely sharp creases (Hoppe et al. 1994, DeRose et al. 1998):
        # a crease edge's point is its midpoint; a vertex on two crease
        # edges follows the cubic B-spline of the crease (1/8, 6/8, 1/8), on
        # three or more (a corner) it stays put; each crease edge's two
        # halves are creases
        rows = np.repeat(np.flatnonzero(cr), 2)
        Ae = _replace_rows(Ae, cr, rows, E[cr].ravel(), np.full(len(rows), 0.5))
        Av = _crease_vertices(cage, Av, 0.75, 0.125)
    S = sp.vstack([Av, Ae, Af]).tocsr()
    k = np.arange(4)
    vk = Q
    ek = n + QE
    ekm = n + np.roll(QE, 1, axis=1)
    f = (n + e + np.arange(m))[:, None].repeat(4, 1)
    Q2 = np.stack([vk, ek, f, ekm], axis=2).reshape(4 * m, 4)
    del k
    ci = np.flatnonzero(cage.crease)
    sharp2 = np.concatenate([np.stack([E[ci, 0], n + ci], 1), np.stack([n + ci, E[ci, 1]], 1)]) if len(ci) \
        else np.zeros((0, 2), np.int64)
    lv2 = np.tile(cage.level[ci] - 1.0, 2)                  # each half has one step less to stay sharp
    return S, Q2, Pairs(sharp2, lv2)


def limit_matrix(cage):
    """Each vertex's position on the limit surface (Catmull-Clark's
    limit mask on quads: (n^2 v + 4 sum edge neighbours + sum diagonals)
    / (n (n + 5)))."""
    sp = _sp()
    Q, E = cage.Q, cage.E
    n = cage.n
    val = cage.valence.astype(float)
    rows, cols, w = [np.arange(n)], [np.arange(n)], [val ** 2]
    rows += [E[:, 0], E[:, 1]]
    cols += [E[:, 1], E[:, 0]]
    w += [np.full(len(E), 4.0), np.full(len(E), 4.0)]
    rows.append(Q.ravel())
    cols.append(np.roll(Q, -2, axis=1).ravel())
    w.append(np.ones(Q.size))
    r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    L = sp.csr_matrix((ww, (r, c)), shape=(n, n))
    Lm = (sp.diags(1.0 / (val * (val + 5.0))) @ L).tocsr()
    if cage.crease.any():
        # on a crease the limit is the crease curve's (a + 4 v + b) / 6; a
        # corner is where it stands
        Lm = _crease_vertices(cage, Lm, 4.0 / 6.0, 1.0 / 6.0)
    return Lm


class Hierarchy:
    """The cage subdivided `level` times: M (fine limit points from the
    cage's control points), the fine quads, and for every fine vertex the
    root face and its (u, v) on that face (dyadic, exact parameters of the
    limit surface)."""

    def __init__(self, cage, level=LEVEL):
        sp = _sp()
        self.cage, self.level = cage, level
        m = len(cage.Q)
        P = sp.identity(cage.n, format="csr")
        c = cage
        root = np.arange(m)
        o = np.zeros((m, 2))
        au = np.tile([1.0, 0.0], (m, 1))
        av = np.tile([0.0, 1.0], (m, 1))
        for _ in range(level):
            S, Q2, sharp2 = subdivision_matrix(c)
            P = (S @ P).tocsr()
            corners = np.stack([o, o + au, o + au + av, o + av], axis=1)       # (m, 4, 2)
            nk = np.roll(corners, -1, axis=1)
            pk = np.roll(corners, 1, axis=1)
            o2 = corners.reshape(-1, 2)
            au2 = ((nk - corners) / 2).reshape(-1, 2)
            av2 = ((pk - corners) / 2).reshape(-1, 2)
            root = np.repeat(root, 4)
            o, au, av = o2, au2, av2
            c = Cage(S @ c.V, Q2, sharp=sharp2)
        self.fine = c
        self.M = (limit_matrix(c) @ P).tocsr()
        self.Pm = P                 # fine control points from the cage's
        self.root, self.o, self.au, self.av = root, o, au, av
        s = 2 ** level
        corners = np.stack([o, o + au, o + au + av, o + av], axis=1)
        ij = np.rint(corners * s).astype(np.int64)
        G = np.full((m, s + 1, s + 1), -1, np.int64)
        G[np.repeat(root, 4), ij[..., 0].ravel(), ij[..., 1].ravel()] = c.Q.ravel()
        if (G < 0).any():
            raise RuntimeError("subdivision grid incomplete")
        self.G = G              # (m, s+1, s+1): fine vertex at (u, v) = (i, j) / s on root face

    def limit(self, C=None):
        return self.M @ (self.cage.V if C is None else C)


# ------------------------------------------------------------------ input

def _warp(P, spots, inverse=False):
    """Space blown up round each spot (centre c, factor k, radius R):
    x -> c + (x - c) s(r), s = 1 + (k - 1) exp(-r^2 / R^2). r s(r) rises
    monotonically for k < 3.2 (its slope is least at r^2 = 1.5 R^2), so the
    map is one to one; `inverse` undoes it (bisection on r, spots in reverse
    order)."""
    P = np.array(P, float)
    for c, k, rad in (spots[::-1] if inverse else spots):
        d = P - np.asarray(c, float)
        r = np.linalg.norm(d, axis=1)
        if not inverse:
            P = P + d * ((k - 1.0) * np.exp(-(r / rad) ** 2))[:, None]
            continue
        lo, hi = r / k, r.copy()
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            big = mid * (1.0 + (k - 1.0) * np.exp(-(mid / rad) ** 2)) > r
            hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
        P = np.asarray(c, float) + d * (0.5 * (lo + hi) / np.maximum(r, 1e-300))[:, None]
    return P


def quad_cage(mesh, faces, crease=None, seed=0, finer=None):
    """An all-quad cage over a closed triangle mesh with about `faces`
    quads (Instant Meshes, pure-quad mode), its vertices on the mesh.

    `finer`: spots (centre, factor k, radius) where the faces should be k
    times smaller. Instant Meshes lays one edge length everywhere, so it
    lays it over the mesh with space blown up k times round each spot
    (`_warp`) and the quads are mapped back: there its edges come out k
    times shorter, elsewhere as asked."""
    if finer:
        import trimesh

        big = trimesh.Trimesh(_warp(mesh.vertices, finer), np.asarray(mesh.faces), process=False)
        v, f = _quads(big, int(faces * big.area / mesh.area), crease, seed)
        return _cage_from_quads(mesh, _warp(v, finer, inverse=True), f)
    return _cage_from_quads(mesh, *_quads(mesh, faces, crease, seed))


def mirrored_quad_cage(mesh, faces, point, normal, cancel=False, seed=0):
    """An all-quad cage of about `faces` quads that is exactly symmetric
    in the plane through `point` with `normal`: returns (cage, mirror),
    mirror[i] the vertex that is vertex i's image (itself on the plane).

    Instant Meshes knows nothing of a part's symmetry: laid over a
    mirror-symmetric mesh its quads and star points fall differently on
    the two sides, and a surface fitted to that cage is not symmetric
    however symmetric the mesh. Here the mesh is cut at the plane, the
    quads are laid over one half with their rows along the cut
    (align_to_boundaries), the cut's vertices are put on the plane and the
    half is reflected, the two sharing those vertices. The cage's edges
    run along the plane, so a face never straddles it.

    `cancel`: star points cancelled too (subdcoarse.simplify with the
    plane's vertices held, one side's result reflected), where the two
    sides still meet edge for edge after it.

    Assumed: the plane cuts the mesh in loops Instant Meshes follows
    (open edges of the half's quads within half a face of the plane are
    taken as on it; other holes are closed as `quad_cage` closes them).
    Raises ValueError when the two halves do not come out as one closed
    cage. Checked against: an ellipsoid and a concept car's sealed body
    (398 faces, images matched to 1e-14 mm: tests/test_subd.py)."""
    import trimesh

    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    p = np.asarray(point, float)
    half = trimesh.intersections.slice_mesh_plane(mesh, n, p, cap=False)
    half.merge_vertices()
    kw = dict(target_face_count=max(8, int(faces) // 8), pure_quad=True, deterministic=True, smooth_iterations=2,
              crease_angle=-1.0, extrinsic=False, align_to_boundaries=True)
    v, f = _instant_quads(half, kw, seed)
    f = f[np.array([len(set(x)) == 4 for x in f.tolist()], bool)]
    if not len(f):
        raise ValueError("Instant Meshes extracted no faces")
    used = np.unique(f)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    v, f = v[used], remap[f]

    def open_vertices(f):
        a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
        twins = set(zip(b.tolist(), a.tolist()))
        return np.unique(np.array([x for e in zip(a.tolist(), b.tolist()) if e not in twins for x in e], np.int64))
    openv = open_vertices(f)
    d = (v - p) @ n
    on = np.zeros(len(v), bool)
    on[openv] = np.abs(d[openv]) < 0.5 * float(np.sqrt(half.area / len(f)))
    if not on.any():
        raise ValueError("the half's quads do not reach the mirror plane")
    v = v - np.where(on, d, 0.0)[:, None] * n
    # the half's other holes are closed on the half (both sides then close
    # alike); a hole the plane runs through stays for the whole cage's cleaning
    nv = len(v)
    v, f = _close_holes(v, f, leave=lambda loop: bool(on[np.asarray(loop)].any()))
    on = np.r_[on, np.zeros(len(v) - nv, bool)]
    img = np.where(on, np.arange(len(v)), len(v) + np.cumsum(~on) - 1)
    v2 = np.concatenate([v, (v - 2.0 * ((v - p) @ n)[:, None] * n)[~on]])
    cage = _cage_from_quads(mesh, v2, np.concatenate([f, img[f][:, ::-1]]))
    # the cleaning (holes closed, pinches split, doublets dissolved) is not
    # told about the plane: the images are found again, and must all be there
    from scipy.spatial import cKDTree
    dist, mirror = cKDTree(cage.V).query(cage.V - 2.0 * ((cage.V - p) @ n)[:, None] * n)
    eps = 1e-9 * float(np.linalg.norm(mesh.extents))
    if dist.max() > eps or (mirror[mirror] != np.arange(cage.n)).any():
        raise ValueError("the mirrored quad cage is not symmetric after its holes were closed")
    if cancel:
        # star points cancelled over the whole cage with the plane's
        # vertices held (subdcoarse.simplify does not know the plane, so
        # its moves differ on the two sides), then one side's quads
        # reflected again: both sides get that side's moves. Kept only
        # if the two halves still share every edge on the plane
        from .subdcoarse import simplify
        try:
            # (held with the faces round them, as are the faces that lie
            # across the plane, a small hole closed there: a move beside
            # the plane can leave a face across it)
            onp = mirror == np.arange(cage.n)
            d0 = (cage.V - p) @ n
            across = (d0[cage.Q].max(axis=1) > eps) & (d0[cage.Q].min(axis=1) < -eps)
            Vs, Qs = simplify(cage.V, cage.Q, frozen=np.unique(cage.Q[onp[cage.Q].any(axis=1) | across]))[:2]
            ds = (Vs - p) @ n
            hi, lo = ds[Qs].max(axis=1), ds[Qs].min(axis=1)
            side, both = Qs[(lo >= -eps) & (hi > eps)], Qs[(lo < -eps) & (hi > eps)]
            # each vertex's image among the simplified vertices (a kept side's vertex need not have one)
            dist, im = cKDTree(Vs).query(Vs - 2.0 * ds[:, None] * n)
            plus = np.unique(np.concatenate([side.ravel(), both[ds[both] >= -eps]]))
            new = np.full(len(Vs), -1)
            new[plus] = np.arange(len(plus))
            onh = np.abs(ds[plus]) < eps
            img = np.where(onh, np.arange(len(plus)), len(plus) + np.cumsum(~onh) - 1)
            minus = both[ds[both] < -eps]
            if len(side) and (dist[minus] <= eps).all() and (new[im[minus]] >= 0).all():
                tab = new.copy()
                tab[minus] = img[new[im[minus]]]                 # a face across the plane: its far vertices are images
                vh = Vs[plus]
                c2 = Cage(np.concatenate([vh, (vh - 2.0 * ds[plus][:, None] * n)[~onh]]),
                          np.concatenate([new[side], img[new[side]][:, ::-1], tab[both].reshape(-1, 4)]))
                d2, m2 = cKDTree(c2.V).query(c2.V - 2.0 * ((c2.V - p) @ n)[:, None] * n)
                twice = np.unique(np.sort(np.stack([c2.Q.ravel(), np.roll(c2.Q, -1, axis=1).ravel()], 1), axis=1),
                                  axis=0, return_counts=True)[1]
                if d2.max() <= eps and (m2[m2] == np.arange(c2.n)).all() and (twice == 2).all():
                    cage, mirror = c2, m2
        except Exception:
            pass                # the cage as laid: symmetric, its star points not cancelled
    return cage, mirror


def _quads(mesh, faces, crease, seed=0):
    # Instant Meshes' pure-quad mode subdivides its quad-dominant mesh once,
    # so ask for a quarter of the faces; the in-memory call hands back
    # triangles, so the quads come through an OBJ
    # with creases, the extrinsic field: the intrinsic one turns its quads
    # 45 degrees on a narrow side between two creases (a 6 mm box side at
    # 2.3 mm faces: no row of edges along either crease to lay it on)
    kw = dict(target_face_count=max(8, int(faces) // 4), pure_quad=True, deterministic=True,
              smooth_iterations=2, crease_angle=-1.0 if crease is None else float(crease), extrinsic=crease is not None)
    step = float(np.sqrt(mesh.area / max(int(faces), 1)))
    if crease is not None:
        # the sharp edges kept (an even resampling rounds them, and the field
        # then has no crease to turn along): an even remesh with its edges
        # along the feature lines (subdcrease.feature_remesh)
        from .subdcrease import feature_remesh

        # (its size on a quarter-octave ladder: the nudged densities of one
        # lay share one remesh)
        rs = 2.0 ** (np.floor(4.0 * np.log2(step * REMESH_STEP)) / 4.0)
        v, f = _instant_quads(feature_remesh(mesh, rs, np.radians(float(crease))), kw, seed)
        if len(f):
            return v, f
    # Instant Meshes lays its field over the input's own vertex graph: an
    # edge longer than the quads it is to lay (a flat face exported as a few
    # long triangles, 48 mm on a 1.6 mm-walled box cover) leaves its field
    # unresolved there and the extraction full of holes at every density
    v, f = _instant_quads(mesh if float(mesh.edges_unique_length.max()) <= step else _even(mesh, 0.25 * step), kw, seed)
    if not len(f):
        # Instant Meshes lays its field over the input's own vertex graph:
        # slivers (an optimized part's exact bores and mount faces are long
        # triangles, aspect over 10^4 beside 0.07 mm ones) leave it thousands
        # of singularities and nothing to extract (the arm link: 0 faces at
        # every density). The cage only needs the shape, so the layout runs on
        # an even resampling of it; the fit is to `mesh` itself.
        v, f = _instant_quads(_even(mesh, 0.25 * float(np.sqrt(mesh.area / max(int(faces), 1)))), kw, seed)
    if not len(f):
        raise CageTopologyError("Instant Meshes extracted no faces")
    return v, f


def _even(mesh, step):
    """`mesh` resampled with even triangles about `step` mm (marching cubes
    of its signed distance), cached on it: the same surface for Instant
    Meshes' layout, without slivers. The grid is refined until it keeps
    every hole (same Euler number), at most about 12M points."""
    cache = mesh.__dict__.setdefault("_lp_even", {})
    lo, hi = mesh.bounds[0], mesh.bounds[1]
    size = hi - lo
    step = max(min(float(step), float(np.median(mesh.edges_unique_length))), float(np.prod(size) / 12e6) ** (1 / 3))
    key = round(step, 4)
    if key in cache:
        return cache[key]
    import trimesh
    from skimage import measure

    out = None
    for _ in range(3):
        pad = 2.0 * step
        # off the grid by an odd fraction: a flat face lying exactly on a
        # row of samples meshes as a torn sheet
        axes = [np.arange(a - pad, b + pad + step, step) + 0.317 * step for a, b in zip(lo, hi)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        S = _signed_distance(mesh, P).reshape([len(a) for a in axes])
        vv, ff, _, _ = measure.marching_cubes(S, 0.0, spacing=(step, step, step))
        out = trimesh.Trimesh(vv + [a[0] for a in axes], ff[:, ::-1], process=True)
        parts = out.split(only_watertight=False)
        if len(parts) > 1:
            # crumbs of a sample or two (a flipped sign) are not the part
            big = max(float(p.area) for p in parts)
            out = trimesh.util.concatenate([p for p in parts if float(p.area) > 1e-3 * big])
        if out.euler_number == mesh.euler_number or float(np.prod(size)) / (0.5 * step) ** 3 > 4e7:
            break
        step *= 0.5
    cache[key] = out
    return out


def _signed_distance(mesh, P):
    """Signed distance (negative inside) from points to a closed mesh."""
    try:
        import igl
        # signed by the angle-weighted pseudonormal: exact on a closed
        # manifold and nine times faster than libigl's default winding
        # number (half an hour of the box cover's resampling); a sliver can
        # still flip a far sample's sign, which `_even` drops as a crumb
        return igl.signed_distance(P, np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64),
                                   sign_type=igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
    except ImportError:
        import trimesh
        return -trimesh.proximity.signed_distance(mesh, P)


_QUIET = {"lock": threading.Lock(), "depth": 0, "saved": None}


@contextlib.contextmanager
def _quiet_stdout():
    """File descriptor 1 sent to /dev/null while any thread is inside: the
    descriptor is the process's, so lays in parallel threads share one
    redirection (the first in makes it, the last out undoes it; each
    undoing its own would leave stdout at /dev/null for good)."""
    import os

    q = _QUIET
    with q["lock"]:
        if q["depth"] == 0:
            sys.stdout.flush()
            q["saved"] = os.dup(1)
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, 1)
            os.close(null)
        q["depth"] += 1
    try:
        yield
    finally:
        with q["lock"]:
            q["depth"] -= 1
            if q["depth"] == 0:
                os.dup2(q["saved"], 1)
                os.close(q["saved"])


def _canonical(V, F, seed=0):
    """(V, F) in an order set by the geometry alone: vertices sorted by
    their coordinates, each face turned to start at its lowest vertex
    (orientation kept), faces sorted. `seed` > 0: then shuffled by that
    seed, vertices and faces, a reproducible other order.

    Instant Meshes in its deterministic mode lays the same quads for the
    same file, but its field and extraction follow the order of the
    input: the same concept-car half with its faces shuffled gave 2044
    quads where the file as cut gave an open cage, and a mirror plane
    moved 1e-6 mm gave another cage again. So a lay is a function of the
    geometry only in this order, and `seed` is the one knob that draws
    another lay of the same geometry."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    o = np.lexsort(V.T[::-1])
    if seed:
        o = np.random.default_rng(int(seed)).permutation(len(V))
    rank = np.empty(len(V), np.int64)
    rank[o] = np.arange(len(V))
    F = rank[F]
    k = F.argmin(axis=1)
    F = F[np.arange(len(F))[:, None], (k[:, None] + np.arange(3)) % 3]
    fo = np.lexsort(F.T[::-1]) if not seed else np.random.default_rng(int(seed) + 1).permutation(len(F))
    return V[o], F[fo]


def _instant_quads(mesh, kw, seed=0):
    """Instant Meshes' pure-quad remesh of `mesh`: (vertices, quads), quads
    possibly empty. The lay depends on the geometry and `seed` only, not
    on the order of the mesh's vertices and faces (`_canonical`)."""
    import os
    import tempfile

    import pyinstantmeshes as im

    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "in.obj"), os.path.join(td, "out.obj")
        with open(src, "w") as fh:
            # one format call a block: the text np.savetxt writes, in a third of its time
            V, F = _canonical(mesh.vertices, mesh.faces, seed)
            F = F + 1
            fh.write(("v %.6f %.6f %.6f\n" * len(V)) % tuple(V.ravel().tolist()))
            fh.write(("f %d %d %d\n" * len(F)) % tuple(F.ravel().tolist()))
        with _quiet_stdout():                # Instant Meshes logs to stdout
            im.remesh_file(src, dst, **kw)
        v, f = [], []
        with open(dst) as fh:
            for line in fh:
                if line.startswith("v "):
                    v.append([float(x) for x in line.split()[1:4]])
                elif line.startswith("f "):
                    f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    if any(len(x) != 4 for x in f):
        raise RuntimeError("quad remesh returned faces that are not quads")
    return np.asarray(v, float).reshape(-1, 3), np.asarray(f, np.int64).reshape(-1, 4)


def _cage_from_quads(mesh, v, f):
    """The quads cleaned (no repeated corner, unused vertices dropped,
    oriented like `mesh`, holes closed, pinches split, doublets dissolved)."""
    f = f[np.array([len(set(x)) == 4 for x in f.tolist()], bool)]      # no repeated corner
    used = np.unique(f)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    v, f = v[used], remap[f]
    # orient outward like the input
    tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    t = v[tri]
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
    if vol * float(mesh.volume) < 0:
        f = f[:, ::-1]
    try:
        v, f = _close_holes(v, f)
    except CageHole as exc:
        if exc.sides * 2 > MAX_HOLE_SIDES:
            # A split doubles the boundary. It can fix parity, never size.
            raise
        # a hole with an odd number of sides cannot be tiled by quads on its
        # own corners (every quad tiling has an even boundary); split every
        # quad in four, which doubles every side, and close it then. The
        # new points are on the old quads, off the surface; the fit moves them.
        v, f = _close_holes(*_split_quads(v, f))
    v, f = _split_pinches(v, f)
    v, f = _dissolve_doublets(v, f)
    return Cage(v, f)


def _curvature_edge(mesh, tol, ripple=None):
    """The cage edge at which a bicubic surface follows the mesh's bends to
    `tol` over all but a hundredth of its area, mm: a cubic spline through
    a curve of radius r at spacing h is off by h^4 / (384 r^3) at most
    between its knots (the leading term of cubic spline interpolation,
    h^4 / 384 times the fourth derivative, on a circle by arc length), so
    h = (384 x 0.9 tol / k^3)^(1/4) at the curvature k that 1% of the area
    exceeds (the fit is held to the 99th percentile of the deviation; 0.9
    as the density search aims). Checked on a holed pebble (predicted
    3.5 mm; laid at 4.5, 3.2 and 2.5 mm it missed, met and met a 0.1 mm
    tolerance) and an arm link (1.8 mm against the 2.0 mm its members'
    thickness gives and its measured 2.0-2.3 mm). `ripple` (degrees): the
    edge also turns through no more than span_angle(ripple) at that
    curvature, so the bicubic's own curvature ripple stays under what a
    Class-A check counts as a wiggle. Assumed: an organic
    mesh (no feature lines: a sharp edge's curvature is its
    tessellation's, not the shape's).
    """
    from .surfacequality import mesh_curvature

    k = mesh_curvature(mesh)["max"]
    area = np.zeros(len(k))
    np.add.at(area, np.asarray(mesh.faces).ravel(), np.repeat(np.asarray(mesh.area_faces) / 3.0, 3))
    o = np.argsort(k)
    k99 = float(k[o][min(np.searchsorted(np.cumsum(area[o]), 0.99 * area.sum()), len(k) - 1)])
    h = float((384.0 * 0.9 * tol / max(k99, 1e-12) ** 3) ** 0.25)
    if ripple:
        h = min(h, span_angle(ripple) / max(k99, 1e-12))
    return h


def span_ripple(theta):
    """A uniform cubic B-spline whose control points lie on a circle,
    each span turning `theta` radians: (the swing of its curvature over
    one span against the circle's curvature, the turning that swing makes:
    swing x the half span of arc from its largest to its least). To
    leading order theta^2 / 8 and theta^3 / 16. No choice of control
    points removes it: it is the bicubic's own."""
    a = np.array([-1.5, -0.5, 0.5, 1.5]) * theta
    P = np.stack([np.cos(a), np.sin(a)], 1)
    t = np.linspace(0.0, 1.0, 513)[:, None]
    B = np.hstack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3]) / 6
    B1 = np.hstack([-3 * (1 - t) ** 2, 9 * t ** 2 - 12 * t, -9 * t ** 2 + 6 * t + 3, 3 * t ** 2]) / 6
    B2 = np.hstack([6 * (1 - t), 18 * t - 12, -18 * t + 6, 6 * t]) / 6
    S, S1, S2 = B @ P, B1 @ P, B2 @ P
    sp = np.linalg.norm(S1, axis=1)
    r = float(np.linalg.norm(S, axis=1).mean())
    k = (S1[:, 0] * S2[:, 1] - S1[:, 1] * S2[:, 0]) / sp ** 3 * r
    swing = float(k.max() - k.min())
    return swing, swing * 0.5 * float(sp.mean()) / r


def span_angle(turn_deg):
    """The angle a cage edge may turn through (radians) for the bicubic
    surface's own curvature ripple over it to stay under `turn_deg` of
    turning, the measure classa.py's `wiggle` counts (`span_ripple`
    solved): 0.64 rad at 1 degree."""
    from scipy.optimize import brentq
    return float(brentq(lambda x: np.degrees(span_ripple(x)[1]) - turn_deg, 1e-3, 3.0))

def _thickness(mesh, n=4000, q=10):
    """The part's thin walls and members, mm: the `q`th percentile of the
    distance straight through it from points on its surface (inward
    rays)."""
    pts, fi = mesh.sample(n, return_index=True) if hasattr(mesh, "sample") else (None, None)
    nrm = mesh.face_normals[fi]
    o = pts - 1e-4 * float(np.linalg.norm(mesh.extents)) * nrm
    try:
        loc, ray, _ = mesh.ray.intersects_location(o, -nrm, multiple_hits=False)
    except Exception:
        return float(np.linalg.norm(mesh.extents))
    if not len(ray):
        return float(np.linalg.norm(mesh.extents))
    d = np.linalg.norm(loc - o[ray], axis=1)
    return float(np.percentile(d[d > 0], q)) if (d > 0).any() else float(np.linalg.norm(mesh.extents))


def _split_quads(v, f):
    """Each quad in four (edge midpoints, face centres; no smoothing):
    an open quad mesh's every boundary loop doubles in length."""
    n = len(v)
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    key = np.minimum(a, b) * n + np.maximum(a, b)
    uk, inv = np.unique(key, return_inverse=True)
    mids = 0.5 * (v[uk // n] + v[uk % n])
    cen = v[f].mean(axis=1)
    m = inv.reshape(-1, 4) + n                      # midpoint of edge (i, i+1)
    c = np.arange(len(f)) + n + len(uk)
    q = []
    for i in range(4):
        q.append(np.stack([f[:, i], m[:, i], c, m[:, (i - 1) % 4]], 1))
    return np.vstack([v, mids, cen]), np.vstack(q)


def _hole_loops(f):
    """The boundary loops of an open quad mesh, each as its vertices in
    order. Walked face by face round each corner, so a vertex two holes (or
    one hole twice) pass through is followed the right way."""
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    he = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(a, b))}
    prev = lambda h: 4 * (h // 4) + (h % 4 - 1) % 4  # noqa: E731
    # hole edge (y -> x) for each face half-edge (x -> y) without a twin
    open_ = {h for (x, y), h in he.items() if (y, x) not in he}
    loops, used = [], set()
    for h0 in open_:
        if h0 in used:
            continue
        loop, h = [], h0
        for _ in range(len(open_) + 1):
            used.add(h)
            loop.append(int(b[h]))                    # the hole runs y -> x
            # round x: from face edge x -> y back through faces to the next open one
            x = int(a[h])
            g = prev(h)                               # p -> x in the same face
            for _ in range(64):
                t = he.get((x, int(a[g])))            # twin x -> p
                if t is None:
                    break
                g = prev(t)
            # g is (p -> x) with no twin: the hole goes on x -> p, i.e. face edge g
            h = g
            if h == h0:
                break
        loops.append(loop)
    return loops


MAX_HOLE_SIDES = 64


class CageHole(CageTopologyError):
    """An open extraction boundary too large or odd to repair locally."""

    def __init__(self, sides):
        self.sides = sides
        super().__init__(f"quad cage has a hole of {sides} sides")


def _close_holes(v, f, leave=None):
    """Instant Meshes can leave a small hole where its extraction gives up;
    a hole with an even number of sides closes with quads round a new
    centre vertex. Returns (v, f); an odd or very long hole raises.
    `leave(loop)`: true for a loop that is to stay open (a half's cut)."""
    n = len(v)
    new_v, new_f = [], []
    for loop in _hole_loops(f):
        if leave is not None and leave(loop):
            continue
        L = len(loop)
        if L % 2 or L > MAX_HOLE_SIDES:
            raise CageHole(L)
        if L == 4:
            new_f.append(loop)
            continue
        ci = n + len(new_v)
        new_v.append(v[loop].mean(axis=0))
        for i in range(0, L, 2):
            new_f.append([ci, loop[i], loop[(i + 1) % L], loop[(i + 2) % L]])
    if not new_f:
        return v, f
    if new_v:
        v = np.vstack([v, new_v])
    return v, np.vstack([f, np.asarray(new_f, np.int64)])


def _split_pinches(v, f):
    """A vertex where two fans of quads touch (Instant Meshes folds a
    quad pair onto itself now and then) becomes one vertex per fan."""
    n = len(v)
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    owner = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(a, b))}
    corners = {}
    for i, x in enumerate(a.tolist()):
        corners.setdefault(x, []).append(i)
    f = f.copy()
    extra = []
    for vtx, cs in corners.items():
        left = set(cs)
        fans = []
        while left:
            c0 = left.pop()
            fan = [c0]
            c = c0
            for _ in range(len(cs) + 1):
                q, k = divmod(c, 4)
                prev = int(a[4 * q + (k - 1) % 4])
                h = owner.get((vtx, prev))            # twin of (prev -> vtx)
                if h is None or h == c0:
                    break
                fan.append(h)
                left.discard(h)
                c = h
            fans.append(fan)
        for fan in fans[1:]:
            idx = n + len(extra)
            extra.append(v[vtx])
            for c in fan:
                f[c // 4, c % 4] = idx
    if extra:
        v = np.vstack([v, extra])
    return v, f


def _dissolve_doublets(v, f):
    """A vertex with two edges (a doublet: two quads folded round it) has
    no Catmull-Clark limit worth the name; the two quads become one."""
    for _ in range(100):
        a = f.ravel()
        b = np.roll(f, -1, axis=1).ravel()
        key = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
        val = np.bincount(key.ravel(), minlength=len(v))
        bad = np.nonzero((val == 2) & (np.bincount(f.ravel(), minlength=len(v)) == 2))[0]
        if not len(bad):
            break
        w = int(bad[0])
        fs = np.nonzero((f == w).any(1))[0]
        if len(fs) != 2:
            raise CageTopologyError("quad cage has a folded doublet")
        q1, q2 = f[fs[0]], f[fs[1]]
        k1 = int(np.nonzero(q1 == w)[0][0])
        r1 = np.roll(q1, -k1)                     # (w, a, x, b)
        k2 = int(np.nonzero(q2 == w)[0][0])
        r2 = np.roll(q2, -k2)                     # (w, b, y, a)
        if r2[1] != r1[3] or r2[3] != r1[1]:
            break
        keep = np.ones(len(f), bool)
        keep[fs] = False
        if r2[2] == r1[2]:
            # the same four corners both ways: the two quads close on each
            # other, a shell of no volume (Instant Meshes leaves one where a
            # thin member pinches off); it is not the part, drop it
            f = f[keep]
            continue
        merged = np.array([r1[1], r1[2], r1[3], r2[2]])
        f = np.vstack([f[keep], merged[None]])
    used = np.unique(f)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    return v[used], remap[f]


def _closest(mesh, P, edge):
    from .brep import _closest as cl
    return cl(mesh, P, edge=edge)


def _samples(mesh, n, seed=0):
    import trimesh
    P, fi = trimesh.sample.sample_surface_even(mesh, int(n), seed=seed)
    if len(P) < 0.5 * n:
        P, fi = trimesh.sample.sample_surface(mesh, int(n), seed=seed)
    return np.asarray(P, float), np.asarray(mesh.face_normals[fi], float)


def fit_cage(cage, mesh, level=LEVEL, iterations=ITERATIONS, smooth=SMOOTH, edge=None, data=None, fair=0.0, H=None,
             settle=None, weights=None):
    """Move the cage's control points so its limit surface lies on `mesh`
    (two-way closest-point least squares, a membrane term on the cage).
    `fair` is the bending weight, one or one per control point.
    A round stops early once no control point moves more than `settle`
    mm in an iteration (the closest points no longer change). `weights`
    (one per fine limit point, one per data sample) scale each point's
    pull (`bound_worst`). Returns (cage, hierarchy) with the fitted
    control points in cage.V."""
    from scipy.spatial import cKDTree
    from scipy.sparse.linalg import factorized

    sp = _sp()
    H = H if H is not None else Hierarchy(cage, level)
    M = H.M
    n = cage.n
    edge = edge or _edge_for(mesh)
    if data is None:
        data = _samples(mesh, min(4 * M.shape[0], 400_000))
    X, NX = data
    wP, wX = weights if weights is not None else (np.ones(M.shape[0]), np.ones(len(X)))
    # membrane: each control point near the mean of its neighbours
    E = cage.E
    Lap = cage_laplacian(cage)
    C = cage.V.copy()
    lam = smooth * M.shape[0] / n
    stiff = np.ones(n)                      # local membrane factor, raised where the surface folds
    MT = M.T.tocsr()
    MtM = (MT @ M).tocsc()
    Bend = bending_energy(cage_bending(cage, Lap), fair, M.shape[0])
    cf = np.unique(H.fine.sharp) if cage.crease.any() else None     # limit points on a crease
    for rnd in range(4):
        Reg = (Lap.T @ sp.diags(lam * stiff) @ Lap + Bend).tocsc()
        pre = None
        for it in range(iterations):
            P = M @ C
            NP = _limit_normals(H, P)
            q, nq = _closest(mesh, P, edge)
            # surface -> mesh: move only along the mesh normal (points slide); a
            # closest point on the far side of a thin wall (its normal facing
            # away) is not this point's surface: no pull
            ok1 = np.einsum("ij,ij->i", nq, NP) > 0.3
            t1 = P - np.where(ok1, np.einsum("ij,ij->i", P - q, nq), 0.0)[:, None] * nq
            if cf is not None:
                # a crease point goes to the edge itself: across one face's
                # normal it would slide off the other face unheld
                t1[cf] = np.where(ok1[cf, None], q[cf], P[cf])
            # mesh -> surface: every input sample pulls its nearest limit point
            j = cKDTree(P).query(X, workers=-1)[1]
            Nj = NP[j]
            ok2 = np.einsum("ij,ij->i", NX, Nj) > 0.3
            t2 = P[j] + (np.einsum("ij,ij->i", X - P[j], Nj) * ok2)[:, None] * Nj
            w2 = 0.5 * len(P) / len(X)
            # normal equations of [M; sqrt(w2) M[j]; membrane; bending]: the
            # sample rows gather onto the limit points they pull, so it is
            # M^T diag(1 + w2 count) M, and M[j] (as many rows as samples)
            # is never formed
            cnt = wP + w2 * np.bincount(j, weights=wX, minlength=len(P))
            acc = np.stack([np.bincount(j, weights=wX * t2[:, k], minlength=len(P)) for k in range(3)], 1)
            rhs = MT @ (wP[:, None] * t1 + w2 * acc)
            if pre is None:
                # factor once a round, at the mean pull; conjugate gradients
                # from there (the counts move a little each round)
                pre = factorized((MtM * float(cnt.mean()) + Reg).tocsc())

            def K(x, cnt=cnt):
                return MT @ (cnt[:, None] * (M @ x)) + Reg @ x
            C0 = C
            C = _pcg(K, pre, rhs, C)
            if settle is not None and it >= 2 and float(np.abs(C - C0).max()) < settle:
                break
        folds = _folds(H, C)
        if not len(folds):
            break
        # stiffen the cage round each fold and fit again (whole cage: the
        # later rounds also carry on the slow closest-point convergence,
        # which the worst-point pulls need as headroom under tolerance)
        verts = np.unique(cage.Q[folds])
        ring = np.unique(cage.Q[(np.isin(cage.Q, verts)).any(1)])
        stiff[ring] *= 30.0
    H.folds = int(len(_folds(H, C)))
    cage.V = C
    return cage, H


def _pcg(K, pre, B, X0, rtol=1e-7, maxiter=200):
    """Solve K X = B (symmetric positive definite, three right-hand
    sides at once) by conjugate gradients from X0, preconditioned by a
    factorization `pre` of a matrix near K."""
    X = X0.copy()
    R = B - K(X)
    nb = np.maximum(np.linalg.norm(B, axis=0), 1e-300)
    Z = np.stack([pre(R[:, k]) for k in range(R.shape[1])], 1)
    Pd = Z.copy()
    rz = np.einsum("ij,ij->j", R, Z)
    for _ in range(maxiter):
        if (np.linalg.norm(R, axis=0) <= rtol * nb).all():
            break
        KP = K(Pd)
        a = rz / np.maximum(np.einsum("ij,ij->j", Pd, KP), 1e-300)
        X += a * Pd
        R -= a * KP
        Z = np.stack([pre(R[:, k]) for k in range(R.shape[1])], 1)
        rz2 = np.einsum("ij,ij->j", R, Z)
        Pd = Z + (rz2 / np.maximum(rz, 1e-300)) * Pd
        rz = rz2
    return X


def _folds(H, C, cos=0.5):
    """Cage faces whose limit surface folds over: a fine quad turned more
    than 60 degrees from its neighbours across smooth edges. Across a
    crease the surface turns a corner on purpose: a quad beside one is
    compared with its neighbours on its own side only (against the mean
    normal of its corners, a quad at a crease corner of a boss's seat or a
    bore's rim read as a fold, and every edit there was refused)."""
    P = H.M @ C
    F = H.fine
    Q, QE = F.Q, F.QE
    fn = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    S = np.stack([np.bincount(QE.ravel(), weights=np.repeat(fn[:, k], 4), minlength=len(F.E)) for k in range(3)], 1)
    smooth = ~F.crease[QE]                                  # (m, 4)
    nb = ((S[QE] - fn[:, None, :]) * smooth[..., None]).sum(axis=1)
    ln = np.linalg.norm(nb, axis=1)
    d = np.einsum("ij,ij->i", fn, nb) / np.maximum(ln, 1e-300)
    return np.unique(H.root[(ln > 1e-12) & (d < cos)])


def _edge_for(mesh):
    ext = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    return max(ext / 300.0, 1e-6)


def _limit_normals(H, P):
    """Vertex normals of the fine limit points (area-weighted from the fine
    quads: at level 3 within a fraction of a degree of the limit's own)."""
    Q = H.fine.Q
    a = P[Q[:, 2]] - P[Q[:, 0]]
    b = P[Q[:, 3]] - P[Q[:, 1]]
    fn = np.cross(a, b)
    N = np.stack([np.bincount(Q.ravel(), weights=np.repeat(fn[:, k], 4), minlength=len(P)) for k in range(3)], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)


def deviation(H, C, mesh, data=None, edge=None):
    """Two-way distance between the limit surface and the mesh, mm:
    surface -> mesh at the fine limit points, mesh -> surface at samples of
    the mesh against the fine limit mesh (sag at level 3 is far below
    any tolerance in use)."""
    # the last round's trimesh objects hold themselves in reference cycles, few and large, which the collector
    # does not get to by itself: 0.7 GB a round on the wrist link, out of 15 GB before the STEP was written
    from .reconstruct import _release_memory
    _release_memory()
    import trimesh

    edge = edge or _edge_for(mesh)
    P = H.M @ C
    q, _ = _closest(mesh, P, edge)
    d1 = np.linalg.norm(P - q, axis=1)
    Q = H.fine.Q
    lm = trimesh.Trimesh(P, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), process=False)
    if data is None:
        data = _samples(mesh, min(2 * len(P), 300_000), seed=1)
    X = data[0]
    q2, _ = _closest(lm, X, edge)
    d2 = np.linalg.norm(X - q2, axis=1)

    def st(d):
        return {"mean": round(float(d.mean()), 4), "p99": round(float(np.percentile(d, 99)), 4),
                "max": round(float(d.max()), 4)}
    return {"surfaceToMesh": st(d1), "meshToSurface": st(d2),
            "p99": round(float(max(np.percentile(d1, 99), np.percentile(d2, 99))), 4),
            "max": round(float(max(d1.max(), d2.max())), 4)}, (d1, d2, X)


def _closest_limit(H, C, X):
    """Closest points on the fine limit mesh to X."""
    import trimesh

    P = H.M @ C
    Q = H.fine.Q
    lm = trimesh.Trimesh(P, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), process=False)
    return _closest(lm, X, _edge_for(lm))[0]


def misses(H, C, mesh, d1, d2, X, bound, min_hole, through=True):
    """Where the limit surface misses the mesh by more than `bound` mm,
    grouped into places (limit points and mesh samples within 1 mm of
    each other). Each place is a "hole" when the surface there spans air:
    a ray from its limit points along the surface normal, either way,
    travels farther than four times the miss before it meets the mesh (the
    cage closed a through-hole: Instant Meshes drops handles smaller than
    its faces); else a "surface" miss (a feature narrower than the cage
    follows). A hole's `diameter` is twice its largest miss (the membrane
    sits a radius from the wall: only the surface's own points count, a
    bore's walls miss by its depth) or, with none of those, the median
    width across it along the missed walls' normals; one under the process's `min_hole`
    could not be printed open anyway. A short hole in a thin web turns the
    membrane's normals off its axis and those rays meet its wall, so with
    `through` a place is also a hole when its limit points are the mouth
    of one by `subdedit.holes` (a straight way through air to the
    membrane over the other mouth). A place whose missed mesh samples sit
    in a slot of air narrower than `min_hole` (across along their own
    normals) is a "gap": a crevice the printer closes too. Returns
    (places, kind of each limit point: 0 within, 1 surface miss, 2 hole or
    gap), places worst first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    P = H.M @ C
    kind = np.zeros(len(P), np.int8)
    i1 = np.flatnonzero(d1 > bound)
    i2 = np.flatnonzero(d2 > bound)
    if not len(i1) and not len(i2):
        return [], kind
    # a mesh sample that misses stands for its nearest limit point
    near = cKDTree(P).query(X[i2], workers=-1)[1] if len(i2) else np.zeros(0, np.int64)
    pts = np.r_[P[i1], X[i2]]
    d = np.r_[d1[i1], d2[i2]]
    li = np.r_[i1, near]
    NP = _limit_normals(H, P)
    o, n = P[li], NP[li]

    def reach(o, dirs):
        loc, ri, _ = mesh.ray.intersects_location(o + 1e-4 * dirs, dirs, multiple_hits=False)
        w = np.full(len(o), np.inf)
        w[ri] = np.linalg.norm(loc - o[ri], axis=1)
        return w
    air = np.minimum(reach(o, n), reach(o, -n)) > 4.0 * d
    if through and len(i1):
        from .subdedit import holes
        mouth = np.zeros(len(P), bool)
        for h in holes(H, C, mesh, d1 > bound, d1):
            mouth[h["points"]] = True
        air |= mouth[li]
    # across: from a missed mesh sample along its own outward normal to the
    # far wall (inf on an open face)
    across = np.full(len(pts), np.inf)
    if len(i2):
        _, nx = _closest(mesh, X[i2], _edge_for(mesh))
        across[len(i1):] = reach(X[i2], nx)
    pr = cKDTree(pts).query_pairs(1.0, output_type="ndarray")
    k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(pts),) * 2),
                                  directed=False)
    out = []
    for g in range(k):
        s = lab == g
        # spans air or not, read from the surface's own missing points: a
        # missed wall sample stands for its nearest limit point, which by a
        # drilled hole is the rim's, on material (a 1.2 mm hole through a 4
        # mm plate read as a 1.2 mm "gap" on three lays of five, its wall
        # samples outvoting the points over it); only a place the surface
        # does not miss itself is read from its wall samples
        own = s[:len(i1)]
        hole = bool(air[:len(i1)][own].mean() > 0.5) if own.any() else bool(air[s].mean() > 0.5)
        # a crevice: the mesh samples the surface misses sit in a slot of
        # air narrower than the process prints open (across, along their
        # own normals, to the facing wall; a boss run into the corner of
        # two walls leaves a wedge 0.001-0.1 mm wide and 1.3 mm deep on an
        # optimized lid). The cage closes it as the printer would: it is
        # reported, not chased with finer faces
        w = across[s][np.isfinite(across[s])]
        gap = not hole and len(w) > 0 and float(np.median(w)) < min_hole
        kind[li[s]] = 2 if (hole or gap) else 1
        m = float(d[s].max())
        c = pts[s][np.argmax(d[s])]
        pl = {"at": np.round(c, 2).tolist(), "miss": round(m, 3),
              "kind": "hole" if hole else "gap" if gap else "surface"}
        if gap:
            pl["width"] = round(float(np.median(w)), 3)
        if hole:
            w = across[s][np.isfinite(across[s])]
            dia = 2.0 * d[:len(i1)][own].max() if own.any() else (float(np.median(w)) if len(w) else 2.0 * m)
            pl["diameter"] = round(float(dia), 2)
            pl["printable"] = bool(pl["diameter"] >= min_hole)
        out.append(pl)
    out.sort(key=lambda p: -p["miss"])
    return out, kind


def _genus(n_vertices, F, euler):
    """Handles of a closed surface: (2 * components - Euler number) / 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    F = np.asarray(F, np.int64)
    k = F.shape[1]
    a = F.ravel()
    b = np.roll(F, -1, axis=1).ravel()
    nc, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n_vertices,) * 2), directed=False)
    used = np.unique(F)
    comps = len(np.unique(lab[used]))
    return (2 * comps - int(euler)) // 2, comps


def topology(mesh, cage, holes, min_hole, bound=None):
    """What surfacing did to the part's holes, said out loud.

    Instant Meshes drops a handle narrower than its faces, and the fit
    then spans it with a membrane (`misses` finds it as a "hole" place).
    Whether that is right is the process's call, not the cage's: a hole
    under the process's smallest printable hole (`min_hole`) is closed by
    the printer anyway (its wall's perimeters meet), so the part as
    printed has it filled; and filling only adds material, which never
    makes a linear-elastic part more compliant, so the checked part stays
    within its check. Opening it to the minimum instead takes material out
    of the members round it, which the check never saw. So such a hole is
    filled, and listed. A handle lost where no place misses by more than
    `bound` is spanned by a membrane within `bound` of the mesh all round:
    a hole narrower than twice that (the fastened lid: genus 15 in, 12
    out, one 0.71 mm hole found), filled for the same reason, counted, and
    vouched for only while 2 `bound` is under `min_hole`. A printable hole
    closed is a miss (repair cuts it open), and a handle the cage has and
    the mesh has not is never right: any of these and `kept` is False."""
    gm, cm = _genus(len(mesh.vertices), mesh.faces, mesh.euler_number)
    gc, cc = _genus(cage.n, cage.Q, cage.n - len(cage.E) + len(cage.Q))
    filled = [dict(p, decision="filled: under the process's smallest hole "
                               f"({min_hole:g} mm), the printer closes it") for p in holes if not p["printable"]]
    lost = gm - gc
    unseen = max(0, lost - len(holes))
    out = {"meshGenus": int(gm), "cageGenus": int(gc), "meshParts": int(cm), "cageParts": int(cc),
           "handlesLost": int(lost), "holesFilled": filled[:20], "filledCount": len(filled) + unseen,
           "filledUnseen": int(unseen),
           "printableClosed": int(sum(p["printable"] for p in holes))}
    why = []
    if gc > gm:
        why.append(f"the cage has {gc - gm} handle(s) the mesh has not")
    if cc != cm:
        why.append(f"{cm} part(s) in, {cc} out")
    if out["printableClosed"]:
        why.append(f"{out['printableClosed']} printable hole(s) closed")
    if unseen and (bound is None or 2.0 * bound >= min_hole):
        why.append(f"{lost} handle(s) lost, {len(holes)} closed hole(s) found")
    elif unseen:
        out["filledUnseenUnder"] = round(2.0 * bound, 3)
    out["kept"] = not why
    if why:
        out["why"] = "; ".join(why)
    return out


def _quadric_scatter(points):
    """Local height residuals for equal-size neighbourhoods. Project
    onto the six columns with a batched thin SVD, using the same rank
    cutoff as lstsq(rcond=None). Checked against individual solves on
    scans, flats and rank-deficient rings."""
    p = points - points.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(p, full_matrices=False)
    x, y, z = np.moveaxis(p @ vt.swapaxes(1, 2), 2, 0)
    design = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=2)
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    rank = s > s[:, :1] * (np.finfo(s.dtype).eps * max(design.shape[1:]))
    coeff = np.einsum("ijk,ij->ik", u, z)
    residual = z - np.einsum("ijk,ik->ij", u, coeff * rank)
    return np.sqrt(np.sum(residual ** 2, axis=1) / max(z.shape[1] - 6, 1))


def noise(mesh, n=20000, rings=2):
    """The scatter the mesh carries at its own sampling scale, mm: the
    median RMS distance of vertices' neighbourhoods (`rings` edges out
    along the mesh, so a double wall or a sheet across a gap is not
    counted) from the quadric through them. A scan or a generated mesh is
    no better than this; a surface fitted closer would be fitting noise."""
    import trimesh

    m = trimesh.Trimesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64), process=False)
    m.merge_vertices()
    V = np.asarray(m.vertices)
    nb = m.vertex_neighbors
    rng = np.random.default_rng(0)
    idx = rng.choice(len(V), min(n, len(V)), replace=False)
    r, groups = [], {}

    def flush():
        for indices in groups.values():
            r.append(_quadric_scatter(V[indices]))
        groups.clear()

    count = 0
    for i in idx:
        ring = {int(i)}
        front = {int(i)}
        for _ in range(rings):
            front = {w for u in front for w in nb[u]} - ring
            ring |= front
        if len(ring) >= 8:
            groups.setdefault(len(ring), []).append(list(ring))
            count += len(ring)
            if count >= 65536:         # bound temporary design matrices even on large fans
                flush()
                count = 0
    flush()
    return float(np.median(np.concatenate(r))) if r else 0.0


REMESH_STEP = 0.25  # the even remesh under a creased lay: a quarter of the cage's faces (as `_even`)
CREASE_GAP = 2.0 / 3.0  # faces no wider than this share of the narrowest flat between creases
CREASE_TRIES = 3  # densities a crease lay is tried at before the part is fitted smooth
CREASES_LAID = 0.95  # creases are laid only when nearly all of the feature lines' length lies on cage edges
NEARLY = 1.15       # a cage whose 99th percentile is within this of the tolerance is fitted on, not laid again
ACCURACY = 0.3      # mm: FDM's typical +- (dfm_reference: PLA/PETG/ABS/nylon), loadpath's first process
MIN_HOLE = 2.0      # mm: FDM's smallest hole that prints open (spec.PROCESSES)


def pick_tolerance(accuracy=None, noise=None):
    """How close the surface has to sit to the mesh, mm, and why.

    A printed part is only as true as its process (`accuracy`, +- mm, the
    material's figure in dfm_reference; FDM's 0.3 when not given): a fit
    error a third of it adds 5% to the error the part already has
    (sqrt(1 + 1/9)), which no measurement of the print would show. A scan
    or a generated mesh is only as true as its own `noise`: fitting closer
    than twice its scatter fits the scatter."""
    acc = ACCURACY if accuracy is None else float(accuracy)
    tol, why = acc / 3.0, f"a third of the process accuracy (+-{acc:g} mm)"
    if noise is not None and 2.0 * noise > tol:
        tol, why = 2.0 * noise, f"twice the input's own noise ({noise:.3f} mm RMS)"
    return tol, why


def _fewer_stars(cage, H, mesh, data, check, tol, bound, min_hole, level, dev, progress=None, over=None, fair=0.0,
                 attempts=2, devx=None):
    """Star points cancelled in pairs (subdcoarse.simplify: edge rotations
    and diagonal collapses, and 3-5 pairs slid together first) where the surface can do without them: the
    moved neighbourhoods are fitted again (subdedit.refit) and the moves
    stand only if the 99th percentile holds and no place misses by more
    than twice the bound or closes a printable hole that did not before;
    where a new place misses, the moves within three faces of it are
    undone (subdcoarse.moves: each on its own, the neighbourhood fitted
    again) and the rest stands, up to `attempts` tries. (It used to
    simplify the cage again from the start with the vertices round the
    misses held, a whole fit and measure per try; the moves are held
    apart, so undoing one leaves the others as they were.) `over`: the
    miss a surface place may not newly exceed (twice the bound; the
    bound's aim once the worst points are pulled in), `fair`: the bending
    the refit keeps, a weight or a function of the cage. `devx`: the (d1, d2, X) of `deviation(H, cage.V,
    mesh, data=check)` when the caller has it. Returns (cage, hierarchy,
    deviation, report, (d1, d2, X) of the cage returned)."""
    from scipy.spatial import cKDTree

    from .subdcoarse import moves, simplify
    from .subdedit import refit

    def bad(H, C, d1, d2, X):
        pl, _ = misses(H, C, mesh, d1, d2, X, min(bound, lim), min_hole)
        return [p for p in pl if p.get("printable") or (p["kind"] == "surface" and p["miss"] > lim)]
    lim = 2.0 * bound if over is None else float(over)
    d1, d2, X = devx if devx is not None else deviation(H, cage.V, mesh, data=check)[1]
    h = float(np.sqrt(mesh.area / len(cage.Q)))
    # a place that already missed is the same place when it is within a
    # face of where it was (a closed hole's or a miss's middle moves a
    # little with every refit; a rounded coordinate called it new)
    was = [p["at"] for p in bad(H, cage.V, d1, d2, X)]
    before = cKDTree(np.asarray(was, float)) if was else None

    def is_new(p):
        return before is None or before.query(np.asarray(p["at"], float))[0] > h
    stars = int((cage.valence != 4).sum())
    rep = {"moves": 0, "starPoints": [stars, stars]}
    # a crease stays as it was laid: its vertices are not moved or rotated
    Vn, Qn, touched, taken, who = simplify(cage.V, cage.Q, frozen=np.unique(cage.sharp), ids=True)
    if not taken:
        return cage, H, dev, rep, (d1, d2, X)
    groups = moves(cage.V, cage.Q, Qn, who)
    undone = np.zeros(len(groups), bool)
    # the state in the old cage's numbering: positions (the fitted ones for
    # the vertices that are still there) and quads (made by the moves not undone)
    pos = cage.V.copy()
    pos[who] = Vn
    quads = who[Qn]
    sharp = cage.sharp
    for attempt in range(attempts):
        used = np.unique(quads)
        remap = np.full(len(cage.V), -1)
        remap[used] = np.arange(len(used))
        c2 = Cage(pos[used], remap[quads], sharp=remap[sharp][(remap[sharp] >= 0).all(axis=1)] if len(sharp) else sharp)
        H2 = Hierarchy(c2, level)
        if not attempt:
            refit(c2, H2, mesh, touched, data, fair=fair(c2) if callable(fair) else fair, settle=tol / 50)
        pos = pos.copy()
        pos[used] = c2.V
        d2v, devx2 = deviation(H2, c2.V, mesh, data=check)
        e1, e2, X2 = devx2
        new = [p for p in bad(H2, c2.V, e1, e2, X2) if is_new(p)]
        if progress:
            progress(f"star points {stars} -> {int((c2.valence != 4).sum())} ({taken} moves, "
                     f"{int(undone.sum())} of {len(groups)} groups undone): "
                     f"p99 {d2v['p99']:.4f} mm, {len(new)} new places over {lim:.2f}")
        if d2v["p99"] <= tol and not new:
            rep = {"moves": int(round(taken * (1.0 - undone.mean()))), "starPoints": [stars, int((c2.valence != 4).sum())]}
            return c2, H2, d2v, rep, devx2
        if not new:
            break
        # the moves within a face of a new place are undone, each whole (then within two, three: the
        # nearest ones first, as few as will do)
        P0 = cage.V
        at = np.array([p["at"] for p in new])
        near = cKDTree(at)
        hit = [g for g, (a, b, vs) in enumerate(groups)
               if not undone[g] and (near.query(P0[vs])[0] <= (attempt + 1) * h).any()]
        if not hit:
            break               # the same places miss with nothing left to undo near them
        undone[hit] = True
        fresh = np.unique(np.concatenate([groups[g][2] for g in hit]))
        quads, pos = _undo(cage, who, Qn, groups, undone, pos, hit)
    return cage, H, dev, rep, (d1, d2, X)


def _undo(cage, who, Qn, groups, undone, pos, hit):
    """The quads with every undone group as the cage had it, the
    positions with the groups `hit` just now put back."""
    Q1o = who[Qn]
    drop = np.zeros(len(Qn), bool)
    add = []
    P = pos.copy()
    for g in np.flatnonzero(undone):
        a, b, vs = groups[g]
        drop[b] = True
        add.append(cage.Q[a])
    # the fit round an undone group goes back to what it was too (a refit
    # of the simplified neighbourhood would carry its own bends over),
    # except the vertices of the groups that stand
    keep = np.concatenate([Q1o[~drop]] + add) if add else Q1o
    free = np.zeros(len(P), bool)
    free[np.concatenate([groups[g][2] for g in hit])] = True
    for _ in range(2):
        free[keep[free[keep].any(axis=1)]] = True
    stand = np.concatenate([groups[g][2] for g in np.flatnonzero(~undone)] + [np.zeros(0, np.int64)])
    free[stand] = False
    P[free] = cage.V[free]
    return keep, P


def surface_mesh(mesh, tolerance=None, faces=None, max_faces=12000, rounds=6, level=LEVEL, progress=None,
                 crease=None, accuracy=None, source=None, min_hole=None, creases=True, ripple=None):
    """Fit a Catmull-Clark surface to a closed mesh. The cage gets denser
    until the two-way deviation's 99th percentile is within `tolerance` mm
    (default `pick_tolerance`: from the process `accuracy` and the noise
    of `source`, the mesh as it came in before any repair, else `mesh`)
    and no hole the process could print (`min_hole`, mm) is closed over.
    Then the worst point is bounded too: every place that misses by more
    than three times the tolerance (the process's own error, so the print
    is off there by at most sqrt(2) of what the process gives anyway)
    pulls harder until it is within (`misses`). Holes under `min_hole`
    the cage closed are reported, not chased: the printer would not have
    left them open. Returns (cage, hierarchy, report).
    `ripple` (degrees, organic parts): the cage's edges are sized place by
    place (subdsize) so that the bicubic surface's own curvature ripple
    over one edge stays under that much turning (`span_angle`; 1 is what
    classa.py counts as a wiggle) as well as within the tolerance.
    """
    from .subdcrease import feature_gap, feature_lines, lay_creases

    t0 = time.time()
    ext = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    nz = noise(source if source is not None else mesh)
    if tolerance is not None:
        tol, why = float(tolerance), "given"
    else:
        tol, why = pick_tolerance(accuracy, nz)
    bound = 3.0 * tol
    min_hole = MIN_HOLE if min_hole is None else float(min_hole)
    area = float(mesh.area)
    # a face no wider than the part's thin walls and members: a cage
    # coarser than a member cannot follow it (Instant Meshes then bridges
    # the holes between members, or leaves holes of its own); ext / 12 on
    # a chunky part. (At 1.2 times the thickness the arm link's first cage
    # missed the tolerance on every run, p99 0.125-0.146 against 0.1, and
    # the one laid after it, 1.4 times the faces, met it: a second lay
    # each time for the sake of a fifth of an edge.)
    edge = min(ext / 12.0, _thickness(mesh))
    size = None          # the cage's edge place by place (`ripple`), else one edge everywhere
    organic = False      # no feature lines: the cage gets finer only where it misses (subdsize)
    if creases and crease is None and not faces:
        # a face no wider than the narrowest flat between two creases (a 2 mm
        # pocket wall between its rims): a crease row each side needs a row
        # of faces between them, and Instant Meshes fits a whole number of
        # rows across, so the faces there are stretched by up to half a row;
        # held to a third (as a traced line may wander), h <= 2/3 of the gap
        # (which lines are features depends on the face size: a pocket's
        # short walls are lines only at faces short enough to hold them,
        # so the size is settled by a few passes)
        for _ in range(3):
            lines0, _ = feature_lines(mesh, tol, edge)
            e2 = min(edge, CREASE_GAP * feature_gap(mesh, lines0, 0.1 * edge, edge / CREASE_GAP)) if lines0 else edge
            if e2 > 0.95 * edge:
                break
            edge = e2
        if not lines0:
            organic = True
            hmax, edge = edge, min(edge, _curvature_edge(mesh, tol))
            if ripple:
                # the same two rules place by place (subdsize): the cage is
                # as fine as the tightest bend asks only at that bend
                from . import subdsize
                size = subdsize.sized(mesh, tol, ripple, hmax, budget=0.8 * max_faces)
                if progress:
                    progress(f"cage sized by curvature: edges {float(size['h'].min()):.2f} to "
                             f"{float(size['h'].max()):.2f} mm, {size['faces']} faces"
                             + (f" (the finest raised to {size['floor']:.2f} mm for the face limit)"
                                if size["floor"] else ""))
    n = int(faces) if faces else min(max_faces, max(96, int(area / edge ** 2)))
    if size is not None:
        n = min(max_faces, max(96, size["faces"]))
    data = _samples(mesh, 300_000)
    check = _samples(mesh, 200_000, seed=1)
    tries = []
    best = None
    spots = []          # where the cage is laid finer (quad_cage `finer`)
    lay_ok = creases    # feature lines still to be laid as creases
    for r in range(rounds):
        cage = None
        crease_tries, best_lay = 0, None
        while cage is None:
            for k, f in enumerate((1.0, 1.08, 0.93, 1.17, 1.3, 1.5, 1.8, 2.2)):
                # an odd or pinched hole, a fold at this density: nudge it
                try:
                    nf = int(n * f)
                    hf = float(np.sqrt(area / nf))
                    # the mesh's sharp edges (subdcrease): the quads' field
                    # turned along them, the cage's edges then laid on them
                    sharp_lines = lay_ok and bool(feature_lines(mesh, tol, hf)[0])
                    ca = crease if crease is not None else (np.degrees(8.0 * tol / hf) if sharp_lines else None)
                    try:
                        if size is not None and ca is None:
                            cage = subdsize.lay(mesh, size, nf)
                        else:
                            cage = quad_cage(mesh, nf, crease=ca, finer=spots)
                    except ValueError as err:
                        if not sharp_lines:
                            raise
                        # the crease field's extraction tore (the box
                        # cover's long flat triangles split fine: holes at
                        # every density); smooth from here on
                        if progress:
                            progress(f"creases: quad cage along them failed ({err}); the part is fitted smooth")
                        lay_ok = sharp_lines = False
                        cage = quad_cage(mesh, nf, crease=crease, finer=spots)
                    if sharp_lines:
                        c2, crep = lay_creases(cage, mesh, tol, h=hf, progress=progress)
                        crease_tries += 1
                        if crep["takenLength"] > (best_lay[1]["takenLength"] if best_lay else 0.0):
                            best_lay = (c2, crep)
                        if crep["takenLength"] >= CREASES_LAID * crep["length"]:
                            cage = c2
                        elif crease_tries < CREASE_TRIES:
                            # Instant Meshes' rows fall differently at a
                            # density a few per cent off: the next nudge
                            if progress:
                                progress(f"creases: {crep['takenLength']:.0f} of {crep['length']:.0f} mm of "
                                         f"feature line laid at {nf} faces; another density")
                            cage = None
                            continue
                        elif best_lay is not None:
                            # the networks laid whole on the best try are
                            # creases, the rest rounded (a whole network has
                            # no crease that stops); a finer round lays again
                            cage, crep = best_lay
                            if progress:
                                progress(f"creases: {crep['takenLength']:.0f} of {crep['length']:.0f} mm of "
                                         f"feature line laid ({crep['networksLaid']} of {crep['networks']} "
                                         "networks); the rest is rounded")
                        else:
                            # no network could be laid on the cage's edges:
                            # the cage is laid again without the crease field
                            if progress:
                                progress(f"creases: none of {crep['length']:.0f} mm of feature line laid; "
                                         "the part is fitted smooth")
                            lay_ok = False
                            cage = quad_cage(mesh, nf, crease=crease, finer=spots)
                    break
                except ValueError as err:
                    if progress:
                        progress(f"quad cage at {int(n * f)} faces: {err}; retrying")
            if cage is None:
                # holes at every nudge: members thinner than the cage's edges
                # (the remesher cannot close a quad strip round them); finer
                if n * 2.2 >= max_faces:
                    raise RuntimeError("no closed quad cage")
                n = int(min(max_faces, n * 2.5))
        cage, H = fit_cage(cage, mesh, level=level, data=data, settle=tol / 50)
        dev, (d1, d2, Xc) = deviation(H, cage.V, mesh, data=check)
        edits = []
        for step in range(2):
            places, _ = misses(H, cage.V, mesh, d1, d2, Xc, bound, min_hole)
            open_holes = [p for p in places if p.get("printable")]
            # a miss twice the bound is a feature narrower than the faces: the
            # pull below cannot bring it in without moving its neighbours
            coarse = [p["miss"] for p in places if p["kind"] == "surface" and p["miss"] > 2.0 * bound]
            if dev["p99"] <= NEARLY * tol and (open_holes or coarse) and not faces:
                # put right in place (subdedit): the bridged hole is cut into
                # this cage, the faces too wide for the shape are refitted or
                # inset, and every other face stays as it is. Laying the
                # cage again finer moves every other place too
                from .subdedit import repair
                cage, H, dev, (d1, d2), left, log = repair(cage, H, mesh, data, check, tol, bound, min_hole, level,
                                                           dev, d1, d2, progress=progress)
                edits += log
                places, _ = misses(H, cage.V, mesh, d1, d2, Xc, bound, min_hole)
                open_holes = [p for p in places if p.get("printable")] if left["holes"] else []
                # a miss the edits left under three times the bound goes to
                # the worst-point stage (pulls, and faces inset where a pull
                # stalls); only a larger one is worth a new cage
                coarse = [left["coarse"]] if left["coarse"] > 3.0 * bound else []
            if step or faces or not tol < dev["p99"] <= NEARLY * tol:
                break
            # nearly there: the closest points were still moving when the
            # fit's rounds ran out. Fitting on from where it stands costs
            # half a new cage and keeps this one's faces
            cage, H = fit_cage(cage, mesh, level=level, data=data, settle=tol / 50, H=H)
            dev, (d1, d2, Xc) = deviation(H, cage.V, mesh, data=check)
            if progress:
                progress(f"cage {len(cage.Q)} faces fitted on: p99 {dev['p99']:.4f} mm")
        tries.append({"faces": len(cage.Q), "irregularVertices": int((cage.valence != 4).sum()), "finerAt": len(spots),
                      "p99": dev["p99"], "max": dev["max"], "printableHolesClosed": len(open_holes),
                      "coarseMiss": max(coarse, default=0.0), "edits": edits})
        if progress:
            progress(f"cage {len(cage.Q)} faces: p99 {dev['p99']:.4f} mm, max {dev['max']:.4f} mm "
                     f"(tolerance {tol:.4f}), {len(open_holes)} printable holes closed")
        # the best try is kept, not the last: a lay with finer spots is
        # Instant Meshes' whole cage afresh, and can close more than it opens
        # (the wrist link: 1 hole closed at 12000 faces, 5 with spots)
        score = (dev["p99"] > tol, len(open_holes), max(coarse, default=0.0), dev["p99"])
        if best is None or score < best[3]:
            best = (cage, H, dev, score)
        # at the face cap a closed hole or a coarse miss still gets its one
        # lay with finer spots: the cap is on the density everywhere, and a
        # hole through a wall thinner than the faces cannot be cut into
        # them (its tube folds: the 35 g wrist link's 2.6 mm hole in a 1.1 mm
        # web at 12000 faces)
        spot_left = dev["p99"] <= tol and (open_holes or coarse) and not spots
        capped = max(n, len(cage.Q)) >= max_faces
        if capped and dev["p99"] > tol and lay_ok and cage.crease.any() and not faces:
            # no room left to get finer, and the creases are what misses:
            # their rows pull the faces beside them out of shape (the 35 g
            # wrist link at 12,000 faces: p99 0.137 mm and ten places over
            # the bound with 158 crease edges, 0.080 and none without). The
            # tolerance goes first; the lines are rounded to within it
            if progress:
                progress(f"creases: p99 {dev['p99']:.4f} mm at the face limit; the part is fitted smooth")
            lay_ok = False
            continue
        if (dev["p99"] <= tol and not open_holes and not coarse) or (capped and not spot_left) or faces:
            break
        # bicubic error falls as h^4 on smooth parts, as h^2 where a feature is
        # narrower than a face; the last two tries say which rate this part
        # is on (faces go as h^-2), and the next cage aims a little under
        # the tolerance: a cage finer than needed has more star points, so
        # more patches, and every fit on it is slower
        rate = 2.5
        if len(tries) >= 2 and tries[-2]["p99"] > dev["p99"] > 0:
            rate = 2.0 * np.log(tries[-2]["p99"] / dev["p99"]) / np.log(len(cage.Q) / tries[-2]["faces"])
            # under 3 the last two tries were still finding the features
            # (a coarse cage misses a loop or a rim outright): near the
            # tolerance the bench parts converge at 2.6-4.5, median 3.3
            # (pebble, arm link, 2026-11-24), and a floor of 2.5 there laid
            # a cage 40% finer than the tolerance needed
            rate = float(np.clip(rate, 3.0, 4.0))
        grow = (dev["p99"] / (0.9 * tol)) ** (2.0 / rate)
        # finer only where the shape is tight: a closed hole opens once four
        # or so edges go round it (edge under 0.7 of its diameter: pi d / 4);
        # a surface miss narrower than the faces falls as the edge^2. Only
        # once the part as a whole is within the tolerance: until then every
        # place misses and the density is the question. The rest keeps
        # its density (Instant Meshes' edge times 1/k round each place, at
        # most 3 a try, over three faces round it)
        # One such try: Instant Meshes lays the whole cage afresh round the
        # spots, so a second round of spots moves every other place too
        # (a hole kept open on one lay closes on the next); after it, the
        # cage gets finer everywhere instead.
        h = np.sqrt(area / len(cage.Q))
        for p in (places if dev["p99"] <= tol and not spots else []):
            if p.get("printable"):
                k = h / (0.7 * p["diameter"])
            elif p["kind"] == "surface" and p["miss"] > 2.0 * bound:
                k = np.sqrt(p["miss"] / (0.9 * bound))
            else:
                continue
            spots.append((np.asarray(p["at"], float), float(np.clip(k, 1.3, 3.0)), 3.0 * h))
        if dev["p99"] <= tol and (open_holes or coarse) and tries[-1]["finerAt"]:
            # the spots did not do it: finer everywhere, as for a hole or a
            # coarse miss without them
            if open_holes:
                grow = max(grow, (h / (0.7 * min(p["diameter"] for p in open_holes))) ** 2)
            if coarse:
                grow = max(grow, (max(coarse) / bound) ** (2.0 / rate))
            n = int(min(max_faces, len(cage.Q) * min(4.0, max(1.3, grow))))
        elif dev["p99"] > tol:
            # no cap on the step: far from the tolerance the error falls
            # slower than the rate's floor says (features not yet followed:
            # the pebble went 1.89 -> 0.97 mm for 4x the faces), so the
            # step under-shoots and a cap only adds a lay (122, 501, 2045,
            # 5642 faces where 122, 1390, ~4000 do)
            n = int(min(max_faces, len(cage.Q) * max(1.3, grow)))
            if organic:
                # finer only where this cage missed (subdsize): one edge
                # for the whole part has to be the one its tightest place
                # needs (a 260 mm water bottle's neck grooves put a
                # 12,000-face even cage at p99 0.22 mm for 0.1). The edge
                # laid here is the field's, scaled to the faces it got
                from . import subdsize
                h_now = (np.full(len(mesh.vertices), np.sqrt(area / len(cage.Q))) if size is None
                         else size["h"] * np.sqrt(size["faces"] / len(cage.Q)))
                h_new = subdsize.finer_where_missed(mesh, h_now, np.concatenate([Xc, H.M @ cage.V]),
                                                    np.concatenate([d2, d1]), 0.9 * tol, rate)
                size = subdsize.for_field(mesh, h_new, budget=max_faces)
                n = min(max_faces, max(96, size["faces"]))
                if size["floor"] and len(tries) >= 2 and tries[-2]["faces"] > 0.9 * len(cage.Q):
                    # the field is at the face limit and so was the cage
                    # before this one: another lay is the same cage again
                    # (a handheld's hull: 10,900, 11,141, 11,261 faces at
                    # p99 0.208, 0.202, 0.205 mm, 75 s each)
                    break
                if progress:
                    progress(f"finer where it missed: edges {float(size['h'].min()):.2f} to "
                             f"{float(size['h'].max()):.2f} mm, {size['faces']} faces")
        else:
            # the next cage is laid afresh and its 99th percentile moves a
            # few percent with it: keep it aimed just under the tolerance
            n = int(min(max_faces, max(n, len(cage.Q) * grow)))
    cage, H, dev = best[:3]
    if not faces and dev["p99"] <= tol:
        cage, H, dev, cancelled, _ = _fewer_stars(cage, H, mesh, data, check, tol, bound, min_hole, level, dev,
                                                  progress)
    else:
        cancelled = {"moves": 0}
    # the smoothest surface the tolerance allows: raise the bending weight
    # while the deviation stays within it (a noisy input's ripples go first)
    fair, fairs = 0.0, []
    if dev["p99"] <= tol:
        V0 = cage.V.copy()
        f = 4e-3

        def open_holes(C, d):
            dd, (e1, e2, Xf) = d
            if dd["max"] <= bound:
                return 0
            return sum(p.get("printable", False) for p in misses(H, C, mesh, e1, e2, Xf, bound, min_hole)[0])
        left = deviation(H, cage.V, mesh, data=check)
        holes0 = open_holes(cage.V, left)
        while f < STIFFEST:
            c2 = Cage(V0.copy(), cage.Q, sharp=cage.sharp)
            c2, _ = fit_cage(c2, mesh, level=level, data=data, fair=f, iterations=6, H=H, settle=tol / 50)
            dx = deviation(H, c2.V, mesh, data=check)
            d2 = dx[0]
            fairs.append({"bending": f, "p99": d2["p99"], "max": d2["max"]})
            if progress:
                progress(f"bending {f:g}: p99 {d2['p99']:.4f} mm")
            if d2["p99"] > tol:
                break
            # nor may it close a hole the process prints: bending pulls a
            # closed crease in like a curve shortening (a 4 mm hole's rim
            # shrank 1.7 mm at the bending its 99th percentile allowed)
            if open_holes(c2.V, dx) > holes0:
                break
            fair, V0, dev, left = f, c2.V.copy(), d2, dx
            f *= 8
        cage.V = V0
        placed = _place_bending(cage, H, mesh, fair, data, check, tol, level,
                                lambda C, dx: open_holes(C, dx) <= holes0, progress, left)
        if placed:
            from scipy.spatial import cKDTree
            cage.V, weight, dev, more = placed
            fairs += more
            # later steps cut and turn faces: a control point there takes the weight of the nearest one here
            at = cKDTree(cage.V.copy())
            fair = lambda c: weight[at.query(c.V)[1]]        # noqa: E731
    # the worst point: places that miss by more than `bound` pull harder
    # (Lawson's minimax reweighting, sharpened: each point's weight grows
    # with (miss / 0.75 aim)^6 a round, at most x17, once it is within a
    # quarter of the aim, holes aside), so the fit spends its freedom only where the
    # shape is tight, while the 99th percentile stays within the tolerance
    # the patches are held within a third of the tolerance of the limit
    # surface (lay_out), so the limit aims that much under the bound
    aim = bound - tol / 3.0

    def bend(c):
        return fair(c) if callable(fair) else fair
    from scipy.spatial import cKDTree

    from .subdedit import inset, refit

    def over(places):
        return max((p["miss"] for p in places if p["kind"] == "surface"), default=0.0)

    def pull_in(cage, H, max_insets=3):
        wP, wX = np.ones(H.M.shape[0]), np.ones(len(data[0]))
        dev, (d1, d2, Xc) = deviation(H, cage.V, mesh, data=check)
        places, kind = misses(H, cage.V, mesh, d1, d2, Xc, aim, min_hole)
        pulls = insets = 0
        while (kind == 1).any():
            stage = 0
            while (kind == 1).any() and stage < 4:
                j = cKDTree(H.M @ cage.V).query(data[0], workers=-1)[1]
                wP *= np.where(kind != 2, np.clip(d1 / (0.75 * aim), 1.0, 1.6) ** 6, 1.0)
                dX = np.linalg.norm(data[0] - _closest_limit(H, cage.V, data[0]), axis=1)
                wX *= np.where(kind[j] != 2, np.clip(dX / (0.75 * aim), 1.0, 1.6) ** 6, 1.0)
                # only the control points round the places that miss are fitted
                # again (subdedit.refit): the rest of the surface is where the
                # fairing left it, and a pull costs seconds, not a whole fit
                c2 = Cage(cage.V.copy(), cage.Q, sharp=cage.sharp)
                refit(c2, H, mesh, np.unique(cage.Q[H.root[(kind == 1)[H.fine.Q].any(axis=1)]]), data, fair=bend(c2),
                      iterations=8, settle=tol / 50, weights=(wP, wX))
                d2v, (e1, e2, Xc) = deviation(H, c2.V, mesh, data=check)
                if d2v["p99"] > tol:
                    break
                was = over(places)
                pl2, k2 = misses(H, c2.V, mesh, e1, e2, Xc, aim, min_hole)
                if over(pl2) > was:
                    break               # the pull made the worst place worse: keep what there was
                cage.V, dev, pulls, stage, d1, d2 = c2.V, d2v, pulls + 1, stage + 1, e1, e2
                places, kind = pl2, k2
                if progress:
                    progress(f"worst-point pull {pulls}: max {dev['max']:.4f} mm, "
                             f"{int(sum(p['kind'] == 'surface' for p in places))} places over {aim:.3f}")
                if over(places) > 0.9 * was:
                    break                   # the pull has stopped gaining: the faces are too wide there
            if not (kind == 1).any() or insets >= max_insets:
                break
            # what pulling cannot bring in gets finer faces, there only: a ring
            # of quads inside the faces that still miss (subdedit.inset), the
            # control points round it fitted again
            res = inset(cage.V, cage.Q, np.unique(H.root[(kind == 1)[H.fine.Q].any(axis=1)]))
            if res is None:
                break
            try:
                c2 = Cage(res[0], res[1], sharp=carry(cage.V, cage.sharp, res[0]))
                H2 = Hierarchy(c2, level)
                refit(c2, H2, mesh, res[2], data, fair=bend(c2), settle=tol / 50)
            except (ValueError, RuntimeError):
                break
            d2v, (e1, e2, X2) = deviation(H2, c2.V, mesh, data=check)
            if d2v["p99"] > tol or len(_folds(H2, c2.V)):
                break
            pl2, k2 = misses(H2, c2.V, mesh, e1, e2, X2, aim, min_hole)
            cage, H, dev, d1, d2, Xc, insets = c2, H2, d2v, e1, e2, X2, insets + 1
            wP, wX = np.ones(H.M.shape[0]), np.ones(len(data[0]))
            places, kind = pl2, k2
            if progress:
                progress(f"faces inset where the pull stalled: {len(cage.Q)} faces, max {dev['max']:.4f} mm, "
                         f"{int(sum(p['kind'] == 'surface' for p in places))} places over {aim:.3f}")
        return cage, H, dev, d1, d2, Xc, places, kind, pulls, insets

    cage, H, dev, d1, d2, Xc, places, kind, pulls, insets = pull_in(cage, H)
    if not faces and dev["p99"] <= tol and any(p.get("printable") for p in places):
        # a cage that only came within the tolerance here (the face limit
        # ended its density search) was never offered the cuts: the wrist
        # link's two 2.2 mm holes, closed until now
        from .subdedit import repair
        shut = sum(p.get("printable", False) for p in places)
        c2, H2, d2v, _, left, log = repair(cage, H, mesh, data, check, tol, bound, min_hole, level, dev, d1, d2,
                                           progress=progress)
        if log and left["holes"] < shut and d2v["p99"] <= tol:
            more = pull_in(c2, H2)
            cage, H, dev, d1, d2, Xc, places, kind = more[:8]
            pulls, insets = pulls + more[8], insets + more[9]
    if insets and not faces:
        # an inset cuts four 3-5 pairs into the cage (its corners); they and
        # any the first pass had to leave are slid together and cancelled
        # as there, now held to the aim the pulls brought every place
        # within: where a place would miss again the star points round it
        # stay (they are the inset's finer faces), up to four tries
        c2, H2, d2v, again, (e1, e2, X2) = _fewer_stars(cage, H, mesh, data, check, tol, bound, min_hole, level, dev,
                                                        progress, over=aim, fair=fair, attempts=4,
                                                        devx=(d1, d2, Xc))
        if again["moves"]:
            cage, H, dev, d1, d2, Xc = c2, H2, d2v, e1, e2, X2
            places, kind = misses(H, cage.V, mesh, d1, d2, Xc, aim, min_hole)
            cancelled = {"moves": cancelled.get("moves", 0) + again["moves"],
                         "starPoints": cancelled.get("starPoints", again["starPoints"])[:1]
                         + again["starPoints"][1:], "afterInsets": again["starPoints"]}
    P = H.M @ cage.V
    surface = [p for p in places if p["kind"] == "surface"]
    holes = [p for p in places if p["kind"] == "hole"]
    gaps = [p for p in places if p["kind"] == "gap"]
    worst = {"bound": round(bound, 4), "aim": round(aim, 4), "minHole": min_hole, "pulls": pulls, "insets": insets,
             "surfaceMax": round(float(max(d1[kind != 2].max(initial=0.0),
                                           d2[kind[cKDTree(P).query(Xc, workers=-1)[1]] != 2].max(initial=0.0))), 4),
             "surfacePlaces": surface[:10], "holesClosed": holes[:20], "gapsClosed": gaps[:20],
             "printableHolesClosed": int(sum(p["printable"] for p in holes)),
             "eulerNumber": {"mesh": int(mesh.euler_number), "cage": int(cage.n - len(cage.E) + len(cage.Q))}}
    worst["topology"] = topo = topology(mesh, cage, holes, min_hole, aim)
    if progress and (topo["filledCount"] or not topo["kept"]):
        progress(f"holes: genus {topo['meshGenus']} in, {topo['cageGenus']} out; {topo['filledCount']} hole(s) "
                 f"under {min_hole:g} mm filled (the printer closes them)" + ("" if topo["kept"] else f"; {topo['why']}"))
    worst["within"] = bool(not surface and not worst["printableHolesClosed"] and worst["topology"]["kept"])
    weight = bend(cage)
    rep = {"bending": float(np.median(weight)), "fairing": fairs, "folds": int(len(_folds(H, cage.V))), "tolerance": round(tol, 4),
           "noise": round(nz, 5), "tolerancePicked": why, "cageFaces": len(cage.Q),
           "irregularVertices": int((cage.valence != 4).sum()), "creaseEdges": int(cage.crease.sum()),
           "deviation": dev, "within": bool(dev["p99"] <= tol), "worst": worst, "starPointsCancelled": cancelled,
           "tries": tries, "seconds": round(time.time() - t0, 1)}
    return cage, H, rep


# ------------------------------------------------------------------ patches

def _bern(d, t):
    from math import comb
    t = np.asarray(t, float)[:, None]
    k = np.arange(d + 1)[None]
    c = np.array([comb(d, i) for i in range(d + 1)], float)[None]
    return c * t ** k * (1 - t) ** (d - k)


def _twins(cage):
    """For every face side (q, k): the other face's side on that edge."""
    m = len(cage.Q)
    flat = cage.QE.ravel()
    order = np.argsort(flat, kind="stable")
    pair = order.reshape(-1, 2)
    tw = np.empty(4 * m, np.int64)
    tw[pair[:, 0]] = pair[:, 1]
    tw[pair[:, 1]] = pair[:, 0]
    return tw // 4, tw % 4


def _side(A, k, s):
    """Side k of grids A (m, s+1, s+1, ...) from corner k to corner k+1."""
    return [A[:, :, 0], A[:, s, :], A[:, ::-1, s], A[:, 0, ::-1]][k]


def _inner(A, k, s):
    """The grid row just inside side k, in the side's direction."""
    return [A[:, :, 1], A[:, s - 1, :], A[:, ::-1, s - 1], A[:, 1, ::-1]][k]


def _ring_normals(cage, C, faces=None):
    """Exact limit normals at the cage's vertices (Catmull-Clark tangent
    masks, Halstead et al. 1993, over each vertex's ordered ring); only
    at the corners of `faces` when given."""
    Q = cage.Q
    m = len(Q)
    tq, tk = _twins(cage)
    N = np.zeros((cage.n, 3))
    done = np.zeros(cage.n, bool)
    for q0 in (range(m) if faces is None else faces):
        for k0 in range(4):
            v = int(Q[q0, k0])
            if done[v]:
                continue
            done[v] = True
            ring_e, ring_f = [], []
            q, k = q0, k0
            for _ in range(64):
                ring_e.append(C[Q[q, (k + 1) % 4]])
                ring_f.append(C[Q[q, (k + 2) % 4]])
                # previous side of q ends at v; its twin starts at v
                kp = (k - 1) % 4
                q, k = int(tq[4 * q + kp]), int(tk[4 * q + kp])
                if q == q0 and k == k0:
                    break
            n = len(ring_e)
            e, f = np.asarray(ring_e), np.asarray(ring_f)
            j = np.arange(n)
            cn = np.cos(2 * np.pi / n)
            A = 1 + cn + np.cos(np.pi / n) * np.sqrt(2 * (9 + cn))
            c0 = np.cos(2 * np.pi * j / n)
            c1 = np.cos(2 * np.pi * (j + 1) / n)
            t1 = (A * c0) @ e + (c0 + c1) @ f
            s0 = np.sin(2 * np.pi * j / n)
            s1 = np.sin(2 * np.pi * (j + 1) / n)
            t2 = (A * s0) @ e + (s0 + s1) @ f
            nv = np.cross(t1, t2)
            N[v] = nv / max(np.linalg.norm(nv), 1e-300)
    return N


def grid_normals(H, C, faces=None):
    """Exact limit-surface normals at every sample of every face's grid
    (m, s+1, s+1, 3): away from the cage's vertices every fine vertex has
    four edges, and its limit tangents are the bicubic B-spline's on its
    3 x 3 neighbours (rows across a cage edge come from the face on the
    other side); at the cage's vertices, the general tangent masks (only
    at the corners of `faces` when given: the rest of their corners are
    left at the grid's estimate)."""
    cage = H.cage
    G = H.G
    m, s1, _ = G.shape
    s = s1 - 1
    X = (H.Pm @ C)[G]                                   # fine control points on the grids
    E = np.zeros((m, s1 + 2, s1 + 2, 3))
    E[:, 1:-1, 1:-1] = X
    tq, tk = _twins(cage)
    for k in range(4):
        out = np.empty((m, s1, 3))
        for k2 in range(4):
            sel = tk.reshape(m, 4)[:, k] == k2
            if sel.any():
                qq = tq.reshape(m, 4)[sel, k]
                out[sel] = _inner(X[qq], k2, s)[:, ::-1]
        if k == 0:
            E[:, 1:-1, 0] = out
        elif k == 1:
            E[:, -1, 1:-1] = out
        elif k == 2:
            E[:, 1:-1, -1] = out[:, ::-1]
        else:
            E[:, 0, 1:-1] = out[:, ::-1]
    w = np.array([1.0, 4.0, 1.0]) / 6.0
    Tu = np.zeros((m, s1, s1, 3))
    Tv = np.zeros((m, s1, s1, 3))
    for b in range(3):
        Tu += w[b] * (E[:, 2:, b:b + s1] - E[:, :-2, b:b + s1]) / 2
        Tv += w[b] * (E[:, b:b + s1, 2:] - E[:, b:b + s1, :-2]) / 2
    N = np.cross(Tu, Tv)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-300)
    Nv = _ring_normals(cage, C, faces)
    for k, (i, j) in enumerate([(0, 0), (s, 0), (s, s), (0, s)]):
        nv = Nv[cage.Q[:, k]]
        if faces is not None:
            have = np.zeros(m, bool)
            have[faces] = True
            nv[~have] = N[~have, i, j]
        # the masks' sign follows the ring's turning; the grid's next sample says which way is out
        ref = N[:, 1 if i == 0 else s - 1, 1 if j == 0 else s - 1]
        nv = nv * np.sign(np.einsum("ij,ij->i", nv, ref))[:, None]
        N[:, i, j] = nv
    return N


def _elevate(c, to):
    """Bezier control points (d+1, ...) raised to degree `to`."""
    c = np.asarray(c, float)
    while len(c) - 1 < to:
        d = len(c) - 1
        n = np.empty((d + 2,) + c.shape[1:])
        n[0], n[-1] = c[0], c[-1]
        for i in range(1, d + 1):
            a = i / (d + 1)
            n[i] = a * c[i - 1] + (1 - a) * c[i]
        c = n
    return c


KINK = 1.0           # degrees: rectangles along the lines meeting at more than this fall back to face patches
TANGENT = 3.0        # weight of "lies in the limit's tangent plane" rows against position rows (mm per unit)
IRREGULAR_DEGREE = 7
REFINE = 0           # times a face at an extraordinary vertex is split before its corner is fitted


def cells(H, refine=REFINE):
    """The patch layout: every cage face whole where its corners are all
    regular, split `refine` times towards each extraordinary corner
    otherwise (its other quarters are exact bicubics). Returns a list of
    (face, i0, j0, size) in the face's sample grid, and for each whether
    it touches an extraordinary vertex."""
    cage = H.cage
    s = H.G.shape[1] - 1
    if s % (2 ** refine):
        raise ValueError("sample grid too coarse for the refinement")
    ev = cage.valence[cage.Q] != 4                         # (m, 4) corner is extraordinary
    cpos = [(0, 0), (s, 0), (s, s), (0, s)]
    out = []

    def touches(q, i0, j0, h):
        for k, (ci, cj) in enumerate(cpos):
            if ev[q, k] and ci in (i0, i0 + h) and cj in (j0, j0 + h):
                return True
        return False

    def walk(q, i0, j0, h, depth):
        t = touches(q, i0, j0, h)
        if t and depth < refine:
            g = h // 2
            for di, dj in ((0, 0), (g, 0), (g, g), (0, g)):
                walk(q, i0 + di, j0 + dj, g, depth + 1)
        else:
            out.append((q, i0, j0, h, t))

    for q in range(len(cage.Q)):
        walk(q, 0, 0, s, 0)
    return out


def patches(H, C, degree=3, irregular=IRREGULAR_DEGREE, tangent=TANGENT, refine=REFINE, *, caps=None):
    """Bezier patches over the cage, a list of (d+1, d+1, 3) control point
    arrays (u along a face's corner 0 -> 1, v along 0 -> 3), and their
    layout (`cells`).

    Away from extraordinary vertices the limit surface is exactly bicubic:
    those patches are the limit surface itself and meet their neighbours
    with C2 continuity. A face at an extraordinary vertex is split
    `refine` times towards it; the quarters away from it are exact
    bicubics again, and the small corner piece (degree `irregular`) is
    fitted to the exact limit points on it *and* to the exact limit tangent
    planes, so the patches round an extraordinary vertex share their edge
    curves exactly and lean on the same tangent plane: G1 to within the
    angle `patch_quality` reports. With refine=0, `caps` may supply
    whole-face B-spline poles for star quads (`subdg2.cage_caps`).
    These take the place of the corresponding Bezier nets."""
    cage = H.cage
    G = H.G
    m, s1, _ = G.shape
    s = s1 - 1
    XG = (H.M @ C)[G]
    lay = cells(H, refine)
    if caps and refine:
        raise ValueError("whole-face caps require refine=0")
    NG = grid_normals(H, C) if any(c[4] and not (caps and c[0] in caps) for c in lay) else None
    if NG is not None and cage.crease.any():
        # beside a crease each face leans on its own side's tangent plane
        # (the two-sided mean there is neither side's: a patch held to it
        # folds over the corner)
        from .subdlines import _one_sided
        NG = _one_sided(H, XG, NG)
    evv = np.zeros(len(H.fine.V), bool)
    evv[G[:, [0, s, s, 0], [0, 0, s, s]][cage.valence[cage.Q] != 4]] = True

    def side_idx(i0, j0, h, k):
        r = np.arange(h + 1)
        if k == 0:
            return i0 + r, np.full(h + 1, j0)
        if k == 1:
            return np.full(h + 1, i0 + h), j0 + r
        if k == 2:
            return i0 + h - r, np.full(h + 1, j0 + h)
        return np.full(h + 1, i0), j0 + h - r

    curves = {}
    tq_, _ = _twins(cage)
    whole_irr = np.zeros(m, bool)              # faces at a star point left whole (refine 0)
    for q, i0, j0, h, irr in lay:
        if irr and h == s:
            whole_irr[q] = True

    def curve(q, i0, j0, h, k):
        ii, jj = side_idx(i0, j0, h, k)
        ids = G[q, ii, jj]
        a, b = int(ids[0]), int(ids[-1])
        key = (min(a, b), max(a, b))
        if key not in curves:
            P = XG[q, ii, jj]
            t = np.arange(h + 1) / h
            fitted = evv[a] or evv[b]
            if h == s and whole_irr[q]:
                fitted = fitted or bool(whole_irr[int(tq_[4 * q + k])])
            if not fitted:
                d = degree
                B = _bern(d, t)
                ends = np.outer(B[:, 0], P[0]) + np.outer(B[:, d], P[-1])
                inner = np.linalg.lstsq(B[:, 1:d], P - ends, rcond=None)[0]
            else:
                d = irregular
                B, dB = _bern(d, t), _dbern(d, t)
                Nn = NG[q, ii, jj]
                ends = np.outer(B[:, 0], P[0]) + np.outer(B[:, d], P[-1])
                dends = np.outer(dB[:, 0], P[0]) + np.outer(dB[:, d], P[-1])
                ni = d - 1
                rows, rhs = [], []
                for kk in range(3):
                    R = np.zeros((h + 1, 3 * ni))
                    R[:, kk::3] = B[:, 1:d]
                    rows.append(R)
                    rhs.append((P - ends)[:, kk])
                R = np.zeros((h + 1, 3 * ni))
                for kk in range(3):
                    R[:, kk::3] = dB[:, 1:d] * Nn[:, kk:kk + 1]
                rows.append(tangent * R)
                rhs.append(-tangent * np.einsum("ij,ij->i", Nn, dends))
                inner = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0].reshape(ni, 3)
            curves[key] = (a, np.vstack([P[0], inner, P[-1]]))
        a0, cv = curves[key]
        return cv if a0 == int(ids[0]) else cv[::-1]

    out = []
    for q, i0, j0, h, irr in lay:
        if caps and q in caps:
            out.append(caps[q][1])
            continue
        d = irregular if irr else degree
        t = np.arange(h + 1) / h
        b = np.zeros((d + 1, d + 1, 3))
        for k in range(4):
            cv = _elevate(curve(q, i0, j0, h, k), d)
            if k == 0:
                b[:, 0] = cv
            elif k == 1:
                b[d, :] = cv
            elif k == 2:
                b[::-1, d] = cv
            else:
                b[0, ::-1] = cv
        B, dB = _bern(d, t), _dbern(d, t)
        n1 = h + 1
        BB = np.einsum("ia,jb->ijab", B, B).reshape(n1 * n1, (d + 1) ** 2)
        border = np.zeros((d + 1, d + 1), bool)
        border[0, :] = border[d, :] = border[:, 0] = border[:, d] = True
        bi = border.ravel()
        known = b.reshape(-1, 3)[bi]
        Xc = XG[q, i0:i0 + n1, j0:j0 + n1].reshape(-1, 3)
        Y = Xc - BB[:, bi] @ known
        if not irr:
            b.reshape(-1, 3)[~bi] = np.linalg.lstsq(BB[:, ~bi], Y, rcond=None)[0]
        else:
            Du = np.einsum("ia,jb->ijab", dB, B).reshape(n1 * n1, -1)
            Dv = np.einsum("ia,jb->ijab", B, dB).reshape(n1 * n1, -1)
            Nq = NG[q, i0:i0 + n1, j0:j0 + n1].reshape(-1, 3)
            ni = int((~bi).sum())
            rows, rhs = [], []
            for kk in range(3):
                R = np.zeros((n1 * n1, 3 * ni))
                R[:, kk::3] = BB[:, ~bi]
                rows.append(R)
                rhs.append(Y[:, kk])
            onb = np.zeros((n1, n1))
            onb[0, :] = onb[-1, :] = onb[:, 0] = onb[:, -1] = 1
            wgt = tangent * np.where(onb.ravel() > 0, 1.0, 0.3)
            for D in (Du, Dv):
                R = np.zeros((n1 * n1, 3 * ni))
                for kk in range(3):
                    R[:, kk::3] = D[:, ~bi] * Nq[:, kk:kk + 1]
                rows.append(wgt[:, None] * R)
                rhs.append(-wgt * np.einsum("ij,ij->i", Nq, D[:, bi] @ known))
            x = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
            b.reshape(-1, 3)[~bi] = x.reshape(ni, 3)
        out.append(b)
    return out, lay


def _patch_eval(b, u, v):
    d = b.shape[0] - 1
    Bu, Bv = _bern(d, u), _bern(d, v)
    return np.einsum("ia,jb,abk->ijk", Bu, Bv, b)


def _patch_normals(b, u, v):
    d = b.shape[0] - 1
    Bu, Bv = _bern(d, u), _bern(d, v)
    Su = np.einsum("ia,ib,abk->ik", _dbern(d, u), Bv, b)
    Sv = np.einsum("ia,ib,abk->ik", Bu, _dbern(d, v), b)
    n = np.cross(Su, Sv)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def patch_quality(H, C, bs, lay, *, caps=None):
    """How far each patch is from the limit surface it stands for (mm, at
    the limit samples), and the angle between neighbouring patches'
    normals along every shared edge piece (degrees; 0 to rounding between
    exact bicubics). For whole-face caps, measure the actual B-spline
    against its grid turned to put the star at (0, 0)."""
    from . import subdg2
    G = H.G
    X = H.M @ C
    err = []
    side = {}
    worst = []
    for b, (q, i0, j0, h, irr) in zip(bs, lay):
        t = np.arange(h + 1) / h
        grid = G[q]
        if caps and q in caps:
            grid = np.rot90(grid, caps[q][0])
            points = subdg2.evaluate(b, np.repeat(t, h + 1), np.tile(t, h + 1)).reshape(h + 1, h + 1, 3)
            normals = subdg2.normals
        else:
            points = _patch_eval(b, t, t)
            normals = _patch_normals
        gap = points - X[grid[i0:i0 + h + 1, j0:j0 + h + 1]]
        err.append((irr, float(np.linalg.norm(gap, axis=2).max())))
        r = np.arange(h + 1)
        sides = [(i0 + r, np.full(h + 1, j0), t, 0 * t), (np.full(h + 1, i0 + h), j0 + r, 1 + 0 * t, t),
                 (i0 + h - r, np.full(h + 1, j0 + h), 1 - t, 1 + 0 * t), (np.full(h + 1, i0), j0 + h - r, 0 * t, 1 - t)]
        for ii, jj, u, v in sides:
            n = normals(b, u, v)
            for vid, nn in zip(grid[ii, jj][1:-1], n[1:-1]):
                key = int(vid)
                if key in side:
                    worst.append(np.degrees(np.arccos(np.clip(nn @ side[key], -1, 1))))
                else:
                    side[key] = nn
    e = np.array([x[1] for x in err])
    irr = np.array([x[0] for x in err])
    w = np.array(worst) if worst else np.zeros(1)
    digits = 9 if caps else 5  # a cap can move by less than 0.00001 mm
    return {"patchToLimit": {"max": round(float(e.max()), digits),
                             "irregularMax": round(float(e[irr].max()), digits) if irr.any() else 0.0,
                             "regularMax": float(e[~irr].max()) if (~irr).any() else 0.0},
            "edgeAngle": {"max": round(float(w.max()), 4), "p99": round(float(np.percentile(w, 99)), 4)},
            "patches": len(bs), "cornerPatches": int(irr.sum())}


def _dbern(d, t):
    t = np.asarray(t, float)
    Bd = _bern(d - 1, t)
    out = np.zeros((len(t), d + 1))
    out[:, :d] -= d * Bd
    out[:, 1:] += d * Bd
    return out


def _bspline_basis(n_spans, t, d=3):
    """Clamped uniform B-spline basis of degree d over [0, n_spans] at t:
    (len(t), n_spans + d)."""
    kn = np.concatenate([np.zeros(d), np.arange(n_spans + 1, dtype=float), np.full(d, float(n_spans))])
    t = np.clip(np.asarray(t, float), 0, n_spans)
    nb = len(kn) - 1
    N = np.zeros((len(t), nb))
    for i in range(nb):
        N[:, i] = (kn[i] <= t) & (t < kn[i + 1])
    N[t >= n_spans, n_spans + d - 1] = 1.0
    N[t >= n_spans, :n_spans + d - 1] = 0.0
    for k in range(1, d + 1):
        M = np.zeros((len(t), nb - k))
        for i in range(nb - k):
            a = kn[i + k] - kn[i]
            b = kn[i + k + 1] - kn[i + 1]
            if a > 0:
                M[:, i] += (t - kn[i]) / a * N[:, i]
            if b > 0:
                M[:, i] += (kn[i + k + 1] - t) / b * N[:, i + 1]
        N = M
    return N


def _oriented(G, q, r):
    """Face q's sample grid turned so its corner r is (0, 0) and its side r
    runs along +i."""
    for k in range(4):
        A = np.rot90(G[q], k)
        s = A.shape[0] - 1
        corner = [G[q, 0, 0], G[q, s, 0], G[q, s, s], G[q, 0, s]][r]
        nxt = [G[q, s, 0], G[q, s, s], G[q, 0, s], G[q, 0, 0]][r]
        if A[0, 0] == corner and A[s, 0] == nxt:
            return k
    raise RuntimeError("face orientation")


def regions(cage, regular, limit=64):
    """Rectangles of regular cage faces, grown greedily: each a list of
    rows of (face, r), r the face's side that runs along the rectangle's
    +u. Inside one the limit surface is one bicubic B-spline."""
    tq, tk = _twins(cage)
    tq, tk = tq.reshape(-1, 4), tk.reshape(-1, 4)
    used = np.zeros(len(cage.Q), bool)

    def step(q, r, d):
        """Across local side d (0 -v, 1 +u, 2 +v, 3 -u): (face, its r)."""
        side = (d + r) % 4
        q2, k2 = int(tq[q, side]), int(tk[q, side])
        return q2, (k2 - (d + 2)) % 4

    out = []
    # seeds far from extraordinary vertices first: big rectangles grow there
    order = np.argsort(-regular.astype(int), kind="stable")
    for q0 in order:
        if used[q0] or not regular[q0]:
            continue
        R = [[(int(q0), 0)]]
        inside = {int(q0)}
        grown = True
        while grown:
            grown = False
            for d in (1, 2, 3, 0):
                if (d in (1, 3) and len(R[0]) >= limit) or (d in (0, 2) and len(R) >= limit):
                    continue
                if d == 1:
                    edge = [row[-1] for row in R]
                elif d == 3:
                    edge = [row[0] for row in R]
                elif d == 2:
                    edge = R[-1]
                else:
                    edge = R[0]
                new = [step(q, r, d) for q, r in edge]
                fs = [q for q, _ in new]
                if any(used[q] or not regular[q] or q in inside for q in fs) or len(set(fs)) != len(fs):
                    continue
                # never close a ring (a rectangle round a tube would meet itself)
                if any(step(q, r, d)[0] in inside for q, r in new):
                    continue
                # the new row/column must itself be a strip: neighbours along it
                along = 2 if d in (1, 3) else 1
                if any(step(*new[i], along) != new[i + 1] for i in range(len(new) - 1)):
                    continue
                if d == 1:
                    for row, x in zip(R, new):
                        row.append(x)
                elif d == 3:
                    for row, x in zip(R, new):
                        row.insert(0, x)
                elif d == 2:
                    R.append(new)
                else:
                    R.insert(0, new)
                inside |= set(fs)
                grown = True
        # R[j][i]: row j along +v, column i along +u
        for row in R:
            for q, _ in row:
                used[q] = True
        out.append(R)
    return out


def pack(H, C, bs, lay):
    """The patch list with every rectangle of whole regular faces merged
    into one clamped bicubic B-spline surface (exact: inside such a
    rectangle the limit surface is one C2 bicubic spline). Returns a list
    of surfaces: ("bezier", poles) or ("bspline", poles (nu, nv, 3), spans
    (a, b))."""
    cage = H.cage
    G = H.G
    s = G.shape[1] - 1
    XG = (H.M @ C)[G]
    whole = {}
    for k, (q, i0, j0, h, irr) in enumerate(lay):
        if h == s and not irr:
            whole[q] = k
    regular = np.zeros(len(cage.Q), bool)
    regular[list(whole)] = True
    out, taken = [], set()
    for R in regions(cage, regular):
        b, a = len(R), len(R[0])
        if a * b == 1:
            continue
        # the samples as one grid: inside the rectangle the limit surface is
        # one uniform bicubic spline, so the clamped one through them is
        # exact, and the fit separates into a solve along u and one along v
        X = np.empty((a * s + 1, b * s + 1, 3))
        for j, row in enumerate(R):
            for i, (q, r) in enumerate(row):
                X[i * s:i * s + s + 1, j * s:j * s + s + 1] = np.rot90(XG[q], _oriented(G, q, r))
        Bu = _bspline_basis(a, np.arange(a * s + 1) / s)
        Bv = _bspline_basis(b, np.arange(b * s + 1) / s)
        poles = np.einsum("ia,ijk,jb->abk", np.linalg.pinv(Bu).T, X, np.linalg.pinv(Bv).T, optimize=True)
        err = float(np.abs(np.einsum("ia,abk,jb->ijk", Bu, poles, Bv, optimize=True) - X).max())
        if err > 1e-6:
            continue                      # not one spline after all (a fold in the layout): keep its patches
        out.append(("bspline", poles, (a, b)))
        taken |= {whole[q] for row in R for q, _ in row}
    for k, bq in enumerate(bs):
        if k not in taken:
            out.append(("bezier", bq))
    return out


# ------------------------------------------------------------------ B-rep

def to_brep(b, sew=SEW):
    """The patches sewn into one closed OpenCascade solid (outward)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.Geom import Geom_BezierSurface
    from OCP.OCP.collections import Array2_gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .brep import _forward
    from .step import _pnt

    from OCP.Geom import Geom_BSplineSurface
    from OCP.OCP.collections import Array1_double, Array1_int

    def knots(n):
        k = Array1_double(1, n + 1)
        m = Array1_int(1, n + 1)
        for i in range(n + 1):
            k.SetValue(i + 1, float(i))
            m.SetValue(i + 1, 4 if i in (0, n) else 1)
        return k, m

    def breaks(br, d=3):                # simple knots of a bicubic; C2 ones of degree d
        k = Array1_double(1, len(br))
        m = Array1_int(1, len(br))
        for i, x in enumerate(br):
            k.SetValue(i + 1, float(x))
            m.SetValue(i + 1, d + 1 if i in (0, len(br) - 1) else d - 2)
        return k, m

    sw = BRepBuilderAPI_Sewing(sew)
    for item in b:
        if isinstance(item, tuple) and item[0] == "nurbs":
            _, P, bu, bv = item[:4]
            arr = Array2_gp_Pnt(1, P.shape[0], 1, P.shape[1])
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    arr.SetValue(i + 1, j + 1, _pnt(P[i, j]))
            ku, mu = breaks(bu)
            kv, mv = breaks(bv)
            surf = Geom_BSplineSurface(arr, ku, kv, mu, mv, 3, 3)
            if len(item) > 4 and item[4]:
                # corners cut out along the surface's own parameter lines
                # for the star points' caps (`subdg2`)
                from .subdg2 import outline
                sw.Add(_trimmed(surf, outline(bu, bv, item[4])))
                continue
            sw.Add(BRepBuilderAPI_MakeFace(surf, 1e-7).Face())
            continue
        if isinstance(item, tuple) and item[0] == "whole":
            # a rectangle with the caps at its corners in it (`subdg2.join`)
            from .subdg2 import DEGREE
            _, P, bu, bv = item
            arr = Array2_gp_Pnt(1, P.shape[0], 1, P.shape[1])
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    arr.SetValue(i + 1, j + 1, _pnt(P[i, j]))
            ku, mu = breaks(bu, DEGREE)
            kv, mv = breaks(bv, DEGREE)
            sw.Add(BRepBuilderAPI_MakeFace(Geom_BSplineSurface(arr, ku, kv, mu, mv, DEGREE, DEGREE), 1e-7).Face())
            continue
        if isinstance(item, tuple) and item[0] == "cap":
            from .subdg2 import DEGREE, knots as cap_knots, rings
            P = item[1]
            arr = Array2_gp_Pnt(1, P.shape[0], 1, P.shape[1])
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    arr.SetValue(i + 1, j + 1, _pnt(P[i, j]))
            kk, mm = cap_knots(rings(P))
            k1, m1 = Array1_double(1, len(kk)), Array1_int(1, len(kk))
            for i in range(len(kk)):
                k1.SetValue(i + 1, float(kk[i]))
                m1.SetValue(i + 1, int(mm[i]))
            sw.Add(BRepBuilderAPI_MakeFace(Geom_BSplineSurface(arr, k1, k1, m1, m1, DEGREE, DEGREE), 1e-7).Face())
            continue
        if isinstance(item, tuple) and item[0] == "bspline":
            _, P, (na, nb) = item
            arr = Array2_gp_Pnt(1, P.shape[0], 1, P.shape[1])
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    arr.SetValue(i + 1, j + 1, _pnt(P[i, j]))
            ku, mu = knots(na)
            kv, mv = knots(nb)
            sw.Add(BRepBuilderAPI_MakeFace(Geom_BSplineSurface(arr, ku, kv, mu, mv, 3, 3), 1e-7).Face())
            continue
        bq = item[1] if isinstance(item, tuple) else item
        n = bq.shape[0]
        arr = Array2_gp_Pnt(1, n, 1, n)
        for i in range(n):
            for j in range(n):
                arr.SetValue(i + 1, j + 1, _pnt(bq[i, j]))
        sw.Add(BRepBuilderAPI_MakeFace(Geom_BezierSurface(arr), 1e-7).Face())
    sw.Perform()
    free = int(sw.NbFreeEdges())
    ex = TopExp_Explorer(sw.SewedShape(), TopAbs_SHELL)
    shells = []
    while ex.More():
        shells.append(TopoDS.Shell(ex.Current()))
        ex.Next()
    if len(shells) > 1 and free == 0:
        # closed pieces: a cage that came apart at a pinch of the mesh (two
        # bodies touching along an edge) or crumbs a hole's rim left. Each
        # closed shell is a solid; crumbs under a thousandth of the body go,
        # real pieces are fused back (an iPhone mount's filled slots left
        # one body and two crumbs).
        from .step import _volume

        solids = sorted((_forward(BRepBuilderAPI_MakeSolid(sh).Solid()) for sh in shells),
                        key=lambda so: -abs(_volume(so)))
        big = abs(_volume(solids[0]))
        keep = [so for so in solids if abs(_volume(so)) > 1e-3 * big]
        solid = keep[0]
        if len(keep) > 1:
            from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
            from OCP.OCP.collections import List_TopoDS_Shape      # as latticestep.py (this OCP has no TopTools_ListOfShape)

            args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
            args.Append(keep[0])
            for so in keep[1:]:
                tools.Append(so)
            fu = BRepAlgoAPI_Fuse()
            fu.SetArguments(args)
            fu.SetTools(tools)
            fu.Build()
            if not fu.IsDone():
                raise RuntimeError(f"sewing left {len(shells)} closed shells that would not fuse")
            solid = fu.Shape()
        return solid, free
    if len(shells) != 1:
        raise RuntimeError(f"sewing left {len(shells)} shells, {free} free edges")
    solid = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
    return _forward(solid), free


def _trimmed(surf, pts, tol=1e-7):
    """A face of `surf` bounded by the closed polygon `pts` in its
    parameters, every side along a parameter line: the edge's 3-D curve is
    the surface's own iso-curve and its 2-D curve the straight line, so the
    edge lies on the surface exactly."""
    from OCP.BRep import BRep_Builder
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Dir2d, gp_Pnt2d
    from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS_Edge, TopoDS_Face, TopoDS_Vertex, TopoDS_Wire

    bb = BRep_Builder()
    face = TopoDS_Face()
    bb.MakeFace(face, surf, tol)
    vs = []
    for u, v in pts:
        vx = TopoDS_Vertex()
        bb.MakeVertex(vx, surf.Value(u, v), tol)
        vs.append(vx)
    wire = TopoDS_Wire()
    bb.MakeWire(wire)
    n = len(pts)
    for i in range(n):
        (ua, va), (ub, vb) = pts[i], pts[(i + 1) % n]
        if abs(va - vb) < 1e-9:
            c3, c2, t0, t1 = surf.VIso(va), Geom2d_Line(gp_Pnt2d(0.0, va), gp_Dir2d(1.0, 0.0)), ua, ub
        else:
            c3, c2, t0, t1 = surf.UIso(ua), Geom2d_Line(gp_Pnt2d(ua, 0.0), gp_Dir2d(0.0, 1.0)), va, vb
        e = TopoDS_Edge()
        bb.MakeEdge(e, c3, tol)
        bb.UpdateEdge(e, c2, face, tol)
        fwd = t1 > t0
        bb.Range(e, min(t0, t1), max(t0, t1))
        first, last = (vs[i], vs[(i + 1) % n]) if fwd else (vs[(i + 1) % n], vs[i])
        bb.Add(e, first.Oriented(TopAbs_FORWARD))
        bb.Add(e, last.Oriented(TopAbs_REVERSED))
        bb.Add(wire, e.Oriented(TopAbs_FORWARD if fwd else TopAbs_REVERSED))
    wire.Closed(True)
    bb.Add(face, wire)
    return face


def write_cage_obj(cage, path):
    with open(path, "w") as fh:
        fh.write("# loadpath subd cage: Catmull-Clark control mesh\n")
        for v in cage.V:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for q in cage.Q:
            fh.write("f " + " ".join(str(int(i) + 1) for i in q) + "\n")


def missed(rep):
    """What a surface's report (`export_surface`) says it did not hold: the
    tolerance at the 99th percentile, the process accuracy at the worst
    point, a printable hole, the part's topology. A valid closed solid can
    miss all four, so a caller asks this before it hands the STEP on. One
    sentence, or None when all are held."""
    w, out = rep["worst"], []
    if not rep["within"]:
        out.append(f"1% of the surface is more than {rep['deviation']['p99']:.3g} mm off the mesh, tolerance {rep['tolerance']:.3g} mm")
    if w["surfacePlaces"]:
        p = max(w["surfacePlaces"], key=lambda q: q["miss"])
        out.append(f"{p['miss']:.3g} mm off at {p['at']}, bound {w['bound']:.3g} mm")
    elif w["patchesMax"] > w["bound"]:
        out.append(f"up to {w['patchesMax']:.3g} mm off, bound {w['bound']:.3g} mm")
    if w["printableHolesClosed"]:
        out.append("a hole the process can print is closed")
    if not w["topology"]["kept"]:
        out.append(w["topology"].get("why") or "holes or handles differ from the mesh")
    return "the STEP does not hold its tolerance: " + "; ".join(out) if out else None


def export_surface(mesh, path, tolerance=None, faces=None, degree=3, progress=None, cage_path=None, packed=True,
                   layout="lines", g2=True, **kw):
    """Mesh in, STEP of a few smooth patches out. Returns a report. With
    `g2` every star point of the cage gets a curvature-continuous cap
    (`subdg2`: its n faces one bi-6 face each, the rectangles the limit
    surface itself and C2 to each other); without, its corner is fitted
    to the limit (G1 to a fraction of a degree, n faces fewer a star
    point)."""
    import os

    from OCP.BRepCheck import BRepCheck_Analyzer

    from .step import _volume, write_step

    t0 = time.time()
    cage, H, rep = surface_mesh(mesh, tolerance=tolerance, faces=faces, progress=progress, **kw)
    if cage_path:
        # written before the patches: a cage whose patches do not sew is
        # still there to look at
        write_cage_obj(cage, cage_path)
        rep["cage"] = str(cage_path)
    Hp = Hierarchy(Cage(cage.V, cage.Q, sharp=cage.sharp), LEVEL + 1)
    rep["folds"] = int(len(_folds(Hp, cage.V)))      # the fit's own, as fairfit reports its (`_folds`)
    b = None
    kinked = None
    by_faces = None

    def faces_patches():
        # a star point's faces whole, as degree-7 patches; split once toward it
        # (quintic corners) where that misses the limit surface by more than a
        # third of the tolerance
        bs, lay = patches(Hp, cage.V, degree, irregular=7, refine=0)
        fq = patch_quality(Hp, cage.V, bs, lay)
        if fq["patchToLimit"]["max"] > rep["tolerance"] / 3:
            bs, lay = patches(Hp, cage.V, degree, irregular=5, refine=1)
            fq = patch_quality(Hp, cage.V, bs, lay)
            fq["starPointsSplit"] = True
        return bs, lay, fq

    if layout == "lines":
        # rectangles along the cage's own lines, star points at their corners
        from .subdlines import lay_out
        b, q = lay_out(Hp, cage.V, rep["tolerance"], progress=progress, g2=g2, misses=True)
        if g2 and b is not None and q.get("caps", {}).get("fitted"):
            # star points no cap fits (a crumpled spot of the cage: the
            # limit is no graph over the tangent plane there, or the cap
            # folds) keep a fitted corner. Beside capped neighbours that
            # corner was seen not to sew (an arm link's fresh cage: 44 free
            # edges; the rows round the caps are held now) and to kink (1.35
            # deg there, 1.18 on a water bottle: a line's slope asked at its
            # capped end; lay_out keeps the capped neighbours of a fitted
            # corner that still kinks fitted too). Should the caps still not
            # sew or kink, the part gets the rectangles without caps.
            why = (f"meets at up to {q['edgeAngle']['max']:.2f} deg" if q["edgeAngle"]["max"] > KINK else None)
            if why is None and not any(x[0] == "band" for x in b):
                free0 = to_brep([x for x in b if x[0] != "band"])[1]
                why = f"sews with {free0} free edges" if free0 else None
            if why:
                if progress:
                    progress(f"lines layout with caps {why} ({q['caps']['fitted']} star points without a cap); "
                             "laid without caps")
                b, q = lay_out(Hp, cage.V, rep["tolerance"], progress=progress, g2=False, misses=True)
                if q is not None:
                    q["capsDropped"] = why
        if b is not None and q["edgeAngle"]["max"] > KINK:
            # kept: face-by-face patches round many star points on creases
            # can fail to sew (an optimized lid: 66 free edges, 9,905 faces),
            # and a kink of a degree or two at a point beats no solid
            kinked = (b, dict(q))
            b, q["layout"] = None, f"rectangles meet at up to {q['edgeAngle']['max']:.2f} deg"
        if b is not None and q.get("missed"):
            # a rectangle misses the limit by more than a third of the
            # tolerance: where the limit is that hard to follow (a 20-valent
            # star point closing a water bottle's neck, the limit folded
            # over: 0.047 mm) the face-by-face patches miss too, by more
            # (0.72 mm there, and 413 tangent breaks where the rectangles
            # have one), so they are taken only where they come closer
            by_faces = faces_patches()
            if by_faces[2]["patchToLimit"]["max"] < q["patchToLimit"]["max"]:
                b, q["layout"] = None, q["missed"]
            else:
                q["facesPatchToLimit"] = by_faces[2]["patchToLimit"]["max"]
                if progress:
                    progress(f"lines layout: {q['missed']}; kept, face-by-face patches miss by "
                             f"{by_faces[2]['patchToLimit']['max']:.4f} mm")
        if b is not None:
            band = [x for x in b if x[0] == "band"]
            b = [x for x in b if x[0] != "band"]
            if band:
                bs, lay = patches(Hp, cage.V, degree, irregular=7, refine=0)
                keep = set(band[0][1].tolist())
                sel = [k for k, c in enumerate(lay) if c[0] in keep]
                b += pack(Hp, cage.V, [bs[k] for k in sel], [lay[k] for k in sel])
            q["patches"] = len(b)
            rep["patches"] = q
        elif progress:
            progress(f"lines layout: {q.get('layout')}; patches face by face")
    if b is None:
        b, lay, q = by_faces or faces_patches()
        q["layout"] = "faces"
        rep["patches"] = q
        if packed:
            b = pack(Hp, cage.V, b, lay)
            rep["patches"]["packedSurfaces"] = int(sum(1 for x in b if x[0] == "bspline"))
    # the written patches sit within patchToLimit of the limit surface, so
    # their worst point away from closed holes is within this
    w = rep["worst"]
    within0 = w["within"]
    w["patchesMax"] = round(w["surfaceMax"] + rep["patches"]["patchToLimit"]["max"], 4)
    w["within"] = bool(w["within"] and w["patchesMax"] <= w["bound"])
    shape, free = to_brep(b)
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    if kinked is not None and (free or not valid):
        kb, kq = kinked
        band = [x for x in kb if x[0] == "band"]
        kb = [x for x in kb if x[0] != "band"]
        if band:
            bs, lay = patches(Hp, cage.V, degree, irregular=7, refine=0)
            keep = set(band[0][1].tolist())
            sel = [k for k, c in enumerate(lay) if c[0] in keep]
            kb += pack(Hp, cage.V, [bs[k] for k in sel], [lay[k] for k in sel])
        kshape, kfree = to_brep(kb)
        if not kfree and BRepCheck_Analyzer(kshape).IsValid():
            if progress:
                progress(f"face-by-face patches sew with {free} free edges; the rectangles kept "
                         f"(they meet at up to {kq['edgeAngle']['max']:.2f} deg)")
            kq["patches"] = len(kb)
            kq["kinkKept"] = True
            rep["patches"] = kq
            b, shape, free, valid = kb, kshape, 0, True
            w["patchesMax"] = round(w["surfaceMax"] + kq["patchToLimit"]["max"], 4)
            w["within"] = bool(within0 and w["patchesMax"] <= w["bound"])
    # points as OpenCascade writes them: rounding the poles of a degree-7
    # patch to 10 nm moves it off its own edges, and a reader cannot mesh it
    wrote = write_step(shape, path, verify=True, decimals=None) if valid and not free else None
    if (wrote is None or not wrote.get("readBackValid", True)) and rep["patches"].get("layout") == "lines":
        # rectangles that do not sew into a closed solid, or that a reader
        # does not get back as one: face by face
        why = f"sews with {free} free edges" if wrote is None else "does not read back as a valid solid"
        wrote = None
        if progress:
            progress(f"lines layout {why}; patches face by face")
        b, lay = patches(Hp, cage.V, degree, irregular=7, refine=0)
        q = patch_quality(Hp, cage.V, b, lay)
        if q["patchToLimit"]["max"] > rep["tolerance"] / 3:
            b, lay = patches(Hp, cage.V, degree, irregular=5, refine=1)
            q = patch_quality(Hp, cage.V, b, lay)
            q["starPointsSplit"] = True
        q["layout"] = f"faces (lines layout {why})"
        rep["patches"] = q
        if packed:
            b = pack(Hp, cage.V, b, lay)
        shape, free = to_brep(b)
        valid = bool(BRepCheck_Analyzer(shape).IsValid())
        w["patchesMax"] = round(w["surfaceMax"] + q["patchToLimit"]["max"], 4)
        w["within"] = bool(not w["surfacePlaces"] and not w["printableHolesClosed"]
                           and w.get("topology", {}).get("kept", True) and w["patchesMax"] <= w["bound"])
    if wrote is None:
        wrote = write_step(shape, path, verify=valid, decimals=None)
    rep.update({"path": str(path), "bytes": os.path.getsize(path), "stepFaces": int(len(b)), "freeEdges": free,
                "valid": bool(valid and wrote.get("readBackValid", valid)),
                "volume": round(_volume(shape), 3), "meshVolume": round(float(mesh.volume), 3),
                "seconds": round(time.time() - t0, 1)})
    rep["missed"] = missed(rep)
    rep["shape"] = shape
    return rep


def tessellate(shape, deflection=0.01, angle=0.1):
    """The B-rep finely triangulated: (trimesh, face index of each
    triangle), for renders and checks that need to see the patches."""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    BRepMesh_IncrementalMesh(shape, deflection, False, angle, True)
    V, F, I = [], [], []
    off = 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    k = 0
    while ex.More():
        f = TopoDS.Face(ex.Current())
        ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            k += 1
            continue
        tr = loc.Transformation()
        nn, nt = tri.NbNodes(), tri.NbTriangles()
        v = np.array([[p.X(), p.Y(), p.Z()] for p in (tri.Node(i + 1).Transformed(tr) for i in range(nn))])
        t = np.array([tri.Triangle(i + 1).Get() for i in range(nt)], np.int64) - 1
        if f.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        V.append(v)
        F.append(t + off)
        I.append(np.full(nt, k))
        off += nn
        k += 1
    m = trimesh.Trimesh(np.concatenate(V), np.concatenate(F), process=False)
    return m, np.concatenate(I)


def surface_file(source, out, size=None, scale=None, up=None, tolerance=None, accuracy=None, faces=None,
                 progress=None, ripple=None):
    """`loadpath surface`: any mesh in (repaired by exterior.load_exterior
    when it is open, self-intersecting or carries debris), `out` (.step),
    `out` .cage.obj and .json beside it. Returns the report (no shape); `ok`
    is false, and `missed` says why, when the STEP is written but does not
    hold its tolerance."""
    import json
    import os

    import trimesh

    from .exterior import load_exterior

    ext = load_exterior(source, size=size, scale=scale, up=up)
    src = None
    try:
        raw = trimesh.load(source, force="mesh", process=False)
        raw.apply_transform(ext.transform)
        src = raw
    except Exception:            # an SDF or CAD source: no triangles of its own to read noise from
        pass
    stem = os.path.splitext(out)[0]
    # a folder named in --out that is not there yet: made, not found missing after the whole fit
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    rep = export_surface(ext.mesh, out, tolerance=tolerance, accuracy=accuracy, faces=faces, source=src,
                         ripple=ripple, cage_path=stem + ".cage.obj", progress=progress)
    rep.pop("shape", None)
    rep["intake"] = {"kind": ext.report.get("kind"), "wrapped": "wrap" in ext.report,
                     "warnings": ext.report.get("warnings", [])}
    rep["ok"] = bool(rep["valid"] and rep["freeEdges"] == 0 and not rep["missed"])
    with open(stem + ".json", "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return rep
