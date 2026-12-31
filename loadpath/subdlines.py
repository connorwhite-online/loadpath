"""
A subdivision surface's patches laid along its own lines: fewer, larger
faces (subd.py's patch writer).

subd.py writes every cage face that touches an extraordinary vertex (a
star point: three, five or more edges) as its own degree-7 Bezier patch,
and merges only the regular faces into rectangles. On a fitted cage most
faces are regular, but a hundred star points with four or five faces
each are four hundred patches, most of the STEP.

Here every edge line leaving a star point is drawn on until it meets
another star point or a line already drawn (a motorcycle graph, Eppstein
et al. 2008). The pieces between the lines are rectangles of cage faces
with star points only at their corners, and each is one B-spline surface:

- along the lines the limit surface is a cubic spline, exact, except on
  the edge that ends at a star point, where the spline's knots are halved
  toward the star point (1/2, 1/4, ... 1/16 of the edge) and the curve is
  fitted to the exact limit points and tangent planes;
- every line is fitted once, and the two rectangles beside it take the
  same curve as their edge (by refitting it on their own knots, exact,
  since their knots hold the line's): they share their edges exactly;
- inside, the poles are fitted to the exact limit points and tangent
  planes, so rectangles round a star point meet G1 to a fraction of a
  degree (reported); away from star points the fit is exact, and
  neighbours meet C2.

Returns the surfaces or None, and subd.py keeps its own patches when the
layout does not come out (a line that closes on itself, a fit outside the
tolerance).
"""
from __future__ import annotations

import numpy as np

DEPTH = None         # knots halved toward a star point down to the samples' spacing (1/32 of the edge)
TANGENT = 3.0        # weight of the tangent-plane rows against position rows (subd.TANGENT)
PIN = 1e4            # weight that holds a line on the limit point at every cage vertex


def _sp():
    import scipy.sparse as sp
    return sp


def _full(br, d=3):
    """Clamped knot vector from sorted breakpoints."""
    br = np.asarray(br, float)
    return np.concatenate([np.full(d, br[0]), br, np.full(d, br[-1])])


def basis(br, t, d=3, der=False):
    """Clamped B-spline basis over breakpoints `br` at t: (len(t), len(br)
    + d - 1), and its derivative when `der`."""
    from scipy.interpolate import BSpline

    kn = _full(br, d)
    t = np.clip(np.asarray(t, float), br[0], br[-1])
    N = BSpline.design_matrix(t, kn, d).toarray()
    if not der:
        return N
    # degree d - 1 on the knots less the outer two, whose functions have no span
    low = BSpline.design_matrix(t, kn[1:-1], d - 1).toarray()
    span = kn[d + 1:-1] - kn[1:-d - 1]
    low = np.divide(d * low, span, out=np.zeros_like(low), where=span > 0)
    return N, np.pad(low, ((0, 0), (1, 0))) - np.pad(low, ((0, 0), (0, 1)))


def _halves(n, start, end):
    """Breakpoints 0..n, halved `start` times into the first span (toward
    a star point there) and `end` times into the last."""
    br = list(range(n + 1))
    for j in range(1, start + 1):
        br.append(2.0 ** -j)
    for j in range(1, end + 1):
        br.append(n - 2.0 ** -j)
    return np.unique(np.asarray(br, float))


def _rowkron(P, Q):
    """Row-wise Kronecker product of two B-spline basis matrices (each row
    at most four nonzeros), sparse: row i is kron(P[i], Q[i])."""
    sp = _sp()
    n, nq = len(P), Q.shape[1]
    ip = np.sort(np.argsort(-np.abs(P), axis=1)[:, :4], axis=1)
    iq = np.sort(np.argsort(-np.abs(Q), axis=1)[:, :4], axis=1)
    r = np.arange(n)[:, None]
    val = (P[r, ip][:, :, None] * Q[r, iq][:, None, :]).reshape(n, -1)
    col = (ip[:, :, None] * nq + iq[:, None, :]).reshape(n, -1)
    return sp.csr_matrix((val.ravel(), (np.repeat(np.arange(n), 16), col.ravel())), shape=(n, P.shape[1] * nq))


def _bicubic_finer(Xq):
    """A face's samples (s+1, s+1, 3) one level finer, (2s+1, 2s+1, 3)
    points and normals, when its limit is one bicubic (a face whose ring
    of cage faces is regular): the bicubic through the samples, exact to
    round-off there. None when it is not one (the samples miss it)."""
    s = Xq.shape[0] - 1
    t = np.arange(s + 1) / s
    V = np.vander(t, 4, increasing=True)
    Vi = np.linalg.pinv(V)                                   # (4, s+1)
    c = np.einsum("ai,bj,ijk->abk", Vi, Vi, Xq)
    fit = np.einsum("ia,jb,abk->ijk", V, V, c)
    if np.abs(fit - Xq).max() > 1e-9 * max(1.0, float(np.ptp(Xq.reshape(-1, 3), axis=0).max())):
        return None
    t2 = np.arange(2 * s + 1) / (2 * s)
    V2 = np.vander(t2, 4, increasing=True)
    D2 = np.c_[np.zeros(len(t2)), np.ones(len(t2)), 2 * t2, 3 * t2 ** 2]
    X2 = np.einsum("ia,jb,abk->ijk", V2, V2, c)
    N2 = np.cross(np.einsum("ia,jb,abk->ijk", D2, V2, c), np.einsum("ia,jb,abk->ijk", V2, D2, c))
    N2 /= np.maximum(np.linalg.norm(N2, axis=2, keepdims=True), 1e-300)
    return X2, N2


def finer_grids(H, C, faces, rings=3, batch=64, *, normals=True):
    """The limit surface one level finer than H on the cage faces `faces`:
    {face: (points (2s+1, 2s+1, 3), one-sided normals)}, the same (u, v)
    as H.G, every other sample H's own. With normals=False the second
    entry is None, saving the tangent masks when only positions are needed.

    Toward a star point the limit is not a bicubic and a rectangle's knots
    halve down to the samples' spacing. At H's (1/16 of an edge) the
    smallest spans have their two ends and nothing between: one halving
    fewer leaves the fit free to fold (1.5 deg between rectangles beside a
    star point on a crease on an optimized lid), one more is singular.
    With these samples the knots halve to 1/32 and the spans are fixed. The whole cage one level finer does not fit in memory (a 12k
    cage is 3.1M faces at H's level), so each face is subdivided once more
    on its own: H's fine faces on it and `rings` rings round them (a fine
    limit point reads two rings of the level before), the open patch
    closed by a mirrored copy glued along its rim, the rim a crease. The
    copy only changes points within two rings of the rim."""
    from scipy.sparse import csr_matrix

    from .subd import Cage, Hierarchy, grid_normals

    F = H.fine
    nf, s = len(F.Q), H.G.shape[1] - 1
    # what every call on this hierarchy and these control points shares
    # (a call for one face used to cost 0.7 s of it on a 12k cage)
    kept = getattr(H, "_finer", None)
    if kept is None or kept[0] is not C:
        vf = csr_matrix((np.ones(F.Q.size), (F.Q.ravel(), np.repeat(np.arange(nf), 4))), shape=(F.n, nf))
        by_root = np.argsort(H.root, kind="stable")
        start = np.searchsorted(H.root[by_root], np.arange(len(H.cage.Q) + 1))
        kept = H._finer = (C, H.Pm @ C, vf, by_root, start)
    _, Pf, vf, by_root, start = kept
    fsharp = F.crease
    out = {}
    faces = np.asarray(sorted(set(int(q) for q in faces)), np.int64)
    for b0 in range(0, len(faces), batch):
        roots = faces[b0:b0 + batch]
        core = np.concatenate([by_root[start[r]:start[r + 1]] for r in roots])
        sel = np.zeros(nf, bool)
        sel[core] = True
        for _ in range(rings):
            vs = np.unique(F.Q[sel])
            sel[np.unique(vf[vs].indices)] = True
        fs = np.flatnonzero(sel)
        Qs = F.Q[fs]
        used, Ql = np.unique(Qs, return_inverse=True)
        Ql = Ql.reshape(-1, 4)
        # the rim: edges with one face in the patch
        e = np.sort(np.stack([Ql, np.roll(Ql, -1, axis=1)], -1).reshape(-1, 2), axis=1)
        key = e[:, 0] * len(used) + e[:, 1]
        uk, cnt = np.unique(key, return_counts=True)
        rim = uk[cnt == 1]
        on_rim = np.zeros(len(used), bool)
        on_rim[rim // len(used)] = True
        on_rim[rim % len(used)] = True
        twin = np.where(on_rim, np.arange(len(used)), len(used) + np.cumsum(~on_rim) - 1)
        Vp = np.r_[Pf[used], Pf[used[~on_rim]]]
        Qp = np.r_[Ql, twin[Ql][:, ::-1]]
        # creases: the part's own (both copies) and the rim
        fe = F.E[fsharp]
        loc = np.full(F.n, -1)
        loc[used] = np.arange(len(used))
        fe = loc[fe]
        fe = fe[(fe >= 0).all(1)]
        sh = np.r_[fe, twin[fe], np.stack([rim // len(used), rim % len(used)], 1)]
        try:
            P = Cage(Vp, Qp, sharp=sh)
        except ValueError:
            # a rim that touches itself (a pinch): these faces stay at H's level
            continue
        H1 = Hierarchy(P, 1)
        X1 = (H1.M @ P.V)[H1.G]
        # normals only on the core's faces (H1's faces are P's, in P's order)
        if normals:
            pos = np.searchsorted(fs, core)
            N1 = grid_normals(H1, P.V, pos)
            if P.crease.any():
                N1 = _one_sided(H1, X1, N1, pos)
        for r in roots:
            js = by_root[start[r]:start[r + 1]]
            Xr = np.full((2 * s + 1, 2 * s + 1, 3), np.nan)
            Nr = np.full_like(Xr, np.nan) if normals else None
            pj = np.searchsorted(fs, js)
            h = np.arange(3) / 2
            ij = np.rint((H.o[js, None, None] + H.au[js, None, None] * h[:, None, None]
                          + H.av[js, None, None] * h[None, :, None]) * 2 * s).astype(int)
            Xr[ij[..., 0], ij[..., 1]] = X1[pj]
            if normals:
                Nr[ij[..., 0], ij[..., 1]] = N1[pj]
            if not np.isnan(Xr).any():
                out[int(r)] = (Xr, Nr)
    return out


def _one_sided(H, XG, NG, faces=None):
    """Normals on the grids of faces beside a crease taken from the face's
    own side: across a crease the limit surface turns a corner, and the
    two-sided masks give the mean of the two sides' normals there."""
    cage = H.cage
    Q, QE = cage.Q, cage.QE
    sh = cage.sharpness
    on = cage.crease[QE].any(axis=1) | (sh[Q] > 0).any(axis=1)
    if faces is not None:
        on &= np.isin(np.arange(len(Q)), faces)
    s = XG.shape[1] - 1
    NG = NG.copy()
    for q in np.flatnonzero(on):
        X = XG[q]
        # second-order differences inside the face, one-sided at its sides
        Xu = np.gradient(X, axis=0, edge_order=2)
        Xv = np.gradient(X, axis=1, edge_order=2)
        N = np.cross(Xu, Xv)
        N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-300)
        # oriented as the face's own normals
        if np.einsum("ijk,ijk->", N, NG[q]) < 0:
            N = -N
        mask = np.zeros((s + 1, s + 1), bool)
        for k in range(4):
            if cage.crease[QE[q, k]]:
                side = [(slice(None), 0), (s, slice(None)), (slice(None), s), (0, slice(None))][k]
                mask[side] = True
        for k, (i, j) in enumerate(((0, 0), (s, 0), (s, s), (0, s))):
            if sh[Q[q, k]] > 0:
                mask[i, j] = True
        NG[q][mask] = N[mask]
    return NG


def motorcycles(cage):
    """Every edge line leaving a star point, drawn on one edge at a time
    (all at once, so none takes more than its share) until it meets a
    star point or a line already drawn. Returns the drawn edges (bool per
    cage edge)."""
    from collections import deque

    from .subd import _twins
    Q, QE = cage.Q, cage.QE
    tq, tk = _twins(cage)
    tq, tk = tq.reshape(-1, 4), tk.reshape(-1, 4)
    cut = np.zeros(len(cage.E), bool)
    hit = cage.valence != 4
    hit = hit.copy()
    ev = np.argwhere(cage.valence[Q] != 4)
    run = deque((int(q), int(k)) for q, k in ev)
    cr = getattr(cage, "crease", None)
    if cr is not None and cr.any():
        # creases are lines already drawn (a patch boundary: the surface
        # turns a corner there); where one ends or turns at a regular vertex
        # a line goes on straight from it, as from a star point
        cut |= cr
        hit |= cage.sharpness > 0
        for q, k in np.argwhere(cr[QE]):
            w = int(Q[q, (k + 1) % 4])
            if cage.valence[w] == 4:
                q2, k2 = int(tq[q, (k + 1) % 4]), int(tk[q, (k + 1) % 4])
                run.append((q2, (k2 + 1) % 4))
    while run:
        q, k = run.popleft()
        e = QE[q, k]
        if cut[e]:
            continue
        cut[e] = True
        w = int(Q[q, (k + 1) % 4])
        if hit[w]:
            continue
        hit[w] = True
        q2, k2 = int(tq[q, (k + 1) % 4]), int(tk[q, (k + 1) % 4])
        run.append((q2, (k2 + 1) % 4))
    return cut


def lay_out(H, C, tolerance, depth=DEPTH, tangent=TANGENT, progress=None, merge=True, finer=True, g2=True,
            _floor={}, cuts=None, misses=False, _fitted=frozenset(), whole=True):
    """The cage's limit surface as rectangles along its lines: (surfaces,
    report) or (None, report) when the layout does not come out (with
    `misses`, a layout whose only fault is a rectangle farther from the
    limit than a third of the tolerance still comes back, its report's
    "missed" saying where, for the caller to weigh against the face-by-face
    patches, which miss too where the limit is that hard to follow). A
    surface is ("nurbs", poles (nu, nv, 3), u breakpoints, v breakpoints,
    corners cut out for caps) or, for a band with no corner (round a tube,
    no star point on it), subd.pack's exact pieces; with `g2`, also
    ("cap", poles (11, 11, 3)) round every star point (`subdg2`: the n
    faces there are one curvature-continuous surface, the rectangles are
    the limit surface itself outside them and meet C2). `whole`: a
    rectangle and the caps at its corners are written as one bi-6 face,
    ("whole", poles, u breakpoints, v breakpoints) (`subdg2.join`: the
    same surface, untrimmed) while the file's pole budget lasts
    (`subdg2.joinable`; "all": every one), the rest as a trimmed bicubic
    and a face a cap."""
    from . import subdg2
    from .subd import _oriented, _twins, grid_normals
    sp = _sp()
    cage = H.cage
    Q, QE, G = cage.Q, cage.QE, H.G
    m = len(Q)
    s = G.shape[1] - 1
    XG = (H.M @ C)[G]
    NG = grid_normals(H, C)
    crease_fine = set()
    if cage.crease.any():
        NG = _one_sided(H, XG, NG)
        crease_fine = set(np.unique(H.fine.sharp).tolist())
    tq, tk = _twins(cage)
    tq, tk = tq.reshape(-1, 4), tk.reshape(-1, 4)
    evv = cage.valence != 4
    evf = evv[Q].any(axis=1)
    # a vertex where a crease turns, where three or more creases meet (the
    # corner rule), or where a crease ends (a dart): the limit round it is
    # no bicubic either (up to 0.034 mm a face off on an optimized lid's
    # boss seats, 0.11 mm beside a wrist link's darts, where star points'
    # faces were 0.11), so the curves and rectangles treat it as a star
    # point: a stop, knots halved toward it, every sample row in its faces
    ce_at = np.bincount(cage.E[cage.crease].ravel(), minlength=cage.n)
    cq = cage.crease[QE]
    turn = np.zeros(cage.n, bool)
    turn[Q[cq & np.roll(cq, 1, axis=1)]] = True
    irr = evv | (ce_at == 1) | (ce_at >= 3) | ((ce_at == 2) & turn)
    irf = irr[Q].any(axis=1)
    # star points that get a curvature-continuous cap (`subdg2`): no crease
    # on their faces, and the faces' corner cells a graph over the tangent
    # plane. The rest (`old`) keep the corner fitted to the limit.
    g2v = np.zeros(cage.n, bool)
    star = {}                                 # star point -> (frame, quadric, level, rings)
    k0, m0 = subdg2.DEFAULT if g2 is True else g2 if g2 else (0, 0)
    if m0 > k0:
        # a cap wider than half a face would reach a face's other star point
        raise ValueError(f"a cap of {m0} rings needs level {m0} or more, got {k0}")
    if g2:
        g2v = evv & (cage.sharpness == 0)
        g2v[Q[cq.any(axis=1)]] = False
        g2v[list(_fitted)] = False
        pts = {}
        for q, k in np.argwhere(g2v[Q]):
            r = _oriented(G, q, k)
            pts.setdefault(int(Q[q, k]), []).append((np.rot90(XG[q], r), np.rot90(NG[q], r)))
        for v, ps in pts.items():
            fr = subdg2.frame(ps[0][0][0, 0], ps[0][1][0, 0])
            # the cap asked for where its piece of the limit is a graph over
            # the tangent plane and the cell and its first ring are within
            # the patches' third of the tolerance of their quadric, else
            # smaller; where none is (a 7- to 9-valent point on a crumpled
            # cage: the limit turns 70 degrees in a third of a millimetre),
            # the smallest, and what it moves is reported and counted
            # (`caps.over`)
            for k in range(max(k0, _floor.get(v, k0)), subdg2.LEVELS + 1):
                pk, f = ps, 1
                if subdg2.cell(k) * s < 1:
                    # the cell between two samples: the faces one level finer
                    if not finer:
                        break
                    fs = [(int(q), int(kk)) for q, kk in np.argwhere(Q == v)]
                    fg = finer_grids(H, C, [q for q, _ in fs])
                    if any(q not in fg for q, _ in fs):
                        break
                    pk = [(np.rot90(fg[q][0], _oriented(G, q, kk)), np.rot90(fg[q][1], _oriented(G, q, kk)))
                          for q, kk in fs]
                    f = 2
                h = int(round(subdg2.size(k, m0) * s * f))
                if min(float((nn[:h + 1, :h + 1] @ fr[1][2]).min()) for _, nn in pk) <= 0:
                    continue
                h = int(round(2 * subdg2.cell(k) * s * f))
                P = np.concatenate([x[:h + 1, :h + 1].reshape(-1, 3) for x, _ in pk])
                c, res = subdg2.quadric((P - fr[0]) @ fr[1].T)
                star[v] = (fr, c, k, m0)
                if res <= tolerance / 3:
                    break
            if v not in star:
                g2v[v] = False
    cut = motorcycles(cage)
    if cuts is not None:
        cut |= np.asarray(cuts, bool)
    depth_arg = depth
    if depth is None:
        depth = int(np.log2(2 * s if finer else s))

    def finer_at(q):
        """Face q one level finer: from `fine`, else the bicubic through H's
        samples (exact on a face with four regular corners), else its own
        open patch. None without `finer`."""
        if not finer:
            return None
        if q not in fine:
            got = _bicubic_finer(XG[q]) if not irf[q] else None      # a capped star point's face: its own patch
            if got is None:
                got = finer_grids(H, C, [q]).get(q)
            fine[q] = got
        return fine[q]

    def cont(q, k):
        q2, k2 = int(tq[q, (k + 1) % 4]), int(tk[q, (k + 1) % 4])
        return q2, (k2 + 1) % 4

    def twin(q, k):
        return int(tq[q, k]), int(tk[q, k])

    def start(q, k):
        return int(Q[q, k])

    # ---- rectangles between the lines
    def find_pieces():
        lab = np.full(m, -1)
        pieces = []
        for q0 in range(m):
            if lab[q0] >= 0:
                continue
            lab[q0] = len(pieces)
            stack, comp = [q0], []
            while stack:
                q = stack.pop()
                comp.append(q)
                for k in range(4):
                    if not cut[QE[q, k]]:
                        q2 = int(tq[q, k])
                        if lab[q2] < 0:
                            lab[q2] = lab[q0]
                            stack.append(q2)
            pieces.append(comp)
        return pieces
    def step(q, r, d):
        side = (d + r) % 4
        q2, k2 = int(tq[q, side]), int(tk[q, side])
        return q2, (k2 - (d + 2)) % 4

    def rect(comp):
        cs = set(comp)
        for q in comp:
            for r in range(4):
                if cut[QE[q, r]] and cut[QE[q, (r + 3) % 4]]:
                    break
            else:
                continue
            R, x = [], (q, r)
            while True:
                row, y = [x], x
                while not cut[QE[y[0], (1 + y[1]) % 4]]:
                    y = step(*y, 1)
                    row.append(y)
                    if len(row) > len(comp):
                        return None
                R.append(row)
                if cut[QE[x[0], (2 + x[1]) % 4]]:
                    break
                x = step(*x, 2)
                if len(R) > len(comp):
                    return None
            fs = [f for row in R for f, _ in row]
            if len(set(len(row) for row in R)) != 1 or len(fs) != len(cs) or set(fs) != cs:
                return None
            return R
        return None


    # A line closes on itself where a crease runs right round a hole's
    # rim with no star point on it (Instant Meshes keeps the rim's rows
    # regular): one cubic curve cannot start and end there, and a whole
    # many-hole part used to go to face-by-face patches for it (thousands
    # of faces, sewn with free edges). The ring is cut open at a seam: the
    # vertex where most lines already meet it, the seam a stop, and a line
    # drawn straight out from it on each side until it meets another (as a
    # motorcycle from a star point), so every rectangle beside the ring has
    # a corner there and none runs across the seam.
    seams = set()
    keep = np.zeros(len(cut), bool)                # lines drawn from stops
    if cuts is not None:
        keep |= np.asarray(cuts, bool)             # and the lines asked for
    # ---- lines: maximal straight runs of drawn edges
    # A line that meets a crease stops there: the surface turns a corner
    # at the crease, and one C2 curve laid on through it misses the turn
    # (0.21-0.27 mm a face off an L-bracket's edges); a line along a crease
    # goes on along it
    shp = cage.sharpness
    crs = cage.crease

    def stops(v, e1, e2):
        return bool(irr[v] or v in seams or shp[v] >= 3 or (shp[v] == 2 and not (crs[e1] and crs[e2])))
    def halvings(v):
        # knots halved toward each star point (and each irregular crease
        # vertex), the same number on a crease: one fewer there once kept a
        # plate's pocket corner within a degree, but on a many-hole lid's
        # boss seats it left rectangles folded beside star points on
        # creases (50 deg between neighbours; 1.5 deg with all four, and the
        # plate still 60 faces, valid). Per point: the lines and every
        # rectangle round it agree
        # a capped star point: 1/2 and 1/4, where the limit is bicubic cell by cell
        return subdg2.halvings(star[v][2]) if g2v[v] else depth if irr[v] else 0
    for _seam_round in range(4 * m + 1):
        ring = None
        # a rectangle that wraps round a member (two opposite sides share a
        # cage vertex: the motorcycles closed a band round it with one line) is
        # one face whose opposite edges meet; a reader rebuilding its 2-D curves
        # by projection puts an edge on the wrong side of the seam and the face
        # comes back invalid. Cut it across the middle (the new line ends on
        # the two lines it runs between) and look again.
        for _ in range(64):
            pieces = find_pieces()
            wrapped = 0
            for comp in pieces:
                R = rect(comp)
                if R is None:
                    continue
                b, a = len(R), len(R[0])
                vs = lambda hs: {int(Q[q, k]) for q, k in hs} | {int(Q[q, (k + 1) % 4]) for q, k in hs}
                v0 = vs([(q, r % 4) for q, r in R[0]])
                v1 = vs([(q, (r + 2) % 4) for q, r in R[-1]])
                u0 = vs([(q, (r + 3) % 4) for q, r in (row[0] for row in R)])
                u1 = vs([(q, (r + 1) % 4) for q, r in (row[-1] for row in R)])
                if v0 & v1 and b >= 2:
                    cut[[QE[q, (r + 2) % 4] for q, r in R[b // 2 - 1]]] = True
                    wrapped += 1
                elif u0 & u1 and a >= 2:
                    cut[[QE[q, (r + 1) % 4] for q, r in (row[a // 2 - 1] for row in R)]] = True
                    wrapped += 1
            if not wrapped:
                break
        merged = _merge(cage, cut, find_pieces, rect, evv, keep) if merge else 0
        if merged:
            pieces = find_pieces()

        line_of = {}                              # edge -> (line, index, same direction as the line)
        lines = []
        for q0 in range(m):
            for k0 in range(4):
                e0 = QE[q0, k0]
                if not cut[e0] or e0 in line_of:
                    continue
                # back up to the line's start
                h = (q0, k0)
                for _ in range(len(cut) + 1):
                    v = start(*h)
                    if evv[v]:
                        break
                    b = twin(*cont(*twin(*h)))
                    if not cut[QE[b]] or stops(v, QE[h], QE[b]):
                        break
                    h = b
                    if h == (q0, k0):
                        ring = (q0, k0)
                        break
                if ring is not None:
                    break
                hs = [h]
                while True:
                    v = int(Q[hs[-1][0], (hs[-1][1] + 1) % 4])
                    if evv[v]:
                        break
                    n = cont(*hs[-1])
                    if not cut[QE[n]] or stops(v, QE[hs[-1]], QE[n]):
                        break
                    if n == hs[0]:
                        ring = hs[0]
                        break
                    hs.append(n)
                L = len(lines)
                for i, hh in enumerate(hs):
                    line_of[int(QE[hh])] = (L, i, start(*hh))
                lines.append(hs)
                if ring is not None:
                    break
            if ring is not None:
                break

        if ring is None:
            ends = {(start(*hs[0]), int(QE[hs[0]])) for hs in lines} | \
                {(int(Q[hs[-1][0], (hs[-1][1] + 1) % 4]), int(QE[hs[-1]])) for hs in lines}
            if not _open_stops([ve for ve in ends if not evv[ve[0]]], cut, cage, twin, cont, keep):
                break
            line_of, lines = {}, []
            continue
        if not _cut_seam(ring, cut, seams, cage, evv, cont, keep):
            return None, {"layout": "a line closes on itself"}
        line_of, lines = {}, []
    old = irr & ~g2v
    # corners whose knots halve down to the finer samples' spacing: the
    # fitted ones and the smallest caps'
    deep = old.copy()
    deep[[v for v, st in star.items() if subdg2.halvings(st[2]) > np.log2(s)]] = True
    oldf = deep[Q].any(axis=1)
    # the limit one level finer than H round irregular vertices, and the
    # knots halved toward them down to its spacing (`finer_grids`)
    fine = finer_grids(H, C, np.flatnonzero(oldf)) if finer and oldf.any() else {}
    # ---- fit every line once
    curves = []
    for hs in lines:
        n = len(hs)
        v0 = start(*hs[0])
        v1 = int(Q[hs[-1][0], (hs[-1][1] + 1) % 4])
        br = _halves(n, halvings(v0), halvings(v1))
        # a span beside a face with a star point corner is two cubics: a knot at its middle
        mids = [i + 0.5 for i, (q, k) in enumerate(hs) if irf[q] or irf[int(tq[q, k])]]
        br = np.unique(np.r_[br, mids])
        t, P, N, near = [], [], [], []
        for i, (q, k) in enumerate(hs):
            from .subd import _side
            if oldf[q] and finer_at(q) is not None:
                # the face's samples one level finer (`finer_grids`)
                Xf, Nf = finer_at(q)
                t.append(i + np.arange(2 * s + 1) / (2 * s))
                P.append(_side(Xf[None], k, 2 * s)[0])
                N.append(_side(Nf[None], k, 2 * s)[0])
                near.append(np.full(2 * s + 1, bool((i == 0 and old[v0]) or (i == n - 1 and old[v1]))))
                continue
            t.append(i + np.arange(s + 1) / s)
            P.append(_side(XG[q:q + 1], k, s)[0])
            N.append(_side(NG[q:q + 1], k, s)[0])
            near.append(np.full(s + 1, bool((i == 0 and old[v0]) or (i == n - 1 and old[v1]))))
        t, P, N, near = np.concatenate(t), np.concatenate(P), np.concatenate(N), np.concatenate(near)
        # toward a capped star point the curve is the limit's from 1/4 of the
        # edge on (cubic cell by cell there: exact) and carries on C2 to the
        # star point itself; the limit's own points nearer are no cubic
        inside = np.zeros(len(t), bool)
        if g2v[v0]:
            inside |= (t > 1e-9) & (t < subdg2.cell(star[v0][2]) - 1e-9)
        if g2v[v1]:
            inside |= (t < n - 1e-9) & (t > n - subdg2.cell(star[v1][2]) + 1e-9)
        if inside.any():
            t, P, N, near = t[~inside], P[~inside], N[~inside], near[~inside]
        # and no tangent-plane row at a capped star point itself: the curve's
        # last span there is the C2 continuation of the exact limit outside
        # the cell with one coefficient left, which its limit point takes;
        # a slope asked for too cannot be met there and, with the rows round
        # the cap held, was met by bending the line's fitted half instead
        # (a line from a fitted 5-valent point to a capped 10-valent one on
        # a water bottle's cage: 8.5 um off the limit mid-line, its two
        # rectangles 1.2 deg apart; the cap replaces the cell anyway)
        if g2v[v0]:
            near &= t > 1e-9
        if g2v[v1]:
            near &= t < n - 1e-9
        B, D = basis(br, t, der=True)
        nb = B.shape[1]
        pin = np.isclose(t, np.round(t))                       # the cage's vertices
        # and the limit's points round a capped end's cell, out to twice
        # its cap (cubic cell by cell there: the line is the limit exactly,
        # whatever its other end is fitted to; see the rectangles' rows)
        if g2v[v0]:
            pin |= t < 2 * subdg2.size(*star[v0][2:]) + 1e-9
        if g2v[v1]:
            pin |= t > n - 2 * subdg2.size(*star[v1][2:]) - 1e-9
        w = np.where(pin, PIN, 1.0)
        rows = [sp.kron(sp.identity(3), sp.csr_matrix(w[:, None] * B))]
        rhs = [(w[:, None] * P).T.ravel()]
        if near.any():
            Dn = D[near]
            Nn = N[near]
            rows.append(tangent * sp.hstack([sp.csr_matrix(Nn[:, c:c + 1] * Dn) for c in range(3)]))
            rhs.append(np.zeros(int(near.sum())))
        A = sp.vstack(rows).tocsr()
        x = _solve(A, np.concatenate(rhs))
        curves.append((br, x.reshape(3, nb).T))

    def evalc(L, t):
        br, Pc = curves[L]
        return basis(br, t) @ Pc

    from .subd import _oriented
    out, caps, over = [], [], set()
    joined = 0.0
    ncaps = 0
    band = np.zeros(m, bool)
    worst = exact = outside = cap_off = cap_moved = 0.0
    cap_curv, cap_offs, cap_limit = [], [], {}
    refloor = {}          # star points whose cap failed this pass -> the level to try next
    worst_at = None
    side_normals = {}
    angles, angle_at = [], []
    side_rect = {}                # fine vertex on a rectangle's side -> the first rectangle there
    kinked = set()                # (rectangle, rectangle) meeting at more than the gate's G1 limit
    corners_of = []               # per rectangle: its corner vertices, and those capped
    g1_limit = _g1_limit()
    for comp in pieces:
        R = rect(comp)
        if R is None:
            if evf[comp].any():
                return None, {"layout": "a piece beside a star point is not a rectangle"}
            band[comp] = True
            continue
        b, a = len(R), len(R[0])
        X = np.empty((a * s + 1, b * s + 1, 3))
        NX = np.empty_like(X)
        Gr = np.empty((a * s + 1, b * s + 1), np.int64)
        Rg = np.zeros((a * s + 1, b * s + 1), bool)              # samples on faces without a star point
        for j, row in enumerate(R):
            for i, (q, r) in enumerate(row):
                k = _oriented(G, q, r)
                X[i * s:i * s + s + 1, j * s:j * s + s + 1] = np.rot90(XG[q], k)
                NX[i * s:i * s + s + 1, j * s:j * s + s + 1] = np.rot90(NG[q], k)
                Gr[i * s:i * s + s + 1, j * s:j * s + s + 1] = np.rot90(G[q], k)
                if not irf[q]:
                    Rg[i * s:i * s + s + 1, j * s:j * s + s + 1] = True
        # the four sides: (half-edges in order along +u / +v, the rectangle's parameter)
        sides = {
            "v0": [(q, r % 4) for q, r in R[0]],
            "v1": [(q, (r + 2) % 4) for q, r in R[-1]],                # these two run against the side
            "u0": [(q, (r + 3) % 4) for q, r in (row[0] for row in R)],
            "u1": [(q, (r + 1) % 4) for q, r in (row[-1] for row in R)],
        }

        def on_line(hs, forward):
            """(line, parameter at the side's start, +1/-1 per unit of the side)."""
            L, i, v = line_of[int(QE[hs[0]])]
            if (start(*hs[0]) == v) == forward:
                return L, float(i), 1.0
            return L, float(i + 1), -1.0

        # v0 runs +u as the faces' own sides; v1, u0 were listed against their sides
        info = {"v0": on_line(sides["v0"], True), "u1": on_line(sides["u1"], True),
                "v1": on_line(sides["v1"], False), "u0": on_line(sides["u0"], False)}
        for key, hs in sides.items():
            if any(line_of.get(int(QE[hh]), (-1,))[0] != info[key][0] for hh in hs):
                return None, {"layout": "a rectangle's side leaves its line"}
        cv = {"00": _vert(Q, R[0][0], 0), "a0": _vert(Q, R[0][-1], 1),
              "ab": _vert(Q, R[-1][-1], 2), "0b": _vert(Q, R[-1][0], 3)}
        corner_ev = {k: irr[v] for k, v in cv.items()}
        dep = {k: halvings(v) for k, v in cv.items()}
        capped = {k: subdg2.size(*star[v][2:]) for k, v in cv.items() if g2v[v]}
        share = 0.5 ** m0                                        # the quadric cell's share of the cap
        depo = {k: (depth if deep[v] else 0) for k, v in cv.items()}

        def in_cell(tu, tv, share):
            """Samples (tu x tv, the rectangle's parameters) less than
            `share` of a capped corner's cap from it both ways (1: the
            cap, `share`: its quadric cell)."""
            m_ = np.zeros((len(tu), len(tv)), bool)
            for key, size in capped.items():
                du = tu if key[0] == "0" else a - tu
                dv = tv if key[1] == "0" else b - tv
                m_ |= (du < share * size - 1e-9)[:, None] & (dv < share * size - 1e-9)[None, :]
            return m_

        def mapped(key, n):
            L, t0, dt = info[key]
            br = curves[L][0]
            lo, hi = sorted((t0, t0 + dt * n))
            inside = br[(br > lo + 1e-12) & (br < hi - 1e-12)]
            return (inside - t0) / dt

        bu = _halves(a, max(dep["00"], dep["0b"]), max(dep["a0"], dep["ab"]))
        bv = _halves(b, max(dep["00"], dep["a0"]), max(dep["0b"], dep["ab"]))
        bu = np.unique(np.r_[bu, mapped("v0", a), mapped("v1", a)])
        bv = np.unique(np.r_[bv, mapped("u0", b), mapped("u1", b)])
        nu, nv = len(bu) + 2, len(bv) + 2

        def edge_poles(key, n, br):
            L, t0, dt = info[key]
            tt = np.unique(np.r_[np.linspace(0, n, 8 * n * s + 1), br])
            Pv = evalc(L, t0 + dt * tt)
            Bt = basis(br, tt)
            Pp = np.linalg.lstsq(Bt, Pv, rcond=None)[0]
            Pp[0], Pp[-1] = Pv[0], Pv[-1]
            return Pp

        poles = np.full((nu, nv, 3), np.nan)
        poles[:, 0] = edge_poles("v0", a, bu)
        poles[:, -1] = edge_poles("v1", a, bu)
        poles[0, :] = edge_poles("u0", b, bv)
        poles[-1, :] = edge_poles("u1", b, bv)
        # samples between H's where the knots are halved toward a star point
        # (the faces round it and the rows and columns of faces the halved
        # knots run through): its smallest spans need points inside them
        extra = None
        hu = (max(depo["00"], depo["0b"]), max(depo["a0"], depo["ab"]))
        hv = (max(depo["00"], depo["a0"]), max(depo["0b"], depo["ab"]))
        if finer and any(hu + hv):
            X2 = np.full((2 * a * s + 1, 2 * b * s + 1, 3), np.nan)
            N2 = np.full_like(X2, np.nan)
            use = np.zeros(X2.shape[:2], bool)
            # on the strips' regular faces the halved spans (the first
            # 1/s of the strip) are all that lack points
            if hu[0]:
                use[:3] = True
            if hu[1]:
                use[-3:] = True
            if hv[0]:
                use[:, :3] = True
            if hv[1]:
                use[:, -3:] = True
            for j, row in enumerate(R):
                for i, (q, r) in enumerate(row):
                    strip = (i == 0 and hu[0]) or (i == a - 1 and hu[1]) or (j == 0 and hv[0]) or (j == b - 1 and hv[1])
                    fq = finer_at(q) if strip or oldf[q] else None
                    if fq is not None:
                        k = _oriented(G, q, r)
                        sl2 = (slice(2 * i * s, 2 * i * s + 2 * s + 1), slice(2 * j * s, 2 * j * s + 2 * s + 1))
                        X2[sl2] = np.rot90(fq[0], k)
                        N2[sl2] = np.rot90(fq[1], k)
                        if oldf[q]:
                            use[sl2] = True
            pi, pj = np.nonzero(use & ~np.isnan(X2[..., 0]) & ~((np.arange(X2.shape[0])[:, None] % 2 == 0) &
                                                          (np.arange(X2.shape[1])[None, :] % 2 == 0)))
            if len(pi):
                # inside a capped corner's quadric cell (a fitted corner's
                # knots run through it): weak rows, as H's own there
                ec = in_cell(np.arange(X2.shape[0]) / (2 * s), np.arange(X2.shape[1]) / (2 * s), share)[pi, pj]
                extra = (pi / (2 * s), pj / (2 * s), X2[pi, pj], N2[pi, pj],
                         (pi == 0) | (pi == 2 * a * s) | (pj == 0) | (pj == 2 * b * s), ec,
                         in_cell(np.arange(X2.shape[0]) / (2 * s), np.arange(X2.shape[1]) / (2 * s), 2.0)[pi, pj] & ~ec)
        # rows: every sample in a face at a star point corner, four a face
        # elsewhere (a cubic span is fixed by four points; the fit there is exact)
        gap = max(1, s // 4)
        iu = np.arange(a * s + 1)
        iv = np.arange(b * s + 1)
        ku = (iu % gap == 0) | (((iu <= s) & (corner_ev["00"] or corner_ev["0b"])) |
                                ((iu >= (a - 1) * s) & (corner_ev["a0"] or corner_ev["ab"])))
        kv = (iv % gap == 0) | (((iv <= s) & (corner_ev["00"] or corner_ev["a0"])) |
                                ((iv >= (b - 1) * s) & (corner_ev["0b"] or corner_ev["ab"])))
        iu, iv = iu[ku], iv[kv]
        Xs, NXs = X[np.ix_(iu, iv)], NX[np.ix_(iu, iv)]
        tu, tv = iu / s, iv / s
        Bu, Du = basis(bu, tu, der=True)
        Bv, Dv = basis(bv, tv, der=True)
        known = ~np.isnan(poles[..., 0])
        kidx = known.ravel()
        A = sp.kron(sp.csr_matrix(Bu), sp.csr_matrix(Bv)).tocsc()
        Ak, Au = A[:, kidx], A[:, ~kidx]
        y = Xs.reshape(-1, 3) - Ak @ poles.reshape(-1, 3)[kidx]
        # inside a capped corner's quadric cell the limit is no bicubic and
        # the cap replaces it (the rectangle is trimmed there): its rows
        # weigh next to nothing, so the rows outside fix the surface there
        # (it is the limit, exactly) and these only settle what is left
        # free inside the cell (knots another corner's cap runs through it)
        rows_in = ~in_cell(tu, tv, share).ravel()
        # and round the cell, out to twice the cap, the rows are held hard:
        # there the limit is a bicubic cell by cell and the rectangle must
        # be it exactly, since the caps of one star point take their sides'
        # 2-jets from different rectangles. A corner of the rectangle fitted
        # to the limit (a star point no cap fits) leaves a residual that a
        # plain least-squares fit spreads into these rows too: 7e-5 mm on an
        # arm link, caps 0.008 mm apart along their shared sides, 44 free
        # edges
        hold = in_cell(tu, tv, 2.0).ravel() & rows_in
        if not rows_in.all() or hold.any():
            wrow = np.where(rows_in, np.where(hold, PIN, 1.0), subdg2.WEAK)
            Au, y = sp.diags(wrow) @ Au, y * wrow[:, None]
        # the tangent planes at every sample too: met exactly where the limit
        # is a bicubic, and where it is not (round a star point) they hold the
        # slope across the rectangle's edges, which positions alone leave
        # loose: kinks of several degrees between neighbours without them
        near = rows_in.reshape(len(iu), len(iv))
        ni = int((~kidx).sum())
        if ni:
            blocks = [sp.kron(sp.identity(3), Au)]
            rhs = [y.T.ravel()]
            if near.any():
                nr = near.ravel()
                Nn = NXs.reshape(-1, 3)[nr]
                edge_row = np.zeros_like(near)
                edge_row[0, :] = edge_row[-1, :] = edge_row[:, 0] = edge_row[:, -1] = True
                wgt = tangent * np.where(edge_row.ravel()[nr], 1.0, 0.3)
                pk = poles.reshape(-1, 3)[kidx]
                for Dm in (sp.kron(sp.csr_matrix(Du), sp.csr_matrix(Bv)).tocsc(),
                           sp.kron(sp.csr_matrix(Bu), sp.csr_matrix(Dv)).tocsc()):
                    Dr = Dm[nr]
                    Dk, Di = Dr[:, kidx], Dr[:, ~kidx]
                    blocks.append(sp.diags(wgt) @ sp.hstack([sp.diags(Nn[:, c]) @ Di for c in range(3)]))
                    rhs.append(-wgt * np.einsum("ij,ij->i", Nn, Dk @ pk))
            if extra is not None:
                eu, ev, Xe, Ne, ee, ec, eh = extra
                Bue, Due = basis(bu, eu, der=True)
                Bve, Dve = basis(bv, ev, der=True)
                rk = _rowkron
                Ae = rk(Bue, Bve)
                pk = poles.reshape(-1, 3)[kidx]
                wp = np.where(ec, subdg2.WEAK, np.where(eh, PIN, 1.0))
                blocks.append(sp.kron(sp.identity(3), sp.diags(wp) @ Ae[:, ~kidx]))
                rhs.append((wp[:, None] * (Xe - Ae[:, kidx] @ pk)).T.ravel())
                we = tangent * np.where(ee, 1.0, 0.3) * ~ec
                for Dm in (rk(Due, Bve), rk(Bue, Dve)):
                    Dk, Di = Dm[:, kidx], Dm[:, ~kidx]
                    blocks.append(sp.diags(we) @ sp.hstack([sp.diags(Ne[:, c]) @ Di for c in range(3)]))
                    rhs.append(-we * np.einsum("ij,ij->i", Ne, Dk @ pk))
            xs = _solve(sp.vstack(blocks).tocsr(), np.concatenate(rhs))
            poles.reshape(-1, 3)[~kidx] = xs.reshape(3, ni).T
        Bu, Du = basis(bu, np.arange(a * s + 1) / s, der=True)
        Bv, Dv = basis(bv, np.arange(b * s + 1) / s, der=True)
        S = np.einsum("ia,abk,jb->ijk", Bu, poles, Bv, optimize=True)
        dev = np.linalg.norm(S - X, axis=2)
        full_u, full_v = np.arange(a * s + 1) / s, np.arange(b * s + 1) / s
        if capped:
            # the caps' cells are the caps' to answer for (below)
            dev[in_cell(full_u, full_v, share)] = 0.0
            if not any(old[v] for v in cv.values()):
                outside = max(outside, float(dev.max()))
        err = float(dev.max())
        if err > worst:
            worst_at = X.reshape(-1, 3)[int(dev.argmax())]
        worst = max(worst, err)
        if Rg.any():
            exact = max(exact, float(dev[Rg].max()))
        # normals along the four sides, keyed by the fine vertex they sit on
        Su = np.einsum("ia,abk,jb->ijk", Du, poles, Bv, optimize=True)
        Sv = np.einsum("ia,abk,jb->ijk", Bu, poles, Dv, optimize=True)
        Nr = np.cross(Su, Sv)
        Nr /= np.maximum(np.linalg.norm(Nr, axis=2, keepdims=True), 1e-300)
        Gs = Gr.copy()
        if capped:
            Gs[in_cell(full_u, full_v, 1.0)] = -1                # the caps' sides, not the rectangle's
        pairs = []
        for sl in ((slice(1, -1), 0), (slice(1, -1), -1), (0, slice(1, -1)), (-1, slice(1, -1))):
            pairs += list(zip(Gs[sl].ravel(), Nr[sl].reshape(-1, 3)))
        # ---- the caps at this rectangle's star points (`subdg2`)
        Tb = subdg2.tables(m0) if capped else None
        mine = {}                 # this rectangle's caps
        for key, size in capped.items():
            v = cv[key]
            fr, cq_, lev, _ = star[v]
            tu = Tb.t * size if key[0] == "0" else a - Tb.t * size
            tv = Tb.t * size if key[1] == "0" else b - Tb.t * size
            Xg = np.einsum("ia,abk,jb->ijk", basis(bu, tu), poles, basis(bv, tv), optimize=True)
            Pc, cr = subdg2.cap(Xg, fr, cq_, m0)
            moved, jac = cr["moved"], cr["jacobian"]
            # against the limit's own points: in the quadric's cell their
            # height over the tangent plane against q (the parameters there
            # are the cap's own), outside it point for point
            h = int(round(size * s))
            iu_ = np.arange(h + 1) if key[0] == "0" else a * s - np.arange(h + 1)
            iv_ = np.arange(h + 1) if key[1] == "0" else b * s - np.arange(h + 1)
            Xc, Gc = X[np.ix_(iu_, iv_)], Gr[np.ix_(iu_, iv_)]
            Lc = (Xc - fr[0]) @ fr[1].T
            tl = np.arange(h + 1) / h
            off = np.linalg.norm(subdg2.evaluate(Pc, np.repeat(tl, h + 1), np.tile(tl, h + 1)).reshape(h + 1, h + 1, 3)
                                 - Xc, axis=2)
            cell = (tl < share - 1e-9)[:, None] & (tl < share - 1e-9)[None, :]
            off[cell] = np.abs(subdg2.qval(cq_, Lc[..., 0], Lc[..., 1]) - Lc[..., 2])[cell]
            off = max(float(off.max()), moved)
            if jac.min() * jac.max() <= 0 or (off > tolerance / 3 and lev < subdg2.LEVELS):
                # folded parameters, or a quadric too far from the limit:
                # a smaller cap for this star point (past the smallest, it
                # keeps its fitted corner)
                if progress:
                    progress(f"lines: star point {v}: no cap with a cell 1/{2 ** (lev + 1)} of an edge "
                             f"({'folded' if jac.min() * jac.max() <= 0 else f'{off:.4f} mm off the limit'})")
                # (every such star point of this pass is gathered and the
                # layout laid once more for them all: one more pass a star
                # point was three layouts of an arm link for its two)
                refloor[int(v)] = lev + 1
                continue
            cap_curv.append(cr["curvature"])
            lo, hi = cap_limit.get(int(v), (np.inf, -np.inf))
            cap_limit[int(v)] = (min(lo, cr["limit"][0]), max(hi, cr["limit"][1]))
            cap_offs.append(off)
            cap_off = max(cap_off, off)
            cap_moved = max(cap_moved, moved)
            if off > tolerance / 3:
                over.add(int(v))
            # normals along the two sides that run into the star point
            n0 = subdg2.normals(Pc, tl[1:], np.zeros(h))
            n1 = subdg2.normals(Pc, np.zeros(h), tl[1:])
            pairs += list(zip(Gc[1:, 0], n0)) + list(zip(Gc[0, 1:], n1))
            ncaps += 1
            mine[key] = (size, Pc)
        ri = len(corners_of)
        corners_of.append((list(cv.values()), [cv[k] for k in capped]))
        for vid, nn in pairs:
            if int(vid) < 0 or int(vid) in crease_fine:
                continue            # a crease: the surfaces meet at its corner, not smoothly
            o = side_normals.get(int(vid))
            if o is None:
                side_normals[int(vid)] = nn
                side_rect[int(vid)] = ri
            else:
                angles.append(np.degrees(np.arccos(np.clip(abs(nn @ o), -1, 1))))
                angle_at.append(int(vid))
                if angles[-1] > g1_limit and side_rect[int(vid)] != ri:
                    kinked.add((side_rect[int(vid)], ri))
        out.append((poles, bu, bv, mine))
        if progress and len(out) % 200 == 0:
            progress(f"lines: {len(out)} rectangles")
    # Two rectangles that meet at more than the gate's G1 limit where one
    # has a fitted corner (a star point no cap fits) and the other's caps
    # hold their sides to the limit: the fitted corner's misfit (its last
    # knot span cannot both pass through the limit point and lie in the
    # tangent plane there, and at a high valence the limit's own slope at
    # the star point is degrees out of that plane) has only that corner's
    # part of the rectangle to go to. Measured: a fitted 11-valent point on
    # a water bottle's shoulder, 0.72 deg between two one-face rectangles
    # with three capped corners each, 0.05 deg with every star point
    # fitted. The capped star points of those two rectangles keep fitted
    # corners too (the patches round them fall back, not the whole part's
    # caps), and the layout is laid once more.
    demote = set()
    for r1, r2 in kinked:
        (c1, k1), (c2, k2) = corners_of[r1], corners_of[r2]
        if any(old[v] for v in c1 + c2) and (k1 or k2):
            demote |= {int(v) for v in k1 + k2}
    if refloor or demote:
        if demote and progress:
            progress(f"lines: {len(demote)} star points beside fitted ones keep a fitted corner "
                     f"(rectangles met at more than {g1_limit} deg)")
        return lay_out(H, C, tolerance, depth=depth_arg, tangent=tangent, progress=progress, merge=merge,
                       finer=finer, g2=g2, _floor={**_floor, **refloor}, cuts=cuts, misses=misses,
                       _fitted=frozenset(_fitted | demote), whole=whole)
    rects, out = out, []
    one = subdg2.joinable(rects, m0, np.inf if whole == "all" else None) if whole else set()
    for i, (poles, bu, bv, mine) in enumerate(rects):
        if i in one:
            face, err = subdg2.join(poles, bu, bv, mine, m0)
            joined = max(joined, err)
            out.append(("whole", *face))
            continue
        # the caps' faces the same way round as the rectangle
        caps += [("cap", Pc if key in ("00", "ab") else Pc.transpose(1, 0, 2)) for key, (_, Pc) in mine.items()]
        cut = {key: size for key, (size, _) in mine.items()}
        if subdg2.outline(bu, bv, cut) is not None:
            out.append(("nurbs", poles, bu, bv, tuple(cut.items())))
    # the limit's own change of mean curvature round each star point, along
    # the edge of its caps' cells (half the range): the cell has one
    # curvature tensor, so the caps change the curvature by at least this
    # much there whatever the blend (`curvatureAdded` is read against it)
    ripple = [0.5 * (hi - lo) for lo, hi in cap_limit.values()]
    worst_angle_at = None
    if angles:
        worst_angle_at = np.round((H.M @ C)[angle_at[int(np.argmax(angles))]], 3).tolist()
    rep = {"layout": "lines", "lines": len(lines), "rectangles": len(out), "merged": merged,
           "bandFaces": int(band.sum()),
           "patchToLimit": {"max": round(worst, 5), "regularMax": exact,
                            "at": np.round(worst_at, 3).tolist() if worst > 0 else None},
           "packedSurfaces": len(out),
           "caps": {"starPoints": len(star), "faces": len(caps), "patches": ncaps,
                    "wholeRectangles": len(one), "joined": joined, "offLimit": round(cap_off, 5),
                    "offLimitMedian": round(float(np.median(cap_offs)), 6) if cap_offs else 0.0,
                    "moved": round(cap_moved, 5), "outsideCaps": outside, "rings": m0,
                    "curvatureAdded": {"median": float(np.median(cap_curv)) if cap_curv else 0.0,
                                       "p99": float(np.percentile(cap_curv, 99)) if cap_curv else 0.0,
                                       "max": float(max(cap_curv, default=0.0))},
                    "curvatureRipple": {"median": float(np.median(ripple)) if ripple else 0.0,
                                        "p99": float(np.percentile(ripple, 99)) if ripple else 0.0,
                                        "max": float(max(ripple, default=0.0))},
                    "levels": np.bincount([st[2] for st in star.values()], minlength=subdg2.LEVELS + 1)[1:].tolist(),
                    "over": len(over), "fitted": int((evv & ~g2v).sum()), "keptFitted": len(_fitted)},
           "edgeAngle": {"max": round(float(max(angles)) if angles else 0.0, 4), "at": worst_angle_at,
                         "p99": round(float(np.percentile(angles, 99)) if angles else 0.0, 4)}}
    if worst > tolerance / 3:
        why = f"a rectangle misses the limit surface by {worst:.4f} mm at {np.round(worst_at, 2).tolist()}"
        if not misses:
            rep["layout"] = why
            return None, rep
        rep["missed"] = why
    worst = max(worst, cap_off)
    rep["patchToLimit"]["max"] = round(worst, 5)
    out += caps
    if band.any():
        out += [("band", np.flatnonzero(band))]
    return out, rep


def _g1_limit():
    """The Class-A gate's tangent break limit, degrees (`classa`)."""
    from .classa import CLASSES
    return CLASSES["A"]["G1"]


def _merge(cage, cut, find_pieces, rect, evv, keep=None):
    """Rectangles side by side that together make one rectangle become one:
    the stretch of line between them is taken out (`cut` changed in place).
    The motorcycle graph runs every line on until it meets another, so a
    line often parts two rectangles of the same width; one B-spline covers
    both, its knots holding both rectangles' (a B-rep face may meet several
    neighbours along one side). A stretch touching a star point stays: a
    star point is a corner of every surface round it. A union whose
    opposite sides meet (wrapped round a member) is not taken. Returns the
    number of merges. A line drawn from a stop (`keep`: a seam's or a
    crease corner's) stays too: the stop is a corner of the rectangles
    beside it, and taking the line out puts it back mid-side."""
    Q, QE = cage.Q, cage.QE
    star_edge = evv[cage.E].any(axis=1) | getattr(cage, "crease", np.zeros(len(cage.E), bool))
    if keep is not None:
        star_edge = star_edge | keep
    merges = 0
    for _ in range(64):
        pieces = find_pieces()
        lab = np.empty(len(Q), np.int64)
        for i, comp in enumerate(pieces):
            lab[comp] = i
        shape = {}
        for i, comp in enumerate(pieces):
            R = rect(comp)
            if R is not None:
                shape[i] = (len(R), len(R[0]))
        # the two pieces each drawn edge parts
        fe = QE.ravel()
        ff = np.repeat(np.arange(len(Q)), 4)
        drawn = cut[fe]
        o = np.argsort(fe[drawn], kind="stable")
        e2, f2 = fe[drawn][o], ff[drawn][o]
        pairs = {}
        for k in range(0, len(e2) - 1, 2):
            a, b = int(lab[f2[k]]), int(lab[f2[k + 1]])
            if a == b or a not in shape or b not in shape:
                continue
            pairs.setdefault((min(a, b), max(a, b)), []).append(int(e2[k]))
        used = set()
        n0 = merges
        # largest unions first: they take the most lines out
        for (a, b), es in sorted(pairs.items(), key=lambda kv: -(np.prod(shape[kv[0][0]]) + np.prod(shape[kv[0][1]]))):
            if a in used or b in used or star_edge[es].any():
                continue
            cut[es] = False
            R = rect(pieces[a] + pieces[b])
            if R is None or _wraps(Q, R):
                cut[es] = True
                continue
            used |= {a, b}
            merges += 1
        if merges == n0:
            break
    return merges


def _cut_seam(ring, cut, seams, cage, evv, cont, keep=None):
    """Open a ring of drawn edges with no stop on it (`lay_out`): pick the
    vertex on it where most other lines meet it, make it a stop, and draw
    a line straight out from it on each side until it meets another line
    or a star point. False if the ring has no vertex to open it at."""
    Q, QE, E = cage.Q, cage.QE, cage.E
    hs, h = [ring], cont(*ring)
    while h != ring and len(hs) <= len(Q) * 4:
        hs.append(h)
        h = cont(*h)
    ring_e = {int(QE[q, k]) for q, k in hs}
    deg = np.bincount(E[cut].ravel(), minlength=cage.n)
    verts = [int(Q[q, k]) for q, k in hs]
    cand = [v for v in verts if v not in seams and not evv[v] and cage.valence[v] == 4]
    if not cand:
        return False
    v = max(cand, key=lambda x: deg[x])
    seams.add(v)
    qs, ks = np.nonzero(Q == v)
    for q, k in zip(qs.tolist(), ks.tolist()):
        h = (q, k)                                      # a half-edge leaving v
        if int(QE[q, k]) in ring_e or cut[QE[q, k]]:
            continue
        for _ in range(len(Q) * 4):
            e = int(QE[h])
            w = int(Q[h[0], (h[1] + 1) % 4])
            on_line = deg[w] > 0
            cut[e] = True
            if keep is not None:
                keep[e] = True
            deg[E[e]] += 1
            if on_line or evv[w] or cut[QE[cont(*h)]]:
                break
            h = cont(*h)
    return True


def _open_stops(ends, cut, cage, twin, cont, keep=None):
    """Give every rectangle a corner where a line ends (`lay_out`). A line
    stops at a crease corner or a seam even where it runs straight on, and
    a face there with only the line's last side drawn has the stop
    in the middle of a rectangle's side: that side runs along two curves
    and no one curve bounds it. Draw a line straight out from the stop
    along the face's other side, until it meets another line or a star
    point. True if any line was drawn."""
    Q, QE, E = cage.Q, cage.QE, cage.E
    evv = cage.valence != 4
    deg = np.bincount(E[cut].ravel(), minlength=cage.n)
    drawn = False
    for v, last in ends:                    # a line's end and its edge there
        qs, ks = np.nonzero(Q == v)
        for q, k in zip(qs.tolist(), ks.tolist()):
            a, b = bool(cut[QE[q, k]]), bool(cut[QE[q, (k + 3) % 4]])
            if a == b or last not in (int(QE[q, k]), int(QE[q, (k + 3) % 4])):
                continue
            h = (q, k) if not a else twin(q, (k + 3) % 4)
            for _ in range(len(Q) * 4):
                e = int(QE[h])
                if cut[e]:
                    break
                w = int(Q[h[0], (h[1] + 1) % 4])
                cut[e] = True
                if keep is not None:
                    keep[e] = True
                deg[E[e]] += 1
                drawn = True
                if deg[w] > 1 or evv[w]:
                    break
                h = cont(*h)
    return drawn


def _wraps(Q, R):
    """A rectangle (rows of (face, side)) whose opposite sides share a
    cage vertex."""
    def vs(hs):
        return {int(Q[q, k]) for q, k in hs} | {int(Q[q, (k + 1) % 4]) for q, k in hs}
    v0 = vs([(q, r % 4) for q, r in R[0]])
    v1 = vs([(q, (r + 2) % 4) for q, r in R[-1]])
    u0 = vs([(q, (r + 3) % 4) for q, r in (row[0] for row in R)])
    u1 = vs([(q, (r + 1) % 4) for q, r in (row[-1] for row in R)])
    return bool(v0 & v1) or bool(u0 & u1)


def _vert(Q, qr, corner):
    """The cage vertex at a rectangle's corner: face (q, r)'s local corner
    `corner` (0 at (0, 0), 1 at (+u, 0), 2 at (+u, +v), 3 at (0, +v))."""
    q, r = qr
    return int(Q[q, (r + corner) % 4])


def _solve(A, b):
    """Least squares through the normal equations (sparse, small
    bandwidth), corrected twice from the residual of the rows themselves
    (the corrected semi-normal equations, Bjorck 1987): the normal
    equations alone square the condition number, and with the pinned rows'
    weight left a fit that should be exact a micron off."""
    from scipy.sparse.linalg import splu
    At = A.T.tocsr()
    lu = splu((At @ A).tocsc())
    x = lu.solve(At @ b)
    for _ in range(2):
        x = x + lu.solve(At @ (b - A @ x))
    return x
