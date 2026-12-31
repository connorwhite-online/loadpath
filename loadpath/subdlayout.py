"""
A coarse patch layout laid on a fine fitted surface: few faces, few star
points, the fine surface's accuracy.

The fine cage that reaches the form has a hundred star points or more
(2000 quads on a car: 56-134), and subdlines writes ~6 faces per star
point. A coarse cage of the same part (the box route's: 8 star points on
a car) cannot reach the form itself (crisp edges, arch lips: millimetres
off), but its motorcycle graph is a good layout: a handful of rectangles
with star points only at their corners. Here that layout is put on the
fine limit surface S and each rectangle is one B-spline fitted to S:

1. every layout vertex on a line goes to the S vertex nearest its own
   limit point; every layout edge on a line goes onto S as the shortest
   path along S's edges (Dijkstra on the level-`level` limit mesh). Where
   shortest paths share a vertex they are laid again one by one, each
   apart from the others and from every other node's two rings, with
   rip-up and reroute (`_disjoint`: the truck's 54 shared vertices); a
   crossing that cannot be laid apart refuses the layout. With `piece`,
   every rectangle is also cut along its own layout lines every `piece`
   edges, and those paths are laid inside their rectangle's region;
2. the paths cut S into one disk per rectangle (flood fill, checked
   against each rectangle's own sides);
3. each line's paths are straightened along S as one curve (Laplacian
   steps, each back onto S by its closest point; only star points stay),
   which takes out the zigzag of S's edges and the turns at the layout
   vertices the line runs through, and every path vertex is moved onto
   its line's fitted curve: a rectangle's samples on its side are its
   boundary's own points;
4. each disk is mapped onto its rectangle [0, nu] x [0, nv] (layout edges
   as units) by a harmonic map, the boundary by arc length along each
   edge's curve, cotangent weights floored positive: a Tutte map onto a
   convex polygon, so no triangle folds (Floater 2003). Normal projection
   of the layout's own limit surface onto S folded 1.15% of the car's
   samples and missed by up to 72 mm at crisp edges (2026-12-13), hence a
   map, not a projection;
5. every line is one cubic B-spline curve, pinned at its layout vertices;
   every rectangle takes the line on each side as its boundary row of
   poles exactly (its knots hold the line's), so neighbours share edges
   and the faces sew;
6. the pole row next to each side lies on a ribbon both neighbours share:
   in the plane of the line's tangent and its normal field (S's normals
   along the line, averaged), so the two faces meet G1 at every pole, and
   never folded back over the side. Where S turns more than CREASE
   degrees across the line, each face keeps its own fit there (a crease);
7. inside, the poles are fitted to S's limit points and facet centroids by
   least squares with a small second-difference term, knots halved in the
   spans of the samples that miss most (the worst 1%) while the p99 miss
   is over the tolerance.

Light control nets are out of reach this way (2026-12-13, car): the misses
spread over every face, and uniform nets converge only at first order in
the knot spacing (28 faces split at every second layout edge: 2.4k poles
5.5 mm p99 off S, 4.9k poles 3.1 mm; adaptive 61k poles 0.07 mm), the rate
of crisp edges that lie across the knot lines. Splitting faces gives the
same poles (6 faces 57k, 28 faces 61k): the crisp lines of S, not the
layout, set the net.

Checked on the CarConcept body (2026-12-13, box cage 112 quads, 8 stars,
fine cage 1872 quads): 6 faces sew into a valid solid; the input mesh's
p99 distance to them 1.01 mm against 0.99 to S itself; G1 median 0.1
degrees along the lines; 57 s. tests/test_subdlayout.py: a cube layout on
a bulged twice-subdivided cube, within 0.02 mm at every sample.
Optional mean value maps checked against the same ribbon fit on
CarConcept and three bench forms (benchmarks.layout_extrema).
"""
from __future__ import annotations

import time

import numpy as np

K0 = 8               # starting spans per layout edge (rectangles and lines)
ROUNDS = 8           # knot-halving rounds
SMOOTH = 1e-5        # second-difference weight, relative to the samples per pole (1e-3 held the star-point corners 0.03 off a 0.02 cube; the ribbon, not this, keeps rows from folding)
PIN = 1e6            # weight holding a line on its layout vertices
LINE = 0.5           # a line's largest miss of its straightened paths, x the tolerance (its paths are then snapped onto it)
NPER = 64            # samples a layout edge of a line's normal field
NAVG = 9             # of them averaged into each normal
CREASE = 10.0        # degrees S turns across a line (within `reach` of it) above which the line is a crease (classa's crease_deg)
GRADE = 3            # knot halvings toward a rectangle corner at a star point (cube test: max 0.022 -> 0.0185 mm)
PER_SPAN = 8         # samples a span needs before it is halved
MAXPOLES = 80000     # a rectangle's poles at most
CHORD = 10.0         # mm a segment's direction out of a node is read over (as curvenet reads a kink: a 10 mm chord)
STOP_Q = 99.0        # the samples' miss percentile held to the tolerance: p99, as everywhere in resurface (max: car
                     # 138k poles, input p99 1.022 mm; p99: 57k, 0.991 mm, gate p99 1.374 vs 1.387, 2026-12-13)


class LayoutError(RuntimeError):
    """The layout does not lay on the surface (a path crossing, a region that is no disk)."""


def _sp():
    import scipy.sparse as sp
    return sp


# ------------------------------------------------------------- B-splines

def _knots(br, d=3):
    return np.r_[[br[0]] * d, br, [br[-1]] * d]


def _design(br, x, d=3):
    from scipy.interpolate import BSpline
    t = _knots(br, d)
    return BSpline.design_matrix(np.clip(x, br[0], np.nextafter(br[-1], -np.inf)), t, d).tocsr()


def _tensor(Bu, Bv):
    """Row-wise Kronecker product of two design matrices (4 entries a row each)."""
    sp = _sp()
    n = Bu.shape[0]
    cu, wu = Bu.indices.reshape(n, -1), Bu.data.reshape(n, -1)
    cv, wv = Bv.indices.reshape(n, -1), Bv.data.reshape(n, -1)
    nv = Bv.shape[1]
    cols = (cu[:, :, None] * nv + cv[:, None, :]).reshape(n, -1)
    vals = (wu[:, :, None] * wv[:, None, :]).reshape(n, -1)
    rows = np.repeat(np.arange(n), cols.shape[1])
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n, Bu.shape[1] * nv))


def _rowkron(A, B):
    """Row-wise Kronecker product of two CSR matrices with any count a row."""
    sp = _sp()
    A, B = A.tocsr(), B.tocsr()
    n = A.shape[0]
    ca, cb = np.diff(A.indptr), np.diff(B.indptr)
    ra = np.repeat(np.arange(n), ca)
    rep = cb[ra]
    ai = np.repeat(np.arange(A.nnz), rep)
    row = ra[ai]
    start = np.repeat(np.cumsum(np.r_[0, rep[:-1]]), rep)
    bi = B.indptr[row] + (np.arange(len(ai)) - start)
    return sp.csr_matrix((A.data[ai] * B.data[bi], (row, A.indices[ai] * B.shape[1] + B.indices[bi])),
                         shape=(n, A.shape[1] * B.shape[1]))


def _ddesign(br, x, d=3):
    """Derivative of the clamped basis at x: (len(x), poles)."""
    sp = _sp()
    t = _knots(br, d)
    m = len(t) - d - 1
    w = d / np.maximum(t[d + 1:d + m] - t[1:m], 1e-300)
    Dm = sp.diags([-w, w], [0, 1], shape=(m - 1, m))
    return (_design(br, x, d - 1) @ Dm).tocsr()


def _d2(n):
    sp = _sp()
    if n < 3:
        return sp.csr_matrix((0, n))
    return sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))


def _d2g(br):
    """Second divided differences of a control polygon at its Greville
    abscissae, scaled to the mean span: the polygon's bend, not its index
    bend (index differences pull refined poles toward their coarse
    neighbours' spacing)."""
    sp = _sp()
    g = _knots(br)
    xi = (g[1:-3] + g[2:-2] + g[3:-1]) / 3.0
    n = len(xi)
    if n < 3:
        return sp.csr_matrix((0, n))
    h = np.diff(xi)
    a, b = 1.0 / h[:-1], 1.0 / h[1:]
    s = ((br[-1] - br[0]) / (len(br) - 1)) ** 2 * 2.0 / (h[:-1] + h[1:])
    return sp.diags([s * a, -s * (a + b), s * b], [0, 1, 2], shape=(n - 2, n)).tocsr()


def _halve(br, x, bad):
    """Breakpoints with every span holding a bad sample halved."""
    i = np.clip(np.searchsorted(br, x[bad], side="right") - 1, 0, len(br) - 2)
    s = np.unique(i)
    if not len(s):
        return br
    return np.unique(np.r_[br, 0.5 * (br[s] + br[s + 1])])


def _curve_eval(C, br, x):
    return _design(br, x) @ C


def _refit_curve(C, br, nbr, x0=None):
    """The same curve on breakpoints `nbr` (which hold `br`): exact, by least
    squares on samples."""
    xs = np.unique(np.r_[np.linspace(nbr[0], nbr[-1], 6 * len(nbr)), nbr])
    B = _design(nbr, xs)
    Y = _curve_eval(C, br, xs)
    from scipy.sparse.linalg import splu
    lu = splu((B.T @ B).tocsc())
    return np.stack([lu.solve(B.T @ Y[:, k]) for k in range(Y.shape[1])], 1)


# ------------------------------------------------------------- the layout

def rectangles(cage, cut=None):
    """The motorcycle graph's pieces as rectangles: (pieces, cut), each piece
    a grid (nu + 1, nv + 1) of cage vertex numbers, or None where a piece
    is no rectangle."""
    from .subd import _twins
    from .subdlines import motorcycles
    Q, QE = cage.Q, cage.QE
    tq, tk = _twins(cage)
    tq, tk = tq.reshape(-1, 4), tk.reshape(-1, 4)
    if cut is None:
        cut = motorcycles(cage)
    m = len(Q)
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
            nv, nu = len(R), len(R[0])
            Vg = np.full((nu + 1, nv + 1), -1, np.int64)
            for j, row in enumerate(R):
                for i, (qq, rr) in enumerate(row):
                    for (di, dj), kk in zip(((0, 0), (1, 0), (1, 1), (0, 1)), range(4)):
                        w = int(Q[qq, (rr + kk) % 4])
                        if Vg[i + di, j + dj] >= 0 and Vg[i + di, j + dj] != w:
                            return None
                        Vg[i + di, j + dj] = w
            return Vg
        return None

    return [rect(c) for c in pieces], cut


def lines(cage, cut):
    """Maximal straight runs of drawn edges: lists of cage vertices. A run
    goes on through a vertex of valence 4 where the opposite edge is drawn
    too, and stops at a star point (or where it meets a line end-on)."""
    from collections import defaultdict
    E = cage.E
    drawn = {(int(a), int(b)) for a, b in E[cut]}
    drawn |= {(b, a) for a, b in drawn}
    # opposite edge at a valence-4 vertex: from the faces round it
    Q = cage.Q
    opp = {}
    nxt = defaultdict(dict)
    for q in Q:
        for k in range(4):
            v, a, b = int(q[k]), int(q[(k + 1) % 4]), int(q[(k + 3) % 4])
            nxt[v][a] = b          # rotating round v: edge to a -> edge to b
    for v, ring in nxt.items():
        if cage.valence[v] != 4 or len(ring) != 4:
            continue
        for a in ring:
            opp[(v, a)] = ring[ring[a]]
    used = set()
    out = []
    for a, b in sorted(drawn):
        if (a, b) in used:
            continue
        # walk back to the start of the run through (a, b)
        chain = [a, b]
        x, y = a, b
        while True:
            p = opp.get((x, y))          # the vertex before x on the line: opposite y round x
            if p is None or (x, p) not in drawn or p == chain[-1]:
                break
            chain.insert(0, p)
            x, y = p, x
            if len(chain) > len(E) + 2:
                raise LayoutError("a line closes on itself")
        x, y = chain[-2], chain[-1]
        while True:
            p = opp.get((y, x))
            if p is not None and p == chain[0] and (y, p) in drawn:
                chain.append(p)          # a closed line (an edge loop with no star point): ends where it starts
                break
            if p is None or (y, p) not in drawn or p == chain[0]:
                break
            chain.append(p)
            x, y = y, p
            if len(chain) > len(E) + 2:
                raise LayoutError("a line closes on itself")
        for u, w in zip(chain[:-1], chain[1:]):
            used.add((u, w))
            used.add((w, u))
        out.append(chain)
    return out


def _split(cage, grids, cut, piece):
    """Every rectangle cut along its own interior layout lines, every
    `piece` layout edges: (rectangles, cut, {added edge: the rectangle it
    splits})."""
    key = {(int(a), int(b)): e for e, (a, b) in enumerate(cage.E)}
    key.update({(b, a): e for (a, b), e in list(key.items())})
    cut = cut.copy()
    parent = {}
    for ri, Vg in enumerate(grids):
        nu, nv = Vg.shape[0] - 1, Vg.shape[1] - 1
        new = [(int(Vg[i, j]), int(Vg[i + 1, j])) for j in range(piece, nv, piece) for i in range(nu)]
        new += [(int(Vg[i, j]), int(Vg[i, j + 1])) for i in range(piece, nu, piece) for j in range(nv)]
        for a, b in new:
            cut[key[(a, b)]] = True
            parent[(min(a, b), max(a, b))] = ri
    out, cut = rectangles(cage, cut)
    if any(g is None for g in out):
        raise LayoutError("a split piece is no rectangle")
    return out, cut, parent


# ------------------------------------------------------------- on S

def _graph(P, T):
    sp = _sp()
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.unique(np.sort(E, 1), axis=0)
    w = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    n = len(P)
    return sp.coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()


def _paths(P, T, node, edges, allow=None):
    """Shortest S-edge path between the two nodes of every layout edge
    (through the vertices `allow`s, besides the nodes, where given)."""
    from scipy.sparse.csgraph import dijkstra
    A = _graph(P, T)
    if allow is not None:
        keep = allow.copy()
        keep[list(node.values())] = True
        D = _sp().diags(keep.astype(float))
        A = (D @ A @ D).tocsr()
        A.eliminate_zeros()
    srcs = np.array(sorted({node[a] for a, _ in edges} | {node[b] for _, b in edges}))
    _, pred = dijkstra(A, indices=srcs, return_predecessors=True)
    row = {int(s): i for i, s in enumerate(srcs)}
    paths = {}
    used = np.zeros(len(P), np.int64)
    for a, b in edges:
        na, nb = node[a], node[b]
        pr = pred[row[na]]
        p = [nb]
        while p[-1] != na:
            x = int(pr[p[-1]])
            if x < 0:
                raise LayoutError("a layout edge's ends are not connected on the surface")
            p.append(x)
        p = np.array(p[::-1])
        paths[(a, b)] = p
        paths[(b, a)] = p[::-1]
        used[p[1:-1]] += 1
    ends = np.array(sorted(set(node.values())))
    if (used > 1).any() or used[ends].any():
        paths = _disjoint(A, paths, edges, node, ends)
    return paths


def _open_wedges(P, T, paths, node, base, edges, parent, lab, owner, reach=8):
    """Where a split line starts on an outer line, its node is moved along
    that line (up to `reach` S vertices) to the nearest vertex with a
    free neighbour inside each rectangle that starts a split line there: a
    path that kinks back at its node can leave a one-triangle wedge with
    no way in (car). The two outer paths are re-cut at the new node."""
    A = _graph(P, T)
    on = np.zeros(len(P), bool)
    for p in paths.values():
        on[p] = True
    by = {}
    for a, b in base:
        by.setdefault(a, []).append((a, b))
        by.setdefault(b, []).append((b, a))
    need = {}
    for a, b in edges:
        ri = parent.get((min(a, b), max(a, b)))
        if ri is None:
            continue
        for v in (a, b):
            if v in by:
                need.setdefault(v, set()).add(ri)
    for v, ris in need.items():
        if len(by[v]) != 2:
            continue
        (_, x), (_, y) = by[v]
        line = np.r_[paths[(x, v)], paths[(v, y)][1:]]
        at = len(paths[(x, v)]) - 1

        def free(c):
            nb = A[line[c]].indices
            return all(any(not on[w] and (lab[(T == w).any(1)] == owner[ri]).any() for w in nb) for ri in ris)
        if free(at):
            continue
        for d in range(1, reach + 1):
            pick = next((c for c in (at - d, at + d) if 0 < c < len(line) - 1 and free(c)), None)
            if pick is not None:
                paths[(x, v)], paths[(v, x)] = line[:pick + 1], line[:pick + 1][::-1]
                paths[(v, y)], paths[(y, v)] = line[pick:], line[pick:][::-1]
                node[v] = int(line[pick])
                break


def _disjoint(A, paths, edges, node, ends, tries=12, ring=2):
    """Shortest paths that share no vertex: where the shortest paths of two
    layout edges meet (beside a star point, where several leave one node in
    narrow sectors), the edges are routed again one by one, shortest first,
    each through the vertices no earlier path and no other node holds. The
    `ring` rings of S vertices round a node are kept for the paths that end
    there (a path passing beside a node walled it in on the car). An edge
    that still finds no way through goes first and all are routed again
    (rip-up and reroute), `tries` times; then LayoutError."""
    from scipy.sparse.csgraph import dijkstra
    sp = _sp()
    n = A.shape[0]
    owner = np.full(n, -1)
    near = np.zeros(n, bool)
    for v in ends:
        near[:] = False
        near[v] = True
        for _ in range(ring):
            near[A[near].indices] = True
        owner[near & (owner == -1)] = v
        owner[near & (owner != v)] = np.where(owner[near & (owner != v)] == -1, v, -2)   # shared by two: nobody's
    order = sorted(edges, key=lambda e: len(paths[e]))
    for _ in range(tries):
        blocked = np.zeros(n, bool)
        blocked[ends] = True
        out, stuck = {}, None
        for a, b in order:
            na, nb = node[a], node[b]
            keep = ~blocked & ((owner == -1) | (owner == na) | (owner == nb))
            keep[[na, nb]] = True
            D = sp.diags(keep.astype(float))
            Ab = (D @ A @ D).tocsr()
            Ab.eliminate_zeros()
            dist, pr = dijkstra(Ab, indices=na, return_predecessors=True)
            if not np.isfinite(dist[nb]):
                stuck = (a, b)
                break
            p = [nb]
            while p[-1] != na:
                p.append(int(pr[p[-1]]))
            p = np.array(p[::-1])
            out[(a, b)] = p
            out[(b, a)] = p[::-1]
            blocked[p[1:-1]] = True
        if stuck is None:
            return out
        order.remove(stuck)
        order.insert(0, stuck)
    raise LayoutError("two layout paths cannot be laid apart on the surface")


def _regions(P, T, paths, grids):
    """S's triangles cut along the paths: the region of each rectangle."""
    sp = _sp()
    from scipy.sparse.csgraph import connected_components
    n = len(P)
    cutk = np.array(sorted({min(int(x), int(y)) * n + max(int(x), int(y))
                            for p in paths.values() for x, y in zip(p[:-1], p[1:])}), np.int64)
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64)
    tri = np.tile(np.arange(len(T)), 3)
    key = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    iscut = np.isin(key, cutk)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    pair = np.flatnonzero(ks[1:] == ks[:-1])
    a, b = o[pair], o[pair + 1]
    keep = ~iscut[a]
    A = sp.coo_matrix((np.ones(int(keep.sum())), (tri[a[keep]], tri[b[keep]])), shape=(len(T), len(T)))
    nc, lab = connected_components(A, directed=False)
    hk = he[:, 0] * n + he[:, 1]
    srt = np.argsort(hk)
    owner = []
    for Vg in grids:
        loop = _loop(Vg)
        q = []
        for x, y in zip(loop, loop[1:] + loop[:1]):
            p = paths[(x, y)]
            q.append(p[:-1].astype(np.int64) * n + p[1:])
        q = np.concatenate(q)
        i = np.searchsorted(hk[srt], q)
        ok = (i < len(hk)) & (hk[srt][np.minimum(i, len(hk) - 1)] == q)
        labs = np.unique(lab[tri[srt[i[ok]]]])
        if len(labs) != 1 or not ok.all():
            raise LayoutError("a rectangle's sides do not bound one region of the surface")
        owner.append(int(labs[0]))
    if len(set(owner)) != len(owner) or len(owner) != nc:
        raise LayoutError(f"{nc} surface regions for {len(owner)} rectangles")
    return lab, owner


def _loop(Vg):
    nu, nv = Vg.shape[0] - 1, Vg.shape[1] - 1
    return ([int(Vg[i, 0]) for i in range(nu)] + [int(Vg[nu, j]) for j in range(nv)]
            + [int(Vg[i, nv]) for i in range(nu, 0, -1)] + [int(Vg[0, j]) for j in range(nv, 0, -1)])


def _loop_uv(Vg, paths, smooth):
    """The rectangle's boundary S vertices and their (u, v), by arc length
    along each layout edge's straightened path."""
    nu, nv = Vg.shape[0] - 1, Vg.shape[1] - 1
    corners = ([(i, 0) for i in range(nu)] + [(nu, j) for j in range(nv)]
               + [(i, nv) for i in range(nu, 0, -1)] + [(0, j) for j in range(nv, 0, -1)])
    ids, uv = [], []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        p = paths[(int(Vg[a]), int(Vg[b]))]
        t = _arc(smooth[(int(Vg[a]), int(Vg[b]))])[:-1, None]
        ids.append(p[:-1])
        uv.append(np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t)
    return np.concatenate(ids), np.concatenate(uv)


def _harmonic(P, Tr, bid, buv, N, fix=None, mean_value=False):
    """Tutte/harmonic map of a disk of triangles onto its boundary's
    polygon: (vertices, uv, folded triangles). `fix`: {0 or 1: (S vertex
    ids, values)}, inner vertices whose u (0) or v (1) is held too (a line
    of S laid on an iso-line of the map); each coordinate is its own
    harmonic function, so the other stays free."""
    sp = _sp()
    from scipy.sparse.linalg import spsolve
    vs = np.unique(Tr)
    loc = np.full(len(P), -1)
    loc[vs] = np.arange(len(vs))
    t = loc[Tr]
    X = P[vs]
    I, J, W = [], [], []
    for k in range(3):
        i, j, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]
        u, v = X[i] - X[o], X[j] - X[o]
        dot = np.einsum("ij,ij->i", u, v)
        cross = np.linalg.norm(np.cross(u, v), axis=1)
        if mean_value:
            # Floater's mean value coordinates: tan(half the angle at o)
            # divided by edge length. Use the conjugate for obtuse angles.
            if np.any(cross == 0):
                raise LayoutError("degenerate triangle in mean value map")
            a, b = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            tan = np.where(dot >= 0, cross / np.maximum(a * b + dot, 1e-300), (a * b - dot) / cross)
            I += [o, o]
            J += [i, j]
            W += [tan / a, tan / b]
        else:
            c = 0.5 * dot / np.maximum(cross, 1e-300)
            I += [i, j]
            J += [j, i]
            W += [c, c]
    I, J, W = np.concatenate(I), np.concatenate(J), np.concatenate(W)
    if not mean_value:
        W = np.maximum(W, 1e-3 * np.abs(W).mean())
    n = len(vs)
    A = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    Lp = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    bl = loc[bid]
    if (bl < 0).any():
        raise LayoutError("a boundary vertex outside its region")
    isb = np.zeros(n, bool)
    isb[bl] = True
    UV = np.zeros((n, 2))
    UV[bl] = buv
    for c in range(2):
        held = isb.copy()
        if fix and c in fix:
            ids, val = fix[c]
            li = loc[np.asarray(ids)]
            ok_ = li >= 0
            li, val = li[ok_], np.asarray(val, float)[ok_]
            li_free = ~isb[li]
            UV[li[li_free], c] = val[li_free]
            held[li[li_free]] = True
        f = ~held
        UV[f, c] = spsolve(Lp[f][:, f].tocsc(), -(Lp[f][:, held] @ UV[held, c]))
    a = UV[t]
    ar = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
    # |dX/du|, |dX/dv| on each triangle (X linear on it), area-averaged to the vertices
    e1, e2 = X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]
    d1, d2 = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    ok = np.abs(det) > 1e-300
    det = np.where(ok, det, 1.0)
    Xu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    Xv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    g = np.stack([np.linalg.norm(Xu, axis=1), np.linalg.norm(Xv, axis=1)], 1) * ok[:, None]
    wt = np.abs(det) * ok
    J = np.stack([np.bincount(t.ravel(), weights=np.repeat(g[:, k] * wt, 3), minlength=n) for k in range(2)], 1)
    J /= np.maximum(np.bincount(t.ravel(), weights=np.repeat(wt, 3), minlength=n), 1e-300)[:, None]
    # a sliver's gradient is no scale: held to a quarter of the median and four times it
    med = np.median(J, axis=0)
    J = np.clip(J, 0.25 * med, 4.0 * med)
    orient = 1.0 if np.einsum("ij,ij->", np.cross(Xu, Xv) * wt[:, None], N[vs][t].mean(axis=1)) >= 0 else -1.0
    return vs, UV, int((ar <= 0).sum()), J, t, orient



SMOOTHING = 30       # rounds of straightening a path on the surface (zigzag along S's edges out)


class _Surface:
    """S's limit mesh with closest points: exact on its facets, normals
    interpolated from the limit normals at their corners."""

    def __init__(self, P, T, N):
        import igl
        self.P, self.T, self.N = np.ascontiguousarray(P, float), np.ascontiguousarray(T, np.int64), N
        self.tree = igl.AABB()
        self.tree.init(self.P, self.T)

    def barycentric(self, X):
        """(triangle, barycentric weights, distance) of each point's closest point."""
        X = np.ascontiguousarray(X, float)
        d2, f, C = self.tree.squared_distance(self.P, self.T, X)
        tri = self.P[self.T[f]]
        v0, v1, v2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], C - tri[:, 0]
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
        b1 = (d11 * d20 - d01 * d21) / den
        b2 = (d00 * d21 - d01 * d20) / den
        return f, np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1), np.sqrt(np.maximum(d2, 0))

    def project(self, X):
        X = np.ascontiguousarray(X, float)
        d2, f, C = self.tree.squared_distance(self.P, self.T, X)
        tri = self.P[self.T[f]]
        v0, v1, v2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], C - tri[:, 0]
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-300)
        b1 = (d11 * d20 - d01 * d21) / den
        b2 = (d00 * d21 - d01 * d20) / den
        w = np.stack([1 - b1 - b2, b1, b2], 1)
        n = np.einsum("ij,ijk->ik", w, self.N[self.T[f]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        return C, n, np.sqrt(np.maximum(d2, 0))


def _straighten(chains, paths, node, P, surf, fixed, rounds=SMOOTHING):
    """The lines' paths moved along the surface to drop the zigzag of S's
    edges and the turns at the layout vertices a line runs through
    (Laplacian steps along each line, each step back onto S by its closest
    point; only the vertices in `fixed`, the star points, stay): {edge:
    smooth points}, same count and order as the path, so a path vertex's
    place along its curve is its parameter. A line through a layout vertex
    kinked there before (each path straightened on its own): the harmonic
    map of the rectangle beside it spread 2 mm of S over a thousandth of
    the parameter at the turn, and the fit missed by a millimetre."""
    prev, nxt = {}, {}
    for ch in chains:
        seq = [node[ch[0]]]
        for a, b in zip(ch[:-1], ch[1:]):
            seq += [int(x) for x in paths[(a, b)][1:]]
        for i in range(1, len(seq) - 1):
            prev[seq[i]], nxt[seq[i]] = seq[i - 1], seq[i + 1]
    mov = np.array(sorted(set(prev) - set(fixed)), np.int64)
    pv = np.array([prev[i] for i in mov], np.int64)
    nv = np.array([nxt[i] for i in mov], np.int64)
    Y = P.copy()
    if len(mov):
        for _ in range(rounds):
            Y[mov] += 0.5 * (0.5 * (Y[pv] + Y[nv]) - Y[mov])
            Y[mov] = surf.project(Y[mov])[0]
    return {k: Y[p] for k, p in paths.items()}, mov, Y[mov]


ALIGN = 0.2          # a line is laid on an iso-line when it strays across less than this share of its run along one


def _aligned(P, vs, UV, lines, nu, nv, reach):
    """Lines of S (polylines, mm) that cross a rectangle nearly along one
    of its directions, held on the iso-line at their median: ({0 or 1:
    (S vertex ids, values)}, (u knots, v knots)) for `_harmonic` and the
    fit. A line counts where its points lie within `reach` of the region,
    run at least one layout edge, and stray across by at most ALIGN of
    their run; a loop (a wheel arch) does neither and is left."""
    from scipy.spatial import cKDTree
    tree = cKDTree(P[vs])
    fix = {0: ([], []), 1: ([], [])}
    knots = ([], [])
    for pts in lines:
        d, q = tree.query(np.asarray(pts, float))
        q = np.unique(q[d < reach])
        if len(q) < 3:
            continue
        uv = UV[q]
        span = np.ptp(uv, axis=0)
        for c in (1, 0):                    # c: the coordinate held (1: the line runs along u)
            run, across = span[1 - c], span[c]
            if run < 1.0 or across > ALIGN * run:
                continue
            val = float(np.median(uv[:, c]))
            top = nv if c == 1 else nu
            if not 0.05 < val < top - 0.05:
                continue
            fix[c][0].extend(vs[q].tolist())
            fix[c][1].extend([val] * len(q))
            knots[c].append(val)
            break
    fix = {c: (np.array(i, np.int64), np.array(v)) for c, (i, v) in fix.items() if i}
    return fix, (knots[0], knots[1])


def _arc(X):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    return s / s[-1]


def _spd(M, B):
    """Solve the symmetric positive definite M X = B (PARDISO when there)."""
    from .fairfit import _pardiso
    if _pardiso():
        import pypardiso
        M = M.tocsr()
        M.sort_indices()
        return np.asarray(pypardiso.spsolve(M, np.ascontiguousarray(B)))
    from scipy.sparse.linalg import splu
    lu = splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return lu.solve(np.asarray(B, float))


# ------------------------------------------------------------- fits

def _normal_field(C, br, surf, reach, per=NPER, avg=NAVG):
    """S along a line: t -> (unit normals averaged over `avg` neighbours,
    True where S turns more than CREASE degrees across the line within
    `reach` of it, between the two points `reach` out on either side)."""
    k = int(round(br[-1] - br[0]))
    tt = np.linspace(br[0], br[-1], max(per * k, 8) + 1)
    Y = _curve_eval(C, br, tt)
    N = surf.project(Y)[1]
    T = _ddesign(br, tt) @ C
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
    b = np.cross(N, T)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-300)
    na = surf.project(Y + reach * b)[1]
    nb = surf.project(Y - reach * b)[1]
    turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", na, nb), -1.0, 1.0)))
    if avg > 1 and len(N) > avg:
        ker = np.ones(avg) / avg
        pad = avg // 2
        Np = np.pad(N, ((pad, pad), (0, 0)), mode="edge")
        N = np.stack([np.convolve(Np[:, c], ker, mode="valid")[:len(tt)] for c in range(3)], 1)
        turn = np.convolve(np.pad(turn, pad, mode="edge"), np.ones(avg), mode="valid")[:len(tt)] / avg
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)

    def field(t):
        n = np.stack([np.interp(t, tt, N[:, c]) for c in range(3)], 1)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300), np.interp(t, tt, turn) > CREASE
    return field


def _fit_line(P, chain, smooth, node, tol, k0=None):
    """One cubic curve along a line's paths, t in [0, len(chain) - 1],
    through every layout vertex: (poles, breakpoints, max miss)."""
    X, t = [], []
    for i, (a, b) in enumerate(zip(chain[:-1], chain[1:])):
        X.append(smooth[(a, b)])
        t.append(i + _arc(smooth[(a, b)]))
    X, t = np.concatenate(X), np.concatenate(t)
    k = len(chain) - 1
    br = np.linspace(0, k, k * (k0 or K0) + 1)
    pins = np.arange(k + 1, dtype=float)
    Y = P[[node[v] for v in chain]]
    for _ in range(ROUNDS):
        B = _design(br, t)
        Bp = _design(br, pins)
        D = _d2(B.shape[1])
        M = (B.T @ B + PIN * (Bp.T @ Bp) + SMOOTH * len(t) / B.shape[1] * (D.T @ D)).tocsc()
        C = _spd(M, B.T @ X + PIN * (Bp.T @ Y))
        r = np.linalg.norm(B @ C - X, axis=1)
        if r.max() <= tol or _ == ROUNDS - 1:
            break
        br = _halve(br, t, r > tol)
    return C, br, float(r.max())


def _fit_rect(uv, X, J, nu, nv, sides, tol, orient, stars=(), log=None, maxpoles=MAXPOLES, extra=((), ()), slack=None):
    """One B-spline over [0, nu] x [0, nv] through `sides` (bottom, right,
    top, left: (poles, breakpoints, (t0, +-1)) each, the line's curve and
    how the side's parameter runs on it), fitted inside to the samples X at
    uv, knots halved where a sample misses by more than `tol`.

    The two pole rows at each side are fixed: the side's own row (its
    line, exactly), and the row in from it along the ribbon the line
    carries: square to the line in S's tangent plane (the line's normal field), as
    long as the map's own |dX/du| or |dX/dv| (J, at the samples) makes it.
    The rectangle on the other side of the line takes the same directions
    turned round, so the two meet G1 at every pole of the line, and no pole
    row can fold back over its side (a free row did, by half a millimetre,
    where the knots were halved to a few tenths of a millimetre beside a
    side). `orient`: +1 where S's normals are du x dv of the map, else -1.
    `stars`: the corners ((0 or nu, 0 or nv)) at a star point, where the map
    takes a corner of 360/n degrees of S to a right angle and is singular:
    the knots there are halved GRADE times toward the corner from the start.
    Returns (poles, u breakpoints, v breakpoints, misses)."""
    from scipy.spatial import cKDTree
    sp = _sp()
    bu = np.linspace(0, nu, nu * K0 + 1)
    bv = np.linspace(0, nv, nv * K0 + 1)

    def side_knots(s, n):
        C, br, (t0, sg) = s[:3]
        x = (br - t0) / sg                  # sg: +-1, or +-(line units per side unit) where a side's segments differ
        return x[(x > 1e-9) & (x < n - 1e-9)]
    bu = np.unique(np.r_[bu, side_knots(sides[0], nu), side_knots(sides[2], nu)])
    bv = np.unique(np.r_[bv, side_knots(sides[1], nv), side_knots(sides[3], nv)])
    bu = np.unique(np.r_[bu, np.asarray(extra[0], float)])
    bv = np.unique(np.r_[bv, np.asarray(extra[1], float)])
    for cu, cv in stars:
        f = 0.5 ** np.arange(1, GRADE + 1) / K0
        bu = np.unique(np.r_[bu, cu + f if cu == 0 else cu - f])
        bv = np.unique(np.r_[bv, cv + f if cv == 0 else cv - f])
    near = cKDTree(uv)

    def side_rows(k, nbr, n, other):
        """The side's row of poles and the ribbon row in from it."""
        C, br, (t0, sg), nfield = sides[k]
        xs = np.unique(np.r_[np.linspace(0, n, 6 * len(nbr)), nbr])
        B = _design(nbr, xs)
        row = _spd((B.T @ B).tocsc(), B.T @ _curve_eval(C, br, t0 + sg * xs))
        g = _knots(nbr)
        xi = (g[1:-3] + g[2:-2] + g[3:-1]) / 3.0                   # Greville abscissae
        T = (_ddesign(br, t0 + sg * xi) @ C) * sg                   # d(side)/d(its parameter)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
        nrm, crease = nfield(t0 + sg * xi)
        nrm = orient * nrm
        # the crossing derivative: k = 0 bottom (+v in), 1 right (-u in), 2 top (-v in), 3 left (+u in)
        z = np.zeros_like(xi)
        at = [np.c_[xi, z], np.c_[z + nu, xi], np.c_[xi, z + nv], np.c_[z, xi]][k]
        q = near.query(at, k=8)[1]
        if k in (0, 2):
            g = J[q, 1].mean(axis=1)
            d = np.cross(nrm, T)                                   # along dX/dv
            step = (other[1] - other[0]) / 3.0 if k == 0 else -(other[-1] - other[-2]) / 3.0
        else:
            g = J[q, 0].mean(axis=1)
            d = -np.cross(nrm, T)                                  # along dX/du
            step = (other[1] - other[0]) / 3.0 if k == 3 else -(other[-1] - other[-2]) / 3.0
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
        return row, d * np.sign(step), abs(step) * g, T, crease

    def solve(Cf, fix, A, D, lam):
        fr = np.flatnonzero(~fix.ravel())
        fx = np.flatnonzero(fix.ravel())
        Af, Ax = A[:, fr], A[:, fx]
        Df, Dx = D[:, fr], D[:, fx]
        cx = Cf.reshape(-1, 3)[fx]
        C = Cf.reshape(-1, 3).copy()
        if len(fr):
            M = (Af.T @ Af + lam * (Df.T @ Df)).tocsr()
            C[fr] = _spd(M, Af.T @ (X - Ax @ cx) - lam * (Df.T @ (Dx @ cx)))
        return C.reshape(Cf.shape)

    for it in range(ROUNDS):
        mu, mv = len(bu) + 2, len(bv) + 2
        fix = np.zeros((mu, mv), bool)
        Cf = np.zeros((mu, mv, 3))
        (r0, d0, g0, t0_, c0), (r1, d1, g1, t1_, c1), (r2, d2, g2, t2_, c2), (r3, d3, g3, t3_, c3) = (
            side_rows(0, bu, nu, bv), side_rows(1, bv, nv, bu), side_rows(2, bu, nu, bv), side_rows(3, bv, nv, bu))
        dirs = [(d0, t0_), (d1, t1_), (d2, t2_), (d3, t3_)]
        creases = [c0, c1, c2, c3]
        Cf[:, 0], Cf[-1, :], Cf[:, -1], Cf[0, :] = r0, r1, r2, r3
        # corners: the two lines meeting there agree to the pin weight; take their mean
        Cf[0, 0] = 0.5 * (r0[0] + r3[0])
        Cf[-1, 0] = 0.5 * (r0[-1] + r1[0])
        Cf[-1, -1] = 0.5 * (r2[-1] + r1[-1])
        Cf[0, -1] = 0.5 * (r2[0] + r3[-1])
        fix[0, :] = fix[-1, :] = fix[:, 0] = fix[:, -1] = True
        A = _tensor(_design(bu, uv[:, 0]), _design(bv, uv[:, 1]))
        D = sp.vstack([sp.kron(_d2g(bu), sp.identity(mv)), sp.kron(sp.identity(mu), _d2g(bv))]).tocsr()
        lam = SMOOTH * len(X) / (mu * mv)
        # the free fit says where each ribbon pole sits; the ribbon keeps that, less its step off the
        # tangent plane (so both sides' rows lie in the one plane at every pole: G1), and never less far in
        # than a tenth of the map's own step (no row folds back over its side). The step along the side
        # stays: dropping it shears the parameters by the side and missed by 0.03 mm on a 0.02 cube
        F = solve(Cf, fix, A, D, lam)
        for (at, base, d, g, tt, cr) in (((slice(2, -2), 1), r0, d0, g0, t0_, c0),
                                         ((-2, slice(2, -2)), r1, d1, g1, t1_, c1),
                                         ((slice(2, -2), -2), r2, d2, g2, t2_, c2),
                                         ((1, slice(2, -2)), r3, d3, g3, t3_, c3)):
            P0 = base[2:-2]
            dd, gg, T, cr = d[2:-2], g[2:-2], tt[2:-2], cr[2:-2]
            w = F[at] - P0
            h = np.einsum("ij,ij->i", w, dd)
            tau = np.einsum("ij,ij->i", w, T)
            rib = P0 + np.maximum(h, 0.1 * gg)[:, None] * dd + tau[:, None] * T
            # where S itself turns a crease's angle across the line, each side keeps its own fit (a G1
            # ribbon there bends both faces off S by tens of degrees: the car's sill and shoulder lines)
            Cf[at] = np.where(cr[:, None], F[at], rib)
        fix[:2, :] = fix[-2:, :] = fix[:, :2] = fix[:, -2:] = True
        # the pole in from a corner: the free fit's, moved the least onto both sides' tangent planes
        # there (each side's ribbon plane at its first pole), so G1 holds at the first pole of every
        # side too (a twist rule, or the free pole, left 5-80 degree breaks beside the car's corners)
        for (i, j, di, dj, ka, kb) in ((0, 0, 1, 1, 0, 3), (-1, 0, -1, 1, 0, 1), (-1, -1, -1, -1, 2, 1),
                                       (0, -1, 1, -1, 2, 3)):
            # side ka runs along u (its pole index i + di), side kb along v (its pole index j + dj)
            na = np.cross(dirs[ka][0][i + di], dirs[ka][1][i + di])
            nb = np.cross(dirs[kb][0][j + dj], dirs[kb][1][j + dj])
            pa, pb = Cf[i + di, j], Cf[i, j + dj]
            f = F[i + di, j + dj]
            Nm = np.stack([na, nb])
            lam_, *_ = np.linalg.lstsq(Nm @ Nm.T + 1e-12 * np.eye(2), np.array([na @ (pa - f), nb @ (pb - f)]),
                                       rcond=1e-6)
            Cf[i + di, j + dj] = f if (creases[ka][i + di] or creases[kb][j + dj]) else f + Nm.T @ lam_
        C = solve(Cf, fix, A, D, lam).reshape(-1, 3)
        r = np.linalg.norm(A @ C - X, axis=1)
        if slack is not None:
            # samples of the source: the face is done once it reads them as well as S does at the
            # percentile held (the fewest poles that keep the fine surface's accuracy); until then the
            # knots are halved where it misses most and more than S does there
            raw = r
            r = np.maximum(raw - slack, 0.0)
            reached = np.percentile(raw, STOP_Q) <= np.percentile(slack, STOP_Q)
        if log:
            log(f"  round {it}: {len(bu) - 1} x {len(bv) - 1} spans, p99 {np.percentile(r, 99):.3f} max {r.max():.3f} mm")
        done = reached if slack is not None else np.percentile(r, STOP_Q) <= tol
        if done or mu * mv > maxpoles or it == ROUNDS - 1:
            break
        # halve only spans with samples enough to hold the finer poles (a span the samples' spacing
        # wide has none to fit and folds)
        iu = np.clip(np.searchsorted(bu, uv[:, 0], side="right") - 1, 0, len(bu) - 2)
        iv = np.clip(np.searchsorted(bv, uv[:, 1], side="right") - 1, 0, len(bv) - 2)
        cell = iu * len(bv) + iv
        cnt = np.bincount(cell, minlength=(len(bu) - 1) * len(bv))
        # halve where the worst (100 - STOP_Q) % miss, not every span with one sample over: a few samples
        # at a crisp edge of S halved whole strips of knots across the face
        bad = (r > max(tol, np.percentile(r, STOP_Q) if STOP_Q < 100 else 0)) & (cnt[cell] >= PER_SPAN)
        if not bad.any():
            break
        bu, bv = _halve(bu, uv[:, 0], bad), _halve(bv, uv[:, 1], bad)
    return C.reshape(mu, mv, 3), bu, bv, r


def _samples(P, Tr, bid, buv, NS, nu, nv, reach, align=None, src=None, mean_value=False):
    """A region's harmonic map and the samples its face is fitted to:
    (X, uv, J, orient, info). `src`: (source points, their closest S
    triangles, barycentric weights, distances, mask of the region's
    triangles among all of S's): the source's points carried in through
    the map; else S's own vertices and triangle centroids."""
    from scipy.spatial import cKDTree
    vs, UV, fold, J, tl, orient = _harmonic(P, Tr, bid, buv, NS, mean_value=mean_value)
    extra, aligned_n = ((), ()), 0
    if align:
        fix, extra = _aligned(P, vs, UV, align, nu, nv, reach)
        if fix:
            got = _harmonic(P, Tr, bid, buv, NS, fix=fix, mean_value=mean_value)
            if got[2] <= fold:
                vs, UV, fold, J, tl, orient = got
                aligned_n = len(extra[0]) + len(extra[1])
            else:
                extra = ((), ())
    # every triangle's centroid too (the map is linear on a triangle, so its parameters are exact; the
    # point is the facet's, within its chord of S): twice the samples where the map stretches S
    if src is not None:
        pts, sf, sw, sd, Tall, region = src
        loc = np.full(len(P), -1)
        loc[vs] = np.arange(len(vs))
        mine = np.flatnonzero(region[sf])
        corner = loc[Tall[sf[mine]]]
        ok = (corner >= 0).all(1)
        mine, corner = mine[ok], corner[ok]
        w = sw[mine][:, :, None]
        X = pts[mine]
        slack = sd[mine]
        UV = (w * UV[corner]).sum(1)
        J = (w * J[corner]).sum(1)
    else:
        X = np.concatenate([P[vs], P[vs][tl].mean(axis=1)])
        UV = np.concatenate([UV, UV[tl].mean(axis=1)])
        J = np.concatenate([J, J[tl].mean(axis=1)])
        slack = None
    # a sample on the outer side of its rectangle's side goes: where a line was straightened through a
    # layout vertex the path vertex moved up to 2 mm (car), and its ring of S triangles with it, so a
    # few samples there sit across the side they were mapped inside of
    Bp = P[bid]
    Tb = np.roll(Bp, -1, axis=0) - np.roll(Bp, 1, axis=0)
    din = np.cross(orient * NS[bid], Tb)
    din /= np.maximum(np.linalg.norm(din, axis=1, keepdims=True), 1e-300)
    dist, j = cKDTree(Bp).query(X)
    inside = np.einsum("ij,ij->i", X - Bp[j], din[j]) > -1e-6 * (1.0 + dist)
    inside |= (dist < 1e-9) | (dist > reach)
    X, UV, J = X[inside], UV[inside], J[inside]
    if slack is not None:
        slack = slack[inside]
    return X, UV, J, orient, dict(samples=len(vs), folded=fold, slack=slack, extra=extra, aligned=aligned_n,
                                  outside=int((~inside).sum()))


def _face_extrema(poles, u, v, grid):
    """Class-A comb on one full rectangular face, before sewing."""
    from . import classa, surfacing

    face = surfacing.Surface(poles, uknots=_knots(u / u[-1]), vknots=_knots(v / v[-1])).face()
    return classa.face_metrics(face, grid=grid)[0]["extrema"]


def _fit_region(P, triangles, bid, buv, normals, nu, nv, reach, sides, tol, stars, log,
                src, extrema_grid, align=None):
    """Compare two maps on the same points, side curves and ribbon fields.
    Checked on the seven-face T-junction, CarConcept and generated bench forms."""
    def fit(mean_value):
        X, uv, J, orient, info = _samples(P, triangles, bid, buv, normals, nu, nv, reach,
                                         align=align, src=src, mean_value=mean_value)
        result = _fit_rect(uv, X, J, nu, nv, sides, tol, orient, stars, log=log,
                           extra=info["extra"], slack=info["slack"])
        return result, info

    base, info = fit(False)
    if extrema_grid is None:
        return base, info
    try:
        alt, other = fit(True)
        if (other["folded"] <= info["folded"] and other["aligned"] >= info["aligned"]
                and other["outside"] == info["outside"] and np.isfinite(alt[0]).all()
                and alt[3].max() <= base[3].max()
                and np.percentile(alt[3], STOP_Q) <= np.percentile(base[3], STOP_Q)
                and _face_extrema(*alt[:3], extrema_grid) < _face_extrema(*base[:3], extrema_grid)):
            return alt, other
    except (LayoutError, ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        log(f"mean value map refused ({exc})")
    return base, info


def lay_on(fine, layout, tolerance, level=4, progress=None, _only=None, piece=None, align=None, source=None,
           extrema_grid=None):
    """The layout cage's rectangles as B-spline faces of the fine cage's
    limit surface: (surfaces, report), a surface ("nurbs", poles, u
    breakpoints, v breakpoints) as subd.to_brep takes it. Raises
    LayoutError where the layout does not lay on the surface. `piece`:
    also cut every rectangle along its own layout lines every `piece`
    edges. `align`: polylines (mm) of S laid on iso-lines of the faces
    they run along (`_aligned`). `source`: points of the source mesh the
    faces are fitted to instead of S's own points, each carried to its
    rectangle through S's closest triangle; a point counts as missed only
    past S's own miss of it (so the tolerance is held against S's reading
    of the source, and the knots go where S reads it better than the face).
    With extrema_grid set, try a mean value map too and keep it only for
    fewer Class-A comb extrema on that grid without worse p99 or peak miss."""
    from scipy.spatial import cKDTree

    from . import subd
    t0 = time.time()
    log = progress or (lambda s: None)
    H = subd.Hierarchy(subd.Cage(fine.V, fine.Q, sharp=getattr(fine, "sharp", None)), level)
    P = H.M @ fine.V
    Qf = H.fine.Q
    T = np.concatenate([Qf[:, [0, 1, 2]], Qf[:, [0, 2, 3]]])
    grids, cut = rectangles(layout)
    if any(g is None for g in grids):
        raise LayoutError("the layout has a piece that is no rectangle")
    base_grids, base_cut, parent = grids, cut, {}
    if piece:
        grids, cut, parent = _split(layout, grids, cut, piece)
    HL = subd.Hierarchy(layout, 1)
    XL = HL.M @ layout.V
    s = HL.G.shape[1] - 1
    vlim = np.zeros((layout.n, 3))
    for k, (i, j) in enumerate(((0, 0), (s, 0), (s, s), (0, s))):
        vlim[layout.Q[:, k]] = XL[HL.G[:, i, j]]
    onl = np.unique(layout.E[cut].ravel())
    dn, nn = cKDTree(P).query(vlim[onl])
    node = dict(zip(onl.tolist(), nn.tolist()))
    if len(set(nn.tolist())) != len(onl):
        raise LayoutError("two layout vertices on one surface vertex")
    edges = [(int(a), int(b)) for a, b in layout.E[cut]]
    base = [(a, b) for a, b in edges if (min(a, b), max(a, b)) not in parent]
    paths = _paths(P, T, node, base)
    if parent:
        # the split lines inside each rectangle's own region: they cannot then cross the outer lines, or wall
        # in a node of another rectangle (laid all at once, paths beside the car's star points did)
        lab0, owner0 = _regions(P, T, paths, base_grids)
        base_nodes = {v for e in base for v in e}
        _open_wedges(P, T, paths, node, base, edges, parent, lab0, owner0)
        for ri, own in enumerate(owner0):
            mine = [(a, b) for a, b in edges if parent.get((min(a, b), max(a, b))) == ri]
            if not mine:
                continue
            inside = np.zeros(len(P), bool)
            inside[T[lab0 == own].ravel()] = True
            on = np.zeros(len(P), bool)
            for p in paths.values():
                on[p] = True
            inside &= ~on
            sub = {v: node[v] for e in mine for v in e}
            # a node inside the rectangle whose nearest S vertex fell outside its region (or on its sides)
            # moves to the region's nearest vertex
            loose = [v for v in sub if v not in base_nodes and not inside[sub[v]]]
            if loose:
                iv = np.flatnonzero(inside)
                j = cKDTree(P[iv]).query(P[[sub[v] for v in loose]])[1]
                for v, k in zip(loose, iv[j]):
                    sub[v] = node[v] = int(k)
            paths.update(_paths(P, T, sub, mine, allow=inside))
    lab, owner = _regions(P, T, paths, grids)
    NS = subd._limit_normals(H, P)
    surf = _Surface(P, T, NS)
    chains = lines(layout, cut)
    stars = [node[v] for v in onl if layout.valence[v] != 4]
    smooth, moved, at = _straighten(chains, paths, node, P, surf, stars)
    # the path vertices moved onto their straightened curves (still on S): the maps' boundaries are the
    # curves the lines are fitted to, so no sample beside a side carries the zigzag into its parameters
    shift = np.linalg.norm(at - P[moved], axis=1) if len(moved) else np.zeros(1)
    log(f"paths straightened: vertices moved p50 {np.median(shift):.3f} max {shift.max():.3f} mm")
    P = P.copy()
    P[moved] = at
    # how far from a side a sample can have been carried across it: the largest move, plus two S edges
    reach = float(shift.max()) + 2.0 * float(np.median(np.linalg.norm(P[T[:, 0]] - P[T[:, 1]], axis=1)))

    t_map = time.time()
    # lines, fitted once
    where = {}                      # directed layout edge -> (line, t at its start, +-1)
    fitted = []
    worst_line = 0.0
    for li, ch in enumerate(chains):
        C, br, miss = _fit_line(P, ch, smooth, node, LINE * tolerance)
        worst_line = max(worst_line, miss)
        fitted.append((C, br))
        for i, (a, b) in enumerate(zip(ch[:-1], ch[1:])):
            where[(a, b)] = (li, i, 1)
            where[(b, a)] = (li, i + 1, -1)
    # a line ending on another line's middle (a T): its end pole onto that line
    inner = {}
    for li, ch in enumerate(chains):
        for i, v in enumerate(ch[1:-1], 1):
            inner[v] = (li, i)
    for li, ch in enumerate(chains):
        C, br = fitted[li]
        for end, x in ((0, 0), (-1, len(ch) - 1)):
            v = ch[end]
            if v in inner and inner[v][0] != li:
                lj, i = inner[v]
                C[end] = _curve_eval(fitted[lj][0], fitted[lj][1], np.array([float(i)]))[0]
    # one normal field along each line, shared by the rectangles on both sides (their ribbons are then
    # coplanar pole by pole): S's normals along the line, averaged over NAVG samples. Read pole by pole off
    # S, a line laid along a crisp edge took the normal of whichever flank it wandered onto, and the two
    # faces met 20 degrees apart there (car)
    nfields = [_normal_field(C, br, surf, reach) for C, br in fitted]
    # every path vertex onto its line (the line misses its straightened path by LINE x the tolerance):
    # a rectangle's samples on its side are then its boundary row's own points, and the first span in from
    # the side (a few tenths of a millimetre where the knots are halved) is not tilted by a side that runs
    # beside its samples (it folded back along the sides of the car's two big faces at half the tolerance)
    for (a, b), p in paths.items():
        if a > b:
            continue
        li, ta, sg = where[(a, b)]
        P[p[1:-1]] = _curve_eval(fitted[li][0], fitted[li][1], ta + sg * _arc(smooth[(a, b)])[1:-1])
    src = sf = sw = sd = None
    if source is not None:
        # the source's own points, carried into each rectangle's parameters through S's closest triangle
        # (barycentric over the map's corners): the faces then follow the source, not S's comb
        src = np.asarray(source, float)
        sf, sw, sd = surf.barycentric(src)
    surfaces, rep_faces = [], []
    worst, pole_count, folds, dropped, aligned_n = 0.0, 0, 0, 0, 0
    allr = []
    for ri, Vg in enumerate(grids):
        if _only is not None and ri not in _only:
            continue
        nu, nv = Vg.shape[0] - 1, Vg.shape[1] - 1
        bid, buv = _loop_uv(Vg, paths, smooth)
        sides = []
        for run in ([Vg[i, 0] for i in range(nu + 1)], [Vg[nu, j] for j in range(nv + 1)],
                    [Vg[i, nv] for i in range(nu + 1)], [Vg[0, j] for j in range(nv + 1)]):
            ws = [where.get((int(x), int(y))) for x, y in zip(run[:-1], run[1:])]
            if any(w is None for w in ws) or len({w[0] for w in ws}) != 1:
                raise LayoutError("a rectangle side is not one line")
            li, t, sg = ws[0]
            sides.append((fitted[li][0], fitted[li][1], (float(t), sg), nfields[li]))
        stars_at = [(i, j) for i in (0, nu) for j in (0, nv) if layout.valence[Vg[i, j]] != 4]
        mask = lab == owner[ri]
        (C, bu, bv, r), info = _fit_region(
            P, T[mask], bid, buv, NS, nu, nv, reach, sides, tolerance, stars_at, log,
            (src, sf, sw, sd, T, mask) if source is not None else None, extrema_grid, align)
        vs_n, fold = info["samples"], info["folded"]
        folds += fold
        aligned_n += info["aligned"]
        dropped += info["outside"]
        worst = max(worst, float(r.max()))
        allr.append(r)
        pole_count += C.shape[0] * C.shape[1]
        surfaces.append(("nurbs", C, bu, bv))
        rep_faces.append(dict(edges=[nu, nv], spans=[len(bu) - 1, len(bv) - 1], samples=vs_n, folded=fold,
                              p99=float(np.percentile(r, 99)), max=float(r.max())))
        log(f"layout rectangle {ri}: {nu} x {nv} edges, {len(bu) - 1} x {len(bv) - 1} spans, "
            f"max {r.max():.3f} mm to the fine surface")
    allr = np.concatenate(allr)
    rep = dict(faces=len(surfaces), layoutQuads=len(layout.Q), layoutStars=int((layout.valence != 4).sum()),
               lines=len(chains), aligned=aligned_n, poles=pole_count, folded=folds, outside=dropped, lineMiss=worst_line,
               toFine=dict(p99=float(np.percentile(allr, 99)), max=float(allr.max())),
               nodeOffset=dict(p50=float(np.median(dn)), max=float(dn.max())),
               seconds=dict(map=round(t_map - t0, 2), fit=round(time.time() - t_map, 2)), rectangles=rep_faces)
    return surfaces, rep


# ------------------------------------------------------------- line networks

def _corridor_paths(P, T, node, segs, tries=12, ring=2, drop=False):
    """S-edge paths along given polylines: segment k of `segs` ((end node,
    end node, polyline)) is the shortest path between its two nodes among
    the S vertices within a corridor round its polyline, each edge
    weighed by how far it strays from it, so a path follows a curved
    line (an arch) instead of cutting its chord. Paths share no vertex
    but their ends; the `ring` rings of S vertices round a node are kept
    for the paths that end there; a segment that finds no way goes first
    and all are routed again, `tries` times, then LayoutError. `drop`:
    a segment that finds no way twice is left out instead (its path is
    None) and the rest are routed again; segments in `drop` (a set) when
    given are left out from the start."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    sp = _sp()
    A = _graph(P, T)
    dropped = set(drop) if isinstance(drop, set) else set()
    n = len(P)
    h = float(np.median(A.data))
    tree = cKDTree(P)
    ends = np.array(sorted(set(node.values())))
    # a vertex within `ring` rings of two nodes goes to the nearer (network nodes can sit 1.6 S edges
    # apart: car), so the path between them still finds a way
    owner = np.full(n, -1)
    od = np.full(n, np.inf)
    near = np.zeros(n, bool)
    for v in ends:
        near[:] = False
        near[v] = True
        for _ in range(ring):
            near[A[near].indices] = True
        iv = np.flatnonzero(near)
        dv = np.linalg.norm(P[iv] - P[v], axis=1)
        take = dv < od[iv]
        owner[iv[take]], od[iv[take]] = v, dv[take]
    sub = []
    for a, b, pts in segs:
        pts = np.asarray(pts, float)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = np.linspace(0, L[-1], max(int(np.ceil(L[-1] / (0.5 * h))), 2) + 1)
        dense = np.stack([np.interp(t, L, pts[:, c]) for c in range(3)], 1)
        off = max(tree.query(dense)[0].max(), 0.0)
        vs = np.unique(np.concatenate(tree.query_ball_point(dense, off + 4.0 * h)).astype(np.int64))
        vs = np.unique(np.r_[vs, node[a], node[b]])
        d = cKDTree(dense).query(P[vs])[0]
        As = A[vs][:, vs].tocoo()
        dm = 0.5 * (d[As.row] + d[As.col]) / h
        W = sp.csr_matrix((As.data * (1.0 + dm * dm), (As.row, As.col)), shape=(len(vs), len(vs)))
        loc = {int(x): i for i, x in enumerate(vs)}
        sub.append((vs, W, loc[node[a]], loc[node[b]]))
    order = sorted((k for k in range(len(segs)) if k not in dropped), key=lambda k: len(sub[k][0]))
    fails = {}
    budget = tries + (2 * len(segs) if drop is not False else 0)
    for _ in range(budget):
        blocked = np.zeros(n, bool)
        blocked[ends] = True
        out, stuck = [None] * len(segs), None
        for k in order:
            vs, W, ia, ib = sub[k]
            na, nb = vs[ia], vs[ib]
            keep = ~blocked[vs] & ((owner[vs] == -1) | (owner[vs] == na) | (owner[vs] == nb))
            keep[[ia, ib]] = True
            D = sp.diags(keep.astype(float))
            Wb = (D @ W @ D).tocsr()
            Wb.eliminate_zeros()
            dist, pr = dijkstra(Wb, indices=ia, return_predecessors=True)
            if not np.isfinite(dist[ib]):
                stuck = k
                break
            p = [ib]
            while p[-1] != ia:
                p.append(int(pr[p[-1]]))
            p = vs[np.array(p[::-1])]
            out[k] = p
            blocked[p[1:-1]] = True
        if stuck is None:
            return out
        order.remove(stuck)
        fails[stuck] = fails.get(stuck, 0) + 1
        if drop is not False and fails[stuck] >= 2:
            dropped.add(stuck)
        else:
            order.insert(0, stuck)
    raise LayoutError(f"two network segments cannot be laid apart on the surface (segment {stuck})")


def _cut_labels(P, T, plist):
    """S's triangles cut along the paths (S vertex sequences): (label of
    each triangle, sorted directed half-edge keys, their triangles)."""
    sp = _sp()
    from scipy.sparse.csgraph import connected_components
    n = len(P)
    cutk = np.array(sorted({min(int(x), int(y)) * n + max(int(x), int(y))
                            for p in plist for x, y in zip(p[:-1], p[1:])}), np.int64)
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64)
    tri = np.tile(np.arange(len(T)), 3)
    key = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    iscut = np.isin(key, cutk)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    pair = np.flatnonzero(ks[1:] == ks[:-1])
    a, b = o[pair], o[pair + 1]
    keep = ~iscut[a]
    A = sp.coo_matrix((np.ones(int(keep.sum())), (tri[a[keep]], tri[b[keep]])), shape=(len(T), len(T)))
    _, lab = connected_components(A, directed=False)
    hk = he[:, 0] * n + he[:, 1]
    srt = np.argsort(hk)
    border = np.bincount(lab[tri[iscut]], minlength=lab.max() + 1)
    return lab, hk[srt], tri[srt], border


def _chains(segs, regions, tangent, kink, through=-0.8, alive=None):
    """Segments joined into lines: two segments that follow each other
    along one side of a region are one line (the side of a region with a
    T-point on it is then one curve), and at a node where four segments
    meet and no side joins them, the two most nearly opposite (cosine of
    their directions out of the node below `through`) run on as one line.
    Returns [[(segment, forward)]] and the joins a side asked for that a
    different side contradicted (each segment end joins at most one)."""
    mate, clash = {}, 0

    def join(x, y):
        nonlocal clash
        if mate.get(x) == y:
            return
        if x in mate or y in mate:
            clash += 1
            return
        mate[x], mate[y] = y, x
    # the straightest first: where two regions ask one segment end to run on into two different
    # segments (a side that turns at a node another region's side runs straight through), the
    # straighter join is kept and the other region's side holds two lines
    alive = set(range(len(segs))) if alive is None else alive
    asks = sorted(((kink(x, y), x, y) for reg in regions for side in reg
                   for x, y in (((s1, 0 if r1 else 1), (s2, 1 if r2 else 0))
                                for (s1, r1), (s2, r2) in zip(side[:-1], side[1:]))
                   if x[0] in alive and y[0] in alive), key=lambda c: c[0])
    turned = 0
    for c, x, y in asks:
        if c > CREASE:
            # a side that turns by more than a crease's angle at a T-point is no one G1 curve: the node is
            # a corner of that region in all but name, and the region is no four-sided patch
            turned += 1
            continue
        join(x, y)
    at = {}
    for k, (a, b, _) in enumerate(segs):
        if k not in alive:
            continue
        at.setdefault(a, []).append((k, 0))
        at.setdefault(b, []).append((k, 1))
    for v, es in at.items():
        free = [e for e in es if e not in mate]
        if len(es) != 4 or len(free) < 2:
            continue
        while len(free) >= 2:
            best = min(((tangent(x) @ tangent(y), x, y) for i, x in enumerate(free) for y in free[i + 1:]),
                       key=lambda c: c[0])
            if best[0] > through:
                break
            mate[best[1]], mate[best[2]] = best[2], best[1]
            free = [e for e in free if e not in best[1:]]
    seen, chains = set(), []
    for k0 in sorted(alive):
        if k0 in seen:
            continue
        # walk back to the line's start (or once round a loop)
        k, fw = k0, True
        while True:
            m = mate.get((k, 0 if fw else 1))
            if m is None or m[0] == k0:
                break
            k, fw = m[0], m[1] == 1
        ch = []
        while k not in seen:
            seen.add(k)
            ch.append((k, fw))
            m = mate.get((k, 1 if fw else 0))
            if m is None:
                break
            k, fw = m[0], m[1] == 0
        chains.append(ch)
    return chains, clash, turned


def lay_network(fine, network, tolerance, level=4, progress=None, source=None, extrema_grid=None):
    """A closed line network's regions as B-spline faces of the fine
    cage's limit surface S: (surfaces, report), as `lay_on` returns.
    `network`: {"lines": [{"points"}], "regions": [{"sides": four lists
    of [line, reversed]}]}, every region a disk with four corners, its
    sides running corner 0 -> 1 -> 2 -> 3 -> 0, a side made of one or
    more lines ("segments" here) that meet end to end (a T-point of
    another region on it); every segment end is a node shared exactly
    (curvenet/linenet write it so). Segments that follow each other along
    a side are fitted as one curve, so the faces on its two sides share
    it; a region's opposite sides may hold different segment counts (the
    face's parameter then runs at a different rate along each). The
    rest is `lay_on`'s: harmonic map per region, G1 ribbon rows from each
    line's averaged normal field, knots halved until the face reads the
    samples (S's points, or `source`'s, with S's own miss as slack).
    Regions the network leaves open (no region) are left out of the
    surfaces and counted in the report. extrema_grid compares two maps
    per face as in lay_on."""
    from scipy.spatial import cKDTree

    from . import subd
    t0 = time.time()
    log = progress or (lambda s: None)
    H = subd.Hierarchy(subd.Cage(fine.V, fine.Q, sharp=getattr(fine, "sharp", None)), level)
    P = H.M @ fine.V
    Qf = H.fine.Q
    T = np.concatenate([Qf[:, [0, 1, 2]], Qf[:, [0, 2, 3]]])
    lines_in = [np.asarray(ln["points"], float) for ln in network["lines"]]
    regions = [[[(int(s), bool(r)) for s, r in side] for side in reg["sides"]] for reg in network["regions"]]
    # nodes: the segments' ends, merged where they coincide
    E = np.array([[p[0], p[-1]] for p in lines_in]).reshape(-1, 3)
    span = float(np.ptp(E, axis=0).max())
    q = cKDTree(E).query(E, k=8, distance_upper_bound=1e-9 * span)[1]
    nid = np.minimum(q.min(axis=1), len(E) - 1)
    _, nid = np.unique(nid, return_inverse=True)
    nodes = np.array([E[nid == i][0] for i in range(nid.max() + 1)])
    segs = [(int(nid[2 * k]), int(nid[2 * k + 1]), p) for k, p in enumerate(lines_in)]
    dn, nn = cKDTree(P).query(nodes)
    # nodes closer than S's edges (on one S vertex): their segments cannot be laid, and go
    shared = np.flatnonzero(np.bincount(nn)[nn] > 1)
    gone = {k for k, (a, b, _) in enumerate(segs) if a in shared or b in shared}
    node = dict(enumerate(nn.tolist()))
    plist = _corridor_paths(P, T, node, segs, drop=gone)
    alive = {k for k, p in enumerate(plist) if p is not None}

    def tangent(e, c=CHORD):
        """A segment's direction out of a node: its chord over c mm (or the whole segment); over a tenth of
        a 3 mm segment the polyline's own zigzag read as 40-degree turns."""
        k, end = e
        p = lines_in[k] if end == 0 else lines_in[k][::-1]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        x = np.array([np.interp(min(c, L[-1]), L, p[:, i]) for i in range(3)])
        d = x - p[0]
        return d / max(np.linalg.norm(d), 1e-300)

    seglen = [float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in lines_in]

    def kink(x, y):
        """Degrees a side turns where segment end x runs on into y: the turn over CHORD mm chords less
        half the turn over twice that (curvenet's measure), so a side that curves steadily through the
        node (over a round) does not count, only a corner in it."""
        def turn(c):
            return 180.0 - np.degrees(np.arccos(np.clip(tangent(x, c) @ tangent(y, c), -1.0, 1.0)))
        # both chords inside both segments (a chord cut short by a segment's end reads steady curvature as
        # a kink: the bulged cube's top edge, cut in half, read 12 degrees)
        c = min(CHORD, 0.5 * seglen[x[0]], 0.5 * seglen[y[0]])
        return turn(c) - 0.5 * turn(2.0 * c)
    chains, clash, turned = _chains(segs, regions, tangent, kink, alive=alive)
    lab, hk, htri, border = _cut_labels(P, T, [p for p in plist if p is not None])
    NS = subd._limit_normals(H, P)
    surf = _Surface(P, T, NS)

    # straighten each line's paths along S (`_straighten`); a node inside two lines stays
    seqs, inner_count = [], {}
    for ch in chains:
        seq = [node[segs[ch[0][0]][0 if ch[0][1] else 1]]]
        for k, fw in ch:
            p = plist[k] if fw else plist[k][::-1]
            seq += [int(x) for x in p[1:]]
        seqs.append(seq)
        for k, fw in ch[1:]:
            v = node[segs[k][0 if fw else 1]]
            inner_count[v] = inner_count.get(v, 0) + 1
    prev, nxt = {}, {}
    for seq in seqs:
        for i in range(1, len(seq) - 1):
            prev[seq[i]], nxt[seq[i]] = seq[i - 1], seq[i + 1]
    fixed = {v for v, c in inner_count.items() if c > 1}
    mov = np.array(sorted(set(prev) - fixed), np.int64)
    Y = P.copy()
    if len(mov):
        pv = np.array([prev[i] for i in mov], np.int64)
        nv_ = np.array([nxt[i] for i in mov], np.int64)
        for _ in range(SMOOTHING):
            Y[mov] += 0.5 * (0.5 * (Y[pv] + Y[nv_]) - Y[mov])
            Y[mov] = surf.project(Y[mov])[0]
    smooth = [None if p is None else Y[p] for p in plist]
    shift = np.linalg.norm(Y[mov] - P[mov], axis=1) if len(mov) else np.zeros(1)
    log(f"network: {len(segs)} segments, {len(chains)} lines, {len(regions)} regions, {turned} side joins turn "
        f"past {CREASE:g} deg, {clash} contradicted; paths straightened p50 {np.median(shift):.3f} max {shift.max():.3f} mm")
    P = Y
    reach = float(shift.max()) + 2.0 * float(np.median(np.linalg.norm(P[T[:, 0]] - P[T[:, 1]], axis=1)))

    t_map = time.time()
    where, fitted, worst_line = {}, [], 0.0
    inner = {}
    for li, ch in enumerate(chains):
        sm, nd = {}, {0: node[segs[ch[0][0]][0 if ch[0][1] else 1]]}
        for i, (k, fw) in enumerate(ch):
            sm[(i, i + 1)] = smooth[k] if fw else smooth[k][::-1]
            nd[i + 1] = node[segs[k][1 if fw else 0]]
            where[k] = (li, i, fw)
            if i:
                inner[nd[i]] = (li, i)
        C, br, miss = _fit_line(P, list(range(len(ch) + 1)), sm, nd, LINE * tolerance)
        worst_line = max(worst_line, miss)
        fitted.append((C, br))
    for li, ch in enumerate(chains):
        C = fitted[li][0]
        for end, v in ((0, node[segs[ch[0][0]][0 if ch[0][1] else 1]]), (-1, node[segs[ch[-1][0]][1 if ch[-1][1] else 0]])):
            if v in inner and inner[v][0] != li:
                lj, i = inner[v]
                C[end] = _curve_eval(fitted[lj][0], fitted[lj][1], np.array([float(i)]))[0]
    nfields = [_normal_field(C, br, surf, reach) for C, br in fitted]
    for k, p in enumerate(plist):
        if p is None or len(p) < 3:
            continue
        li, i, fw = where[k]
        a = _arc(smooth[k])[1:-1]
        P[p[1:-1]] = _curve_eval(fitted[li][0], fitted[li][1], i + a if fw else i + 1 - a)
    src = sf = sw = sd = None
    if source is not None:
        src = np.asarray(source, float)
        sf, sw, sd = surf.barycentric(src)

    def t_of(k, rev):
        """(line, its t where the segment is entered, direction of t along the traversal)."""
        li, i, fw = where[k]
        d = 1 if fw else -1
        start = (i if fw else i + 1) if not rev else (i + 1 if fw else i)
        return li, float(start), d if not rev else -d

    surfaces, rep_faces, allr = [], [], []
    owners, skipped = [], []
    worst, pole_count, folds, dropped = 0.0, 0, 0, 0
    for ri, reg in enumerate(regions):
        try:
            # the side's segments: one line, consecutive, in one direction
            sides, loop_ids, loop_uv = [], [], []
            m = [len(sd_) for sd_ in reg]
            nu, nv = max(m[0], m[2]), max(m[1], m[3])
            cor = [np.array(c, float) for c in ((0, 0), (nu, 0), (nu, nv), (0, nv))]
            for kside, side in enumerate(reg):
                li, ta, sg = t_of(*side[0])
                for j, (k, rev) in enumerate(side):
                    lj, tj, sj = t_of(k, rev)
                    if lj != li or sj != sg or abs(tj - (ta + sg * j)) > 1e-9:
                        raise LayoutError(f"side {kside} is not one line")
                    p = plist[k][::-1] if rev else plist[k]
                    t = _arc(smooth[k][::-1] if rev else smooth[k])[:-1, None]
                    f0, f1 = j / len(side), (j + 1) / len(side)
                    a, b = cor[kside], cor[(kside + 1) % 4]
                    loop_ids.append(p[:-1])
                    loop_uv.append(a + (b - a) * (f0 + (f1 - f0) * t))
                n = nu if kside in (0, 2) else nv
                if kside < 2:
                    sides.append((fitted[li][0], fitted[li][1], (ta, sg * m[kside] / n), nfields[li]))
                else:
                    sides.append((fitted[li][0], fitted[li][1], (ta + sg * m[kside], -sg * m[kside] / n), nfields[li]))
            bid = np.concatenate(loop_ids)
            buv = np.concatenate(loop_uv)
            # the region: the triangles on one side of its loop (whichever side the network ran it)
            own = None
            for b_ in (bid, bid[::-1]):
                qk = b_.astype(np.int64) * len(P) + np.roll(b_, -1)
                i = np.searchsorted(hk, qk)
                ok = (i < len(hk)) & (hk[np.minimum(i, len(hk) - 1)] == qk)
                labs = np.unique(lab[htri[i[ok]]])
                if ok.all() and len(labs) == 1 and border[labs[0]] == len(b_):
                    own = int(labs[0])
                    break
            if own is None or own in owners:
                raise LayoutError("a region's sides do not bound one region of the surface")
            owners.append(own)
            # corners far from square (the map is singular there): knots graded toward them
            stars_at = []
            for c, (i, j) in enumerate(((0, 0), (nu, 0), (nu, nv), (0, nv))):
                x = P[bid[np.flatnonzero((buv == cor[c]).all(1))[0]]]
                pa = P[bid[np.flatnonzero((buv == cor[c]).all(1))[0] + 1 - len(bid)]]
                pb = P[bid[np.flatnonzero((buv == cor[c]).all(1))[0] - 1]]
                ca = (pa - x) / np.linalg.norm(pa - x)
                cb = (pb - x) / np.linalg.norm(pb - x)
                if abs(np.degrees(np.arccos(np.clip(ca @ cb, -1, 1))) - 90.0) > 30.0:
                    stars_at.append((i, j))
            mask = lab == own
            (C, bu, bv, r), info = _fit_region(
                P, T[mask], bid, buv, NS, nu, nv, reach, sides, tolerance, stars_at, log,
                (src, sf, sw, sd, T, mask) if source is not None else None, extrema_grid)
            folds += info["folded"]
            dropped += info["outside"]
        except (LayoutError, np.linalg.LinAlgError, ValueError, IndexError, KeyError, TypeError) as e:
            skipped.append((ri, str(e)))
            log(f"network region {ri}: left out ({e})")
            continue
        worst = max(worst, float(r.max()))
        allr.append(r)
        pole_count += C.shape[0] * C.shape[1]
        surfaces.append(("nurbs", C, bu, bv))
        rep_faces.append(dict(region=ri, edges=[nu, nv], spans=[len(bu) - 1, len(bv) - 1], samples=info["samples"],
                              folded=info["folded"], p99=float(np.percentile(r, 99)), max=float(r.max())))
    if not surfaces:
        raise LayoutError("no network region laid on the surface")
    allr = np.concatenate(allr)
    labs = set(np.unique(lab).tolist())
    open_tris = int(np.isin(lab, list(labs - set(owners))).sum())
    rep = dict(faces=len(surfaces), regions=len(regions), segments=len(segs), lines=len(chains), segmentsLeftOut=len(segs) - len(alive), sideTurns=turned, sideClashes=clash,
               leftOut=skipped, openArea=float(open_tris) / len(T), poles=pole_count, folded=folds, outside=dropped,
               lineMiss=worst_line, toFine=dict(p99=float(np.percentile(allr, 99)), max=float(allr.max())),
               nodeOffset=dict(p50=float(np.median(dn)), max=float(dn.max())),
               seconds=dict(map=round(t_map - t0, 2), fit=round(time.time() - t_map, 2)), rectangles=rep_faces)
    return surfaces, rep


def tessellate(surfaces, n=300):
    """The faces as one triangle mesh, each evaluated on an n x n grid of
    its parameters (plus its knots): for gates that read many faces of
    many poles without OpenCascade's mesher."""
    import trimesh
    V, F, off = [], [], 0
    for s in surfaces:
        _, C, bu, bv = s[:4]
        u = np.unique(np.r_[np.linspace(bu[0], bu[-1], n), bu])
        v = np.unique(np.r_[np.linspace(bv[0], bv[-1], n), bv])
        X = _rowkron(_design(bu, np.repeat(u, len(v))), _design(bv, np.tile(v, len(u)))) @ C.reshape(-1, 3)
        i = np.arange(len(u) * len(v)).reshape(len(u), len(v))
        a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
        V.append(X)
        F.append(np.r_[np.c_[a, b, c], np.c_[a, c, d]] + off)
        off += len(X)
    return trimesh.Trimesh(np.concatenate(V), np.concatenate(F), process=False)

