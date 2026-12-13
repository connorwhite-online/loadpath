"""A fused closed body cut into panels at its grooves, for `loadpath
resurface --panels` (`panels.read_pieces` runs `fused` on a source that is
one closed piece). A generator moulds a car's shut lines into its one skin
as shallow V or U channels; each channel that closes off a sheet becomes
the gap between two panels. `cut` returns open sheets (V, F) and a report;
`fused` returns them as the `Piece`s `read_pieces` gives.

1. Grooves, measured with a rolling ball (a morphological closing of the
   surface from outside). A ball of radius r is dropped onto each vertex
   along the surface's normal over the ball's footprint (area-weighted
   vertex normals within r, so a channel's walls cancel) until it touches a
   vertex;
   the depth is how far the vertex lies below the resting ball. On a
   convex or flat stretch, or a concave one gentler than 1/r, the ball
   rests on the vertex: depth 0. Over a channel narrower than 2r it rests
   on the lips: depth = the channel's depth less the ball's dip between
   them (about w^2/8r). Only vertices under every free ball centred along
   a vertex normal are dropped on (the screen). Radii double from twice the
   5th-percentile edge (a ball finer than the edges falls between vertices)
   up to half the body's smallest extent (a ball that size measures the
   body's own form, not a groove in it).
   A groove is a concave channel with lips: from r to 2r its depth below
   the ball settles (grows by less than half: the dip halves), and the
   stretch deeper than the threshold keeps its width (the distance to the
   nearest vertex off it moves by under an edge). A one-sided concave
   crease (a fender's foot, an inside corner) or a concave form tighter
   than the ball fails both: its depth grows with r, and so does the
   stretch under the ball. The depth must clear z x `subd.noise` at both
   rungs, z the extreme of that many independent vertices (sqrt(2 ln N), as
   featurelines reads its crests).
2. Which grooves cut. The faces off every groove fall into connected
   sheets. A groove vertex cuts when sheets lie on both sides of it within
   the channel's own crossing: its geodesic distance (Dijkstra on the
   edges) to the nearest sheet plus to the nearest other one is under
   2/sqrt(3) (the graph's excess over the surface's geodesic) x (width +
   twice its depth), plus an edge each side; the width there is twice the
   largest half-width among the 32 groove vertices round it. A groove that
   fades out, a pit, or a channel inside one panel has one sheet round it:
   it is put back, uncut, so a groove only cuts a sheet it closes off. A
   sheet smaller across than the widest crossing (crumbs where channels
   meet) is channel, not panel.
3. Gap or split, per shut line (pair of sheets). Its width w is read lip to
   lip: from each groove vertex, the nearest vertex of each sheet's rim;
   the median distance between the two. Each lip is placed to half the
   run across the surface of the edges from the rim into the channel (h),
   so the width to h. Where w >= 3h (the width known to a third or better,
   the floor and both walls each carried by an edge) the floor and walls
   are removed, cut where the depth crosses the threshold, and the panels
   keep a gap of about w. Narrower, the channel is filled (each vertex
   moved along its way up to the resting ball onto a thin plate from rim
   to rim, which meets both sheets' tangent planes; the ring of sheet
   vertices beside it floats with it, a wall vertex just inside a lip
   reading as sheet) and split down its centre line (equal geodesic distance to both sheets):
   the panels meet at a seam on the envelope, neither keeping half a
   channel down its edge. Both cuts follow the zero set of a field
   interpolated along the crossing edges, not the edges, so the panels'
   edges are clean; a crossing within a quarter edge of a vertex moves onto
   it (`_clip`), so no sliver is left for a chart to fold.
4. User lines: polylines on the surface (the 3D Studio's drawn lines),
   laid on the mesh and split like a narrow groove (the band of vertices
   within half their longest edge of the line). Like a groove, a line cuts
   only where it closes off a sheet with the grooves and the other lines.
   The CLI reads none yet: `read_pieces` cuts at grooves only; pass
   `lines` to `cut` (mm, in the mesh's frame).

Report: noise, threshold, the radii tried, groove vertices read and put
back (closing nothing off), panels, their areas, and per cut its two
panels (indices into the sheets, largest first), kind (groove / line), mode
(gap / split), width (lip to lip, mm), depth (90th percentile over it),
edges across (w / h).

Checked against: a grooved tube (tests/test_cut.py: two grooves cut, a
fading groove and a convex crease do not, a groove inside the noise is not
read, a drawn line cuts only where it closes a sheet) and the fused car
(benchmarks/fusedcar.py: 14 panels designed, V and U grooves 2-6 mm, a
fender line, a fading groove on the hood; docs/RESURFACE.md, Panels).
Assumed: the body is closed and two-manifold, as a generator's skin is;
the ball touches vertices, not faces, so it is good where edges are
shorter than the ball (the screen starts at twice the fine edges).
"""
from __future__ import annotations

import numpy as np


def _edges(F):
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def _graph(V, F):
    from scipy.sparse import coo_matrix
    E = _edges(F)
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    n = len(V)
    return coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(), E, w


def _face_components(F, keep):
    """Labels (-1 off `keep`) of the faces in `keep`, joined through shared edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.nonzero(keep)[0]
    lab = -np.ones(len(F), np.int64)
    if not len(idx):
        return lab, 0
    sub = F[idx]
    key = np.sort(np.stack([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]], 1), 2).reshape(-1, 2)
    _, eid = np.unique(key, axis=0, return_inverse=True)
    M = coo_matrix((np.ones(eid.size), (np.repeat(np.arange(len(sub)), 3), eid.ravel())),
                   shape=(len(sub), int(eid.max()) + 1)).tocsr()
    n, l = connected_components(M @ M.T, directed=False)
    lab[idx] = l
    return lab, n


def _drop(V, N, tree, idx, r, eps):
    """Drop a ball of radius r onto vertices `idx` along N[idx] until it
    touches the mesh (a vertex within `eps` of its surface): how far each
    vertex lies below the resting ball, mm."""
    lo = np.zeros(len(idx))
    hi = np.full(len(idx), 2.0 * r)
    if not len(idx):
        return hi
    P, D = V[idx], N[idx]
    for _ in range(40):                                  # raise until clear
        ok = tree.query(P + hi[:, None] * D, distance_upper_bound=r)[0] >= r - eps
        if ok.all():
            break
        hi = np.where(ok, hi, 2.0 * hi)
    for _ in range(int(np.ceil(np.log2(max(float(hi.max()), eps) / max(0.25 * eps, 1e-9))))):   # to a quarter of eps
        mid = 0.5 * (lo + hi)
        ok = tree.query(P + mid[:, None] * D, distance_upper_bound=r)[0] >= r - eps
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi - r


def _smooth_normals(N, tree, P, k=64):
    """Vertex normals averaged over the k nearest vertices (about four edges round)."""
    _, nb = tree.query(P, k=min(k, tree.n))
    n = N[nb].sum(1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _envelope_normals(NA, tree, P, r):
    """The surface's normal over a ball's footprint: area-weighted vertex normals (NA) summed within r of
    points thinned to r/4 apart, each point taking its nearest's. Over a channel narrower than r the walls'
    normals cancel and the envelope's remain; four edges round is not enough for a wall a few edges high."""
    from scipy.spatial import cKDTree
    if not len(P):
        return np.zeros((0, 3))
    _, keep = np.unique(np.floor(P / (0.25 * r)).astype(np.int64), axis=0, return_index=True)
    S = P[keep]
    n = np.array([NA[nb].sum(0) for nb in tree.query_ball_point(S, r)])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n[cKDTree(S).query(P)[1]]


def _edge_lengths(V, F):
    _, E, w = _graph(V, F)
    hv = np.zeros(len(V))
    hmax = np.zeros(len(V))
    cnt = np.zeros(len(V))
    np.add.at(hv, E.ravel(), np.r_[w, w])
    np.add.at(cnt, E.ravel(), 1.0)
    np.maximum.at(hmax, E[:, 0], w)
    np.maximum.at(hmax, E[:, 1], w)
    return hv / np.maximum(cnt, 1.0), hmax, w


def grooves(V, F, noise=None, progress=None):
    """Per vertex: groove depth (0 off a groove) and the ball radius it was
    read at; plus the threshold, the noise and the radii tried (the module
    docstring, 1)."""
    import trimesh
    from scipy.spatial import cKDTree

    from . import subd

    mesh = trimesh.Trimesh(V, F, process=False)
    if noise is None:
        noise = float(subd.noise(mesh))
    N = np.asarray(mesh.vertex_normals, float)
    NA = N * np.bincount(F.ravel(), weights=np.repeat(mesh.area_faces / 3.0, 3), minlength=len(V))[:, None]
    hv, hmax, w = _edge_lengths(V, F)
    thr = float(np.sqrt(2.0 * np.log(max(len(V), 10)))) * noise
    tree = cKDTree(V)
    depth = np.zeros(len(V))
    radius = np.zeros(len(V))
    found = np.zeros(len(V), bool)
    r = 2.0 * float(np.percentile(w, 5))
    prev = None                      # (candidates, depth, half-width) at the rung before
    radii = []
    halfwidth = np.zeros(len(V))
    lift = np.zeros((len(V), 3))     # from each groove vertex up to the resting ball
    while r < 0.5 * float(np.min(mesh.extents)):
        radii.append(r)
        # screen: below every ball that rests on a vertex along its normal touching nothing else
        C = V + r * N
        free = tree.query(C, distance_upper_bound=r)[0] >= r - thr
        cand = np.nonzero(cKDTree(C[free]).query(V)[0] - r > thr)[0] if free.any() else np.arange(len(V))
        up = _envelope_normals(NA, tree, V[cand], r)
        d = _drop(V, _put(N, cand, up), tree, cand, r, thr)
        # the channel's half-width at each vertex: how far the nearest vertex off it lies
        off = np.ones(len(V), bool)
        off[cand[d > thr]] = False
        hw = cKDTree(V[off]).query(V[cand])[0] if off.any() else np.full(len(cand), np.inf)
        new = 0
        if prev is not None and len(cand) and len(prev[0]):
            pcand, pd, phw = prev
            pos = np.minimum(np.searchsorted(pcand, cand), len(pcand) - 1)
            had = pcand[pos] == cand
            before = np.where(had, pd[pos], 0.0)
            hw0 = np.where(had, phw[pos], 0.0)
            # a channel's depth below the ball settles as the ball grows (its dip between the lips, about
            # w^2/8r, halves), and the channel keeps its lips (its half-width moves by under an edge); a
            # crease's or a concave form's depth grows with r, and the stretch under the ball widens
            ok = ((before > thr) & (d > thr) & (d - before <= 0.5 * before) & (hw <= hw0 + hmax[cand])
                  & ~found[cand])
            sel = cand[ok]
            depth[sel], radius[sel], halfwidth[sel] = d[ok], r, hw[ok]
            lift[sel] = up[ok] * d[ok, None]
            found[sel] = True
            new = int(ok.sum())
        if progress:
            progress(f"cut: ball {r:.2f} mm, {len(cand)} vertices under it, {new} on grooves")
        prev = (cand, d, hw)
        r *= 2.0
    return dict(depth=depth, radius=radius, halfwidth=halfwidth, lift=lift, groove=found, threshold=thr, noise=noise, radii=radii, h=hv, hmax=hmax)


def _put(N, idx, rows):
    out = N.copy()
    out[idx] = rows
    return out


def _lay(V, F, line):
    """A polyline laid on the mesh: (points on the surface resampled finer than the edges, max offset mm)."""
    import trimesh
    P = np.asarray(line, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    step = 0.25 * float(np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)))
    pts = [P[:1]]
    for a, b, L in zip(P[:-1], P[1:], seg):
        n = max(int(np.ceil(L / step)), 1)
        pts.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    Q = np.vstack(pts)
    S, dist, _ = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), Q)
    return S, float(np.max(dist)) if len(dist) else 0.0


def _clip(V, F, s, attrs=(), snap=0.25):
    """The part of a mesh where s >= 0, cut along the zero set of the
    per-vertex field s by linear interpolation on each crossing edge;
    `attrs` (per-vertex arrays) interpolated the same way. Returns (V, F, attrs).
    A crossing nearer an edge's end than `snap` of the edge is moved onto
    that vertex (its s set to 0, a boundary vertex), unless the vertex's
    ring changes side more than twice (snapping would pinch the sheet
    there): a crossing beside a vertex leaves a sliver that a chart folds and
    boundary points far closer together than the edges, which hide the
    other side of a gap from a nearest-neighbour search. A quarter edge is
    inside the error of the graph distances the fields are made of (2/sqrt 3
    over the channel's crossing, at least two edges)."""
    s = np.asarray(s, float).copy()
    F = np.asarray(F, np.int64)
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    keep = s >= 0
    x = keep[E[:, 0]] != keep[E[:, 1]]
    t = s[E[x, 0]] / (s[E[x, 0]] - s[E[x, 1]])
    turns = np.zeros(len(V), np.int64)          # side changes round each vertex's ring
    for r in range(3):
        np.add.at(turns, F[:, r], keep[F[:, (r + 1) % 3]] != keep[F[:, (r + 2) % 3]])
    near = np.concatenate([E[x, 0][t < snap], E[x, 1][t > 1.0 - snap]])
    near = near[turns[near] <= 2]
    s[near] = 0.0
    pos, neg = s > 0, s < 0
    npos, nneg = pos[F].sum(1), neg[F].sum(1)
    whole = (nneg == 0) & ((npos > 0) | (s[F] == 0).all(1))
    out = [F[whole]]
    mixed = np.nonzero((npos > 0) & (nneg > 0))[0]
    if len(mixed):
        T = F[mixed]
        a, b = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).T
        cr = s[a] * s[b] < 0
        uq, inv = np.unique(np.sort(np.column_stack([a[cr], b[cr]]), axis=1), axis=0, return_inverse=True)
        tq = s[uq[:, 0]] / (s[uq[:, 0]] - s[uq[:, 1]])
        xid = -np.ones(len(a), np.int64)
        xid[cr] = len(V) + inv.ravel()
        xid = xid.reshape(3, -1).T                 # the crossing on edge r -> r+1 of each face, or -1
        poly = -np.ones((len(T), 6), np.int64)     # each face's kept polygon, in order
        cnt = np.zeros(len(T), np.int64)
        rows = np.arange(len(T))
        for r in range(3):
            v = T[:, r]
            for val, ok in ((v, s[v] >= 0), (xid[:, r], xid[:, r] >= 0)):
                poly[rows[ok], cnt[ok]] = val[ok]
                cnt += ok
        for j in range(1, 5):                      # fan from the first corner
            ok = cnt > j + 1
            out.append(np.column_stack([poly[ok, 0], poly[ok, j], poly[ok, j + 1]]))
        V = np.vstack([V, V[uq[:, 0]] + tq[:, None] * (V[uq[:, 1]] - V[uq[:, 0]])])
        attrs = [np.concatenate([x, x[uq[:, 0]] + tq * (x[uq[:, 1]] - x[uq[:, 0]])]) for x in attrs]
    F2 = np.vstack(out) if out else np.zeros((0, 3), np.int64)
    used = np.unique(F2)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F2], [x[used] for x in attrs]


def _fill(V, F, free, up):
    """V with the `free` vertices moved along `up` (unit, per vertex) to the
    smoothest surface the rest of the mesh meets: least squares on the
    umbrella Laplacian of every vertex whose ring holds a free vertex, a
    thin plate (biharmonic) over the channel that takes the surrounding
    surface's tangent plane at its rim, so the fill has no crease. Each
    umbrella of a plane lies in it, so a plane is filled flat whatever the
    tessellation."""
    from scipy.sparse import coo_matrix, diags, identity, vstack
    from scipy.sparse.linalg import spsolve
    fi = np.nonzero(free)[0]
    if not len(fi):
        return V
    E = _edges(F)
    n = len(V)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    L = (diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)) @ A - identity(n)).tocsr()
    rows = np.nonzero(free | (A @ free.astype(float) > 0))[0]
    Lr = L[rows]
    Lf = Lr[:, fi]
    M = vstack([Lf @ diags(up[fi, c]) for c in range(3)]).tocsr()
    b = -np.concatenate([Lr @ V[:, c] for c in range(3)])
    t = spsolve((M.T @ M).tocsc(), M.T @ b)
    out = V.copy()
    out[fi] += up[fi] * np.asarray(t).reshape(-1, 1)
    return out


def cut(V, F, lines=(), noise=None, progress=None):
    """Cut a closed mesh (V mm, F) at its grooves and along `lines`
    (polylines on the surface). Returns ([(V, F)] open sheets, largest
    first, report); the mesh whole when nothing closes off a panel."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    g = grooves(V, F, noise=noise, progress=progress)
    thr, hv, hmax = g["threshold"], g["h"], g["hmax"]
    G, _, _ = _graph(V, F)
    groove = g["groove"].copy()
    band = np.zeros(len(V), bool)
    laid = []
    for line in lines:
        S, offset = _lay(V, F, line)
        on = cKDTree(S).query(V)[0] <= 0.5 * hmax
        band |= on
        laid.append(dict(points=len(S), offset=round(offset, 4), vertices=int(on.sum())))
    # how far a crossing of the channel at a vertex can run: its width and both walls, at the graph's excess
    # over the surface's geodesic (2/sqrt 3), and an edge each side
    # (its width: twice the largest half-width among the groove vertices round it)
    width = np.zeros(len(V))
    gi = np.nonzero(groove)[0]
    if len(gi):
        _, nb = cKDTree(V[gi]).query(V[gi], k=min(32, len(gi)))
        width[gi] = 2.0 * g["halfwidth"][gi][nb].reshape(len(gi), -1).max(1)
    reach = np.where(groove, 2.0 / np.sqrt(3.0) * (width + 2.0 * g["depth"]) + 2.0 * hmax, 0.0)
    reach = np.where(band, np.maximum(reach, 2.0 * hmax + hv), reach)
    off = groove | band
    cap = float(reach.max()) if off.any() else 0.0

    def sheets(off):
        lab, n = _face_components(F, ~off[F].any(1))
        for k in range(n):                       # smaller across than a channel's crossing: channel
            if float(np.linalg.norm(np.ptp(V[np.unique(F[lab == k])], axis=0))) < cap:
                lab[lab == k] = -1
        ids = np.unique(lab[lab >= 0])
        return np.where(lab >= 0, np.searchsorted(ids, lab), -1), len(ids)

    restored = 0
    while True:
        lab, n = sheets(off)
        if n < 2:
            break
        D = np.full((n, len(V)), np.inf)
        for k in range(n):
            D[k] = dijkstra(G, indices=np.unique(F[lab == k]), min_only=True, limit=cap)
        two = np.sort(D, axis=0)[:2]
        idx = np.nonzero(off)[0]
        lone = idx[~(two[0, idx] + two[1, idx] <= reach[idx])]   # one sheet round it: closes nothing off
        if not len(lone):
            break
        restored += int(np.count_nonzero(groove[lone]))
        off[lone] = groove[lone] = band[lone] = False
    report = dict(noise=round(g["noise"], 5), threshold=round(thr, 5), radii=[round(r, 3) for r in g["radii"]],
                  grooveVertices=int(g["groove"].sum()), restored=restored, lines=laid, cuts=[])
    if n < 2:
        report["panels"] = 1
        return [(V, F)], report
    order = np.argsort(D, axis=0)
    pair = np.sort(order[:2], axis=0)
    # lips: each sheet's vertices on a face that touches a channel
    rim = {}
    touch = off[F].any(1)
    for k in range(n):
        rv = np.unique(F[(lab == k) & ~off[F].any(1)])
        rv = rv[np.isin(rv, np.unique(F[touch]))]
        rim[k] = (rv, cKDTree(V[rv]) if len(rv) else None)
    # the spacing each lip is placed to: the edges from a sheet's rim into the channel, their run across the
    # surface (their part in the envelope's tangent plane; down a vertical wall, nothing)
    import trimesh
    _, E, w = _graph(V, F)
    cross_e = off[E[:, 0]] != off[E[:, 1]]
    rv = np.where(off[E[cross_e, 0]], E[cross_e, 1], E[cross_e, 0])
    ev = V[E[cross_e, 1]] - V[E[cross_e, 0]]
    Nr = _smooth_normals(np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals), cKDTree(V), V[rv])
    run = np.linalg.norm(ev - np.einsum("ij,ij->i", ev, Nr)[:, None] * Nr, axis=1)
    hl = np.zeros(len(V))
    cnt = np.zeros(len(V))
    np.add.at(hl, rv, run)
    np.add.at(cnt, rv, 1.0)
    hl = np.where(cnt > 0, hl / np.maximum(cnt, 1.0), hv)
    gap = {}
    for a, b in sorted({tuple(p) for p in pair[:, off].T}):
        on = np.nonzero(off & (pair[0] == a) & (pair[1] == b))[0]
        gv = on[groove[on]]
        h = float(np.median(hv[on]))
        if len(gv) >= 3 and rim[a][1] is not None and rim[b][1] is not None:
            ia = rim[a][0][rim[a][1].query(V[gv])[1]]
            ib = rim[b][0][rim[b][1].query(V[gv])[1]]
            wd = float(np.median(np.linalg.norm(V[ia] - V[ib], axis=1)))   # lip to lip
            h = float(np.median(np.r_[hl[ia], hl[ib]]))
            dp = float(np.percentile(g["depth"][gv], 90))
            gap[(a, b)] = wd >= 3.0 * h
            kind = "groove"
        else:
            wd, dp, kind = 0.0, 0.0, "line"
            gap[(a, b)] = False
        report["cuts"].append(dict(panels=[a, b], kind=kind, mode="gap" if gap[(a, b)] else "split",
                                   width=round(wd, 3), depth=round(dp, 3), edgesAcross=round(wd / h, 2)))
    removed = off & np.array([gap.get((int(x), int(y)), False) for x, y in pair.T])
    s_rm = np.where(removed, np.minimum(thr - g["depth"], -thr * 1e-3), thr)
    # a split channel is filled first (a thin plate from rim to rim along each vertex's way up to its resting
    # ball), so the panels meet on the envelope at a seam rather than each keeping half a channel down its edge;
    # a removed channel is filled with it, so it does not pull a split one down where the two meet.
    # the ring of sheet vertices beside a channel floats with it: a wall vertex just inside a lip lies under the
    # threshold, so it reads as sheet while it sits up to twice the threshold below the envelope
    # (not a groove read and put back, such as one fading out of the channel: that stays as it is)
    adj = G.copy()
    adj.data[:] = 1.0
    chan = off & groove
    up = adj @ (g["lift"] * chan[:, None]) * ~chan[:, None] + g["lift"]
    up /= np.maximum(np.linalg.norm(up, axis=1), 1e-300)[:, None]
    split = off & ~removed & groove
    rim = ~off & ~g["groove"]
    Vs = V.copy()
    if split.any():
        moved = split | ((adj @ split.astype(float) > 0) & rim)
        Vs[moved] = _fill(V, F, chan | ((adj @ chan.astype(float) > 0) & rim), up)[moved]
    big = 1e9
    out = []
    for k in range(n):
        others = np.min(np.delete(D, k, axis=0), axis=0)
        s = np.where(np.isfinite(D[k]), np.where(np.isfinite(others), others, big) - D[k], -big)
        Vk, Fk, (rk,) = _clip(Vs, F, s, [s_rm])
        Vk, Fk, _ = _clip(Vk, Fk, rk)
        lk, nk = _face_components(Fk, np.ones(len(Fk), bool))
        if nk > 1:                                # crumbs a clip leaves: keep the sheet
            Fk = Fk[lk == np.argmax(np.bincount(lk))]
            used = np.unique(Fk)
            remap = -np.ones(len(Vk), np.int64)
            remap[used] = np.arange(len(used))
            Vk, Fk = Vk[used], remap[Fk]
        out.append((Vk, Fk))
    area = np.array([float(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())
                     / 2 for v, f in out])
    rank = np.argsort(-area)
    newid = np.empty(n, np.int64)
    newid[rank] = np.arange(n)
    for c in report["cuts"]:
        c["panels"] = sorted(int(newid[p]) for p in c["panels"])
    report["panels"] = n
    report["areas"] = [round(float(area[i]), 1) for i in rank]
    return [out[i] for i in rank], report


def fused(raw):
    """`panels.read_pieces`' hook: a source that is one closed piece is
    cut at its grooves into open sheets (Pieces named <name>.<k>, the
    report on each piece's `extra["cut"]`); anything else comes back as it is."""
    if len(raw) != 1 or not raw[0].closed:
        return raw
    import dataclasses

    p = raw[0]
    sheets, report = cut(p.V, p.F)
    if len(sheets) < 2:
        p.extra["cut"] = report
        return raw
    out = []
    for k, (V, F) in enumerate(sheets):
        q = dataclasses.replace(p, name=f"{p.name}.{k}", V=V, F=F, closed=False, extra={"cut": report})
        q.area = float(np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()) / 2
        out.append(q)
    return out
