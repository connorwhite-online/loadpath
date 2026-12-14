"""
A closed network of character lines: every region a disk with four
corners, ready to be one face each (subdlayout.lay_on takes it as a
layout).

curvenet finds where no fair face may cross; a face also needs an edge
all round. Found lines stop short of each other (the car's 180 lines left
one region covering 65 % of the body, 2026-12-14), so they are closed the
way a surfacer closes a sketch:

1. every line is laid on the skin as a path along its edges (Dijkstra
   between its points' nearest vertices, on the skin decimated to
   `FACES` triangles: the layout re-lays every side on its own surface,
   so the path only has to say which side of the line a triangle is on);
2. a line end that meets no other line is carried on along its own
   tangent, across the surface, until it meets a line, for at most its
   own length (a character line runs out into another; one that runs
   into nothing within its length bounds no face): then it joins it, else
   it is dropped. Dangling ends left after that are pruned;
3. the cut edges split the skin into regions; a region with more than
   one boundary loop (an annulus round an arch, the body round a closed
   line) is cut along the shortest path between its loops until it is a
   disk;
4. corners: every point where the region's boundary kinks past the
   crease angle within the skin's tangent plane (the turn over a 10 mm
   chord less half the turn over 20 mm, so a curved side is no kink),
   read on the network smoothed along its lines (the edge paths zigzag by
   an edge); at least four (sharpest turns, then arclength quarters);
5. a region with n != 4 corners is cut into n quads from its centre to
   its sides' midpoints (Catmull-Clark), the cuts laid by a Tutte map onto
   the regular n-gon and faired along themselves as far as they stay
   inside the region.

Measured 2026-12-14 (the layout thread laid v1, corners at junctions only:
sides kinked at T-points in regions holding 85-97 % of the area): v2 car
474 quads, 19 % with a side kinking past 10 degrees (all on the cuts of
split regions, where the map bends), truck 514 / 40 %, Porsche 677 / 23 %.

Output (`to_json`): {"lines": [{"points": [[x,y,z], ...]}] (one per
boundary segment between nodes), "regions": [{"sides": [[[line,
reversed], ...] x 4], "corners": [[x,y,z] x 4]}]}: each side the
segments from one corner to the next, in order round the region.

Assumed: `FACES` (the decimated skin) is fine enough for lines a plane
spacing apart; regions smaller than `MIN_AREA` x spacing^2 are merged into
their largest neighbour (smaller than a face the sections can resolve).
"""
from __future__ import annotations

import numpy as np

FACES = 40000
MIN_AREA = 4.0


def _graph(V, F):
    import scipy.sparse as sp
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    n = len(V)
    G = sp.coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    return G, E


def _path(G, a, b, limit):
    from scipy.sparse.csgraph import dijkstra
    if a == b:
        return [a]
    d, pred = dijkstra(G, indices=a, return_predecessors=True, limit=limit)
    if not np.isfinite(d[b]):
        return None
    out = [b]
    while out[-1] != a:
        out.append(int(pred[out[-1]]))
    return out[::-1]


class Net:
    def __init__(self, mesh, spacing=None, faces=FACES):
        import trimesh
        from scipy.spatial import cKDTree
        V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        if len(F) > faces:
            import fast_simplification
            V, F = fast_simplification.simplify(V.astype(np.float32), F, 1.0 - faces / len(F))
            V, F = np.asarray(V, float), np.asarray(F, np.int64)
        self.mesh = trimesh.Trimesh(V, F, process=True)
        self.V, self.F = np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces)
        self.G, self.E = _graph(self.V, self.F)
        self.tree = cKDTree(self.V)
        self.h = float(np.median(np.linalg.norm(self.V[self.E[:, 0]] - self.V[self.E[:, 1]], axis=1)))
        size = float(np.linalg.norm(self.V.max(0) - self.V.min(0)))
        self.spacing = spacing or size / 120.0
        self.cut = set()            # cut edges (i, j), i < j

    # -- laying lines ---------------------------------------------------------------
    def lay(self, P):
        """A polyline as a vertex path on the skin."""
        ids = self.tree.query(np.asarray(P, float))[1]
        ids = [int(i) for k, i in enumerate(ids) if k == 0 or i != ids[k - 1]]
        path = [ids[0]]
        for a, b in zip(ids[:-1], ids[1:]):
            seg = _path(self.G, a, b, 4.0 * np.linalg.norm(self.V[a] - self.V[b]) + 3 * self.h)
            if seg is None:
                return None
            path += seg[1:]
        return path

    def _add(self, path):
        for a, b in zip(path[:-1], path[1:]):
            self.cut.add((min(a, b), max(a, b)))

    def _cut_vertices(self):
        return {v for e in self.cut for v in e}

    def extend(self, path, at_end, max_len):
        """Carry a line on from one end along its tangent until it meets a
        cut vertex: the joining path, or None."""
        P = self.V[path] if at_end else self.V[path[::-1]]
        k = min(len(P) - 1, max(2, int(self.spacing / self.h)))
        t = P[-1] - P[-1 - k]
        if np.linalg.norm(t) < 1e-12:
            return None
        t /= np.linalg.norm(t)
        own = set(path)
        cutv = np.array(sorted(self._cut_vertices() - own), dtype=np.int64)
        if not len(cutv):
            return None
        from scipy.spatial import cKDTree
        ct = cKDTree(self.V[cutv])
        # an end within a plane spacing of another line meets it there (the sections place a line's end only
        # to within a spacing: the box's edges stop 3 mm short of its corners at 6 mm spacing)
        d0, j0 = ct.query(P[-1])
        if d0 <= self.spacing:
            a = int(self.tree.query(P[-1])[1])
            return _path(self.G, a, int(cutv[j0]), 3.0 * self.spacing + 3 * self.h)
        x = P[-1].copy()
        walked = 0.0
        trail = [int(self.tree.query(x)[1])]
        while walked < max_len:
            y = x + t * self.h
            cp, _, tri = self.mesh.nearest.on_surface([y])
            y = cp[0]
            n = self.mesh.face_normals[tri[0]]
            t = y - x
            t -= n * (t @ n)
            if np.linalg.norm(t) < 1e-12:
                return None
            t /= np.linalg.norm(t)
            walked += np.linalg.norm(y - x)
            x = y
            vi = int(self.tree.query(x)[1])
            if vi != trail[-1]:
                trail.append(vi)
            d, j = ct.query(x)
            if d <= 1.5 * self.h:
                trail.append(int(cutv[j]))
                out = [trail[0]]
                for a, b in zip(trail[:-1], trail[1:]):
                    seg = _path(self.G, a, b, 6 * self.h + 2 * np.linalg.norm(self.V[a] - self.V[b]))
                    if seg is None:
                        return None
                    out += seg[1:]
                return out
        return None

    def prune(self):
        """Drop dangling cut edges until every cut vertex meets two or more."""
        while True:
            deg = {}
            for a, b in self.cut:
                deg[a] = deg.get(a, 0) + 1
                deg[b] = deg.get(b, 0) + 1
            bad = {v for v, d in deg.items() if d == 1}
            if not bad:
                return
            self.cut = {e for e in self.cut if e[0] not in bad and e[1] not in bad}

    # -- regions -------------------------------------------------------------------
    def regions(self):
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        adj = self.mesh.face_adjacency
        ae = np.sort(self.mesh.face_adjacency_edges, axis=1)
        keep = np.array([(int(a), int(b)) not in self.cut for a, b in ae], bool)
        a = adj[keep]
        n = len(self.F)
        A = sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
        _, lab = connected_components(A, directed=False)
        return lab

    def boundary_loops(self, lab, r):
        """Boundary loops of region r: lists of vertices."""
        faces = np.flatnonzero(lab == r)
        sub = self.F[faces]
        E = np.vstack([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]])
        key = np.sort(E, axis=1)
        u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        bd = E[cnt[inv.ravel()] == 1]
        nxt = {}
        for a, b in bd:
            nxt.setdefault(int(a), []).append(int(b))
        loops, seen = [], set()
        for s in list(nxt):
            if s in seen:
                continue
            loop, v = [], s
            while v not in seen:
                seen.add(v)
                loop.append(v)
                cand = [w for w in nxt.get(v, []) if w not in seen]
                if not cand:
                    break
                v = cand[0]
            loops.append(loop)
        return loops

    def make_disks(self, rounds=60):
        """Cut every region with several boundary loops between its two
        nearest loops (shortest path through the region) until all are disks."""
        for _ in range(rounds):
            lab = self.regions()
            changed = False
            for r in np.unique(lab):
                loops = self.boundary_loops(lab, r)
                if len(loops) < 2:
                    continue
                faces = np.flatnonzero(lab == r)
                verts = np.unique(self.F[faces])
                sub = {int(v): i for i, v in enumerate(verts)}
                G = self.G[verts][:, verts]
                from scipy.sparse.csgraph import dijkstra
                A = [sub[v] for v in loops[0] if v in sub]
                d, pred, src = dijkstra(G, indices=A, return_predecessors=True, min_only=True)
                best = None
                for L in loops[1:]:
                    for v in L:
                        if v in sub and np.isfinite(d[sub[v]]) and (best is None or d[sub[v]] < d[sub[best]]):
                            best = v
                if best is None:
                    continue
                path = [sub[best]]
                while pred[path[-1]] >= 0:
                    path.append(int(pred[path[-1]]))
                self._add([int(verts[i]) for i in path])
                changed = True
            if not changed:
                return lab
        return self.regions()


def build(mesh, lines, spacing=None, progress=None):
    """The closed network (see module docstring): (Net, labels, report)."""
    import time
    t0 = time.time()
    net = Net(mesh, spacing)
    paths = []
    for ln in lines:
        p = net.lay(ln["points"])
        if p is not None and len(p) > 1:
            paths.append(p)
            net._add(p)
    laid = len(paths)
    joined = 0
    for p in sorted(paths, key=len, reverse=True):
        L = float(np.linalg.norm(np.diff(net.V[p], axis=0), axis=1).sum())
        deg = {}
        for a, b in net.cut:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        for end in (True, False):
            v = p[-1] if end else p[0]
            if deg.get(v, 0) >= 2:
                continue
            ext = net.extend(p, end, L)
            if ext is not None:
                net._add(ext)
                joined += 1
    net.prune()
    lab = net.make_disks()
    lab = _merge_small(net, lab)
    rep = dict(laid=laid, joined=joined, cutEdges=len(net.cut), regions=int(len(np.unique(lab))),
               seconds=round(time.time() - t0, 2))
    if progress:
        progress(f"linenet: {rep['regions']} regions from {laid} lines ({joined} ends joined)")
    return net, lab, rep


def _merge_small(net, lab):
    area = net.mesh.area_faces
    for _ in range(50):
        regs, inv = np.unique(lab, return_inverse=True)
        A = np.bincount(inv, weights=area)
        small = regs[A < MIN_AREA * net.spacing ** 2]
        if not len(small):
            return lab
        r = small[0]
        # the cut edges it shares with its largest neighbour go
        adj = net.mesh.face_adjacency
        ae = np.sort(net.mesh.face_adjacency_edges, axis=1)
        a, b = lab[adj[:, 0]], lab[adj[:, 1]]
        m = ((a == r) ^ (b == r))
        nb = np.where(a[m] == r, b[m], a[m])
        if not len(nb):
            return lab
        best = regs[np.argmax([A[np.searchsorted(regs, x)] if x in nb else -1 for x in regs])]
        for (u, v), na, nb_ in zip(ae[m], a[m], b[m]):
            if {na, nb_} == {r, best}:
                net.cut.discard((int(u), int(v)))
        net.prune()
        lab = net.regions()
    return lab


def smooth_positions(net, rounds=40):
    """Positions of the cut graph's vertices with the edge-path zigzag taken out: each vertex on a line
    (two cut neighbours) moved toward their mean, junctions and line ends held, then back onto the skin.
    The edge paths zigzag by about an edge (4 mm on a 40k-face car skin), so a side's direction is only
    steady over chords of a few edges until this is done."""
    nb = {}
    for a, b in net.cut:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    vs = np.array(sorted(nb))
    if not len(vs):
        return {}
    loc = {v: i for i, v in enumerate(vs)}
    X = net.V[vs].copy()
    two = np.array([len(nb[v]) == 2 for v in vs])
    A = np.array([loc[nb[v][0]] if len(nb[v]) == 2 else i for i, v in enumerate(vs)])
    B = np.array([loc[nb[v][1]] if len(nb[v]) == 2 else i for i, v in enumerate(vs)])
    for _ in range(rounds):
        X[two] = 0.5 * X[two] + 0.25 * (X[A[two]] + X[B[two]])
    X = net.mesh.nearest.on_surface(X)[0]
    return {int(v): X[i] for i, v in enumerate(vs)}


def _smooth_loop(V, loop, fixed, rounds=10):
    """Loop positions with the edge-path zigzag taken out (umbrella steps along the loop, fixed points held);
    the turns are read on these, the faces are laid on the skin again by the layout."""
    P = V[loop].copy()
    hold = np.array([v in fixed for v in loop])
    for _ in range(rounds):
        Q = 0.5 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        P = np.where(hold[:, None], P, 0.5 * (P + Q))
    return P


def _chord_turn(P, chord, N=None):
    """Turn of a closed polyline at each point between the chords `chord` back and ahead (radians);
    with the skin's normals N, the turn within the tangent plane (geodesic: a side running over a round
    of the skin bends with it, which a face's side may; it may not kink across it)."""
    n = len(P)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]
    L = s[-1]
    out = np.zeros(n)
    ss = np.r_[s[:-1] - L, s[:-1], s[:-1] + L]
    PP = np.vstack([P, P, P])
    for i in range(n):
        a = PP[np.searchsorted(ss, s[i] - chord) ]
        b = PP[min(np.searchsorted(ss, s[i] + chord), 3 * n - 1)]
        u, w = P[i] - a, b - P[i]
        if N is not None:
            u, w = u - N[i] * (u @ N[i]), w - N[i] * (w @ N[i])
        nu, nw = np.linalg.norm(u), np.linalg.norm(w)
        if nu > 1e-12 and nw > 1e-12:
            out[i] = np.arccos(np.clip(u @ w / (nu * nw), -1.0, 1.0))
    return out, s[:-1], L


def corners(net, lab, chord=None, pos=None):
    """Corners per disk region: every point where its boundary kinks more than the crease angle at the
    scale of `chord` (default two plane spacings, ~10 mm on a car at 1:10), one per `chord`;
    at least 4 (sharpest turns, then arclength quarters). {region: (loop, [indices], P smoothed)}."""
    from .curvenet import CREASE_DEG
    chord = chord or 2.0 * net.spacing
    deg = {}
    for a, b in net.cut:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    junction = {v for v, d in deg.items() if d >= 3}
    out = {}
    for r in np.unique(lab):
        loops = net.boundary_loops(lab, r)
        if len(loops) != 1 or len(loops[0]) < 8:
            continue
        loop = loops[0]
        P = np.array([pos[v] for v in loop]) if pos is not None else _smooth_loop(net.V, loop, junction)
        L0 = float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1).sum())
        c = min(chord, L0 / 8.0)
        # a kink, not a bend: the turn over the chord less half the turn over twice it (a circle's
        # boundary turns c/R and 2c/R, no kink; a corner of theta turns theta both times)
        # the region's own normal at each boundary vertex (its faces round it): on a line along a crisp
        # edge the skin's nearest face flips between the two sides, and the flips read as turns
        fr = np.flatnonzero(lab == r)
        acc = np.zeros((len(net.V), 3))
        for j in range(3):
            np.add.at(acc, net.F[fr, j], net.mesh.face_normals[fr] * net.mesh.area_faces[fr, None])
        N = acc[loop]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
        t1, s, L = _chord_turn(P, c, N)
        t2 = _chord_turn(P, min(2 * c, L0 / 4.0), N)[0]
        turn = 2.0 * np.maximum(t1 - 0.5 * t2, 0.0)
        n = len(loop)
        lim = np.radians(CREASE_DEG)
        gap = min(chord, L / 8.0)

        def apart(i, chosen, g):
            return all(min(abs(s[i] - s[j]), L - abs(s[i] - s[j])) >= g for j in chosen)
        chosen = []
        for i in np.argsort(-turn):
            if turn[i] <= lim:
                break
            if apart(i, chosen, gap):
                chosen.append(int(i))
        for i in np.argsort(-turn):
            if len(chosen) >= 4:
                break
            if apart(i, chosen, L / 8.0):
                chosen.append(int(i))
        q = 0
        while len(chosen) < 4 and q < 64:
            i = int(np.searchsorted(s, (q / 4.0) * L) % n)
            if apart(i, chosen, L / 16.0):
                chosen.append(i)
            q += 1
        out[int(r)] = (loop, sorted(chosen), P)
    return out


def _tutte(net, lab, r, loop, ch):
    """Region r mapped onto the regular n-gon (n = len(ch) corners), boundary by arclength per side:
    (vertex ids, uv, faces in local ids)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    faces = net.F[lab == r]
    verts = np.unique(faces)
    loc = -np.ones(len(net.V), np.int64)
    loc[verts] = np.arange(len(verts))
    Fl = loc[faces]
    n = len(ch)
    poly = np.c_[np.cos(2 * np.pi * np.arange(n) / n), np.sin(2 * np.pi * np.arange(n) / n)]
    m = len(loop)
    uvb = np.zeros((m, 2))
    for k in range(n):
        a, b = ch[k], ch[(k + 1) % n]
        idx = [(a + j) % m for j in range(((b - a) % m) + 1)]
        X = net.V[[loop[i] for i in idx]]
        t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        t = t / max(t[-1], 1e-12)
        for i, tt in zip(idx, t):
            uvb[i] = (1 - tt) * poly[k] + tt * poly[(k + 1) % n]
    # cotangent weights, floored positive (a Tutte map then, no fold: Floater 2003), as subdlayout._harmonic:
    # uniform weights bunch the skin's small triangles and bend the n-gon's straight spokes on the skin
    N = len(verts)
    X = net.V[verts]
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, w = X[Fl[:, a]] - X[Fl[:, c]], X[Fl[:, b]] - X[Fl[:, c]]
        cot = (u * w).sum(1) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-12)
        cot = np.maximum(0.5 * cot, 1e-3)
        rows += [Fl[:, a], Fl[:, b]]
        cols += [Fl[:, b], Fl[:, a]]
        vals += [cot, cot]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    Lp = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    b = loc[np.array(loop)]
    free = np.setdiff1d(np.arange(N), b)
    uv = np.zeros((N, 2))
    uv[b] = uvb
    if len(free):
        A = Lp[free][:, free].tocsc()
        rhs = -Lp[free][:, b] @ uvb
        uv[free] = np.c_[spsolve(A, rhs[:, 0]), spsolve(A, rhs[:, 1])]
    return verts, uv, Fl, poly


def _map_back(net, verts, uv, Fl, Q):
    """Points of the parameter plane back on the skin: the triangle holding each (barycentric, all >= -tol)."""
    A, B, C = uv[Fl[:, 0]], uv[Fl[:, 1]], uv[Fl[:, 2]]
    T00, T01, T10, T11 = B[:, 0] - A[:, 0], C[:, 0] - A[:, 0], B[:, 1] - A[:, 1], C[:, 1] - A[:, 1]
    det = T00 * T11 - T01 * T10
    ok = np.abs(det) > 1e-15
    out = []
    for q in Q:
        dx, dy = q[0] - A[:, 0], q[1] - A[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            l1 = (T11 * dx - T01 * dy) / det
            l2 = (-T10 * dx + T00 * dy) / det
        worst = np.where(ok, np.minimum(np.minimum(l1, l2), 1 - l1 - l2), -np.inf)
        fi = int(np.argmax(worst))
        if worst[fi] < -1e-6:
            out.append(None)
            continue
        X = net.V[verts[Fl[fi]]]
        out.append((1 - l1[fi] - l2[fi]) * X[0] + l1[fi] * X[1] + l2[fi] * X[2])
    return out


def to_json(net, lab, path=None, samples=48):
    """The network as {"lines": [{"points"}], "regions": [{"sides", "corners"}]}
    (module docstring): every region four-sided. A region with n != 4
    corners is cut into n quads at its centre (the n-gon's centre under a
    Tutte map, so no cut folds) and its sides' arclength midpoints, the
    Catmull-Clark split. Segments run between nodes (junctions, corners,
    side midpoints) and are written smoothed (`_smooth_loop`)."""
    import json
    deg = {}
    for a, b in net.cut:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    pos = smooth_positions(net)
    cs = corners(net, lab, pos=pos)
    mids = {}
    for r, (loop, ch, P) in cs.items():
        if len(ch) == 4:
            continue
        m = len(loop)
        mm = []
        for k in range(len(ch)):
            a, b = ch[k], ch[(k + 1) % len(ch)]
            idx = [(a + j) % m for j in range((b - a) % m + 1)]
            X = P[idx]
            t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
            mm.append(idx[int(np.argmin(np.abs(t - 0.5 * t[-1])))])
        mids[r] = mm
    nodes = {v for v, d in deg.items() if d >= 3}
    for r, (loop, ch, P) in cs.items():
        nodes |= {loop[i] for i in ch} | {loop[i] for i in mids.get(r, [])}
    seg_id, lines = {}, []

    def boundary(loop, a, b):
        """[[line, reversed], ...] from loop index a to b (forward)."""
        m = len(loop)
        idx = [(a + j) % m for j in range((b - a) % m + 1)]
        out, cur = [], [loop[idx[0]]]
        for i in idx[1:]:
            v = loop[i]
            cur.append(v)
            if v in nodes or i == b:
                key = ("b", min(cur[0], cur[-1]), max(cur[0], cur[-1]), min(cur[1:-1] or [-1]), len(cur))
                if key not in seg_id:
                    seg_id[key] = (len(lines), cur[0])
                    lines.append({"points": np.round([pos[u] for u in cur], 4).tolist()})
                li, first = seg_id[key]
                out.append([li, bool(first != cur[0])])
                cur = [v]
        return out
    regions = []
    for r, (loop, ch, P) in cs.items():
        area = round(float(net.mesh.area_faces[lab == r].sum()), 2)
        if len(ch) == 4:
            sides = [boundary(loop, ch[k], ch[(k + 1) % 4]) for k in range(4)]
            regions.append({"sides": sides, "corners": np.round([pos[loop[i]] for i in ch], 4).tolist(),
                            "area": area, "region": r})
            continue
        n = len(ch)
        verts, uv, Fl, poly = _tutte(net, lab, r, loop, ch)
        mid_uv = 0.5 * (poly + np.roll(poly, -1, 0))
        spokes = []
        for k in range(n):                       # centre -> midpoint of side k, mapped back to the skin
            Q = np.outer(np.linspace(0, 1, samples), mid_uv[k])
            X = _map_back(net, verts, uv, Fl, Q[:-1])
            if any(x is None for x in X):
                spokes = None
                break
            X = np.vstack(X + [pos[loop[mids[r][k]]]])
            # the map is piecewise linear on the skin's triangles: its straight lines bend at every edge
            # they cross, so the spoke is faired along itself (ends held) and put back on the skin
            # (as far as it stays inside its region: faired straight across a concave stretch of the
            # boundary it would leave it)
            Y = X.copy()
            for _ in range(10):
                Z = Y.copy()
                for _ in range(40):
                    Z[1:-1] = 0.5 * Z[1:-1] + 0.25 * (Z[:-2] + Z[2:])
                Z[1:-1], _, f = net.mesh.nearest.on_surface(Z[1:-1])
                if (lab[f] != r).any():
                    break
                Y = Z
            X = Y
            spokes.append(len(lines))
            lines.append({"points": np.round(X, 4).tolist()})
        if spokes is None:
            continue
        centre = lines[spokes[0]]["points"][0]
        for k in range(n):                       # quad k: corner k, mid k, centre, mid k-1
            km = (k - 1) % n
            sides = [boundary(loop, mids[r][km], ch[k]), boundary(loop, ch[k], mids[r][k]),
                     [[spokes[k], True]], [[spokes[km], False]]]
            sides = [sides[1], sides[2], sides[3], sides[0]]
            regions.append({"sides": sides, "corners": np.round([pos[loop[ch[k]]], pos[loop[mids[r][k]]], centre,
                                                                  pos[loop[mids[r][km]]]], 4).tolist(),
                            "area": None, "region": r, "split": [k, n]})
    out = {"lines": lines, "regions": regions}
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    return out
