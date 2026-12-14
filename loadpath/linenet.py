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
4. corners: of the junctions on a region's boundary the four where the
   boundary turns most (the rest stay on the sides as T-junctions, which
   the layout takes); a region with fewer junctions takes its sharpest
   boundary turns, then arclength quarters;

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


def _turn(V, loop, i, k):
    n = len(loop)
    a, b, c = V[loop[(i - k) % n]], V[loop[i]], V[loop[(i + k) % n]]
    u, w = b - a, c - b
    nu, nw = np.linalg.norm(u), np.linalg.norm(w)
    if nu < 1e-12 or nw < 1e-12:
        return 0.0
    return float(np.arccos(np.clip(u @ w / (nu * nw), -1.0, 1.0)))


def corners(net, lab):
    """Four corners per disk region: {region: (loop, [4 loop indices])}."""
    deg = {}
    for a, b in net.cut:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    k = max(2, int(round(net.spacing / net.h)))
    out = {}
    for r in np.unique(lab):
        loops = net.boundary_loops(lab, r)
        if len(loops) != 1 or len(loops[0]) < 8:
            continue
        loop = loops[0]
        n = len(loop)
        kk = min(k, max(1, n // 8))
        turn = np.array([_turn(net.V, loop, i, kk) for i in range(n)])
        gap = n // 8
        chosen = []
        for pool in ([i for i in range(n) if deg.get(loop[i], 0) >= 3], list(range(n))):
            for i in sorted(pool, key=lambda i: -turn[i]):
                if len(chosen) == 4:
                    break
                if all(min(abs(i - j), n - abs(i - j)) > gap for j in chosen):
                    chosen.append(i)
        q = 0
        while len(chosen) < 4:           # a round region: arclength quarters
            i = (q * n) // 4
            if all(min(abs(i - j), n - abs(i - j)) > gap // 2 for j in chosen):
                chosen.append(i)
            q += 1
        out[int(r)] = (loop, sorted(chosen))
    return out


def to_json(net, lab, path=None, V=None):
    """The network as {"lines": [{"points"}], "regions": [{"sides", "corners"}]}
    (module docstring). Segments run between nodes: junctions of the cut
    graph and every region's corners."""
    import json
    V = net.V if V is None else V
    deg = {}
    for a, b in net.cut:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    cs = corners(net, lab)
    nodes = {v for v, d in deg.items() if d >= 3}
    for loop, ch in cs.values():
        nodes |= {loop[i] for i in ch}
    seg_id, lines, regions = {}, [], []
    for r, (loop, ch) in cs.items():
        n = len(loop)
        start = ch[0]
        order = [(start + j) % n for j in range(n + 1)]
        sides, cur, side = [], [], []
        cut_at = set(ch)
        for j, i in enumerate(order):
            v = loop[i]
            cur.append(v)
            if j > 0 and (v in nodes or i in cut_at):
                key = (min(cur[0], cur[-1]), max(cur[0], cur[-1]), min(cur[1:-1] or [-1]))
                if key not in seg_id:
                    seg_id[key] = (len(lines), cur[0])
                    lines.append({"points": np.round(V[cur], 4).tolist()})
                li, first = seg_id[key]
                side.append([li, bool(first != cur[0])])
                cur = [v]
                if i in cut_at:
                    sides.append(side)
                    side = []
        if len(sides) == 4:
            regions.append({"sides": sides, "corners": np.round(V[[loop[i] for i in ch]], 4).tolist(),
                            "area": round(float(net.mesh.area_faces[lab == r].sum()), 2)})
    out = {"lines": lines, "regions": regions}
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    return out
