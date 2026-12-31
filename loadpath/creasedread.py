"""Cut a clean mesh along its own sharp lines, for `primitivesolid` to give each region a trimmed face of its own.

A quad cage cannot follow the creases of a designed shell: on the Ploopy mouse's top shell (genus 3, 3.3 m of sharp edge)
the cage's edges caught 1.0 m of it in pieces with 340 loose ends, and 935 of the STEP's 1,109 broken joins ran into one
of those ends. The mesh's own edges are whole lines, so here they are the borders: every line sharper than the angle that
leaves the fewest loose ends, and where one fades out inside a surface, on along what is left of it to the next line.
A band that bends tighter than one spline net over its whole region could follow (a rounding) is cut out too, along the
shortest line that parts it from the calm ground, and that line evened out along the surface. Flat regions become planes;
the rest is meshed evenly, finer where it is narrow or tightly curved. A mesh whose walls run through each other is cut
down to the solid it encloses first. Checked against that mouse's three shells, among them the button cover, all long
rounded slots, and two domes that meet in a rim (docs/development-notes/TRUTH-EVALS.md).
"""
from __future__ import annotations

import numpy as np

from . import primitiveread as R
from .unfacet import bowed, surface, unfacet

FINEST, COARSEST = 0.15, 1.0      # mm: the facets' size range. Below it a printer resolves nothing; above, 1 mm of a 50 mm radius sags 2.5 um
ACROSS = 6                        # facets across a region: two spans of a cubic and room to bend
FLAT = 1e-3                       # mm: a region this flat is a plane
WHOLE = 0.25                      # of the part's size: sharp line per loose end. Designed shells and arms run 0.56 to 1.7, lumpy, marched and smooth meshes 0.004 to 0.08
NET = 0.025                       # of the part's size: mean width of what the lines enclose, by area. Designed parts 0.05 to 0.4; lines all over a noisy mesh, few of them ending, 0.003 to 0.014
LOW = np.radians(10)                # below it no edge is taken for a crease: facets 1 mm long on a 6 mm radius turn as much
GRADE = 0.3                       # how fast the facets may grow with distance, the usual limit for well-shaped triangles


class _Mesh:
    """Faces with their region and the normal of the CAD facet they were cut from, the sides they share, and the facet
    size wanted at each point."""

    def __init__(self, V, F, N, c=None, want=None, facet=None, shallow=()):
        self.V, self.F, self.N, self.c, self.want = V, F, N, c, want
        # A closed mesh has two sides per edge. One stable sort gives both
        # the incident faces in input order and the inverse edge numbering.
        a, b = F.ravel().astype(np.int64, copy=False), np.roll(F, -1, 1).ravel()
        key = np.minimum(a, b) * len(V) + np.maximum(a, b)
        by = np.argsort(key, kind="stable")
        u = key[by[::2]]
        if len(by) % 2 or np.any(u != key[by[1::2]]) or np.any(u[1:] == u[:-1]):
            raise ValueError("the mesh is not closed")
        self.u = np.stack([u // len(V), u % len(V)], 1)
        self.inv = np.empty_like(by)
        self.inv[by.reshape(-1, 2)] = np.arange(len(u))[:, None]
        self.f = (by // 3).reshape(-1, 2)
        self.angle = np.arccos(np.clip((N[self.f[:, 0]] * N[self.f[:, 1]]).sum(1), -1, 1))
        self.length = np.linalg.norm(V[self.u[:, 0]] - V[self.u[:, 1]], axis=1)
        self.inv = self.inv.reshape(-1, 3)
        self.facet = np.arange(len(F)) if facet is None else facet          # the CAD facet each was cut from
        k = np.sort(self.facet[self.f], 1).astype(np.int64)
        self.shallow, self.pair = shallow, k[:, 0] << 32 | k[:, 1]
        T = V[F]
        self.area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2

    def sharp(self, theta):
        """The edges sharper than theta, and those of the shallow creases found."""
        return (self.angle > theta) | np.isin(self.pair, self.shallow)

    def width(self):
        """Each region's mean width, and the length it shares with each neighbour as rows (a, b, length)."""
        k = self.c[self.f]
        x = k[:, 0] != k[:, 1]
        n = self.c.max() + 1
        round_ = np.bincount(k[x].ravel(), np.repeat(self.length[x], 2), n)
        return 2 * np.bincount(self.c, self.area, n) / np.maximum(round_, 1e-9), k[x], self.length[x]


def sharp_angle(m):
    """The angle between 10 and 60 degrees whose sharper edges have the fewest loose ends for their length: too low and
    the facets of fillets come in, too high and whole lines break up. The shell's own CAD edges read the same at 26."""
    best = None
    for deg in range(round(np.degrees(LOW)), 61, 2):
        on = m.angle > np.radians(deg)
        if not on.any():
            break
        score = ((np.bincount(m.u[on].ravel()) == 1).sum() + 1) / m.length[on].sum()
        if best is None or score < best[0]:
            best = score, deg
    return np.radians(best[1]) if best else np.pi


def _shallow(m, sharp):
    """The edges too shallow for `sharp` that are creases all the same, as each turns more than twice what the surface does
    at its two facets' other sides (a fillet's facets all turn alike), where they lead on from line to line."""
    beside = np.where(sharp, 0, m.angle)[m.inv[m.f]] * (m.inv[m.f] != np.arange(len(m.f))[:, None, None])
    lone = ~sharp & (m.angle > LOW) & (m.angle > 2 * beside.max((1, 2)))
    for _ in range(len(lone)):
        loose = np.bincount(m.u[sharp | lone].ravel(), minlength=len(m.V)) == 1
        drop = lone & loose[m.u].any(1)
        if not drop.any():
            break
        lone &= ~drop
    return np.unique(m.pair[lone])


def _regions(m, cut):
    _, c = R._parts(m.f, ~cut, len(m.F))
    m.c = c
    for _ in range(len(m.F)):                            # a region narrower than the finest facet goes to the neighbour it shares most with
        w, k, ln = m.width()
        bad = np.flatnonzero((w < FINEST / 2) & (np.bincount(k.ravel(), minlength=len(w)) > 0))
        if not len(bad):
            break
        b = bad[np.argmin(w[bad])]
        q = (k == b).any(1)
        m.c = np.where(m.c == b, np.bincount(k[q].sum(1) - b, ln[q]).argmax(), m.c)
        m.c = np.unique(m.c, return_inverse=True)[1]
    return m


def _bend(m, sharp, turn=np.pi / ACROSS):
    """The facet size a point's curvature allows, as a function of the point: the radius it bends with, read off the angles
    between the CAD's own facets, times the turn a facet may take, growing no faster than GRADE away from there. ACROSS of
    them go round half a circle, the most that a face goes round once a ring is halved."""
    from scipy.spatial import cKDTree

    tall = m.area[m.f].sum(1) / np.maximum(m.length, 1e-12)                  # the two facets' mean height
    on = ~sharp & (tall * m.angle / 8 > FLAT)                                # a turn that shows: rounding tilts the slimmest facets
    size = np.clip(turn * tall[on] / m.angle[on], FINEST, COARSEST)
    tight = size < COARSEST
    if not tight.any():
        return lambda X: np.full(len(X), COARSEST)
    X, size, ln = m.V[m.u[on][tight]], size[tight], m.length[on][tight]
    k = np.maximum(np.ceil(ln / COARSEST).astype(int), 1)
    i = np.repeat(np.arange(len(k)), k)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[i]
    X, step = X[i, 0] * (1 - t[:, None]) + X[i, 1] * t[:, None], np.floor(np.log2(size[i] / FINEST) * 2)
    trees = [(FINEST * 2 ** (b / 2), cKDTree(X[step == b])) for b in np.unique(step)]
    return lambda Q: np.minimum(COARSEST, np.min([h + GRADE * t.query(Q, distance_upper_bound=COARSEST / GRADE)[0] for h, t in trees], axis=0))


def _radius(m, sharp):
    """The radius each CAD facet bends with: its area over the turn at its sides, half of each its own. A fillet's facets
    read its radius and the ground beside it, turning at one side only, a far larger one."""
    tall = m.area[m.f].sum(1) / np.maximum(m.length, 1e-12)
    turn = np.where(~sharp & (tall * m.angle / 8 > FLAT), m.angle * m.length, 0)
    return 2 * m.area / np.maximum(turn[m.inv].sum(1), 1e-12)


def _split(m, limit, bend):
    """Edges longer than limit(mesh) halved, the longest of each face first, until none is."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        long = m.length > limit(m)
        if not long.any():
            return m
        rank = np.empty(len(m.u))                        # near-equal lengths in a mixed order: along a strip each would wait for the next
        rank[np.lexsort((rng.permutation(len(m.u)), np.floor(2 * np.log2(np.maximum(m.length, 1e-12)))))] = np.arange(1, len(m.u) + 1)
        le = np.where(long[m.inv], rank[m.inv], 0)
        j, rows = le.argmax(1), np.arange(len(m.F))
        side = m.inv[rows, j]
        do = (le.max(1) > 0) & (np.bincount(side[le.max(1) > 0], minlength=len(m.u))[side] == 2)       # both faces' longest
        es = np.unique(side[do])
        at = np.full(len(m.u), -1)
        at[es] = len(m.V) + np.arange(len(es))
        V = np.vstack([m.V, m.V[m.u[es]].mean(1)])
        p, q, r = np.take_along_axis(m.F[do], (j[do][:, None] + np.arange(3)) % 3, 1).T
        mid = at[side[do]]
        F = np.vstack([m.F[~do], np.c_[p, mid, r], np.c_[mid, q, r]])
        c = None if m.c is None else np.r_[m.c[~do], m.c[do], m.c[do]]
        m = _Mesh(V, F, np.vstack([m.N[~do], m.N[do], m.N[do]]), c, np.r_[m.want, bend(V[len(m.V):])],
                  np.r_[m.facet[~do], m.facet[do], m.facet[do]], m.shallow)
    raise ValueError("the mesh does not split evenly")


def _flat(m, J):
    """The plane faces J lie in to FLAT, or None: (a point, the way out)."""
    X, a = m.V[m.F[J]], np.maximum(m.area[J], 1e-12)
    o, d = R._fit_plane(np.arange(len(J)), X.mean(1), a)
    if np.abs((X - o) @ d).max() >= FLAT:
        return None
    return o, d if (m.N[J] * a[:, None]).sum(0) @ d > 0 else -d


def _whole(m):
    """Neighbours in one plane made one region: a cut has no business on flat ground."""
    for _ in range(m.c.max() + 1):
        order = np.argsort(m.c, kind="stable")
        flat = [_flat(m, J) for J in np.split(order, np.cumsum(np.bincount(m.c))[:-1])]
        k = np.unique(np.sort(m.c[m.f], 1), axis=0)
        to = np.arange(len(flat))
        for a, b in k[k[:, 0] != k[:, 1]]:
            if flat[a] and flat[b] and to[a] == a and to[b] == b and flat[a][1] @ flat[b][1] > 0 \
                    and _flat(m, np.flatnonzero((m.c == a) | (m.c == b))):
                to[b] = a
        if (to == np.arange(len(to))).all():
            return m
        m.c = np.unique(to[m.c], return_inverse=True)[1]
    return m


def _grounds(m, sharp, sigma):
    """A number for each CAD facet that lies in a flat of the part's own, 0 for the rest: facets in one plane, so wide for the
    turn at their edge that a surface bending on through them would bow out over three times as far as the facets it leads
    on to do, or all on the whole (sigma, RMS). No exporter leaves such a chord (`unfacet.bowed`'s rule for lines), so the
    flat ends there, however smoothly the next surface leads off it."""
    n, c = R._parts(m.f, (m.angle < FLAT) & ~sharp, len(m.F))
    k = c[m.f]
    x = k[:, 0] != k[:, 1]
    wide = 2 * np.bincount(c, m.area, n) / np.maximum(np.bincount(k[x].ravel(), np.repeat(m.length[x], 2), n), 1e-9)
    on = x & ~sharp
    a, b, turn, bow, next_ = *k[on].T, m.angle[on], np.zeros(n), np.zeros(n)
    np.maximum.at(bow, np.r_[a, b], np.r_[wide[a] * turn, wide[b] * turn] / 8)
    np.maximum.at(next_, np.r_[a, b], np.r_[bow[b], bow[a]])
    flat = (bow > 3 * np.minimum(next_, sigma)) & (bow > FLAT) & (wide > ACROSS * FINEST)
    flat &= np.isin(np.arange(n), k[x & sharp]) | (np.bincount(c) > 3)       # in the midst of a skin three may lie in a plane by chance
    for q in np.flatnonzero(flat):
        flat[q] = _flat(m, np.flatnonzero(c == q)) is not None
    return np.where(flat, np.arange(1, n + 1), 0)[c]


def _bands(m, cut, radius):
    """The cut edges and those round what bends (radius: of each CAD facet) too tightly for its region's net: SPANS over the
    region's length, two to each radius. A CAD facet reads its own radius loosely, so the line between the two is the
    shortest that still parts them: a tooth narrower than two of the facets a strip one radius wide
    gets costs more to go round than it holds."""
    from .primitivesolid import SPANS

    _regions(m, cut)
    n, C = m.c.max() + 1, m.V[m.F].mean(1)
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, m.c, C)
    np.maximum.at(hi, m.c, C)
    tight = radius[m.facet] < (2 * (hi - lo).max(1) / SPANS)[m.c]

    def crumbs(tight):                                   # of either, too small for four facets a side: they go with what is round them
        for keep in (False, True):
            k, part = R._parts(m.f, ~cut & (tight[m.f[:, 0]] == tight[m.f[:, 1]]), len(m.F))
            area = np.bincount(part, m.area, k)
            side = np.bincount(part, m.want[m.F].mean(1) * m.area, k) / np.maximum(area, 1e-30)
            tight = tight ^ ((tight == keep) & (area < 4 * side ** 2)[part])
        return tight

    was = crumbs(tight)
    tight = _divided(m, ~cut, np.where(was, -1, 1) * m.area * ACROSS / (2 * m.want[m.F].mean(1)))
    given = was & ~tight                                 # where a strip tapers, what it gives up may be all that holds two surfaces apart
    part = R._parts(m.f, ~cut & (was[m.f[:, 0]] == was[m.f[:, 1]]), len(m.F))[1]
    k, lost = R._parts(m.f, ~cut & given[m.f].all(1), len(m.F))
    e = m.f[~cut & (given[m.f[:, 0]] != given[m.f[:, 1]])]
    e = np.where(given[e[:, :1]], e, e[:, ::-1])
    e = e[~was[e[:, 1]]]
    sides = np.unique(np.stack([lost[e[:, 0]], part[e[:, 1]]], 1), axis=0)
    tight |= given & (np.bincount(sides[:, 0], minlength=k) > 1)[lost]
    tight = crumbs(tight)
    return cut | (tight[m.f[:, 0]] != tight[m.f[:, 1]])


def _lengths(m):
    """A curved strip longer than a net as fine as it is wide can span, cut across into lengths that one can."""
    from .primitivesolid import SPANS

    w, C, c = m.width()[0], m.V[m.F].mean(1), m.c.copy()
    for k in np.flatnonzero(np.bincount(m.c) > 1):
        J = np.flatnonzero(m.c == k)
        X = (C[J] - C[J].mean(0)) @ np.linalg.eigh(np.cov(C[J].T))[1][:, 2]
        n = int(np.ceil(np.ptp(X) / (SPANS * w[k])))
        if n > 1 and not _flat(m, J):
            c[J] = c.max() + 1 + np.minimum((X - X.min()) / np.ptp(X) * n, n - 1).astype(int)
    m.c = R._parts(m.f, c[m.f[:, 0]] == c[m.f[:, 1]], len(m.F))[1]
    return m


def _run_on(m, sharp, theta):
    """The sharp edges with every loose end run on to the nearest line: the shortest way, an edge as long as it is flat, so
    that a crease that fades is followed while there is anything left of it. Its own line counts where it goes round
    further than a half circle does its chord (across a rim's narrow side, say): nearer than that closes off nothing."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components, dijkstra

    cut, n = sharp.copy(), len(m.V)
    cost = m.length * np.maximum(1 - m.angle / theta, 0.05)
    name = {tuple(e): i for i, e in enumerate(m.u.tolist())}
    for _ in range(3 * n):
        ends = np.flatnonzero(np.bincount(m.u[cut].ravel(), minlength=n) == 1)
        ends = ends[~np.isin(ends, getattr(m, "stuck", []))]
        if not len(ends):
            break
        on = np.zeros(n, bool)
        on[m.u[cut].ravel()] = True
        _, line = connected_components(sp.coo_matrix((np.ones(cut.sum()), m.u[cut].T), shape=(n, n)), False)
        v = int(ends[0])
        d, back = dijkstra(sp.coo_matrix((cost[~cut], m.u[~cut].T), shape=(n, n)), False, indices=v, return_predecessors=True, limit=np.inf if len(ends) < 2 else 60.0)
        goal = np.flatnonzero(on & np.isfinite(d))
        goal = goal[goal != v]
        round_ = np.where(line == line[v], dijkstra(sp.coo_matrix((m.length[cut], m.u[cut].T), shape=(n, n)), False, indices=v), np.inf)
        for w in goal[np.argsort(d[goal])]:
            way, far = [], round_[w]
            while w != v:
                a = int(back[w])
                way.append(name[min(a, w), max(a, w)])
                w = a
            if far > np.pi / 2 * m.length[way].sum():
                cut[way] = True
                break
        else:
            m.stuck = [*getattr(m, "stuck", []), v]
    return cut


def _divided(m, on, lean):
    """The faces on the negative side of the division that costs least: |lean| for each face on the side it does not lean to, and
    the length of the edges (of those `on`) between the two sides."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    n, unit = len(m.F), 1e4                              # whole numbers: a tenth of a micron
    (i, j), w = m.f[on].T, np.maximum(unit * m.length[on], 1).astype(np.int32)
    s, t, x = np.flatnonzero(lean < 0), np.flatnonzero(lean > 0), np.rint(unit * np.abs(lean)).astype(np.int32)
    G = sp.coo_matrix((np.r_[w, w, x[s], x[t]], (np.r_[i, j, np.full(len(s), n), t], np.r_[j, i, s, np.full(len(t), n + 1)])), shape=(n + 2,) * 2).tocsr()
    out = np.zeros(n + 2, bool)
    out[breadth_first_order((G - maximum_flow(G, n, n + 1).flow > 0).astype(np.int8), n, return_predecessors=False)] = True
    return out[:n]


def _parted(m, cut, theta):
    """The cut lines, with the cheapest further line wherever one has the same region on both sides, as a single loop round
    a handle does: the least cut between its two banks, an edge as long as it is flat."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

    cut, flat = cut.copy(), np.maximum(1 - m.angle / theta, 0.05)
    given = np.zeros(len(cut), bool)
    for _ in range(len(cut)):
        c = R._parts(m.f, ~cut, len(m.F))[1][m.f]
        same = np.flatnonzero(cut & ~given & (c[:, 0] == c[:, 1]))
        if not len(same):
            break
        e = same[m.length[same].argmax()]
        inside = c[:, 0] == c[e, 0]
        _, line = connected_components(sp.coo_matrix((np.ones(len(same)), m.u[same].T), shape=(len(m.V),) * 2), False)
        mine = same[line[m.u[same, 0]] == line[m.u[e, 0]]]
        ends = np.bincount(m.u[mine].ravel(), minlength=len(m.V))
        near = (ends[m.F] >= 2).any(1) & ~(ends[m.F] == 1).any(1)            # the faces along the line, not round its ends
        near[m.f[e]] = True
        bank = R._parts(m.f, ~cut & near[m.f].all(1), len(m.F))[1]
        a, b = bank[m.f[e]]
        A, B = (near & (bank == a), near & (bank == b)) if a != b else np.arange(len(m.F)) == m.f[e][:, None]
        k, n = np.flatnonzero(inside & ~cut & (c[:, 1] == c[e, 0])), len(m.F)
        w = np.maximum((1e3 * m.length[k] * flat[k]).astype(np.int32), 1)
        s, t = np.flatnonzero(A), np.flatnonzero(B)
        i, j = m.f[k].T
        big = np.int32(1e8)
        G = sp.coo_matrix((np.r_[w, w, np.full(len(s) + len(t), big)],
                           (np.r_[i, j, np.full(len(s), n), t], np.r_[j, i, s, np.full(len(t), n + 1)])), shape=(n + 2, n + 2)).tocsr()
        flow = maximum_flow(G, n, n + 1)
        reach = np.zeros(n + 2, bool)
        reach[breadth_first_order((G - flow.flow > 0).astype(np.int8), n, return_predecessors=False)] = True
        new = k[reach[i] != reach[j]]
        cut[new] = True
        given[e] = True
    return cut


def untangled(mesh):
    """A closed clean mesh whose walls run through each other by more than an edge's tolerance, as its solid part alone: what
    its surface goes round the right way, cut out exactly. A wall that has passed through the next one leaves a pocket
    inside out between them, and no material. (mesh, whether it was)"""
    from .primitivesolid import GAP
    from .selfx import crossing_deeper

    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces).astype(np.int64)
    if not len(crossing_deeper(V, F, GAP)):
        return mesh, False
    import igl.copyleft.cgal as exact
    import manifold3d

    V, F = exact.mesh_boolean(V, F, np.zeros((0, 3)), np.zeros((0, 3), np.int64), "union")[:2]
    got = manifold3d.Manifold(manifold3d.Mesh64(np.asarray(V, float), np.asarray(F).astype(np.uint64))).simplify(FLAT / 10)      # the cuts leave needles
    if got.status() != manifold3d.Error.NoError or got.is_empty():
        return mesh, False
    got = got.to_mesh64()
    return _pointless(np.asarray(got.vert_properties)[:, :3], np.asarray(got.tri_verts).astype(np.int64), FLAT / 10), True


def _pointless(V, F, near):
    """The closed mesh with points joined by edges shorter than `near` made one, and the sheets that then only touch there
    parted: an opening no wider than that is where a cut pinched the surface, and not one of the part's."""
    import trimesh

    from .subdcrease import _unpinched

    e = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    _, c = R._parts(e, np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) < near, len(V))
    _, first, c = np.unique(c, return_index=True, return_inverse=True)
    F = c[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    return _unpinched(trimesh.Trimesh(V[first], F, process=False))


def read(mesh, progress=None):
    """What `primitivesolid.faces` takes, from a clean closed mesh: points, faces, a label a face (a plane's number, or
    below -1 for a surface to be fitted), planes, facet size a face, the mesh's own scatter and the way back onto it. None
    where its sharp edges do not run in whole lines: a smooth mesh, or a noisy one."""
    import igl

    from .subdcrease import _unpinched

    mesh = _unpinched(mesh)
    V0, F0 = np.asarray(mesh.vertices, float), np.asarray(mesh.faces).astype(np.int64)
    m = _Mesh(V0, F0, np.asarray(mesh.face_normals, float))
    theta = sharp_angle(m)
    sharp = m.angle > theta
    ends = (np.bincount(m.u[sharp].ravel(), minlength=1) == 1).sum()
    whole = np.linalg.norm(np.ptp(V0, 0))
    if m.length[sharp].sum() < WHOLE * max(ends, 1) * whole:
        return None                                      # no clean mesh's lines
    m.c = R._parts(m.f, ~sharp, len(m.F))[1]
    if np.average(m.width()[0][m.c], weights=m.area) < NET * whole:
        return None
    m.shallow = _shallow(m, sharp)
    sharp = m.sharp(theta)
    cad, line = m, sharp
    small = ~sharp & (m.area[m.f].min(1) > 1e-4)                             # facets of a smooth surface sag an eighth of length times turn
    sigma = max(float(np.sqrt(np.average((m.length[small] * m.angle[small] / 8) ** 2, weights=m.length[small]))), 1e-3)
    bend, radius = _bend(m, sharp, 1.0), _radius(m, sharp)
    fine = _bend(m, sharp)
    m.want = bend(m.V)
    size = lambda m: np.clip(2 * m.width()[0] / ACROSS, FINEST, COARSEST)    # noqa: E731

    def limit(m):
        k, sh = m.c[m.f], m.sharp(theta)
        width = size(m)[k].min(1)
        local = np.minimum(width, m.want[m.u].min(1))
        return np.where((k[:, 0] != k[:, 1]) | sh, 1.5 * local, 2 * width)

    m = _split(_regions(m, sharp), limit, bend)
    sharp = m.sharp(theta)
    ground = _grounds(cad, line, sigma)[m.facet][m.f]
    cut = _parted(m, _run_on(m, sharp, theta) | (ground[:, 0] != ground[:, 1]), theta)
    m = _whole(_regions(m, _bands(m, cut, radius)))
    m.want = fine(m.V)
    m = _split(_lengths(_split(m, limit, fine)), limit, fine)
    h = size(m)
    if progress:
        progress(f"creases: {len(h)} regions cut at {np.degrees(theta):.0f} deg, {int(cut.sum() - sharp.sum())} edges run on")

    # All smoothing passes project onto the same immutable CAD facets.
    tree = igl.AABB()
    tree.init(V0, F0)

    def skin(X):
        return tree.squared_distance(V0, F0, np.asarray(X, float))[2]

    got = _meshed(m, h, theta, fine, skin)
    V, held = got["points"], got["held"]
    V[held] = bowed(cad, line, theta, sigma, V[held])
    got["points"], most = unfacet(cad, line, V, got["faces"], held, got["labels"] >= 0)
    return dict(got, reach=(V, most), tangent={}, sigma=sigma, turn=theta, skin=surface(got["points"], got["faces"], theta))


def _meshed(m, h, theta, bend, skin):
    """Each region meshed on its own between borders that stay as they are."""
    import gpytoolbox
    import igl
    from scipy.spatial import cKDTree

    P, FF, LL, HH, VV, top = [], [], [], [], [m.V], len(m.V)
    held = np.unique(m.u[m.sharp(theta)])
    inside = m.sharp(theta)
    inside &= m.c[m.f[:, 0]] == m.c[m.f[:, 1]]
    for k in range(len(h)):
        J = np.flatnonzero(m.c == k)
        vi, g = np.unique(m.F[J], return_inverse=True)
        g, X = g.reshape(-1, 3), m.V[vi]
        plane = _flat(m, J)
        if plane:
            P.append(R.Surface("plane", *plane, 0.0, float(m.area[J].sum()), 0.0))
            FF.append(vi[g])
            LL.append(np.full(len(g), len(P) - 1))
            HH.append(np.full(len(g), h[k]))
            continue
        crease = np.searchsorted(vi, m.u[inside & (m.c[m.f[:, 0]] == k)])
        U, G = gpytoolbox.remesh_botsch(X.copy(), g.astype(np.int32), i=6, h=float(h[k]), feature_edges=crease if len(crease) else None)
        old, new = (igl.boundary_facets(q.astype(np.int64))[0] for q in (g, G))
        rim = np.unique(old)
        far, at = cKDTree(U).query(X[rim])
        if far.max() > 1e-9 or len(np.unique(at)) != len(at) or not _same(at[np.searchsorted(rim, old)], new):
            U, G, at, rim = X, g, np.arange(len(X)), np.arange(len(X))       # the border moved: this one stays as it was cut
        to = np.full(len(U), -1)
        to[at] = vi[rim]
        to[to < 0] = top + np.arange((to < 0).sum())
        VV.append(U[to >= top])
        top += len(VV[-1])
        FF.append(to[G])
        LL.append(np.full(len(G), -2 - k))
        HH.append(np.full(len(G), h[k]))
    F, L, H = np.vstack(FF), np.concatenate(LL), np.concatenate(HH)
    used, F = np.unique(F, return_inverse=True)
    V, F = np.vstack(VV)[used], F.reshape(-1, 3).astype(np.int64)

    # where it bends tighter than the region's facets carry, they are halved and put back on the mesh
    kind, c = np.unique(L, return_inverse=True)
    T, h = V[F], np.array([H[c == k][0] for k in range(len(kind))])
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])

    def limit(m):
        k = m.c[m.f]
        free = (k[:, 0] == k[:, 1]) & (kind[k[:, 0]] < 0)
        held = np.where(free, 0, m.length)[m.inv].max(1)                     # a face is no finer than a border it lies on
        return np.where(free, np.maximum(1.5 * np.minimum(h[k[:, 0]], m.want[m.u].min(1)), held[m.f].max(1)), np.inf)

    m = _split(_Mesh(V, F, N / np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None], c, bend(V)), limit, bend)
    V = m.V
    V[len(used):] = skin(V[len(used):])
    held = np.isin(np.arange(len(V)), np.searchsorted(used, held))
    m = _even(_Mesh(V, m.F, m.N, m.c, m.want), held, kind, skin)
    V = m.V
    given = np.zeros(len(m.F), bool)
    while True:                                          # a tip is given face by face, and what is left may be a tooth; none is given back
        c = np.where(given, m.c, _blunt(m))
        if (c == m.c).all():
            break
        given, m.c = given | (c != m.c), c
    return dict(points=V, faces=m.F, labels=kind[_swept(m, m.c, kind)], surfaces=P, h=np.minimum(h[m.c], m.want[m.F].mean(1)),
                held=held)


def _even(m, held, kind, skin):
    """The mesh with the borders that cross smooth ground slid along it until they wave no shorter than twice a strip is wide:
    they were cut facet by facet, and nothing there says where between two facets. Points of sharp lines (held) and of
    flats, and where three regions meet, stay. Taubin's low-pass (1995), which does not shrink a loop."""
    import scipy.sparse as sp

    n, x = len(m.V), m.c[m.f[:, 0]] != m.c[m.f[:, 1]]
    line = np.bincount(m.u[x].ravel(), minlength=n)
    fixed = held.copy()
    fixed[m.F[kind[m.c] >= 0]] = True
    slid = (line == 2) & ~fixed
    near = slid.copy()
    for _ in range(ACROSS // 2):                         # what lies beside goes along
        near[m.u[near[m.u].any(1)]] = True
    free = slid | (near & (line == 0) & ~fixed)
    if not slid.any():
        return m
    i, j = np.r_[m.u, m.u[:, ::-1]].T
    on = np.where(slid[i], np.r_[x, x], free[i])         # a border's point follows its line, any other what is round it
    A = sp.csr_matrix((np.ones(on.sum()), (i[on], j[on])), shape=(n, n))
    at, k = np.flatnonzero(free), np.asarray(A.sum(1)).ravel()
    A = sp.diags(1 / k[at]) @ A[at]
    stop = 1 - np.cos(np.pi / ACROSS)                    # a wave of twice ACROSS edges
    V = m.V.copy()
    for q in range(4 * ACROSS ** 2):                     # what passes along a line of n edges in n^2 steps, for that wave
        w = 0.5 if q % 2 == 0 else -1 / (1 / 0.5 - stop)
        V[at] += w * (A @ V - V[at])
        if q % ACROSS == ACROSS - 1:
            V[at] = skin(V[at])
    V[at] = skin(V[at])
    for _ in range(n):                                   # none is turned over for it
        T, O = V[m.F], m.V[m.F]
        a, b = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in (T, O))
        bad = (a * b).sum(1) < 0.25 * (b * b).sum(1)
        back = np.unique(m.F[bad])
        back = back[(V[back] != m.V[back]).any(1)]
        if not len(back):
            break
        V[back] = m.V[back]
    return _Mesh(V, m.F, m.N, m.c, m.want)


def _same(a, b):
    """Whether two lists of edges are the same edges."""
    a, b = (np.unique(np.sort(e, 1), axis=0) for e in (a, b))
    return a.shape == b.shape and (a == b).all()


def _blunt(m):
    """The regions with the points of their wedges and their waists given to the side they bend to least, where the lines on
    their two sides are nearer than they may miss and be drawn off by: no face can be trimmed between two lines that close."""
    from scipy.spatial import cKDTree

    from .primitivesolid import DRAWN, GAP

    c, out, C, wide = m.c, m.c.copy(), m.V[m.F].mean(1), 2 * (GAP + DRAWN)
    on = np.flatnonzero(c[m.f[:, 0]] != c[m.f[:, 1]])
    k = np.ceil(m.length[on] / (wide / 4)).astype(int)
    i = np.repeat(np.arange(len(on)), k)
    t = ((np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k) + 0.5) / k[i])[:, None]
    X, e = m.V[m.u[on[i], 0]] * (1 - t) + m.V[m.u[on[i], 1]] * t, on[i]
    if not len(X):
        return out
    tree = cKDTree(X)
    for j in np.flatnonzero((tree.query(C)[0] < wide / 2) & (np.bincount(c)[c] > 1)):
        q = np.unique(e[tree.query_ball_point(C[j], wide)])                  # the lines near it, and where each comes nearest
        q = q[(c[m.f[q]] == c[j]).any(1)]
        f = m.f[q]
        f = np.where(c[f[:, 0]] == c[j], f[:, 1], f[:, 0])                   # the face across the line there
        way = m.V[m.u[q, 1]] - m.V[m.u[q, 0]]
        d = m.V[m.u[q, 0]] - C[j]
        d = d + np.clip(-(d * way).sum(1) / (way * way).sum(1), 0, 1)[:, None] * way
        r = np.linalg.norm(d, axis=1)
        square = np.abs((d * way).sum(1)) < 0.5 * r * np.linalg.norm(way, axis=1)               # straight across to it, not along it
        across = square[:, None] & square & (r[:, None] + r < wide) & (d @ d.T < -0.5 * r[:, None] * r)     # and one either side
        if across.any():
            f = f[across.any(1)]
            out[j] = c[f[(m.N[f] @ m.N[j]).argmax()]]
    # thin for less than a facet's length, the tip of a blunt corner, it is left to the corner to cover
    go = out != c
    n, part = R._parts(m.f, go[m.f].all(1) & (c[m.f[:, 0]] == c[m.f[:, 1]]), len(c))
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for q in range(3):
        np.minimum.at(lo, part, m.V[m.F[:, q]])
        np.maximum.at(hi, part, m.V[m.F[:, q]])
    return np.where(go & (np.linalg.norm(hi - lo, axis=1) > 2 * FINEST)[part], out, c)


def _swept(m, c, kind):
    """The regions c with their crumbs, pieces with no room for four of the finest facets, given to the surface they bend to
    least of those beside them, a flat only where there is no other, and never so that it closes round an opening."""
    from .primitivesolid import _handles

    c, moved = c.copy(), True
    while moved:                                         # one at a time, as what lies beside the others changes with it
        n, part = R._parts(m.f, c[m.f[:, 0]] == c[m.f[:, 1]], len(c))
        area, moved = np.bincount(part, m.area, n), False
        k = part[m.f]
        x = k[:, 0] != k[:, 1]
        k, f, w = np.r_[k[x], k[x][:, ::-1]], np.r_[m.f[x], m.f[x][:, ::-1]], np.tile(m.length[x], 2)
        turn = w * (m.N[f[:, 0]] * m.N[f[:, 1]]).sum(1)
        for q in np.flatnonzero(area < 4 * FINEST ** 2)[np.argsort(area[area < 4 * FINEST ** 2])]:
            i = np.flatnonzero((k[:, 0] == q) & (area[k[:, 1]] > area[q]))
            curved = kind[c[f[i, 1]]] < 0
            i = i[curved] if curved.any() else i
            J = part == q
            to, at = np.unique(k[i, 1], return_inverse=True)
            for b in to[np.argsort(-np.bincount(at, turn[i], len(to)) / np.maximum(np.bincount(at, w[i], len(to)), 1e-30))] if len(to) else ():
                if not _handles(m.F[J | (part == b)]):
                    c[J], moved = c[np.flatnonzero(part == b)[0]], True
                    break
            if moved:
                break
    return c
