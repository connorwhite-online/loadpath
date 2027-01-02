"""Every sharp outside corner of the finished mesh broken by a small round (`mesh.edgeBreak`, mm), as deburring or tumbling leaves it.

The exact cuts come last and leave knife edges: round each screw hole, at a bore's mouth, where a seat's plane ends. No process leaves those
and a drawing says "break all edges". A cutter is swept along each such edge: its section spans `size` along the face on either
side and its back is a round whose curvature starts and ends at nothing, so it runs into both faces smoothly. One boolean takes all
of them off, so the mesh stays closed.

What is an edge: two faces that turn outward by more than TURN. Inside corners stay. Where the chain of edges is shorter than a few times `size` it
is the mesh's, not the part's, and stays. An edge that turns a corner is two edges. One that ends at a corner is cut right through it; one that grows blunt, or runs into a wall,
has its round fade out over FADE, so neither a step nor a nick in the wall is left. The drawn regions then lack their corners, and `verify` counts nothing missing that lies within
`size` of the surface. The STEP keeps its sharp edges: there the drawing note does this.

Checked 2027-01-02 against the volume a round of this section takes off a cylinder's two rims and a hole's (within 3%, test_edgebreak.py).
Assumed: walls are several times `size`; one under three times it loses both its edges' corners and is left to the wall check.
"""
from __future__ import annotations

import numpy as np

TURN = 35.0         # degrees
CORNER = 60.0       # degrees an edge turns in its own length: about where its radius is under the size
SECTION = 11        # points across the round
FADE = 8.0          # times the size: the length over which the round dies out where the edge does


def _chains(edges):
    """Paths of vertex ids through an edge graph, closed ones with the first id repeated, split where other than two edges meet."""
    nb = {}
    for a, b in edges:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    left = {tuple(sorted(e)) for e in edges}
    out = []

    def walk(a, b):
        path = [a, b]
        left.discard(tuple(sorted((a, b))))
        while len(nb[path[-1]]) == 2 and path[-1] != path[0]:
            c = next((q for q in nb[path[-1]] if tuple(sorted((path[-1], q))) in left), None)
            if c is None:
                break
            left.discard(tuple(sorted((path[-1], c))))
            path.append(c)
        return path
    for a in [v for v, q in nb.items() if len(q) != 2]:
        for b in nb[a]:
            if tuple(sorted((a, b))) in left:
                out.append(walk(a, b))
    while left:
        out.append(walk(*next(iter(left))))
    return out


def _corners(path, V, size):
    """The path cut where it turns by more than CORNER within `size` to either side: swept round such a corner, a section laps over the one
    before it, and the cut leaves two sheets on each other."""
    p, n = V[path], len(path)
    closed = path[0] == path[-1]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])

    def at(x):
        x = np.mod(x, s[-1]) if closed else np.clip(x, 0.0, s[-1])
        return np.stack([np.interp(x, s, p[:, i]) for i in range(3)], 1)

    a, b = _unit(p - at(s - size)), _unit(at(s + size) - p)
    turn = np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))
    if not closed:
        turn[[0, -1]] = 0.0
    cuts = []
    for i in np.argsort(-turn[:n - closed]):
        if turn[i] <= CORNER:
            break
        if all(min(abs(s[i] - s[j]), s[-1] - abs(s[i] - s[j]) if closed else np.inf) > size for j in cuts):
            cuts.append(int(i))
    if not cuts:
        return [path]
    cuts.sort()
    if closed:
        path = path[cuts[0]:-1] + path[:cuts[0] + 1]
        cuts = [c - cuts[0] for c in cuts] + [n - 1]
    else:
        cuts = [0, *cuts, n - 1]
    return [path[i:j + 1] for i, j in zip(cuts[:-1], cuts[1:])]


def _resample(p, closed, gap, *fields):
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(int(round(s[-1] / gap)), 8 if closed else 2)
    t = np.linspace(0.0, s[-1], n + 1)[:n if closed else n + 1]
    return [np.stack([np.interp(t, s, f[:, i]) for i in range(3)], 1) for f in (p, *fields)]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]


def _sweep(p, closed, na, nb, size, fades=(False, False)):
    """(vertices, faces) of the cutter along p, whose faces either side have the normals na and nb; it dies out at the ends that fade."""
    from scipy.ndimage import gaussian_filter1d

    mode = "wrap" if closed else "nearest"
    na, nb = (_unit(gaussian_filter1d(q, 1.5, axis=0, mode=mode)) for q in (na, nb))
    T = np.roll(p, -1, 0) - np.roll(p, 1, 0) if closed else np.gradient(p, axis=0)
    T = _unit(gaussian_filter1d(T, 1.5, axis=0, mode=mode))
    ta, tb = np.cross(na, T), np.cross(nb, T)
    ta = _unit(ta * -np.sign((ta * nb).sum(1))[:, None])
    tb = _unit(tb * -np.sign((tb * na).sum(1))[:, None])
    u = np.linspace(0.0, 1.0, SECTION)
    # a quintic whose first and last three points are in line: no curvature where it meets either face
    w = np.stack([(1 - u) ** 5, 5 * u * (1 - u) ** 4, 10 * u ** 2 * (1 - u) ** 3, 10 * u ** 3 * (1 - u) ** 2, 5 * u ** 4 * (1 - u), u ** 5])
    along_a, along_b = w[0] + 0.7 * w[1] + 0.35 * w[2], 0.35 * w[3] + 0.7 * w[4] + w[5]
    full, size = size, np.full((len(p), 1), float(size))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    for d, fade in zip((s, s[-1] - s), fades):
        if fade:
            t = np.clip(d / min(FADE * full, 0.5 * s[-1]), 0.0, 1.0)
            size *= np.maximum(t ** 3 * (10 - 15 * t + 6 * t * t), 0.02)[:, None]
    lift = 0.1 * size       # clear of the two faces, which the boolean must cross and not lie on
    ring = [p + size * (a * ta + b * tb) for a, b in zip(along_a, along_b)]
    ring = [p + size * ta + lift * (na + 0.3 * ta), *ring, p + size * tb + lift * (nb + 0.3 * tb), p + 1.5 * lift * (na + nb)]
    V = np.stack(ring, 1)
    if not closed:          # on past the corner it ends at
        V = np.concatenate([*([] if fades[0] else [V[:1] - full * T[0]]), V, *([] if fades[1] else [V[-1:] + full * T[-1]])])
    n, m = V.shape[:2]
    i, j = np.meshgrid(np.arange(n if closed else n - 1), np.arange(m), indexing="ij")
    at = lambda a, b: (a % n) * m + b % m       # noqa: E731
    F = [np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1)], -1).reshape(-1, 3),
         np.stack([at(i, j), at(i + 1, j + 1), at(i, j + 1)], -1).reshape(-1, 3)]
    V = V.reshape(-1, 3)
    if not closed:          # fans from a point within each end
        for e, flip in ((0, 1), (n - 1, -1)):
            fan = np.array([[len(V), at(e, q), at(e, q + 1)][::flip] for q in range(m)])
            V = np.vstack([V, V[e * m:(e + 1) * m].mean(0)])
            F.append(fan)
    return V, np.vstack(F)


def _goes_on(part, end, ahead, out, size):
    """Whether there is material just past an edge's end: the edge has grown blunt or met a wall, and is not at a corner of the part."""
    import manifold3d as m3d

    at = end + 0.5 * size * ahead / np.linalg.norm(ahead) - 0.15 * size * out
    ball = m3d.Manifold.sphere(0.05 * size, 8).translate([float(x) for x in at])
    return (part ^ ball).volume() > 0.5 * ball.volume()


def break_edges(mesh, size):
    """(the mesh with its sharp outside corners broken by `size` mm, {"size", "edges", "length", "removed"})."""
    import manifold3d as m3d
    import trimesh

    from .shapes import manifold_from_trimesh, trimesh_from_manifold

    part = manifold_from_trimesh(mesh)
    # the edges are read off a copy without the needles a boolean leaves along them, which break an edge into pieces
    mesh, given = trimesh_from_manifold(part.simplify(0.004 * size)), mesh
    N, area = mesh.face_normals, mesh.area_faces
    turn = np.degrees(mesh.face_adjacency_angles)
    # a needle's own normal says nothing
    big = area > 1e-4 * size * size
    pair = mesh.face_adjacency
    sharp = (turn > TURN) & mesh.face_adjacency_convex & big[pair].all(1)
    E = mesh.face_adjacency_edges[sharp]
    beside = {tuple(sorted(e)): f for e, f in zip(E.tolist(), pair[sharp].tolist())}
    cutters, length = [], 0.0
    for path in [q for c in _chains(E.tolist()) for q in _corners(c, np.asarray(mesh.vertices), size)]:
        closed = path[0] == path[-1]
        p = np.asarray(mesh.vertices)[path]
        run = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        if run < 4.0 * size:
            continue
        if not closed and run > 8.0 * size and np.linalg.norm(p[0] - p[-1]) < 0.5 * size and len({*path}) > 3:     # all but a needle's width
            p[-1], closed = p[0], True
        # the two faces' normals, each kept to its own side along the chain
        sides = []
        for a, b in zip(path[:-1], path[1:]):
            f, g = beside[tuple(sorted((a, b)))]
            if sides and N[f] @ sides[-1][0] + N[g] @ sides[-1][1] < N[g] @ sides[-1][0] + N[f] @ sides[-1][1]:
                f, g = g, f
            sides.append((N[f], N[g]))
        q = np.array(sides)
        at = [(np.vstack([q[:1, i], q[:, i]]) + np.vstack([q[:, i], q[-1:, i]])) / 2 for i in (0, 1)]
        if closed:
            for a, i in zip(at, (0, 1)):
                a[0] = a[-1] = (q[0, i] + q[-1, i]) / 2
        p, *at = _resample(p, closed, 0.5 * size, *at)
        fades = (False, False) if closed else [_goes_on(part, *e, size) for e in (
            (p[0], p[0] - p[1], at[0][0] + at[1][0]), (p[-1], p[-1] - p[-2], at[0][-1] + at[1][-1]))]
        if all(fades) and run < 2.0 * FADE * size:       # it would never reach its full size: a crease in the grown skin, no edge
            continue
        got = _sweep(p, closed, *at, size, fades)
        t = trimesh.Trimesh(*got, process=False)
        if t.volume < 0:
            t.invert()
        try:
            cutters.append(manifold_from_trimesh(t))
        except ValueError:
            continue
        length += run
    if not cutters:
        return given, {"size": size, "edges": 0, "length": 0.0, "removed": 0.0}
    out = (part - m3d.Manifold.batch_boolean(cutters, m3d.OpType.Add)).simplify(1e-6)
    return trimesh_from_manifold(out), {"size": size, "edges": len(cutters), "length": round(float(length), 1),
                                        "removed": round(float(part.volume() - out.volume()), 3)}


def turned_caps(V, F, tol=2e-3, rounds=12):
    """The faces with each triangle flatter than `tol` mm turned over its longest side into the one it lies against. A boolean leaves thousands along a
    cut, a few nanometres wide and facing anywhere, and a polished render or a slicer that goes by normals shows them as specks. No point
    of the surface moves more than `tol`."""
    F, m = np.array(F), len(V)

    def shape(t):
        """height over the longest side, which side that is, the shortest side"""
        p = V[t]
        e = p[:, [1, 2, 0]] - p
        side = np.linalg.norm(e, axis=2)
        return np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1) / np.maximum(side.max(1), 1e-12), side.argmax(1), side.min(1)

    for _ in range(rounds):
        high, at, short = shape(F)
        bad = np.flatnonzero((high < tol) & (short > np.maximum(1.5 * high, 1e-4)))
        he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        key = he[:, 0].astype(np.int64) * m + he[:, 1]
        order = np.argsort(key)

        def find(a, b):
            q = a.astype(np.int64) * m + b
            i = order[np.searchsorted(key, q, sorter=order).clip(max=len(key) - 1)]
            return i % len(F), key[i] == q
        a, b, c = (F[bad, (at[bad] + i) % 3] for i in range(3))
        twin, ok = find(b, a)
        d = F[twin].sum(1) - a - b
        one, two = np.stack([c, a, d], 1), np.stack([c, d, b], 1)
        ok &= np.minimum(shape(one)[0], shape(two)[0]) > 1.5 * np.minimum(high[bad], high[twin])
        ok &= ~find(c, d)[1] & ~find(d, c)[1]
        used, made = np.zeros(len(F), bool), set()
        for j in np.flatnonzero(ok)[np.argsort(high[bad][ok])]:
            f, g, e = bad[j], twin[j], (min(c[j], d[j]), max(c[j], d[j]))
            if not (used[f] or used[g] or e in made):
                used[[f, g]] = True
                made.add(e)
                F[f], F[g] = one[j], two[j]
        if not made:
            break
    return F
