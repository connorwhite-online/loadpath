"""Every sharp outside corner of the finished mesh broken by a small round (`mesh.edgeBreak`, mm), as deburring or tumbling leaves it.

The exact cuts come last and leave knife edges: round each screw hole, at a bore's mouth, where a seat's plane ends. No process leaves those
and a drawing says "break all edges". A cutter is swept along each such edge: its section spans `size` along the face on either
side and its back is a round whose curvature starts and ends at nothing, so it runs into both faces smoothly. One boolean takes all
of them off, so the mesh stays closed.

What is an edge: two faces that turn outward by more than TURN. Inside corners stay. Where the chain of edges is shorter than a few times `size` it
is the mesh's, not the part's, and stays. An edge that turns a corner is two edges. One that ends at a corner is cut right through it; one that grows blunt, or runs into a wall,
has its round fade out over FADE, so neither a step nor a nick in the wall is left. The drawn regions then lack their corners, and `verify` counts nothing missing that lies within
`size` of the surface. The STEP keeps its sharp edges: there the drawing note does this.

Checked 2027-01-02 against the volume a round of this section takes off a cylinder's two rims and a hole's (within 3%, test_edgebreak.py). Where only
grown edges are broken (`asked`), five eval parts keep their strength within 0.7% and their mass within 0.06%.
Assumed: walls are several times `size`; one under three times it loses both its edges' corners and is left to the wall check.
"""
from __future__ import annotations

import numpy as np

TURN = 35.0         # degrees
CORNER = 60.0       # degrees an edge turns in its own length: about where its radius is under the size
DRAWN = 0.03        # mm from a drawn shape a face may lie and be its: a bore's facets sag by this
SECTION = 11        # points across the round
FADE = 8.0          # times the size: the length over which the round dies out where the edge does
RISE = 4.0          # run to one of rise of the cutter past the round's end
FADED = 0.35        # of the size, by the edge's end


def asked(study):
    """(mm, whether only the edges the optimizer made) the study's part has broken. `mesh.edgeBreak` speaks for every edge, 0 for none. Without it
    a printed part has the edges broken where a grown face runs out into a cut or drawn one: nobody asked for those to be sharp,
    while a drawn edge stays as drawn. Assumed: half the process's thinnest feature, a round on
    either side of the thinnest wall it can make. Not for a part drawn from a mould, cut or extruded: a round at the parting line is an undercut,
    and along an extrusion's ends the profile changes."""
    said = ((getattr(study, "raw", None) or {}).get("mesh") or {}).get("edgeBreak")
    if said is not None:
        return float(said), False
    if getattr(study, "access", None) is not None or getattr(study, "extrusion", None) is not None:
        return 0.0, True
    return 0.5 * float(getattr(getattr(study, "process", None), "min_feature", None) or 0.0), True


def grown_side(study):
    """break_edges' `grown` for a study's part."""
    from .reconstruct import _bearing_shapes

    drawn = [r.shape for r in [*study.preserve, *study.keep_out]] + list(study.design_space)
    borne = _bearing_shapes(study)

    def side(P):
        def on(shapes):
            return np.min([np.abs(np.broadcast_to(s.sdf(P), len(P))) for s in shapes], axis=0) < DRAWN if shapes else np.zeros(len(P), bool)
        return np.where(on(borne), -1, np.where(on(drawn), 0, 1))
    return side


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


def _sides(path, beside, N):
    """(edges, 2, 3) the normals of the faces either side of each edge, each kept to its own side along the path."""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        f, g = beside[tuple(sorted((a, b)))]
        if out and N[f] @ out[-1][0] + N[g] @ out[-1][1] < N[g] @ out[-1][0] + N[f] @ out[-1][1]:
            f, g = g, f
        out.append((N[f], N[g]))
    return np.array(out)


def _corners(path, V, size, sides=None):
    """The path cut where it turns by more than CORNER within `size` to either side: swept round such a corner, a section laps over the one
    before it, and the cut leaves two sheets on each other. Cut too where a face beside it (`sides`) gives way to another at an edge."""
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
    if sides is not None and len(sides) > 1:
        was = np.roll(sides, 1, axis=0)
        if closed and (sides[0] * was[0]).sum() < (sides[0] * was[0][::-1]).sum():
            was[0] = was[0][::-1]
        met = (sides * was).sum(2).min(1) < np.cos(np.radians(TURN))
        met[0] &= closed
        turn[:-1][met] = 180.0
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


def _runs(path, V, size, yes):
    """The stretches of the path whose edges are `yes` (a bool per edge), read over two sizes either way: a needle's face says nothing for sure."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(V[path], axis=0), axis=1))])
    w = np.concatenate([[0.0], np.cumsum(np.diff(s) * yes)])
    mid, n = (s[1:] + s[:-1]) / 2, len(yes)
    lo, hi = np.maximum(mid - 2 * size, 0.0), np.minimum(mid + 2 * size, s[-1])
    on = np.interp(hi, s, w) - np.interp(lo, s, w) > 0.5 * (hi - lo)
    if on.all() or not on.any():
        return [path] if on.all() else []
    if path[0] == path[-1]:             # a ring starts where it is not
        k = int(np.flatnonzero(~on)[0])
        path, on = path[k:-1] + path[:k + 1], np.roll(on, -k)
    step = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    return [path[a:b + 1] for a, b in zip(step[::2], step[1::2])]


def _resample(p, closed, gap, *fields):
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(int(round(s[-1] / gap)), 8 if closed else 2)
    t = np.linspace(0.0, s[-1], n + 1)[:n if closed else n + 1]
    return [np.stack([np.interp(t, s, f[:, i]) for i in range(3)], 1) for f in (p, *fields)]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def _sweep(p, closed, na, nb, size, fades=(False, False), surface=None):
    """(vertices, faces) of the cutter along p, whose faces either side have the normals na and nb; it dies out at the ends that fade.
    `surface(points)` gives the nearest point of the part and its normal: a face that curves within the round's own width is met where it is, not where
    its tangent at the edge goes, or the cut ends short of it and leaves flakes."""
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
    full, size = size, np.full((len(p), 1), float(size))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    off = np.zeros((len(p), 1))
    for d, fade in zip((s, s[-1] - s), fades):
        if fade:
            # narrower, then lifted off the edge altogether: shrunk to nothing it would graze both faces, and their facets tear it into flakes
            t = np.clip(d / min(FADE * full, 0.5 * s[-1]), 0.0, 1.0)
            size *= (FADED + (1 - FADED) * _ease(t))[:, None]
            off = np.maximum(off, 1.0 - _ease(2.0 * t)[:, None])
    lift = 0.1 * size       # clear of the two faces, which the boolean must cross and not lie on

    def meets(n, t):
        """where the round ends on a face, the face's normal there, the way back to the edge along it"""
        q = p + size * t
        if surface is None:
            return q, n, -t
        got, m = surface(q)
        there = (np.linalg.norm(got - q, axis=1) < 0.5 * size[:, 0]) & ((m * n).sum(1) > 0.5)
        q = q + gaussian_filter1d(np.where(there[:, None], got - q, 0.0), 0.5, axis=0, mode=mode)
        m = _unit(gaussian_filter1d(np.where(there[:, None], m, n), 1.5, axis=0, mode=mode))
        back = p - q
        return q, m, _unit(back - (back * m).sum(1)[:, None] * m)

    (qa, ma, ba), (qb, mb, bb) = meets(na, ta), meets(nb, tb)
    hull = [qa, qa + 0.3 * size * ba, qa + 0.65 * size * ba, qb + 0.65 * size * bb, qb + 0.3 * size * bb, qb]
    ring = [sum(c * h for c, h in zip(col, hull)) for col in w.T]
    middle = ring[SECTION // 2] - p
    # it leaves each face at a slight rise: upright, a face a micron off where it was read would stand as a lip
    ring = [qa + lift * (ma - RISE * ba), *ring, qb + lift * (mb - RISE * bb), p + 1.5 * lift * (na + nb)]
    V = np.stack(ring, 1) - (1.3 * off * middle)[:, None]
    if not closed:          # on past the corner it ends at
        V = np.concatenate([*([] if fades[0] else [V[:1] - full * T[0]]), V, *([] if fades[1] else [V[-1:] + full * T[-1]])])
    n, m = V.shape[:2]
    i, j = np.meshgrid(np.arange(n if closed else n - 1), np.arange(m), indexing="ij")
    at = lambda a, b: (a % n) * m + b % m       # noqa: E731
    F = [np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1)], -1).reshape(-1, 3),
         np.stack([at(i, j), at(i + 1, j + 1), at(i, j + 1)], -1).reshape(-1, 3)]
    V = V.reshape(-1, 3)
    if not closed:          # each end a fan from the point outside the corner, which sees the whole crescent
        for e, flip in ((0, 1), (n - 1, -1)):
            F.append(np.array([[at(e, m - 1), at(e, q), at(e, q + 1)][::flip] for q in range(m - 2)]))
    return V, np.vstack(F)


def _goes_on(part, end, ahead, out, size):
    """Whether there is material just past an edge's end: the edge has grown blunt or met a wall, and is not at a corner of the part."""
    import manifold3d as m3d

    at = end + 0.5 * size * ahead / np.linalg.norm(ahead) - 0.15 * size * out
    ball = m3d.Manifold.sphere(0.05 * size, 8).translate([float(x) for x in at])
    return (part ^ ball).volume() > 0.5 * ball.volume()


def break_edges(mesh, size, grown=None):
    """(the mesh with its sharp outside corners broken by `size` mm, {"size", "edges", "length", "removed"}).
    `grown(points)`: 1 where no drawing put the surface there, 0 where one did, -1 where something bears on it. With it only the edges that have
    a grown face on a side, and none that is borne on, are broken."""
    import manifold3d as m3d
    import trimesh

    from .brep import _closest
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
    V = np.asarray(mesh.vertices)
    paths = [q for c in _chains(E.tolist()) for q in _corners(c, V, size, _sides(c, beside, N))]
    if grown is not None and len(E):
        mid, t = V[E].mean(1), _unit(V[E[:, 1]] - V[E[:, 0]])
        new = []
        for f in pair[sharp].T:         # a point of each face beside the edge
            d = mesh.triangles_center[f] - mid
            d -= (d * t).sum(1)[:, None] * t
            new.append(grown(mid + d * np.minimum(2.0, 0.5 * size / np.maximum(np.linalg.norm(d, axis=1), 1e-12))[:, None]))
        new = (np.max(new, 0) > 0) & (np.min(new, 0) >= 0)
        new = {tuple(sorted(e)): bool(v) for e, v in zip(E.tolist(), new)}
        paths = [r for q in paths for r in _runs(q, V, size, np.array([new[tuple(sorted(e))] for e in zip(q[:-1], q[1:])]))]
    cutters, length = [], 0.0
    ends = np.array([V[q[i]] for q in paths for i in (0, -1)])

    def surface(q):
        return _closest(mesh, q)

    for path in paths:
        closed = path[0] == path[-1]
        p = V[path]
        run = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        if run < 4.0 * size:
            continue
        if not closed and run > 8.0 * size and np.linalg.norm(p[0] - p[-1]) < 0.5 * size and len({*path}) > 3:     # all but a needle's width
            p[-1], closed = p[0], True
        q = _sides(path, beside, N)
        at = [(np.vstack([q[:1, i], q[:, i]]) + np.vstack([q[:, i], q[-1:, i]])) / 2 for i in (0, 1)]
        if closed:
            for a, i in zip(at, (0, 1)):
                a[0] = a[-1] = (q[0, i] + q[-1, i]) / 2
        p, *at = _resample(p, closed, 0.5 * size, *at)
        # past a corner whose other edges stay sharp, a cut that ran on would leave a nick in them
        fades = (False, False) if closed else [(np.linalg.norm(ends - e[0], axis=1) < size).sum() < 2 or _goes_on(part, *e, size) for e in (
            (p[0], p[0] - p[1], at[0][0] + at[1][0]), (p[-1], p[-1] - p[-2], at[0][-1] + at[1][-1]))]
        if all(fades) and run < 2.0 * FADE * size:       # it would never reach its full size: a crease in the grown skin, no edge
            continue
        got = _sweep(p, closed, *at, size, fades, surface)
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
