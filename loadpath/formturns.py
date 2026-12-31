"""
Turns a part may take that the form itself gives.

placement.py tries quarter turns. A form that is not square to its axes (a wedge, a stand, a handle at an angle) has
room for a cell or a board that lies along it and at no quarter turn. `turns` reads those directions off the solids:

- the form's own flat faces, widest first (`flats`), and the edges where the planes of two of them meet: a face and
  such an edge in it are a frame a part can lie square to;
- the principal directions of the cavity, where they are distinct: a form with no flat faces still has a long way and
  a thin way;
- the part's own flat faces, read the same way, so a part drawn askew in its own file, or one with a bevelled side,
  is laid by those too.

Every way of putting a frame of the part on a frame of the form is a turn. One that comes within a grid cell of a turn
already tried, or that only turns a part onto itself, is left out: the search could not tell them apart. No angle is
guessed, and a form square to its axes gives none.

What counts as a face to lie on: a flat no smaller than the smallest side of the part, since on a smaller one no side
of the part can rest. That also passes over the facets of a round wall, as long as they are narrower than the part.

`fit` finishes a part that nearly goes in: the move and small turn together that raise its least room most, on exact
distances (placement._ease with the three turns added), kept only when the exact room of every point says so.

Checked in tests/test_formturns.py on a wedge, whose slope is known, and on a box, which gives no turn.
"""
from __future__ import annotations

import numpy as np

__all__ = ["flats", "frames", "turns", "about", "walls", "rest", "fit"]

# orientations one part is tried in here, at most: three frames' worth, so a many-sided form costs a few times the
# quarter turns and not hundreds. The widest faces come first
MOST = 72


def flats(mesh, off: float) -> list:
    """[(area, unit normal)] of the mesh's flat faces, widest first, one per direction (a face and the one opposite
    share theirs: the wider area). off: mm a face may be out of its plane."""
    import trimesh
    n, a = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    adj, ang = np.asarray(mesh.face_adjacency), np.asarray(mesh.face_adjacency_angles)
    reach = max(float(np.linalg.norm(np.ptp(np.asarray(mesh.bounds), axis=0))), 1e-9)
    lab = trimesh.graph.connected_component_labels(adj[ang < off / reach], node_count=len(n))
    k = int(lab.max()) + 1
    N = np.column_stack([np.bincount(lab, a * n[:, i], k) for i in range(3)])
    area = np.linalg.norm(N, axis=1)
    out = []
    tri = np.asarray(mesh.triangles)
    for i in np.argsort(-area)[:4 * MOST]:
        if area[i] <= 1e-9:
            break
        d = N[i] / area[i]
        if np.ptp(tri[lab == i].reshape(-1, 3) @ d) > 2.0 * off:
            continue                        # gently round, not flat
        if all(abs(d @ e) < np.cos(off / reach) for _, e in out):
            out.append((float(area[i]), d))
    return out


def frames(dirs: list) -> list:
    """Right-handed frames (columns) from flat faces: x a face's normal, y the edge where it meets another, the widest
    pair first. One frame per set of three axes."""
    out = []
    for i, (a, u) in enumerate(dirs):
        for j, (b, v) in enumerate(dirs):
            y = np.cross(u, v)
            s = np.linalg.norm(y)
            if i != j and s > 1e-3:
                out.append((a + b, a, np.column_stack([u, y / s, np.cross(u, y / s)])))
    out.sort(key=lambda f: (-round(f[0], 6), -round(f[1], 6)))
    if len(dirs) == 1:                       # one way only (a coin cell's ends): the other two are free, so the nearest
        out.append((0, 0, _onto(np.eye(3)[int(np.argmax(np.abs(dirs[0][1])))], dirs[0][1])))
    keep = []
    for F in [f[2] for f in out]:
        if all(_apart(F, K) > 1e-3 for K in keep):
            keep.append(F)
        if len(keep) >= MOST:
            break
    return keep


def _onto(a, b):
    """The least turn that brings direction a onto b (or onto -b, where that is nearer)."""
    b = b if a @ b >= 0 else -b
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _apart(F, K) -> float:
    """rad between two frames, whichever way round their axes are taken."""
    from .placement import _R24
    tr = max(float(np.sum(F * (K @ S))) for S in _R24)
    return float(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def _cavity_frame(p, h):
    """The principal axes of the cavity's cells as a frame. Two extents the same to within a cell leave the axes in
    that plane free (the nearest are taken), and three the same give None: those are not the form's own directions."""
    if len(p) < 4:
        return None
    w, U = np.linalg.eigh(np.cov(np.asarray(p, float).T))
    thin, long = np.diff(np.sqrt(np.maximum(w, 0.0))) * np.sqrt(12.0) >= h      # a box's extent is sqrt(12) deviations
    if thin and long:
        U = U[:, ::-1]
        return U if np.linalg.det(U) > 0 else -U
    if thin or long:
        d = U[:, 0] if thin else U[:, 2]
        return _onto(np.eye(3)[int(np.argmax(np.abs(d)))], d)
    return None


def rest(verts) -> float:
    """The area of the smallest side of the box round the part."""
    s = np.sort(np.ptp(verts, axis=0))
    return float(s[0] * s[1])


def _onto_itself(verts, h):
    """The quarter turns about its own axes that leave the part where it was, to half a cell."""
    from scipy.spatial import cKDTree

    from .placement import _R24
    v = verts[::max(len(verts) // 2000, 1)]
    tree = cKDTree(verts)
    return [S for S in _R24 if float(tree.query(v @ S.T)[0].max()) < 0.5 * h]


def _new(R, tried, own, reach, h) -> bool:
    """Whether R puts the part a cell or more from every turn in `tried`, its own symmetry counted."""
    # the farthest a point `reach` from the middle is moved by the turn between them
    tr = np.einsum("ij,nik,mkj->nm", R, np.asarray(tried), np.asarray(own))
    return bool((reach * np.sqrt(np.maximum(3.0 - tr, 0.0)) >= h).all())


def turns(exterior, cavity, verts, meshes, h: float, tried: list) -> tuple[list, list]:
    """(those that lay a part on the form's faces, those along its cavity's principal directions): turns not in
    `tried`. exterior: its trimesh (or None); cavity: points through it; verts: the part's, round its middle; meshes:
    its solids; h: mm of a grid cell. They are kept apart because a part flat to a wall is the one that is easy to
    hold: the cavity's directions are for what no wall takes."""
    from .placement import _R24
    least = rest(verts)
    reach = float(np.linalg.norm(verts, axis=1).max())
    way = _cavity_frame(cavity, h)
    walls_ = frames([f for f in flats(exterior, 0.5 * h) if f[0] >= least]) if exterior is not None else []
    # square to the axes the quarter turns are all it gives
    sets = [[f for f in F if reach * _apart(f, np.eye(3)) >= h] for F in (walls_, [] if way is None else [way])]
    if not any(sets):
        return [], []
    P = [np.eye(3)] + [f for m in meshes for f in frames([f for f in flats(m, 0.5 * h) if f[0] >= least])]
    P = [f for i, f in enumerate(P) if all(reach * _apart(f, k) >= h for k in P[:i])]
    own = _onto_itself(verts, h)
    out = [[], []]
    for F, got in zip(sets, out):
        for _, i, j in sorted((i + j, i, j) for i in range(len(F)) for j in range(len(P))):
            for S in _R24:
                R = F[i] @ S @ P[j].T
                if len(got) < MOST and _new(R, [*tried, *out[0], *out[1]], own, reach, h):
                    got.append(R)
    return out[0], out[1]


def about(axis, dirs: list, verts, meshes, h: float, tried: list) -> list:
    """Turns of the ones in `tried` about `axis` alone that bring a flat side of the part along one of `dirs`,
    [(area, normal)], seen along that axis."""
    from .motion import rotation
    axis = np.asarray(axis, float)
    least = rest(verts)
    reach = float(np.linalg.norm(verts, axis=1).max())
    mine = list(np.eye(3)) + [d for m in meshes for a, d in flats(m, 0.5 * h) if a >= least]
    own = _onto_itself(verts, h)

    def across(d):
        u = d - (d @ axis) * axis
        n = np.linalg.norm(u)
        return u / n if n > 1e-3 else None
    out = []
    for _, d in dirs:
        u = across(d)
        for R0 in tried if u is not None else []:
            for q in mine:
                v = across(R0 @ q)
                if v is None:
                    continue
                R = rotation(axis, float(np.degrees(np.arctan2(np.cross(v, u) @ axis, v @ u)))) @ R0
                if _new(R, list(tried) + out, own, reach, h):
                    out.append(R)
                    if len(out) >= MOST:
                        return out
    return out


def walls(mesh, axis, h: float) -> list:
    """[(area, normal)] of the walls of an opening along `axis` that a socket in it has to be square to: its widest
    pair. None for a round one, whose widest pair is less than a hexagon's third of the way round."""
    n, a = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    side = float(a[np.abs(n @ axis) < 0.5].sum())
    f = [(w, d) for w, d in flats(mesh, 0.5 * h) if abs(d @ axis) < 1e-3]
    if not f or side <= 0:
        return []
    d = f[0][1]
    return f[:1] if a[np.abs(n @ d) > 1.0 - 1e-6].sum() >= side / 3.0 - 1e-6 else []


def fit(room, pts, R, t, need: float, reach: float, axes=None):
    """The pose near (R, t) with the most room, stopping at `need`: (R, t, its room). room(points) is exact; pts: the
    part's, already turned by R, round its middle; reach: mm it may slide; axes: rows it may turn about (all three)."""
    from scipy.optimize import linprog

    from .motion import rotation
    R, t0 = np.asarray(R, float), np.asarray(t, float)
    A = np.eye(3) if axes is None else np.atleast_2d(np.asarray(axes, float))
    B = np.eye(3)
    far = float(np.linalg.norm(pts, axis=1).max())
    t, p = t0, np.asarray(pts, float)
    r = room(p + t)
    w, trust = float(r.min()), 0.5 * reach
    for _ in range(40):
        if w >= need or trust < 0.004:
            break
        # a turn is counted by how far it takes the farthest point, so one trust serves both; a point moves by both
        i = np.flatnonzero(r < min(w, need) + 4.0 * trust)
        if len(i) > 500:
            i = i[np.argpartition(r[i], 500)[:500]]
        q = p[i] + t
        g = np.column_stack([(room(q + 0.01 * b) - room(q - 0.01 * b)) / 0.02 for b in B])
        J = np.column_stack([g, np.column_stack([np.einsum("ij,ij->i", g, np.cross(a, p[i])) for a in A]) / far])
        k = J.shape[1]
        off = t - t0
        lp = linprog(np.r_[np.zeros(k), -1.0], A_ub=np.column_stack([-J, np.ones(len(i))]), b_ub=r[i],
                     bounds=[(max(-trust, -reach - o), min(trust, reach - o)) for o in off]
                     + [(-trust, trust)] * len(A) + [(None, need + 0.02)])
        if lp.status != 0:
            break
        turn = lp.x[3:k] / far @ A
        a = float(np.linalg.norm(turn))
        dR = rotation(turn / a, np.degrees(a)) if a > 1e-9 else np.eye(3)
        t1, p1 = t + lp.x[:3], p @ dR.T
        r1 = room(p1 + t1)
        if float(r1.min()) > w + 1e-4:
            gain = float(r1.min()) - w
            R, t, p, r, w = dR @ R, t1, p1, r1, float(r1.min())
            trust *= 1.5 if gain > 0.5 * trust else 1.0
        else:
            trust *= 0.4
    return R, t, w
