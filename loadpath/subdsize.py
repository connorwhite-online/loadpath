"""A quad cage whose faces are sized by the surface's curvature, place by
place (subd.py's first cage when a curvature ripple is asked for).

subd.span_angle gives the angle a cage edge may turn through before the
bicubic surface's own curvature ripples by more than a Class-A check
allows, and subd._curvature_edge the edge that keeps a cubic within the
tolerance of a bend. Both are edges per curvature. One edge for the whole
part has to be the one its tightest hundredth needs (a holed pebble's
1.6 mm rims: 1.0 mm, 8555 faces); sized where it stands, the same rules
ask for 0.9 mm at the rims and 3.4 mm on the flanks.

Instant Meshes lays one edge length everywhere. It is given a copy of the
mesh in which every edge is h0 / h times as long, h the edge wanted there
(`immerse`: as-similar-as-possible, each vertex's star scaled and freely
rotated, alternating a rotation fit a vertex with one sparse solve: the
local/global scheme of Sorkine & Alexa 2007 with a scale), lays its even
quads over that, and each quad vertex is carried back to the same triangle
and barycentric coordinates of the mesh itself (`lay`).

The copy is an immersion, not an embedding: its sheets may pass through
each other, and the closest triangle to a quad vertex can then be on the
wrong sheet (46 of 3037 vertices on the pebble, which put 53 cage edges
across the part and left the fit 0.34 mm off). A vertex whose closest
triangle faces away from the quads round it takes the closest triangle
that faces their way instead.

How fast the size may change is a measured choice (`GRADE`): a size that
changes over the surface is a curved metric, and the quads' cross field
pays for it in star points (Gauss-Bonnet). On the pebble: at 0.25 mm of
edge a mm, 1570 faces but 236 star points up to valence 12 and 12 folds
in the fit; at 0.1, 3040 faces, 153 star points (the even 8555-face cage
has 124 to 192), no fold, p99 0.012 mm at a tolerance of 0.1, and the
same share of faces failing the Class-A check (4%) as the even cage.

Assumed: an organic mesh (no feature lines; a sharp edge's curvature is
its tessellation's), closed, its triangles small against the edges
wanted (the size and the immersion are carried on its vertices).

Checked against: a constant size (the copy is the mesh, scaled:
tests/test_subdsize.py), a sphere with a size that doubles from pole to
pole (cage edges within a quarter of the size asked), the pebble above.
"""
import numpy as np

GRADE = 0.1          # mm of cage edge per mm along the surface, at most (measured: module docstring)
ITERATIONS = 30      # local/global rounds of the immersion


def size_field(mesh, tol, ripple, hmax=None, grade=GRADE):
    """The cage edge wanted at each vertex of `mesh`, mm: the least of the
    edge a cubic keeps within 0.9 `tol` of a bend of the largest principal
    curvature there (subd._curvature_edge's rule) and the edge that turns
    through subd.span_angle(ripple); no coarser than `hmax` (subd's edge
    for the part's thin members; default the even edge of a 96-face
    cage, the least subd lays); then no steeper than `grade` (`graded`).
    No floor here: holding it to the one edge the two rules give for the
    part's tightest hundredth (1.04 for 0.75 mm on the pebble) took its
    failing faces from 2% to 6%. Where a mesh's noise and pinholes read as
    curvature (an optimized arm link asks for 0.15 mm) `sized`'s face
    budget raises the finest places instead."""
    from .subd import span_angle
    from .surfacequality import mesh_curvature

    k = np.maximum(np.abs(mesh_curvature(mesh)["max"]), 1e-12)
    h = (384.0 * 0.9 * tol / k ** 3) ** 0.25
    if ripple:
        h = np.minimum(h, span_angle(ripple) / k)
    h = np.minimum(h, np.sqrt(float(mesh.area) / 96.0) if hmax is None else hmax)
    return h if grade is None else graded(mesh, h, grade)


def graded(mesh, h, grade=GRADE):
    """h (a size a vertex) made no steeper than `grade` along the mesh's
    edges, never larger: every vertex takes the least of h(u) + grade x
    the path to u (Dijkstra from all vertices at once)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    E, L, n = mesh.edges_unique, mesh.edges_unique_length, len(mesh.vertices)
    G = sp.coo_matrix((np.r_[L, L, h / grade], (np.r_[E[:, 0], E[:, 1], np.full(n, n)], np.r_[E[:, 1], E[:, 0], np.arange(n)])),
                      shape=(n + 1, n + 1)).tocsr()
    return np.minimum(h, grade * dijkstra(G, indices=n)[:n])


def immerse(V, F, s, iterations=ITERATIONS):
    """Positions whose edges are s (a factor a vertex) times V's, each
    vertex's star freely rotated. Returns (positions, each edge's length
    over the length asked of it)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import factorized

    V = np.asarray(V, float)
    n = len(V)
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    i, j = E[:, 0], E[:, 1]
    e = V[j] - V[i]
    L0 = np.linalg.norm(e, axis=1)
    w = 1.0 / np.maximum(L0, 1e-9) ** 2                     # every edge's relative error counts the same
    sij = np.sqrt(s[i] * s[j])
    W = sp.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    Lap = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    Lap = Lap + sp.diags(np.r_[1e-8 * float(w.mean()), np.zeros(n - 1)])     # one vertex held: the copy may sit anywhere
    solve = factorized(Lap.tocsc())
    R = np.tile(np.eye(3), (n, 1, 1))
    for _ in range(iterations):
        T = (0.5 * (R[i] + R[j]) @ (-e)[:, :, None])[:, :, 0] * (w * sij)[:, None]
        b = np.zeros((n, 3))
        np.add.at(b, i, T)
        np.add.at(b, j, -T)
        X = np.stack([solve(b[:, k]) for k in range(3)], axis=1)
        ep = X[j] - X[i]
        C = (w * sij)[:, None, None] * (e[:, :, None] * ep[:, None, :])
        S = np.zeros((n, 3, 3))
        np.add.at(S, i, C)
        np.add.at(S, j, C)
        U, _, Vt = np.linalg.svd(S)
        U[:, :, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]
        R = np.transpose(U @ Vt, (0, 2, 1))
    return X, np.linalg.norm(X[j] - X[i], axis=1) / (L0 * sij)


def sized(mesh, tol, ripple, hmax=None, grade=GRADE, budget=None):
    """What `lay` needs for `mesh`, its edges from `size_field`: see
    `for_field`."""
    return for_field(mesh, size_field(mesh, tol, ripple, hmax, grade), grade, budget)


def for_field(mesh, h, grade=GRADE, budget=None):
    """What `lay` needs for `mesh` and the edge `h` wanted at each of its
    vertices: {"copy": the immersed mesh, "faces": the quads that tile it
    at the middle size (the cage's face count as sized), "h": the size
    field, "floor": None, or the edge the finest places were raised to so
    that the cage has no more than `budget` faces (the edge asked for is
    then met only where it is that or more; coarser everywhere instead
    would put edges wider than the part's members, and Instant Meshes
    leaves holes there)}."""
    import trimesh

    F = np.asarray(mesh.faces)
    h = graded(mesh, np.asarray(h, float), grade)

    def count(h):
        return float((np.asarray(mesh.area_faces) / h[F].mean(axis=1) ** 2).sum())
    floor = None
    if budget is not None and count(h) > budget:
        lo, hi = float(h.min()), float(h.max())
        for _ in range(8):                      # the floor to within 1/256 of the field's range
            floor = 0.5 * (lo + hi)
            lo, hi = (floor, hi) if count(graded(mesh, np.maximum(h, floor), grade)) > budget else (lo, floor)
        floor = hi
        h = graded(mesh, np.maximum(h, floor), grade)
    h0 = float(np.median(h))
    X, _ = immerse(mesh.vertices, F, h0 / h)
    copy = trimesh.Trimesh(X, F, process=False)
    return {"copy": copy, "faces": int(copy.area / h0 ** 2), "h": h, "floor": floor}


def finer_where_missed(mesh, h, X, d, aim, rate=4.0, most=2.0):
    """The size field `h` with the edge cut where a cage of that size
    missed: `d` (mm) is the miss measured at points `X` on or near the
    mesh, each counted at its nearest vertex (the largest there). A
    bicubic's error falls as the edge^`rate` (4 on a smooth bend, 2 where
    a feature is narrower than a face: subd.surface_mesh measures which),
    so a vertex that missed by m > `aim` takes h (aim / m)^(1 / rate), at
    most `most` times finer a round (the rate is an estimate, and the
    next cage is measured again). Vertices within `aim` keep their edge;
    `graded` (in `for_field`) then carries the finer edge outward."""
    from scipy.spatial import cKDTree

    m = np.zeros(len(mesh.vertices))
    np.maximum.at(m, cKDTree(mesh.vertices).query(X)[1], d)
    cut = np.clip((aim / np.maximum(m, 1e-300)) ** (1.0 / rate), 1.0 / most, 1.0)
    return np.asarray(h, float) * cut


def carry_back(mesh, copy, v, f):
    """The quads' vertices `v` (on `copy`) on `mesh`: same triangle, same
    barycentric coordinates; a vertex whose closest triangle faces away
    from the quads round it takes the closest one that faces their way."""
    from scipy.spatial import cKDTree
    from trimesh.triangles import closest_point, points_to_barycentric

    from .brep import _closest
    from .subd import _edge_for

    cp, _ = _closest(copy, v, edge=_edge_for(copy))
    tri = np.asarray(copy.triangles)
    FN = np.asarray(copy.face_normals)
    cen = tri.mean(axis=1)
    tree = cKDTree(cen)
    # the triangle each closest point is on: of those whose centroid is near, the one it lies in
    near = tree.query(cp, k=min(8, len(cen)))[1].reshape(len(cp), -1)
    q = closest_point(tri[near.ravel()], np.repeat(cp, near.shape[1], axis=0)).reshape(len(cp), -1, 3)
    pick = np.linalg.norm(q - cp[:, None], axis=2).argmin(axis=1)
    fi = near[np.arange(len(cp)), pick]
    qn = np.zeros_like(v)
    for k in range(4):
        a, b, c = v[f[:, k]], v[f[:, (k + 1) % 4]], v[f[:, k - 1]]
        np.add.at(qn, f[:, k], np.cross(b - a, c - a))
    qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-300)
    dot = np.einsum("ij,ij->i", qn, FN[fi])
    if (dot < 0).mean() > 0.5:                 # the quads came wound the other way
        qn, dot = -qn, -dot
    reach = min(400, len(cen))
    for p in np.flatnonzero(dot < 0.5).tolist():
        idx = tree.query(v[p], k=reach)[1]
        idx = idx[FN[idx] @ qn[p] > 0.5]
        if len(idx):
            c = closest_point(tri[idx], np.repeat(v[p][None], len(idx), axis=0))
            m = int(np.linalg.norm(c - v[p], axis=1).argmin())
            fi[p], cp[p] = idx[m], c[m]
    bc = points_to_barycentric(tri[fi], cp)
    return np.einsum("ij,ijk->ik", bc, np.asarray(mesh.vertices)[np.asarray(mesh.faces)[fi]])


def lay(mesh, size, faces, crease=None, seed=0):
    """A quad cage of about `faces` faces over `mesh`, sized by `size`
    (from `sized`): Instant Meshes over the immersed copy, carried back.
    `crease` (degrees) and `seed`: subd.quad_cage's."""
    from .subd import _cage_from_quads, _quads

    v, f = _quads(size["copy"], faces, crease, seed)
    f = f[np.array([len(set(x)) == 4 for x in f.tolist()], bool)]
    return _cage_from_quads(mesh, carry_back(mesh, size["copy"], v, f), f)
