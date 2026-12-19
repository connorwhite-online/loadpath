"""
Pull a region of a NURBS skin, and measure what moved.

`region_pull(faces, region, offset, falloff)` moves a selected part of a skin
(a list of `surfacing.Surface` faces) by `offset` mm along a direction, fading
to nothing over `falloff` mm outside the selection (one-sided: the selection
itself moves rigidly by the full offset). `compare(before, after, region)`
reads how far the exact surfaces moved, inside and outside the selection.

    faces = [Surface.from_geom(g) for g in step_faces]
    region = Region.from_faces(faces, [4, 5, 9])            # or Region.from_outline(faces, outline, view_dir)
    new, rep = region_pull(faces, region, offset=2.0, falloff=25.0)
    rep["peak"], rep["outside"]["max"], rep["features"]

The field. Every point x of the skin moves by `offset * dir * w(d(x))`, d the
distance from x to the selection and w the quintic smootherstep (1 at the
selection, 0 at `falloff`, flat to second order at both ends). One field for
the whole skin, so faces that share an edge move the same way there; each
face follows it by least squares in its own basis, refined by exact knot
halving until its largest miss is under `tol`. A face far from the selection
has a zero field and is returned unchanged (identical poles).

What is reported (all measured on the exact surfaces at the same parameters,
never on a coarse mesh, which gave false ~1 mm readings):
`peak` (largest displacement along the direction, to compare with the request),
`beyondBlend` (movement past the blend, on its own: only the fit tolerance, since
poles whose influence lies wholly beyond are put back exactly),
`inside` / `outside` (max, rms; the outside's worst point and face),
`fitMiss` (largest distance of a refit face from the field), `seamGap` (largest
gap across edges the faces shared before, after; `seamGapBefore` is the
skin's own), `features` (edges between
faces that are creases, and any named curves in `features=`, that lie in the
selection or its falloff zone, each with the move it got).

Options: `direction` defaults to the selection's mean surface normal ("pointwise" =
each point along its own normal, "view" = an outline's viewing direction, or a
vector); `distance` "3d" (default), "surface" (along the skin: a thin part's far wall
is not near; read from a 2 mm mesh, fit ~0.07 mm, use tol=0.05, slow: ~40 s on 2
faces) or "stretched" (per-axis factors); `keep` curves that stay put and set the
blend; `Region.from_uv` selects part of one face. Faces with a periodic direction
(a one-piece wrapped tube) refine by doubling their poles.

Assumptions: faces are untrimmed B-spline surfaces (a Surface); with the default 3D
distance a thin part's far wall inside `falloff` moves too (it shows in `outside`).
Checked on a creased two-panel skin (tests/test_regionpull.py) and on CarBody's 30
faces: a 2 mm pull of an 80 x 50 mm outline on the roof, 25 mm falloff, peak 2.002 mm,
fit miss 0.013 mm, seam gaps unchanged (0.0015 mm), 5 s. Pulling whole faces (3 mm, two
side faces, 20 mm) took 188 s (global knot halving of every touched face) and missed the field
by 0.053 mm at the pole cap: ok=False says so.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import surfacing as S
from .surfaceedit import refine

GRID = 41                    # samples per direction when reading a face
PITCH = 2.0                  # mm between mesh samples of a selection (more samples on a big face)
CREASE_DEGREES = 20.0


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _n_for(s, pitch):
    """Samples per direction so a face's sample pitch is about `pitch` mm."""
    P = _points(s, 21)
    span = max(float(np.linalg.norm(np.diff(P, axis=0), axis=-1).sum(0).max()),
               float(np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1).max()))
    return int(np.clip(np.ceil(span / pitch) + 1, GRID, 801))


def _grow(m):
    """The mask and its eight neighbours."""
    g = m.copy()
    g[1:] |= m[:-1]; g[:-1] |= m[1:]
    h = g.copy()
    h[:, 1:] |= g[:, :-1]; h[:, :-1] |= g[:, 1:]
    return h


def _uv(n=GRID):
    t = np.linspace(0.0, 1.0, n)
    return t, t


def _points(s, n=GRID):
    u, v = _uv(n)
    return s(u, v)                                    # (n, n, 3)


def _normals(s, n=GRID):
    u, v = _uv(n)
    nr = np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1))
    return nr / np.maximum(np.linalg.norm(nr, axis=-1, keepdims=True), 1e-300)


class Region:
    """The selected part of a skin as a triangle mesh of its surface;
    `dist` is the exact distance from any point to that mesh (0 on it). The
    mesh's chord error against the true surface is far under a falloff."""

    _tree = None
    plane = None             # (u axis, v axis, polygon): an outline's own distance, exact in its view
    eps = 0.1                # mm: a point this close to the selection counts as in it

    def __init__(self, vertices, triangles, direction=None, normals=None):
        import trimesh
        self.mesh = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(triangles), process=False)
        self.direction = None if direction is None else _unit(direction)
        self.normal = None if normals is None else _unit(np.asarray(normals).reshape(-1, 3).mean(0))

    @staticmethod
    def _grid_tris(n, mask=None, offset=0):
        i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
        a = (i * n + j).ravel() + offset
        b, c, d = a + 1, a + n, a + n + 1
        T = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
        if mask is not None:
            m = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
            T = T[np.tile(m.ravel(), 2)]
        return T

    @classmethod
    def from_faces(cls, faces, ids, pitch=PITCH):
        V, T, N = [], [], []
        for i in ids:
            n = _n_for(faces[i], pitch)
            T.append(cls._grid_tris(n, offset=sum(len(v) for v in V)))
            V.append(_points(faces[i], n).reshape(-1, 3))
            N.append(_normals(faces[i], n).reshape(-1, 3))
        return cls(np.concatenate(V), np.concatenate(T), normals=np.concatenate(N))

    @classmethod
    def from_uv(cls, faces, face, box, pitch=PITCH):
        """Part of one face: the parameter box (u0, u1, v0, v1) of `faces[face]`."""
        u0, u1, v0, v1 = box
        s = faces[face]
        n = _n_for(s, pitch)
        u, v = np.linspace(u0, u1, n), np.linspace(v0, v1, n)
        X = s(u, v).reshape(-1, 3)
        nr = np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1))
        nr = (nr / np.maximum(np.linalg.norm(nr, axis=-1, keepdims=True), 1e-300)).reshape(-1, 3)
        return cls(X, cls._grid_tris(n), normals=nr)

    @classmethod
    def from_outline(cls, faces, outline, direction, pitch=PITCH):
        """Skin inside the closed `outline` seen along `direction`, on the
        side facing the viewer (a cell with any corner inside; a closed skin is
        read outward whichever way its parametrisation faces)."""
        d = _unit(direction)
        a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        u_ = _unit(np.cross(d, a))
        v_ = np.cross(d, u_)
        O = np.asarray(outline, float)
        poly = np.c_[O @ u_, O @ v_]
        V, T, N, off = [], [], [], 0
        for s in faces:
            n = _n_for(s, pitch)
            X, Nn = _points(s, n).reshape(-1, 3), _normals(s, n).reshape(-1, 3)
            if s.uperiodic or s.vperiodic:
                # a closed skin: outward is away from its centre, whichever way the parameters run
                Nn = Nn * (1.0 if float(np.mean(np.einsum("ij,ij->i", Nn, X - X.mean(0)))) >= 0 else -1.0)
            m = (_inside(poly, np.c_[X @ u_, X @ v_]) & ((Nn @ d) < 0)).reshape(n, n)
            m = _grow(m)      # a strip narrower than the sample pitch has no cell with all corners inside
            t = cls._grid_tris(n, m, off)
            if len(t):
                T.append(t)
                N.append(Nn[m.ravel()])
            V.append(X)
            off += len(X)
        if not T:
            raise ValueError("the outline selects no part of the skin (check direction and outline)")
        r = cls(np.concatenate(V), np.concatenate(T), direction=d, normals=np.concatenate(N))
        r.plane = (u_, v_, poly)
        return r

    def mesh_dist(self, X):
        """Exact distance to the selection's triangles, from the triangles
        around the nearest few vertices (a KD-tree; trimesh's own closest-point
        query took 2 ms a point). Exact unless the nearest triangle touches
        none of those vertices, which a mesh at this pitch does not do."""
        X = np.asarray(X, float)
        flat = X.reshape(-1, 3)
        if self._tree is None:
            V, T = np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces)
            self._used = np.unique(T)                                  # vertices of unselected cells have no triangle
            self._tree = cKDTree(V[self._used])
            order = np.argsort(T.ravel(), kind="stable")
            cnt = np.bincount(T.ravel(), minlength=len(V))
            pad = np.full((len(V), max(int(cnt.max()), 1)), -1, np.int64)
            start = np.r_[0, np.cumsum(cnt)]
            tri_of = order // 3
            for k in range(pad.shape[1]):
                has = cnt > k
                pad[has, k] = tri_of[start[:-1][has] + k]
            self._pad = pad
        _, vi = self._tree.query(flat, k=min(3, len(self._used)))
        vi = self._used[vi]
        cand = self._pad[vi].reshape(len(flat), -1)
        T = np.asarray(self.mesh.faces)
        V = np.asarray(self.mesh.vertices)
        ok = cand >= 0
        tri = T[np.where(ok, cand, 0)]
        d = _point_tri(flat[:, None, :], V[tri[..., 0]], V[tri[..., 1]], V[tri[..., 2]])
        d = np.where(ok, d, np.inf).min(1)
        return d.reshape(X.shape[:-1])
    def dist(self, X, falloff=None):
        """Distance to the selection: to its mesh, or for an outline the
        distance to the polygon in the outline's view (exact; a staircase
        of mesh cells would put 2 mm of jitter in the field). Points behind
        the selection by more than 2 falloffs (the far wall of a thin part)
        are pushed out of reach, smoothly."""
        X = np.asarray(X, float)
        if self.plane is None:
            return self.mesh_dist(X)
        u_, v_, poly = self.plane
        flat = X.reshape(-1, 3)
        P = np.c_[flat @ u_, flat @ v_]
        d = np.full(len(P), np.inf)
        a, b = poly, np.roll(poly, -1, axis=0)
        ab = b - a
        for i in range(len(a)):
            t = np.clip(((P - a[i]) @ ab[i]) / (ab[i] @ ab[i] + 1e-300), 0, 1)
            d = np.minimum(d, np.linalg.norm(P - (a[i] + t[:, None] * ab[i]), axis=1))
        d[_inside(poly, P)] = 0.0
        if falloff is not None:
            d3 = self.mesh_dist(flat)
            far = np.clip((d3 - 2 * falloff) / falloff, 0.0, 1.0)         # 0 within 2 falloffs of the selection, 1 beyond 3
            d = d + far * 10 * falloff
        return d.reshape(X.shape[:-1])


def _point_tri(P, A, B, C):
    """Distance from points P to triangles ABC (broadcast arrays (..., 3)):
    the closest point on the triangle, as in Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    with np.errstate(all="ignore"):
        denom = 1.0 / (va + vb + vc)
        v_, w_ = vb * denom, vc * denom
        q = A + ab * v_[..., None] + ac * w_[..., None]                          # interior
        # edge AB
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        q = np.where(m[..., None], A + ab * (d1 / (d1 - d3))[..., None], q)
        # edge AC
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        q = np.where(m[..., None], A + ac * (d2 / (d2 - d6))[..., None], q)
        # edge BC
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        q = np.where(m[..., None], B + (C - B) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None], q)
        # vertices
        q = np.where(((d1 <= 0) & (d2 <= 0))[..., None], A, q)
        q = np.where(((d3 >= 0) & (d4 <= d3))[..., None], B, q)
        q = np.where(((d6 >= 0) & (d5 <= d6))[..., None], C, q)
    return np.linalg.norm(P - q, axis=-1)


def _inside(poly, pts):
    x, y = pts[:, 0], pts[:, 1]
    out = np.zeros(len(pts), bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        out ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-300) + x0)
    return out


def _w(d, falloff):
    """Quintic smootherstep, 1 at d = 0 down to 0 at d = falloff."""
    s = np.clip(d / falloff, 0.0, 1.0)
    return 1.0 - s ** 3 * (10 - 15 * s + 6 * s * s)


def _smoother(t):
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


class _Geodesic:
    """Distance along the skin from the selection: Dijkstra over the faces'
    sample meshes (coincident edge vertices welded), read back at any point
    from its nearest mesh vertices (inverse-distance weighted, so it is smooth
    at the pitch scale)."""

    def __init__(self, faces, region, pitch):
        self.region = region
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        V, T, off = [], [], 0
        for f in faces:
            n = _n_for(f, pitch)
            V.append(_points(f, n).reshape(-1, 3))
            T.append(Region._grid_tris(n, offset=off))
            off += len(V[-1])
        V, T = np.concatenate(V), np.concatenate(T)
        size = float(np.ptp(V, axis=0).max())
        tree = cKDTree(V)
        pairs = tree.query_pairs(1e-5 * size, output_type="ndarray")               # weld the shared edges
        parent = np.arange(len(V))
        for a, b in pairs:
            ra, rb = a, b
            while parent[ra] != ra:
                ra = parent[ra]
            while parent[rb] != rb:
                rb = parent[rb]
            parent[max(ra, rb)] = min(ra, rb)
        for k in range(len(V)):
            r = k
            while parent[r] != r:
                r = parent[r]
            parent[k] = r
        T = parent[T]
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = e[e[:, 0] != e[:, 1]]
        w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        G = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
        src = np.where(region.mesh_dist(V) <= 1e-9 + region.eps)[0]
        self.V = V
        self.d = dijkstra(G, directed=False, indices=src, min_only=True)
        self.d[~np.isfinite(self.d)] = 1e9                                            # unreachable (another piece)
        self.tree = cKDTree(V)

    def __call__(self, X):
        flat = np.asarray(X, float).reshape(-1, 3)
        r, i = self.tree.query(flat, k=10)
        w = 1.0 / (r + 0.25 * r.mean(1, keepdims=True)) ** 2
        Dx = self.V[i] - flat[:, None, :]                                              # (m, k, 3)
        A = np.concatenate([np.ones(Dx.shape[:2] + (1,)), Dx], axis=2)                 # local plane d = a + g . dx, solved for a
        AtW = A.transpose(0, 2, 1) * w[:, None, :]
        M = AtW @ A + 1e-9 * np.eye(4)
        d = np.linalg.solve(M, AtW @ self.d[i][..., None])[:, 0, 0]
        d3 = self.region.mesh_dist(flat)
        d = np.where(d3 <= self.region.eps, 0.0, np.maximum(d, d3))                   # 0 on the selection; never shorter than the straight line
        return d.reshape(np.shape(X)[:-1])


def _distance(region, faces, mode, stretch, pitch=PITCH):
    if mode == "3d":
        return lambda X, falloff=None: region.dist(X, falloff)
    if mode == "stretched":
        st = np.asarray(stretch if stretch is not None else (1, 1, 1), float)
        sr = Region(np.asarray(region.mesh.vertices) * st, np.asarray(region.mesh.faces))
        return lambda X, falloff=None: sr.mesh_dist(np.asarray(X, float) * st)
    if mode == "surface":
        g = _Geodesic(faces, region, pitch)
        return lambda X, falloff=None: g(X)
    raise ValueError("distance is '3d', 'surface' or 'stretched'")


def _keep_distance(keep, spacing=1.0):
    pts = []
    for c in keep:
        c = np.asarray(c, float)
        for a, b in zip(c[:-1], c[1:]):
            k = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)) + 1)
            pts.append(a + (b - a) * np.linspace(0, 1, k)[:, None])
    tree = cKDTree(np.concatenate(pts))
    return lambda X: tree.query(np.asarray(X, float).reshape(-1, 3))[0].reshape(np.shape(X)[:-1])


def _field(region, vec, falloff, dist=None, boxed=True, keep_dist=None, pointwise=None):
    """The displacement field. `vec` is a fixed vector (or None with `pointwise(X)`
    giving each point's own); `dist(X, falloff)` the distance from the selection;
    `boxed` skips points beyond a box round the selection (3D distance only)."""
    dist = dist or (lambda X, f=None: region.dist(X, f))
    lo, hi = region.mesh.bounds[0] - falloff, region.mesh.bounds[1] + falloff
    if region.plane is not None:                                   # an outline reaches through the part along its view: box it in the view only
        u_, v_, poly = region.plane
        plo, phi = poly.min(0) - falloff, poly.max(0) + falloff

    def f(X):
        X = np.asarray(X, float)
        w = np.zeros(X.shape[:-1])
        if not boxed:
            near = np.ones(X.shape[:-1], bool)
        elif region.plane is not None:
            P = np.stack([X @ u_, X @ v_], -1)
            near = ((P >= plo) & (P <= phi)).all(-1)
        else:
            near = ((X >= lo) & (X <= hi)).all(-1)
        if near.any():
            d = dist(X[near], falloff)
            wn = _w(d, falloff)
            if keep_dist is not None:
                dk = keep_dist(X[near])
                wn = wn * (1.0 - _smoother(d / np.maximum(d + dk, 1e-12)))     # exactly 0 (and flat) on a keep curve
            w[near] = wn
        v = vec if vec is not None else pointwise(X)
        return v * w[..., None]
    return f


def _params(s, axis, n):
    """Sample parameters: uniform, plus every knot span cut in four, so no
    span (refinement makes tiny ones) goes unsampled."""
    b = s.breaks(axis)
    sub = (b[:-1, None] + (b[1:] - b[:-1])[:, None] * np.arange(5)[None, :] / 4).ravel()
    return np.unique(np.concatenate([np.linspace(0.0, 1.0, n), sub]))


def _refine(s, axes=(0, 1)):
    """Halve every span. An open surface: exact knot insertion. A surface with a
    periodic direction (it wraps all the way round): the same uniform space with
    its spans halved (2n poles periodic, 2n - degree open), refit to `s` itself,
    exact to rounding because the coarse uniform space lies inside the fine one."""
    if not (s.uperiodic or s.vperiodic):
        return refine(s)
    if s.weights is not None or not s.uniform:
        raise NotImplementedError("only uniform non-rational surfaces with a periodic direction can be refined here")
    P = s.poles
    for ax in axes:
        per = s.uperiodic if ax == 0 else s.vperiodic
        deg = s.udeg if ax == 0 else s.vdeg
        n = P.shape[ax]
        n2 = 2 * n if per else 2 * n - deg
        g = np.linspace(0.0, 1.0, 4 * n2, endpoint=not per)
        T = np.linalg.lstsq(S.basis(n2, deg, per, g), S.basis(n, deg, per, g), rcond=None)[0]      # (n2, n)
        P = np.moveaxis(np.tensordot(T, P, axes=(1, ax)), 0, ax)
    return S.Surface(P, s.udeg, s.vdeg, s.uperiodic, s.vperiodic)


def _coarse_axes(s):
    """Axes to halve: those whose poles are further apart in mm (both when alike).
    Only a surface with a periodic direction refines one axis at a time."""
    if not (s.uperiodic or s.vperiodic):
        return (0, 1)
    P = _points(s, 21)
    mm = [float(np.linalg.norm(np.diff(P, axis=a), axis=-1).sum(a).max()) / s.poles.shape[a] for a in (0, 1)]
    if max(mm) < 1.5 * min(mm):
        return (0, 1)
    return (int(np.argmax(mm)),)


def _refit(s, field, tol, max_poles):
    """`s` with its poles moved so the surface follows `field` (a map of 3D
    points to displacement). Returns (surface, largest miss, refinements)."""
    from scipy.sparse.linalg import lsqr
    for rounds in range(6):
        nu, nv, _ = s.poles.shape
        n = min(max(GRID, 3 * max(nu, nv)), 160)
        u, v = _params(s, "u", n), _params(s, "v", n)
        X = s(u, v)
        F = field(X).reshape(-1, 3)
        if not np.abs(F).max() > 1e-12:
            return s, 0.0, rounds
        if s.weights is None:
            # tensor grid, polynomial surface: the fit separates into one small solve per axis
            Bu = S._axis_basis(*s._axis("u"), u)
            Bv = S._axis_basis(*s._axis("v"), v)
            mu, mv = len(u), len(v)
            Fg = F.reshape(mu, mv, 3)
            A = np.linalg.lstsq(Bu, Fg.reshape(mu, mv * 3), rcond=1e-12)[0].reshape(nu, mv, 3)
            dP = np.linalg.lstsq(Bv, A.transpose(1, 0, 2).reshape(mv, nu * 3), rcond=1e-12)[0]
            dP = dP.reshape(nv, nu, 3).transpose(1, 0, 2)
            # a pole whose basis function lies wholly where the field is zero is put back exactly (no ringing reaches it)
            nz = (np.abs(Fg).max(-1) > 1e-12).astype(float)
            reach = ((Bu != 0).T.astype(float) @ nz @ (Bv != 0).astype(float)) > 0
            dP = (dP * reach[..., None]).reshape(-1, 3)
        else:
            U, V = np.meshgrid(u, v, indexing="ij")
            H = s.rows(U.ravel(), V.ravel())
            # LSQR on H itself (refined knots make the normal equations hopeless); damping keeps unreached poles at zero
            dP = np.stack([lsqr(H, F[:, k], damp=1e-6, atol=1e-13, btol=1e-13, iter_lim=4000)[0] for k in range(3)], 1)
            nzr = (np.abs(F).max(-1) > 1e-12).astype(float)
            dP = dP * ((abs(H) > 0).T @ nzr > 0)[:, None]
        out = s.with_poles(s.poles + dP.reshape(nu, nv, 3))
        # the miss is measured against the field at the original positions, on a finer grid
        um, vm = _params(s, "u", 2 * n), _params(s, "v", 2 * n)
        Xm = s(um, vm)
        miss = float(np.linalg.norm(out(um, vm) - Xm - field(Xm), axis=-1).max())
        if miss <= tol or nu * nv * 4 > max_poles ** 2:
            return out, miss, rounds
        s = _refine(s, _coarse_axes(s))
    return out, miss, rounds


def region_pull(faces, region, offset, falloff=None, *, direction=None, distance="3d", stretch=None, keep=None,
                tol=0.01, max_poles=200, features=None, pitch=PITCH):
    """Pull the selected part of `faces` by `offset` mm, fading over `falloff` mm
    outside. Returns (new faces, report).

    `direction`: None = the selection's mean surface normal (outward as the
    surface is parametrised; give a vector to flip it); "pointwise" = each
    point moves along the normal of the selection beside it (a swelling, not
    a shift); "view" = an outline's viewing direction (it pushes a hump
    down); or a vector.
    `distance`: "3d" straight line (default), "surface" along the skin (a
    thin part's far wall is not near), "stretched" with `stretch` = (sx, sy,
    sz) factors on the axes (a long soft blend one way, short the other).
    `keep`: polylines that must not move. The blend is then 1 on the selection
    and exactly 0 (flat) on each curve, split by relative distance; with
    `falloff=None` it reaches 2 x the distance from the selection to the
    nearest curve.
    Poles whose influence lies wholly outside the blend are restored exactly."""
    if direction is None:
        d = region.normal if region.normal is not None else region.direction
    elif isinstance(direction, str):
        if direction == "view":
            d = region.direction
        elif direction == "pointwise":
            d = None
        else:
            raise ValueError("direction is None, 'pointwise', 'view' or a vector")
    else:
        d = _unit(direction)
    pw = isinstance(direction, str) and direction == "pointwise"
    if d is None and not pw:
        raise ValueError("this selection has no direction: pass one")
    keep_dist = _keep_distance(keep) if keep else None
    if falloff is None:
        if not keep:
            raise ValueError("falloff is needed unless keep curves set it")
        pts = np.concatenate([np.asarray(c, float) for c in keep])
        falloff = 2.0 * float(region.mesh_dist(pts).min())
        if falloff <= 0:
            raise ValueError("a keep curve touches the selection")
    dist = _distance(region, faces, distance, stretch, pitch)
    pointwise = None
    if pw:
        vn = np.asarray(region.mesh.vertex_normals)
        if region.normal is not None and (vn @ region.normal).mean() < 0:
            vn = -vn
        used = np.unique(np.asarray(region.mesh.faces))
        tree = cKDTree(np.asarray(region.mesh.vertices)[used])
        pointwise = lambda X: float(offset) * vn[used][tree.query(X.reshape(-1, 3))[1]].reshape(X.shape)
    vec = None if pointwise else float(offset) * d
    if pointwise:
        field = _field(region, None, float(falloff), dist, distance == "3d", keep_dist, pointwise)
    else:
        field = _field(region, vec, float(falloff), dist, distance == "3d", keep_dist)
    new, miss = [], 0.0
    for s in faces:
        out, m, _ = _refit(s, field, tol, max_poles)
        new.append(out)
        miss = max(miss, m)
    rep = compare(faces, new, region, direction=d, features=features, falloff=falloff, requested=float(offset),
                  dist=(lambda X, f=None: dist(X, f)))
    rep["fitMiss"] = round(miss, 5)
    rep["direction"] = None if d is None else d.tolist()
    rep["falloff"] = float(falloff)
    peak_ok = True if d is None else abs(rep["peak"] - float(offset)) <= max(2 * tol, 0.02 * abs(offset))
    rep["ok"] = bool(miss <= 2 * tol and peak_ok)
    return new, rep


def compare(before, after, region=None, *, direction=None, features=None, falloff=None, requested=None, n=GRID, dist=None):
    """How far `after` moved from `before` (same faces, same parameters):
    inside and outside `region`, the worst outside point, the seam gaps."""
    inside_max = outside_max = beyond_max = 0.0
    beyond_worst = None
    sq_in, n_in, sq_out, n_out = 0.0, 0, 0.0, 0
    worst, peak, changed = None, 0.0, 0
    for k, (a, b) in enumerate(zip(before, after)):
        if a is b or np.array_equal(a.poles, b.poles):
            continue
        changed += 1
        Xa, Xb = _points(a, n), _points(b, n)
        mv = Xb - Xa
        mag = np.linalg.norm(mv, axis=-1)
        dd = None if region is None else (dist or region.dist)(Xa, falloff)
        inside = np.ones(mag.shape, bool) if region is None else dd <= region.eps
        if dd is not None and falloff is not None:
            far = dd > falloff                                   # beyond the blend: nothing should have moved
            if far.any():
                mb = np.where(far, mag, 0.0)
                ib = np.unravel_index(int(np.argmax(mb)), mb.shape)
                if mb[ib] > beyond_max:
                    beyond_max, beyond_worst = float(mb[ib]), {"face": k, "point": Xa[ib].round(3).tolist(), "move": round(float(mb[ib]), 6)}
        if direction is not None:
            peak = max(peak, float((mv @ _unit(direction)).max()))
        if inside.any():
            inside_max = max(inside_max, float(mag[inside].max()))
            sq_in += float((mag[inside] ** 2).sum())
            n_in += int(inside.sum())
        if (~inside).any():
            mo = np.where(inside, 0.0, mag)
            i = np.unravel_index(int(np.argmax(mo)), mo.shape)
            if mo[i] > outside_max:
                outside_max, worst = float(mo[i]), {"face": k, "point": Xa[i].round(3).tolist(), "move": round(float(mo[i]), 4)}
            sq_out += float((mag[~inside] ** 2).sum())
            n_out += int((~inside).sum())
    rep = {"facesChanged": changed,
           "inside": {"max": round(inside_max, 4), "rms": round(float(np.sqrt(sq_in / max(n_in, 1))), 4)},
           "outside": {"max": round(outside_max, 4), "rms": round(float(np.sqrt(sq_out / max(n_out, 1))), 4), "worst": worst},
           "beyondBlend": {"max": round(beyond_max, 6), "worst": beyond_worst},
           "peak": round(peak, 4), "seamGap": _seam_gap(before, after), "seamGapBefore": _seam_gap(before, before)}
    if requested is not None:
        rep["requested"] = requested
    if region is not None and falloff is not None:
        rep["features"] = _features(before, after, region, falloff, features)
    return rep


def _edge_samples(s, n=33):
    t = np.linspace(0, 1, n)
    z, o = np.zeros(n), np.ones(n)
    return [(("u0", z, t)), (("u1", o, t)), (("v0", t, z)), (("v1", t, o))]


def _edge_pts(s, side_uv):
    _, uu, vv = side_uv
    return s.derivative(uu, vv, grid=False)


def _seam_gap(before, after, n=33):
    """Largest gap, after the edit, across edges that met before it."""
    A, who = [], []
    for k, s in enumerate(before):
        for e in _edge_samples(s, n):
            A.append(_edge_pts(s, e))
            who.append((k, e))
    allp = np.concatenate(A)
    size = float(np.ptp(allp, axis=0).max())
    tree = cKDTree(allp)
    pairs = tree.query_pairs(1e-5 * size, output_type="ndarray")
    if not len(pairs):
        return 0.0
    owner = np.concatenate([[k] * n for k, _ in who])
    pairs = pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]]
    if not len(pairs):
        return 0.0
    # after: same parameters on the new faces
    B = []
    for k, e in who:
        B.append(_edge_pts(after[k], e))
    B = np.concatenate(B)
    return round(float(np.linalg.norm(B[pairs[:, 0]] - B[pairs[:, 1]], axis=1).max()), 6)


def _features(before, after, region, falloff, named, n=33):
    out = {"creases": [], "named": {}}
    P, who = [], []
    for k, s in enumerate(before):
        for e in _edge_samples(s, n):
            X = _edge_pts(s, e)
            P.append(X)
            who.append((k, e))
    for (ka, ea), Xa in zip(who, P):
        near = region.dist(Xa, falloff) < falloff
        if not near.any():
            continue
        s = before[ka]
        side, uu, vv = ea
        mid = len(uu) // 2
        # the crease angle across the edge: this face's normal against the face beside it
        N = np.cross(s.derivative(uu, vv, 1, 0, grid=False), s.derivative(uu, vv, 0, 1, grid=False))
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
        for kb in range(ka + 1, len(before)):
            for eb in _edge_samples(before[kb], n):
                Xb = _edge_pts(before[kb], eb)
                if np.linalg.norm(Xa - Xb, axis=1).max() > 1e-4 * max(np.ptp(Xa, axis=0).max(), 1.0):
                    continue
                Nb = np.cross(before[kb].derivative(eb[1], eb[2], 1, 0, grid=False),
                              before[kb].derivative(eb[1], eb[2], 0, 1, grid=False))
                Nb /= np.maximum(np.linalg.norm(Nb, axis=1, keepdims=True), 1e-300)
                ang = float(np.degrees(np.arccos(np.clip(abs((N * Nb).sum(1)).min(), 0, 1))))
                if ang > CREASE_DEGREES:
                    mv = np.linalg.norm(_edge_pts(after[ka], ea) - Xa, axis=1)
                    out["creases"].append({"faces": [ka, kb], "angle": round(ang, 1),
                                           "at": Xa[mid].round(2).tolist(), "maxMove": round(float(mv.max()), 4)})
    for name, pts in (named or {}).items():
        pts = np.asarray(pts, float)
        dd = region.dist(pts, falloff)
        out["named"][name] = {"inSelection": int((dd <= region.eps).sum()), "inFalloff": int(((dd > region.eps) & (dd < falloff)).sum()),
                              "points": len(pts)}
    return out
