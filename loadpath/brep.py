"""
Smooth B-rep from a finished part: the organic body as large Bezier
patches, the bores, bosses and flat faces as true cylinders and planes.

step.py's default STEP keeps the exact shapes exact and facets the rest.
Facets are fine to print from and to mate against, but a CAD user cannot
fillet, offset or shell them. This module works on the finished mesh, after
the booleans, so no OpenCascade boolean ever has to cut a smooth surface:

1. label: every triangle lying on one of the plan's exact surfaces (a box
   face, a bore, a boss, a cap) gets that surface's label; the organic rest
   splits into smooth regions at creases; slivers join their surroundings;
2. coarsen: decimate.py's passes, no field, with a rule that keeps the
   seams (a vertex only collapses into a neighbour carrying all its labels,
   seam vertices only along their seam, corners never) and relaxation
   rounds between them. Organic triangles stay well shaped and do not lean
   far off the surface, so a patch never wraps a tight bend;
3. edges: a coarse edge on a seam follows the mesh's seam path, one inside
   the organic body is its chord draped evenly over the surface; both
   become Bezier curves of the patch degree (5 by default);
4. faces: organic triangles pair up into quads, one patch each (the odd
   ones out split into three quads), its sides those curves and its inside
   fitted to points pulled onto the mesh along the patch normal and held
   to the surface's normal along every shared side, so two patches meet in
   one tangent plane (gpatch.py); each
   connected exact region is one face on its surface, bounded by its seams;
5. sew, make the solid.

The caller (step.export_step, surface="smooth") checks the result (valid,
volume against the mesh) and falls back to facets if it is not right.
Six optimized parts of 23,000 to 61,000 triangles (a bell crank, a gripper
finger, a sensor mount, a hook, an arm link, a motor mount) were the check:
where patches only shared their sides they met at 3.3 degrees in the middle
of the bell crank's joints and under 0.1 on 0.1% of their length; now 97% of
it. What is left is where the mesh itself has a crease under CREASE.
The closest-point grid's samples are checked on a known lattice,
a collapsed edge and the Carrera assembly against the array calculation.
"""
from __future__ import annotations

import numpy as np

from . import gpatch

__all__ = ["coarsen", "label", "smooth_brep", "surfaces"]

TOL = 0.005          # mm: a vertex this close to an exact surface lies on it
PATCHES = 2000       # organic triangles to start the layout from (two make one patch; refined where it misses)
RAY_MAX = 3.0        # mm: farthest a patch point is pulled along its normal onto the surface
CREASE = 40.0        # degrees: organic faces meeting sharper than this are separate smooth regions
SEW = 0.01           # mm: sewing tolerance (exact faces' seams sit within TOL of the patches')
ASPECT = 0.1         # least 2*area / longest edge^2 of a patch (equilateral 0.87)
LEAN = 0.5           # least cosine between a patch's plane and the surface normal at its corners
BULGE = 0.5 * np.tan(0.5 * np.arccos(LEAN))   # how far an arc whose ends lean that much rises over its chord
REFINE = 0.07        # mm: a patch or edge missing the mesh by more is split
REFINE_ROUNDS = 8
ROWS = np.array([1.0, 1.5, 2.0, 2.5])   # mesh edges in from a crease where the normal beside it is read
CALM = 0.3            # of what _across allows a patch: a layout edge may be turned to a place this flat
KINK = 1.0            # degrees: a patch turned further off its neighbours' normals is split (what classa.py calls a visible kink)
SIDE = 100            # times a side counts against a spoke in how the surface turns at its midpoint: it is already laid
FLAT = 160.0         # degrees: widest corner of a patch
MIN_SPLIT = 0.3      # mm: shortest edge that splits
ISLAND = 1.0         # mm^2: label regions smaller than this, inside one other region, join it
NEEDLE = 0.05        # mm: a triangle this low over its longest side
TURN = 0.5           # least cosine between a coarsened face's normal and its old one


class Surf:
    """An exact surface piece: plane (point, normal, in-bounds test),
    cylinder (p0, axis, r, axial range) or sphere (center, r)."""

    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)

    def key(self):
        if self.kind == "plane":
            n = self.n if self.n[np.argmax(np.abs(self.n))] > 0 else -self.n
            return ("plane", *np.round(n, 6), round(float(self.p @ n), 5))
        if self.kind == "cylinder":
            a = self.axis if self.axis[np.argmax(np.abs(self.axis))] > 0 else -self.axis
            q = self.p0 - (self.p0 @ a) * a
            return ("cylinder", *np.round(a, 6), *np.round(q, 5), round(self.r, 5))
        return ("sphere", *np.round(self.c, 5), round(self.r, 5))

    def dist(self, P):
        if self.kind == "plane":
            return np.abs((P - self.p) @ self.n)
        if self.kind == "cylinder":
            d = P - self.p0
            t = d @ self.axis
            return np.abs(np.linalg.norm(d - t[:, None] * self.axis, axis=1) - self.r)
        return np.abs(np.linalg.norm(P - self.c, axis=1) - self.r)

    def normal(self, P):
        if self.kind == "plane":
            return np.broadcast_to(self.n, P.shape)
        if self.kind == "cylinder":
            d = P - self.p0
            d = d - (d @ self.axis)[:, None] * self.axis
            return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        d = P - self.c
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    def inside(self, P, tol=0.02):
        if self.kind == "plane" and self.box is not None:
            lo, hi = self.box
            return np.all((P >= lo - tol) & (P <= hi + tol), axis=1)
        if self.kind == "plane" and self.disk is not None:
            c, r0, r1 = self.disk
            d = np.linalg.norm(P - c - ((P - c) @ self.n)[:, None] * self.n, axis=1)
            return (d >= r0 - tol) & (d <= r1 + tol)
        if self.kind == "cylinder":
            t = (P - self.p0) @ self.axis
            return (t >= -tol) & (t <= self.length + tol)
        return np.ones(len(P), bool)

    def geom(self):
        from OCP.Geom import Geom_CylindricalSurface, Geom_Plane, Geom_SphericalSurface
        from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

        if self.kind == "plane":
            return Geom_Plane(gp_Pnt(*map(float, self.p)), gp_Dir(*map(float, self.n)))
        if self.kind == "cylinder":
            return Geom_CylindricalSurface(gp_Ax3(gp_Pnt(*map(float, self.p0)), gp_Dir(*map(float, self.axis))),
                                           float(self.r))
        return Geom_SphericalSurface(gp_Ax3(gp_Pnt(*map(float, self.c)), gp_Dir(0, 0, 1)), float(self.r))



def _reps(tri, s):
    """Points on every triangle no farther than `s` from any point of it
    (a lattice of spacing s in the triangle's own frame, kept inside it,
    and every side sampled at s), and the triangle each belongs to. A
    sliver L long gets about 2 L / s of them where splitting it into
    triangles no longer than s gives (L / s)^2."""
    from .closestjit import _fill_halves, _fill_lattice, centroid_radii

    # Classify once and keep the original order within each group.
    cen, radius = centroid_radii(tri)
    small = radius <= s
    if small.all():
        return cen, np.arange(len(tri))
    # Cutting through the midpoints gives four triangles at half
    # scale. Each lies within s of its centroid if the parent fits 2s.
    compact = radius <= 2.0 * s
    half = np.flatnonzero(~small & compact)
    large = np.flatnonzero(~compact)
    small = np.flatnonzero(small)
    prefix = len(small) + 4 * len(half)
    size = prefix
    if len(large):
        capacity, frame = _lattice_frame(tri[large], s)
        size += capacity
    points = np.empty((size, 3))
    owner = np.empty(size, np.int64)
    points[:len(small)] = cen[small]
    owner[:len(small)] = small
    if len(half):
        _fill_halves(tri, half, points[len(small):prefix], owner[len(small):prefix])
    if len(large):
        size = prefix + _fill_lattice(large, frame, points[prefix:], owner[prefix:])
    return points[:size], owner[:size]


def _lattice_axes_numpy(tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    # the frame along the longest side
    sides = np.stack([b - a, c - b, a - c], 1)
    ln = np.linalg.norm(sides, axis=2)
    r = np.argmax(ln, axis=1)
    o = tri[np.arange(len(tri)), r]
    e = sides[np.arange(len(tri)), r]
    opp = tri[np.arange(len(tri)), (r + 2) % 3]
    L = np.maximum(np.linalg.norm(e, axis=1), 1e-300)
    u = e / L[:, None]
    xo = ((opp - o) * u).sum(1)
    w = (opp - o) - xo[:, None] * u
    Hh = np.linalg.norm(w, axis=1)
    w = w / np.maximum(Hh, 1e-300)[:, None]
    return sides, ln, o, u, w, L, Hh, xo


def _lattice_frame(tri, s):
    """Storage bound and local frames for triangles with centroid radius above 2s."""
    from . import closestjit

    axes = closestjit._lattice_axes(tri) if closestjit._compiled_triangles(tri) else None
    if axes is None:
        # Replay exceptional arithmetic under the caller's NumPy error policy.
        axes = _lattice_axes_numpy(tri)
    sides, ln, o, u, w, L, Hh, xo = axes
    nx = np.ceil(L / s).astype(np.int64) + 1
    ny = np.ceil(Hh / s).astype(np.int64) + 1
    m = np.ceil(ln / s).astype(np.int64) + 1
    # An out-of-range cast would give a negative loop bound and
    # silently omit a facet. Even a zero-length side has one site.
    if min(nx.min(), ny.min(), m.min()) < 1:
        raise ValueError("invalid triangle lattice dimensions")
    # Even valid dimensions can overflow the rectangle product or the
    # batch sum. Only use fixed-width arithmetic when a bound fits.
    limit = np.iinfo(np.intp).max // (3 * np.dtype(float).itemsize)
    if len(tri) * (int(nx.max()) * int(ny.max()) + 3 * int(m.max())) <= limit:
        capacity = int((nx * ny).sum() + m.sum())
    else:
        capacity = sum(int(x) * int(y) for x, y in zip(nx, ny)) + sum(map(int, m.flat))
        if capacity > limit:
            raise ValueError("triangle lattice exceeds addressable storage")
    return capacity, (tri, sides, o, u, w, L, Hh, xo, nx, ny, m)


def _closest(mesh, P, edge=0.5, k=16, index=False):
    """Closest points on a mesh to P and the normals there, exact: a
    uniform grid of `edge` mm cells, each triangle filed in the cells its
    `_reps` fall in (a sliver in the cells along it, not in its bounding
    box), searched ring by ring out from each point until no unsearched
    cell can hold a closer triangle (closestjit.Grid); the rare point that
    is still unsure after 64 rings is searched out to the whole grid. (It used to
    split the mesh to `edge` and try the k nearest centroids: an exact
    boolean's or a CAD flat's slivers split as a quadtree, (length /
    edge)^2 triangles each, 6.8 million and a gigabyte on an optimized
    lid, and the nearest centroids missed the closest triangle by up to
    0.07 mm.) `k` is no longer used. With `index`, the triangles too."""
    from . import closestjit

    cache = getattr(mesh, "_loadpath_closest", None)
    if cache is None or cache[0] != edge:
        tri = np.asarray(mesh.vertices, float)[np.asarray(mesh.faces, np.int64)]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
        grid = closestjit.Grid(tri, edge, adapt_cell=True) if closestjit.available() else None
        cache = (edge, tri, nrm, grid)
        mesh._loadpath_closest = cache
    _, tri, nrm, grid = cache
    P = np.asarray(P, float).reshape(-1, 3)
    if grid is not None:
        out, best, done = grid.closest(P)
        todo = np.flatnonzero(~done)
    else:
        out, best = np.empty_like(P), np.zeros(len(P), np.int64)
        todo = np.arange(len(P))
    if len(todo) and grid is not None:
        # far from the part: rings out to the whole grid
        o2, b2, _ = grid.closest(P[todo], max_ring=int(grid.dims.max()) + 1)
        out[todo], best[todo] = o2, b2
    elif len(todo):
        o2, b2 = _closest_cand(P[todo], tri, np.broadcast_to(np.arange(len(tri)), (len(todo), len(tri))))
        out[todo], best[todo] = o2, b2
    return (out, nrm[best], best) if index else (out, nrm[best])


def _closest_cand(P, tri, cand):
    from . import closestjit
    if closestjit.available():
        return closestjit.closest_k(P, tri, np.ascontiguousarray(cand))
    from .fields import _closest_on_triangles
    out, best = np.empty_like(P), np.zeros(len(P), np.int64)
    k = cand.shape[1]
    for j in range(0, len(P), 100_000):
        q = P[j:j + 100_000]
        c = cand[j:j + 100_000]
        T = tri[c]
        Q = np.repeat(q[:, None], k, axis=1).reshape(-1, 3)
        C = _closest_on_triangles(Q, T[:, :, 0].reshape(-1, 3), T[:, :, 1].reshape(-1, 3),
                                  T[:, :, 2].reshape(-1, 3)).reshape(len(q), k, 3)
        b = np.argmin(np.sum((C - q[:, None]) ** 2, axis=2), axis=1)
        r = np.arange(len(q))
        out[j:j + len(q)] = C[r, b]
        best[j:j + len(q)] = c[r, b]
    return out, best

def _shape_surfaces(shape, out):
    from .shapes import Box, Cylinder, Shell, Slot, Sphere, Union

    if isinstance(shape, Box):
        for a in range(3):
            n = np.zeros(3)
            n[a] = 1.0
            for at in (shape.lo, shape.hi):
                lo, hi = shape.lo.copy(), shape.hi.copy()
                lo[a] = hi[a] = at[a]
                out.append(Surf("plane", p=at.copy(), n=n.copy(), box=(lo, hi), disk=None))
    elif isinstance(shape, Cylinder):
        out.append(Surf("cylinder", p0=shape.p0.copy(), axis=shape.axis.copy(), r=shape.r, length=shape.length))
        if shape.r_inner > 0:
            out.append(Surf("cylinder", p0=shape.p0.copy(), axis=shape.axis.copy(), r=shape.r_inner,
                            length=shape.length))
        for c in (shape.p0, shape.p1):
            out.append(Surf("plane", p=c.copy(), n=shape.axis.copy(), box=None, disk=(c.copy(), shape.r_inner, shape.r)))
    elif isinstance(shape, Slot):
        for s in shape.ends():
            _shape_surfaces(s, out)
        half = np.array([shape.span, shape.r, 0.5 * shape.length])
        for a in ((1, 2) if shape.span > 0 else ()):         # its flat sides, and its two faces between the round ends
            e = np.where(np.arange(3) == a, 0.0, half) @ np.abs(shape.R)
            for at in (shape.center - half[a] * shape.R[a], shape.center + half[a] * shape.R[a]):
                out.append(Surf("plane", p=at, n=shape.R[a].copy(), box=(at - e, at + e), disk=None))
    elif isinstance(shape, Sphere):
        out.append(Surf("sphere", c=np.asarray(shape.center, float), r=float(shape.r)))
    elif isinstance(shape, Union):
        for s in shape.shapes:
            _shape_surfaces(s, out)
    elif isinstance(shape, Shell):
        for s in (shape.outer, shape.inner, shape.clip):
            if s is not None:
                _shape_surfaces(s, out)
    return out


def drawn_cylinders(study):
    """Every cylinder drawn in the study's kept and kept-out regions, however
    deep in a union or a cut. A plan's exact leaves hold only the regions
    that are exact shapes whole: screw holes less an imported pad's mesh
    reach the part as that mesh's facets, and nothing said they were round
    (the step-import tutorial's four M3 holes)."""
    from .shapes import Boolean, Cylinder, Union

    out, todo = [], [r.shape for r in (*study.preserve, *study.keep_out)]
    while todo:
        q = todo.pop()
        if isinstance(q, Cylinder):
            out.append(q)
        elif isinstance(q, Boolean):
            todo += q.parts
        elif isinstance(q, Union):
            todo += q.shapes
    return out


def drawn_planes(study):
    """The flat faces of every mesh drawn in the study's kept and kept-out regions (an imported pad, the body of a motor a
    bracket is cut round): each set of coplanar facets that the mesh turns away from at a crease on every side. A plan's
    exact leaves know shapes only, so a face cut by such a mesh came out in as many patches as its triangles asked."""
    from .shapes import Boolean, MeshShape, Union

    out, todo = [], [r.shape for r in (*study.preserve, *study.keep_out)]
    while todo:
        q = todo.pop()
        if isinstance(q, (Boolean, Union)):
            todo += q.parts if isinstance(q, Boolean) else q.shapes
        elif isinstance(q, MeshShape):
            m = q.mesh
            turn, pairs = np.degrees(m.face_adjacency_angles), m.face_adjacency
            part = np.full(len(m.faces), -1)
            for k, f in enumerate(m.facets):
                part[f] = k
            part[part < 0] = len(m.facets) + np.arange(int((part < 0).sum()))      # (a face of one triangle)
            a, b = part[pairs].T
            soft = np.unique(np.r_[a, b][np.tile((a != b) & (turn < CREASE), 2)])
            first = np.unique(part, return_index=True)
            for k, i in zip(*first):
                if k in soft:
                    continue
                P = m.triangles[part == k].reshape(-1, 3)
                out.append(Surf("plane", p=P[0].copy(), n=np.array(m.face_normals[i], float), box=(P.min(0), P.max(0)), disk=None))
    return out


def one_flat(mesh, surfs, gap=2 * SEW):
    """Parallel flats that meet in a step no higher than the sewing can tell (`gap`) made one: (mesh, surfs, {key of the
    plane: faces to label with it}). A motor body drawn 0.01 mm off the face of the pad beside it leaves such a step: its
    two edges are one edge to the sewing, and the solid came out open there. The flat on the later surface moves by the
    step onto the earlier one (a plan's own face comes before one read from a mesh); flats that don't meet stay put."""
    planes = [(k, s) for k, s in enumerate(surfs) if s.kind == "plane"]
    pairs = [(p, k) for j, (k, s) in enumerate(planes) for _, p in planes[:j]
             if abs(p.n @ s.n) > 1 - 1e-9 and p.key() != s.key() and abs((s.p - p.p) @ p.n) <= gap]
    if not pairs:
        return mesh, surfs, {}
    import trimesh

    V, E, F = np.array(mesh.vertices, float), np.asarray(mesh.edges_unique), np.asarray(mesh.faces)
    surfs, flat, moved = list(surfs), {}, {}
    for p, k in pairs:
        s = surfs[k]
        if k in moved:
            continue
        on, base = (s.dist(V) < TOL) & s.inside(V), (p.dist(V) < TOL) & p.inside(V)
        on &= ~base
        if not ((on[E[:, 0]] & base[E[:, 1]]) | (on[E[:, 1]] & base[E[:, 0]])).any():
            continue
        V[on] -= ((V[on] - p.p) @ p.n)[:, None] * p.n
        surfs[k] = Surf("plane", p=p.p, n=p.n * np.sign(p.n @ s.n), box=s.box, disk=s.disk)
        moved[k] = True
        # the step's own faces have no height left, so no normal to be known by
        flat.setdefault(p.key(), []).append(np.flatnonzero((on | base)[F].all(axis=1) & on[F].any(axis=1)))
    if not moved:
        return mesh, surfs, {}
    return trimesh.Trimesh(V, F, process=False), surfs, {q: np.unique(np.concatenate(f)) for q, f in flat.items()}


def surfaces(plan):
    """The exact surfaces of a CSG plan's exact leaves, one per distinct
    plane, cylinder or sphere (pieces of one plane share it)."""
    from .sharp import Exact, _leaves

    out = []
    for lf in _leaves(plan):
        if isinstance(lf, Exact):
            _shape_surfaces(lf.shape, out)
    return out


def label(mesh, surfs, tol=TOL):
    """Per face: 0 for organic, k + 1 for a face lying on surfs[k] (all three
    corners within `tol`, inside its bounds, normal along the surface's).
    Surfaces with the same geometry share a label."""
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    C = V[F].mean(axis=1)
    fn = np.asarray(mesh.face_normals)
    lab = np.zeros(len(F), np.int64)
    best = np.full(len(F), np.inf)
    keys = {}
    T = V[F]
    high = 2.0 * np.asarray(mesh.area_faces) / np.maximum(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(axis=1), 1e-12)
    for k, s in enumerate(surfs):
        lk = keys.setdefault(s.key(), k + 1)
        dv = s.dist(V)
        ok = (dv < max(tol, getattr(s, "within", None) or 0.0)) & s.inside(V)
        on = ok[F].all(axis=1)
        if not on.any():
            continue
        i = np.flatnonzero(on)
        para = np.abs(np.einsum("ij,ij->i", fn[i], s.normal(C[i]))) > getattr(s, "lean", 0.995)
        if hasattr(s, "onto"):                               # (a needle with its corners on a round says nothing by its normal)
            para |= high[i] < NEEDLE
        i = i[para]
        d = dv[F[i]].sum(axis=1)
        better = d < best[i]
        lab[i[better]] = lk
        best[i[better]] = d[better]
    return lab


def creases(mesh, lab, O, angle=CREASE):
    """Organic faces (label 0) split into smooth regions at creases (faces
    meeting at more than `angle` degrees), labelled O, O + 1, ...: a patch
    must not round over a sharp edge of the field."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    org = lab == 0
    A = np.asarray(mesh.face_adjacency)
    keep = org[A[:, 0]] & org[A[:, 1]] & (np.asarray(mesh.face_adjacency_angles) < np.radians(angle))
    n = len(lab)
    G = sp.coo_matrix((np.ones(keep.sum()), (A[keep, 0], A[keep, 1])), shape=(n, n))
    _, comp = connected_components(G, directed=False)
    out = lab.copy()
    _, ids = np.unique(comp[org], return_inverse=True)
    out[org] = O + ids
    return out


def peninsulas(mesh, lab, O, rounds=4):
    """Exact faces poking into the organic body (two of their three
    neighbours organic, of one region) turn organic: a seam that juts out
    and back makes a face boundary cross itself."""
    A = np.asarray(mesh.face_adjacency)
    lab = lab.copy()
    for _ in range(rounds):
        nb = [[] for _ in range(len(lab))]
        for x, y in A:
            nb[x].append(y)
            nb[y].append(x)
        flip = []
        for f in np.flatnonzero(lab < O):
            other = [lab[g] for g in nb[f] if lab[g] != lab[f]]
            if len(other) >= 2 and other[0] >= O and all(o == other[0] for o in other):
                flip.append((f, other[0]))
        if not flip:
            break
        for f, l in flip:
            lab[f] = l
    return lab


def islands(mesh, lab, area=ISLAND, surfs=None, tol=0.02):
    """Small label regions (under `area` mm^2) wholly surrounded by one other
    label take that label: a sliver of organic faces inside a flat face (its
    normals too noisy for label()) would cut a slit into the plane."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    A = np.asarray(mesh.face_adjacency)
    fa = np.asarray(mesh.area_faces)
    n = len(lab)
    for _ in range(3):
        same = lab[A[:, 0]] == lab[A[:, 1]]
        G = sp.coo_matrix((np.ones(same.sum()), (A[same, 0], A[same, 1])), shape=(n, n))
        nc, comp = connected_components(G, directed=False)
        ca = np.bincount(comp, fa, minlength=nc)
        small = ca < area
        if not small.any():
            break
        d = ~same
        a, b = A[d, 0], A[d, 1]
        # neighbour labels of each small component
        cs = np.r_[comp[a], comp[b]]
        nb = np.r_[lab[b], lab[a]]
        m = small[cs]
        cs, nb = cs[m], nb[m]
        if not len(cs):
            break
        K = int(lab.max()) + 1
        u = np.unique(cs.astype(np.int64) * K + nb)
        uc, ul = u // K, u % K
        cnt = np.bincount(uc, minlength=nc)
        one = np.full(nc, -1)
        one[uc[cnt[uc] == 1]] = ul[cnt[uc] == 1]
        flip = small & (one >= 0)
        if surfs:                    # onto an exact surface only if the island lies on it
            V = np.asarray(mesh.vertices, float)
            F = np.asarray(mesh.faces)
            for c in np.flatnonzero(flip):
                t = int(one[c])
                if t in surfs:
                    P = V[F[comp == c].ravel()]
                    if surfs[t].dist(P).max() > tol:
                        flip[c] = False
        if not flip.any():
            break
        f = flip[comp]
        lab = lab.copy()
        lab[f] = one[comp[f]]
    return lab


def _vertex_sets(F, lab, n):
    K = int(lab.max()) + 1 if len(lab) else 1
    pairs = np.unique(F.ravel().astype(np.int64) * K + np.repeat(lab, 3))
    v, l = pairs // K, pairs % K
    nl = np.bincount(v, minlength=n)
    h = np.zeros(n)
    rnd = np.random.default_rng(7).random(K) + 1.0
    np.add.at(h, v, rnd[l])
    one = np.full(n, -1)
    one[v[nl[v] == 1]] = l[nl[v] == 1]
    return K, pairs, nl, h, one


def needles(CV, F, lab, cuts, O):
    """Coarse triangles whose long side runs past their own third corner, before the sides in `cuts` ({(a, b): (point,
    length, the triangle either side)}) are cut: cut there, the new vertex fell on that corner and the patches either side
    lay on each other (the arm link's smooth STEP was no solid). Returns (faces, labels, cuts not to make): the long side
    goes to the other diagonal, or, on a seam of two organic regions, the triangle joins the region across it, since the
    seam through its corner leaves it nothing of its own."""
    F, lab, gone, used = F.copy(), lab.copy(), set(), set()
    M = int(F.max()) + 1
    have = {int(min(f[k], f[k - 1])) * M + int(max(f[k], f[k - 1])) for f in F for k in range(3)}
    for e, (q, length, *ts) in cuts.items():
        c, d = (next(int(x) for x in F[t] if x not in e) for t in ts) if not used & set(ts) else (-1, -1)
        if c == d:
            continue
        off = np.linalg.norm(CV[[c, d]] - q, axis=1)
        k = int(np.argmin(off))
        if lab[ts[0]] != lab[ts[1]]:
            if off[k] < 1e-9 and min(lab[ts[0]], lab[ts[1]]) >= O:
                lab[ts[k]] = lab[ts[1 - k]]
                gone.add(e)
        elif off[k] < ASPECT * length:
            gone.add(e)
            if min(c, d) * M + max(c, d) in have:
                continue
            a, b = e
            f = [int(x) for x in F[ts[0]]]
            if f[(f.index(a) + 1) % 3] != b:
                a, b = b, a
            F[ts[0]], F[ts[1]] = [c, a, d], [c, d, b]
            have.add(min(c, d) * M + max(c, d))
            used |= set(ts)
    return F, lab, gone


def round_out(mesh, CV, F, lab, O, passes=6, own=None):
    """The organic coarse triangles rounder: an edge between two of one region goes to the other diagonal where the worse
    of the pair gets rounder and neither cuts further through the material (_across; `own`, the regions' own faces). Cutting sides leaves fans of
    needles, and a patch on a needle runs its two directions nearly together: its normal there is anybody's guess, tens
    of degrees off in a zebra."""
    F = F.copy()

    def grade(T):
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        # a triangle turned over, or on edge, is no better than none
        q = np.einsum("ij,ij->i", n, _closest(mesh, T.mean(axis=1))[1])
        q /= np.maximum(((T - np.roll(T, 1, axis=1)) ** 2).sum(axis=2).max(axis=1), 1e-300)
        return q.reshape(-1, 2).min(axis=1)

    for _ in range(passes):
        E, key, f0, f1 = _edge_faces(F)
        M = int(F.max()) + 1
        ok = (lab[f0] == lab[f1]) & (lab[f0] >= O)
        e, t, u = E[ok], f0[ok], f1[ok]
        c, d = (F[x][(F[x] != e[:, :1]) & (F[x] != e[:, 1:])] for x in (t, u))
        free = (c != d) & ~np.isin(np.minimum(c, d) * M + np.maximum(c, d), key)
        e, t, u, c, d = e[free], t[free], u[free], c[free], d[free]
        on = F[t, (np.argmax(F[t] == e[:, :1], axis=1) + 1) % 3] == e[:, 1]
        a, b = np.where(on, e[:, 0], e[:, 1]), np.where(on, e[:, 1], e[:, 0])
        new = np.stack([np.stack([c, a, d], axis=1), np.stack([c, d, b], axis=1)], axis=1)
        was = np.stack([F[t], F[u]], axis=1)
        gain = grade(CV[new].reshape(-1, 3, 3)) - grade(CV[was].reshape(-1, 3, 3))
        k = np.flatnonzero(gain > 0.05)
        if not len(k):
            break
        lk = None if own is None else np.repeat(lab[t[k]], 2)
        c0, c1 = (_across(own or mesh, CV[x[k]].reshape(-1, 3, 3), lk).reshape(-1, 2).max(axis=1) for x in (was, new))
        k = k[(c1 < CALM) | (c1 <= c0)]
        used, pairs, done = set(), set(), 0
        for i in k[np.argsort(-gain[k])]:
            p = (min(c[i], d[i]), max(c[i], d[i]))
            if t[i] in used or u[i] in used or p in pairs:
                continue
            F[t[i]], F[u[i]] = new[i]
            used |= {t[i], u[i]}
            pairs.add(p)
            done += 1
        if not done:
            break
    return F


def tilt(mesh, C):
    """What a reflection shows of the patches C and their distance does not:
    the angle 99% and 99.9% of their area keeps within of the mesh's normals,
    the worst of it that is at least 0.1 mm^2 in one patch and where that
    is, and the area over 10 degrees off. 1 to 2 degrees are the mesh's own
    facets."""
    a, w = lean(mesh, C)
    o = np.argsort(a, axis=None)
    c = np.cumsum(w.ravel()[o])
    at = lambda q: round(float(a.ravel()[o[min(np.searchsorted(c, q * c[-1]), len(o) - 1)]]), 2)
    k = np.argsort(-a, axis=1)                      # each patch's angle with 0.1 mm^2 of it further off
    more = np.cumsum(np.take_along_axis(w, k, axis=1), axis=1) >= 0.1
    worst = np.where(more.any(axis=1), np.take_along_axis(a, np.take_along_axis(k, more.argmax(axis=1)[:, None], axis=1), axis=1)[:, 0], 0.0)
    i = int(worst.argmax())
    return {"p99": at(0.99), "p999": at(0.999), "max": round(float(worst[i]), 1), "at": [round(float(x), 1) for x in C[i].mean(axis=(0, 1))],
            "over10mm2": round(float(w[a > 10].sum()), 2), "mm2": round(float(w.sum()), 1)}


def longest(CV, v):
    """The longest side (a < b) of the triangle v."""
    return max(((min(v[k], v[k - 1]), max(v[k], v[k - 1])) for k in range(3)),
               key=lambda e: float(np.sum((CV[e[0]] - CV[e[1]]) ** 2)))


def cut_long(split, CV, F, faces, may):
    """The sides to cut, and with them the longest side of every triangle one
    of them is a side of (Rivara's rule): cut only across another side, round
    after round, a triangle's angles close up to needles, and a patch on a
    needle, its two directions all but one, turns tens of degrees off the
    surface between its sides. faces(side) -> its two triangles; may(t, side):
    whether triangle t can have that side cut."""
    split, todo = set(split), list(split)
    while todo:
        for t in faces(todo.pop()):
            e = longest(CV, [int(v) for v in F[t]])
            if e not in split and may(t, e):
                split.add(e)
                todo.append(e)
    return split


def lean(mesh, C, q=5):
    """(angles, areas), (m, q * q) each: how far Bezier patches C (m, n, n, 3)
    lean off the mesh at points spread over them, in degrees, and the area
    each point stands for. The angle is to the nearest normal among the
    faces round the closest point, so either side of a crease will do."""
    from math import comb

    d = C.shape[1] - 1
    t = (np.arange(q) + 0.5) / q
    bern = lambda d: np.array([[comb(d, j) * x ** j * (1 - x) ** (d - j) for j in range(d + 1)] for x in t])
    B, G = bern(d), d * bern(d - 1)
    X = np.einsum("ua,nabk,vb->nuvk", B, C, B).reshape(-1, 3)
    n = np.cross(np.einsum("ua,nabk,vb->nuvk", G, np.diff(C, axis=1), B), np.einsum("ua,nabk,vb->nuvk", B, np.diff(C, axis=2), G)).reshape(-1, 3)
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-300)[:, None]
    _, _, f = _closest(mesh, X, index=True)
    # poles laid the other way round: sewing turns the face, so turn it here
    way = (np.einsum("nj,nj->n", n, mesh.face_normals[f]) * area).reshape(len(C), -1).sum(axis=1)
    n *= np.repeat(np.where(way < 0, -1.0, 1.0), q * q)[:, None]
    near = mesh.vertex_faces[mesh.faces[f]].reshape(len(f), -1)
    cos = np.where(near >= 0, np.einsum("nkj,nj->nk", mesh.face_normals[near], n), -1.0).max(axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))).reshape(len(C), -1), area.reshape(len(C), -1) / q ** 2


def _edge_faces(F):
    """(edges a<b, face on each side): closed manifold, so each edge has two."""
    a = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    b = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    f = np.tile(np.arange(len(F)), 3)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * (int(F.max()) + 1) + hi
    o = np.argsort(key, kind="stable")
    key, f = key[o], f[o]
    first = np.r_[True, key[1:] != key[:-1]]
    i = np.flatnonzero(first)
    j = i + 1
    j = np.minimum(j, len(key) - 1)
    E = np.stack([lo[o][i], hi[o][i]], axis=1)
    return E, key[i], f[i], f[j]


def coarsen(mesh, lab, patches=PATCHES, curved=None, surfs=None, O=None, progress=None):
    """The labelled mesh coarsened until about `patches` organic triangles
    remain and the exact regions are as coarse as their seams allow. Returns
    (vertex indices into the mesh, faces, labels)."""
    from .decimate import decimate

    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, np.int64)
    st = {}
    rng = np.random.default_rng(0)
    if O is None:                   # labels from O up are organic (0 alone, by default)
        O = 0
    if curved is None:
        curved = np.zeros(int(lab.max()) + 1, bool)

    def allow(E, Fc, lb):
        K, pairs, nl, h, one = _vertex_sets(Fc, lb, int(Fc.max()) + 1)
        a, b = E[:, 0], E[:, 1]
        a_in_b = (nl[a] == 1) & np.isin(b * K + one[a], pairs)
        b_in_a = (nl[b] == 1) & np.isin(a * K + one[b], pairs)
        ok = a_in_b | b_in_a
        # along a seam: both ends on the same two surfaces, the edge between
        # them, or one end where the seam ends: a stray seam vertex 0.1 mm
        # short of a corner put a needle beside it
        both2 = ((nl[a] == 2) & (nl[b] == 2) & (h[a] == h[b])) | ((np.minimum(nl[a], nl[b]) == 2) & (np.maximum(nl[a], nl[b]) > 2))
        if both2.any():
            _, key, f0, f1 = _edge_faces(Fc)
            kq = np.minimum(a, b).astype(np.int64) * (int(Fc.max()) + 1) + np.maximum(a, b)
            pos = np.clip(np.searchsorted(key, kq), 0, len(key) - 1)
            seam = (key[pos] == kq) & (lb[f0[pos]] != lb[f1[pos]])
            ok |= both2 & seam
        # organic triangles: stop at the budget
        org = (one[a] >= O) | (one[b] >= O)
        n_org = int((lb >= O).sum())
        room = max(0, (n_org - int(patches)) // 2)
        oi = np.flatnonzero(ok & org)
        if len(oi) > 4 * room:               # near the budget: a spread-out few, not a cluster
            ok[rng.choice(oi, len(oi) - 4 * room, replace=False)] = False
        st.update(nl=nl, one=one, K=K, pairs=pairs)
        return ok

    def place(W, a, b):
        nl, one, K, pairs = st["nl"], st["one"], st["K"], st["pairs"]
        a_in_b = (nl[a] == 1) & np.isin(b * K + one[a], pairs)
        return np.where((a_in_b | ((nl[a] == 2) & (nl[b] > 2)))[:, None], W[b], W[a])

    from scipy.spatial import cKDTree

    tree = cKDTree(V)

    def shape(T, lb):
        e = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], axis=1)
        n = np.cross(e[:, 0], -e[:, 2])
        area2 = np.linalg.norm(n, axis=1)
        q = area2 / np.maximum((e ** 2).sum(axis=2).max(axis=1), 1e-300)
        n = n / np.maximum(area2[:, None], 1e-300)
        return q, np.einsum("kj,kcj->kc", n, own.normals(T, lb)).min(axis=1)

    def quality(Told, Tnew, lb):
        """No slivers, and no patch leaning far off the surface at its
        corners (a big patch over a tight bend fills badly), unless it was
        already that bad. Exact faces merge back whole: any shape will do."""
        q0, l0 = shape(Told, lb)
        q1, l1 = shape(Tnew, lb)
        organic = ((q1 > ASPECT) | (q1 >= q0)) & ((l1 > LEAN) | (l1 >= l0))
        # nor one cutting through the material, from one face of a thin wall
        # to the other: its corners can all lean right
        i = np.flatnonzero(organic & (lb >= O))
        if len(i):
            c = _across(own, Tnew[i], lb[i])
            organic[i] = (c < 1.0) | (c <= _across(own, Told[i], lb[i]))
            # nor one reaching over the region beside it: on a strip narrower than its curved seam's chord rises, such
            # patches fold over the flat face next to them, and splitting them made more
            i = i[organic[i]]
            c = _beside(mesh, lab, Tnew[i], lb[i])
            k = np.flatnonzero(c)
            organic[i[k]] = c[k] <= _beside(mesh, lab, Told[i[k]], lb[i[k]])
        bend = (l1 > LEAN) | (l1 >= l0)             # a bore's triangle: under ~60 degrees of arc
        return np.where(lb >= O, organic, np.where(curved[np.minimum(lb, len(curved) - 1)], bend, True))

    import trimesh

    own = _Regions(mesh, lab)
    org = trimesh.Trimesh(V, F[lab >= O], process=False) if (lab >= O).any() else None
    W, Fc, lb = V, F, np.asarray(lab)
    passes = 6
    for _ in range(60):
        before = len(Fc)
        W, Fc, stats, _ = decimate(W, Fc, None, 0.0, 1.0, max_passes=passes, min_gain=0.0, progress=progress,
                                   place=place, turn=TURN, labels=lb, allow=allow, max_reject=40, quality=quality)
        lb = stats["labels"]
        if (lb >= O).sum() <= patches or (len(Fc) > 0.995 * before and passes >= 40):
            break
        if len(Fc) > 0.95 * before:
            # the shortest edges go first, and here they are ones that may not: each has to fail a few times before
            # the longer ones round it get their turn (a motor mount stuck at 7,000 triangles of 1 mm that way)
            passes *= 2
        W = _relax(W, Fc, lb, org, surfs or {}, O, own)
        Fc = round_out(mesh, W, Fc, lb, O, own=own)
    Fc = round_out(mesh, W, Fc, lb, O, own=own)
    # which coarse vertices still sit on one of the mesh's vertices (seams, corners)
    d, vid = tree.query(W)
    vid[d > 1e-9] = -1
    return W, vid, Fc, lb


class _Regions:
    """The mesh one label at a time. Beside a crease the nearest face is as
    likely the far side's, which leans off everything on this side: a
    triangle is held to its own region's faces."""

    def __init__(self, mesh, lab):
        self.mesh, self.lab, self.part = mesh, np.asarray(lab), {}
        self.tree = {}

    def of(self, k):
        import trimesh

        k = int(k)
        if k not in self.part:
            F = np.asarray(self.mesh.faces)[self.lab == k]
            self.part[k] = trimesh.Trimesh(*_used(np.asarray(self.mesh.vertices), F), process=False) if len(F) else self.mesh
        return self.part[k]

    def closest(self, P, lb):
        """`_closest` of points (k, c, 3), the k-th row on region lb[k]."""
        q, n = np.empty(P.shape), np.empty(P.shape)
        for k in np.unique(lb):
            i = lb == k
            a, b = _closest(self.of(k), P[i].reshape(-1, 3))
            q[i], n[i] = a.reshape(P[i].shape), b.reshape(P[i].shape)
        return q, n

    def normals(self, T, lb):
        """The vertex normals of region lb[k] at the corners of triangle k: the nearest vertex's."""
        from scipy.spatial import cKDTree

        n = np.empty(T.shape)
        for k in np.unique(lb):
            i, m = lb == k, self.of(k)
            if int(k) not in self.tree:
                self.tree[int(k)] = cKDTree(m.vertices)
            n[i] = np.asarray(m.vertex_normals)[self.tree[int(k)].query(T[i].reshape(-1, 3))[1]].reshape(-1, 3, 3)
        return n


def _used(V, F):
    v, i = np.unique(F, return_inverse=True)
    return V[v], i.reshape(-1, 3)


def _across(own, T, lb=None):
    """How far each triangle, of region lb, cuts through the material instead
    of lying on the surface, 1 at the most a patch follows: the surface
    (`own`, _Regions; or a mesh, all of it, and no lb) nearest the middle of it or of a side leans off it by
    LEAN, or is as far off as an arc whose ends lean that much rises."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    P = np.concatenate([0.5 * (T + np.roll(T, -1, axis=1)), T.mean(axis=1)[:, None]], axis=1)
    q, m = own.closest(P, lb) if lb is not None else (x.reshape(P.shape) for x in _closest(own, P.reshape(-1, 3)))
    d = np.linalg.norm(q - P, axis=2).max(axis=1)
    lean = np.einsum("kcj,kj->kc", m, n).min(axis=1)
    long = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2).max(axis=1)
    return np.maximum((1.0 - lean) / (1.0 - LEAN), d / np.maximum(BULGE * long, 1e-300))


def _beside(mesh, lab, T, lb):
    """How many of four points inside each triangle have a face of some other
    region than its own nearest to them."""
    if not len(T):
        return np.zeros(0, int)
    P = np.einsum("pc,kcj->kpj", np.array([[1, 1, 1], [3, 1, 1], [1, 3, 1], [1, 1, 3]]) / np.array([3, 5, 5, 5])[:, None], T)
    _, _, f = _closest(mesh, P.reshape(-1, 3), index=True)
    return (np.asarray(lab)[f].reshape(-1, 4) != np.asarray(lb)[:, None]).sum(axis=1)


def _relax(W, F, lb, org, surfs, O, own, rounds=2, step=0.5):
    """Even out the patch layout: each vertex inside one region moves halfway
    to its neighbours' average, back onto its surface (the organic mesh, or
    its exact surface). Seam and corner vertices stay put."""
    import trimesh

    n = len(W)
    _, _, nl, _, one = _vertex_sets(F, lb, n)
    free = (nl == 1)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    W = W.copy()
    for _ in range(rounds):
        was = W.copy()
        S = np.zeros_like(W)
        c = np.zeros(n)
        np.add.at(S, E[:, 0], W[E[:, 1]])
        np.add.at(c, E[:, 0], 1)
        A = S / np.maximum(c, 1)[:, None]
        T = W + step * (A - W)
        o = free & (one >= O)
        if org is not None and o.any():
            cp, cn = _closest(org, T[o])
            vn = trimesh.Trimesh(W, F, process=False).vertex_normals[o]
            ok = np.einsum("ij,ij->i", cn, vn) > 0.5
            idx = np.flatnonzero(o)
            W[idx[ok]] = cp[ok]
        for k, sf in surfs.items():
            e = free & (one == k)
            if e.any():
                W[e] = _onto(sf, T[e])
        if org is not None:                     # not where it pulls a triangle through the material
            i = np.flatnonzero(lb >= O)
            c = _across(own, W[F[i]], lb[i])
            back = i[(c >= 1.0) & (c > _across(own, was[F[i]], lb[i]))]
            W[F[back].ravel()] = was[F[back].ravel()]
    return W


def _graph(mesh, mask_v=None, mask_e=None):
    import scipy.sparse as sp

    E = np.asarray(mesh.edges_unique)
    w = np.linalg.norm(mesh.vertices[E[:, 0]] - mesh.vertices[E[:, 1]], axis=1)
    keep = np.ones(len(E), bool)
    if mask_v is not None:
        keep &= mask_v[E[:, 0]] & mask_v[E[:, 1]]
    if mask_e is not None:
        keep &= mask_e
    n = len(mesh.vertices)
    return sp.coo_matrix((w[keep], (E[keep, 0], E[keep, 1])), shape=(n, n)).tocsr()


def _path(G, a, b, limit):
    from scipy.sparse.csgraph import dijkstra

    d, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True, limit=limit)
    if not np.isfinite(d[b]):
        return None
    p = [b]
    while p[-1] != a:
        p.append(pred[p[-1]])
        if p[-1] < 0:
            return None
    return p[::-1]


def _fit(P, tol):
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.OCP.collections import Array1_gp_Pnt

    from .step import _pnt

    if len(P) > 40:                          # a long path: keep the ends, thin the middle
        i = np.unique(np.r_[np.linspace(0, len(P) - 1, 40).round().astype(int)])
        P = P[i]
    if len(P) == 2:
        P = np.vstack([P[0], P.mean(axis=0), P[1]])
    arr = Array1_gp_Pnt(1, len(P))
    for j, p in enumerate(P):
        arr.SetValue(j + 1, _pnt(p))
    return GeomAPI_PointsToBSpline(arr, 2, 5, GeomAbs_C2, tol).Curve()


def smooth_brep(mesh, plan, patches=PATCHES, order=gpatch.D, progress=None, drawn=(), most=None):
    """The part as an OpenCascade solid: exact faces on the plan's planes,
    cylinders and spheres, on the `drawn` shapes' cylinders and on any Surf among them, smooth
    B-spline patches elsewhere. Returns
    (solid, report). Raises if the construction fails, or if the layout still
    holds more than `most` organic triangles once coarsened."""
    import time

    import trimesh
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BezierSurface
    from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .step import _pnt, _volume

    t0 = time.time()
    surfs = surfaces(plan) if plan is not None else []
    for q in drawn:                                 # their walls: an end is only where a hole was drawn to
        surfs += [q] if isinstance(q, Surf) else [x for x in _shape_surfaces(q, []) if x.kind == "cylinder"]
    mesh, surfs, flat = one_flat(mesh, surfs)
    lab = label(mesh, surfs)
    keys = {}
    geo = {}
    for k, s in enumerate(surfs):
        lk = keys.setdefault(s.key(), k + 1)
        geo.setdefault(lk, s)
    for k, f in flat.items():
        lab[f] = keys[k]
    curved = np.zeros(int(lab.max()) + 1, bool)
    for lk, sf in geo.items():
        if lk < len(curved):
            curved[lk] = sf.kind != "plane"
    O = (max(geo) if geo else 0) + 1
    lab = islands(mesh, peninsulas(mesh, creases(mesh, lab, O), O))
    CV, vid, F, flab = coarsen(mesh, lab, patches, curved, geo, O)
    if most is not None and int((flab >= O).sum()) > most:
        raise RuntimeError(f"{int((flab >= O).sum())} patches to lay, more than the {most} facets that would do")
    # a coarse patch can end up an island inside another face (a sliver of the
    # body on a flat face): it joins that face
    flab = islands(trimesh.Trimesh(CV, F, process=False), flab, ISLAND, geo)
    V = np.asarray(mesh.vertices, float)
    t1 = time.time()

    # fine-mesh graphs for the paths
    fl = lab
    Ef, _, f0, f1 = _edge_faces(np.asarray(mesh.faces, np.int64))
    seam_e = fl[f0] != fl[f1]
    import scipy.sparse as sp

    CE, ckey, cf0, cf1 = _edge_faces(F)
    own = _Regions(mesh, lab)
    N = int(order) + 1                              # points per patch side
    # the whole surface is the target: a patch near a seam lands on the true
    # surface either side, and a demoted exact region (below) is patches too
    org_mesh = trimesh.Trimesh(V, np.asarray(mesh.faces), process=False)

    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector  # embreex: ~100x faster
    except ImportError:
        from trimesh.ray.ray_triangle import RayMeshIntersector

    rays = RayMeshIntersector(org_mesh)
    G1 = N - 1 == gpatch.D                          # patches held to one normal along every shared side
    cn = gpatch.surface_normals(V, np.asarray(mesh.faces, np.int64), lab) if G1 else None

    def normal_at(P):
        """The surface's normals at points on it, smooth across facets and
        one-sided at creases (the side the closest triangle is on)."""
        import trimesh.triangles as tt

        q, _, i = _closest(org_mesh, P, index=True)
        b = np.clip(tt.points_to_barycentric(org_mesh.triangles[i], q), 0, 1)
        b[~np.isfinite(b).all(axis=1)] = 1 / 3
        return gpatch.unit(np.einsum("nc,nck->nk", b, cn[i]))

    def pull(P, nrm, reach=None):
        """Points onto the organic surface along the patch normal (the nearer
        hit either way, where the surface faces the same way); else the
        closest point, where its normal agrees; else left where they are."""
        if not len(P):
            return P
        best = np.full(len(P), np.inf)
        out = P.copy()
        lim = np.full(len(P), RAY_MAX) if reach is None else np.minimum(reach, RAY_MAX)
        for sgn in (1.0, -1.0):
            loc, ri, ti = rays.intersects_location(P, sgn * nrm, multiple_hits=False)
            if not len(ri):
                continue
            d = np.linalg.norm(loc - P[ri], axis=1)
            ok = (np.einsum("ij,ij->i", org_mesh.face_normals[ti], nrm[ri]) > 0.3) & (d < lim[ri]) & (d < best[ri])
            out[ri[ok]] = loc[ok]
            best[ri[ok]] = d[ok]
        miss = ~np.isfinite(best)
        if miss.any():
            cp, cn = _closest(org_mesh, P[miss])
            idx = np.flatnonzero(miss)
            # where it faces the same way; else (a layout triangle wrapped
            # round a thin wall's edge, its normal side-on to the surface)
            # wherever it is within reach: a point left off the surface
            # drags its whole patch off
            ok = (np.einsum("ij,ij->i", cn, nrm[miss]) > 0.3) | (np.linalg.norm(cp - P[miss], axis=1) < lim[miss])
            out[idx[ok]] = cp[ok]
        return out

    def evenly(P, n):
        """Polylines (m, k, 3) at n even steps of length each."""
        m, k = P.shape[:2]
        d = np.concatenate([np.zeros((m, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), axis=1)], axis=1)
        t = d[:, -1:] * np.linspace(0, 1, n)
        i = np.clip((d[:, :, None] <= t[:, None]).sum(axis=1) - 1, 0, k - 2)
        r = np.arange(m)[:, None]
        w = np.clip((t - d[r, i]) / np.maximum(d[r, i + 1] - d[r, i], 1e-300), 0, 1)[..., None]
        return P[r, i] * (1 - w) + P[r, i + 1] * w

    def resample(P, n):
        return evenly(np.asarray(P, float)[None], n)[0]

    def drape(P, nrm, rounds=4):
        """Polylines (m, n, 3) between pairs of surface points onto the
        surface, evenly spaced: pulling a chord along one direction bunches
        its points up at a bend, and the gaps between them cut the corner."""
        P = np.array(P, float)
        m, n = P.shape[:2]
        R = np.repeat(np.asarray(nrm, float)[:, None], n - 2, axis=1).reshape(-1, 3)
        # the surface under a chord is never further from it than half its
        # length: a hit beyond is another sheet (a thin wall's far side)
        reach = np.repeat(0.5 * np.linalg.norm(P[:, -1] - P[:, 0], axis=1) + TOL, n - 2)
        for k in range(rounds + 1):
            P[:, 1:-1] = pull(P[:, 1:-1].reshape(-1, 3), R, reach).reshape(m, n - 2, 3)
            if k < rounds:
                P = evenly(P, n)
        return P

    kinks = [0]                                      # patches over KINK at the last refining round
    turned = [np.zeros(0)]                          # degrees each patch keeps off the shared normals
    laid = [None]                                   # the patches' poles

    def casteljau(C):
        """Poles of the two halves (t <= 1/2, t >= 1/2) of a Bezier curve."""
        L, R = [C[0]], [C[-1]]
        W = C.copy()
        for _ in range(N - 1):
            W = 0.5 * (W[:-1] + W[1:])
            L.append(W[0])
            R.append(W[-1])
        return np.array(L), np.array(R[::-1])

    grain = float(np.median(mesh.edges_unique_length))

    def net(poly, fl_edge, poles, along):
        """Curves and normals of the organic net (gpatch): `poles` and, on
        edges inside one smooth region, `along` filled in; both sides of an
        edge then hold to the same tangent planes."""
        reg = {}                                    # one normal per coarse vertex and region
        t, k = np.nonzero(flab[:, None] >= O + np.zeros((1, 3), int))
        v = F[t, k]
        c = CV[F[t]].mean(axis=1)
        # one-sided: read a little way into the triangle, on its own surface
        nn = normal_at(CV[v] + 0.02 * (c - CV[v]))
        # at a crease the mesh's first row of triangles is slivers, and their
        # normals swing tens of degrees from one to the next (the arm link's
        # boss: a ladder of ripples along it). Read past that row, and carried
        # back to the crease at the rate it turns there.
        rim = np.zeros(len(CV), bool)
        rim[CE[flab[cf0] != flab[cf1]].ravel()] = True
        r = np.flatnonzero(rim[v])
        if len(r):
            into = c[r] - CV[v[r]]
            far = np.linalg.norm(into, axis=1)
            x = np.minimum(grain * ROWS / np.maximum(far, 1e-9)[:, None], 0.5 * ROWS / ROWS[-1])
            S = np.stack([normal_at(CV[v[r]] + f[:, None] * into) for f in x.T], axis=1)
            w = x - x.mean(axis=1, keepdims=True)
            rate = np.einsum("mk,mkj->mj", w, S) / (w ** 2).sum(axis=1)[:, None]
            nn[r] = gpatch.unit(S.mean(axis=1) - rate * x.mean(axis=1)[:, None])
        key = v.astype(np.int64) * (int(flab.max()) + 1) + flab[t]
        uk, inv = np.unique(key, return_inverse=True)
        s = np.stack([np.bincount(inv, nn[:, j]) for j in range(3)], axis=1)
        rn = gpatch.unit(s)
        reg = {(int(q // (int(flab.max()) + 1)), int(q % (int(flab.max()) + 1))): j for j, q in enumerate(uk)}
        es = [e for e in poly if fl_edge[e]]
        la = {(int(a), int(b)): (int(flab[i]), int(flab[j])) for (a, b), i, j in zip(CE, cf0, cf1)}
        n = 2 * gpatch.K - 1
        P = np.empty((len(es), n, 3))
        size = np.array([len(poly[e]) for e in es], int)
        for k in np.unique(size):                  # those drawn with as many points, at once
            i = np.flatnonzero(size == k)
            P[i] = evenly(np.stack([poly[es[j]] for j in i]).astype(float), n)
        seam = np.array([la[e][0] != la[e][1] for e in es], bool)      # (none at all on a part that is exact all over)
        # where two seam edges run on through a vertex, one direction for both
        ends = {}
        for i in np.flatnonzero(seam):
            ends.setdefault(es[i][0], []).append((i, 0, P[i, 1] - P[i, 0]))
            ends.setdefault(es[i][1], []).append((i, 1, P[i, -2] - P[i, -1]))
        T = np.full((len(es), 2, 3), np.nan)
        for q, x in ends.items():
            if len(x) == 2:
                d0, d1 = (gpatch.unit(y[2]) for y in x)
                if d0 @ d1 < -np.cos(np.radians(CREASE)):
                    d = gpatch.unit(d0 - d1)
                    for y in x:
                        T[y[0], y[1]] = d
                    for lb in {b for y in x for b in la[es[y[0]]]}:
                        j = reg.get((q, lb))
                        if j is not None:
                            rn[j] = gpatch.unit(rn[j] - (rn[j] @ d) * d)
        E = np.full((len(es), 2, 3), np.nan)
        for i, e in enumerate(es):
            if not seam[i]:
                E[i] = rn[reg[(e[0], la[e][0])]], rn[reg[(e[1], la[e][0])]]
        C = gpatch.net_curves(P, E[:, 0], E[:, 1], T[:, 0], T[:, 1])
        ins = np.flatnonzero(~seam)
        if len(ins):
            Q = np.einsum("ni,mik->mnk", gpatch.bern(np.linspace(0, 1, n)), C[ins])
            S = normal_at(Q.reshape(-1, 3)).reshape(len(ins), n, 3)
            S[:, 0], S[:, -1] = E[ins, 0], E[ins, 1]
            # a crease counts towards the curvature on both its sides, and
            # keeps its own shape
            two = [(i, k) for i in np.flatnonzero(seam) for k in (0, 1) if (es[i][0], la[es[i]][k]) in reg]
            node = np.array([[reg[(q, la[es[i]][k])] for q in es[i]] for i, k in [(i, 0) for i in ins] + two])
            Ca = np.concatenate([C[ins], C[[i for i, _ in two]]])
            W = gpatch.corner_shape(node, rn, Ca, np.concatenate([S, np.full((len(two), n, 3), np.nan)]), points=P[ins])
            C[ins], end = gpatch.settle(C[ins], node[:len(ins)], rn, W)
            for i, x in zip(ins, gpatch.along(C[ins], S, end)):
                along[es[i]] = x
        poles.update(zip(es, C))

    def sheet(o, lines, poles, along):
        """The one smooth surface an odd triangle's three patches are laid on
        (None where its sides are not on one): each is small enough to take
        after the facets instead, and rippled."""
        none = np.full((2 * gpatch.K - 1, 3), np.nan)
        P = np.stack([gpatch.bern(np.linspace(0, 1, 13)) @ poles[e] for e in o[3]])
        sh = gpatch.Sheet(P, np.stack([along.get(e, none) for e in o[3]]), lines.reshape(-1, 3), cfn_of(o[1]), 0.5 * REFINE)
        return sh if sh.ok else None

    def cfn_of(f):
        return gpatch.unit(np.cross(CV[f[1]] - CV[f[0]], CV[f[2]] - CV[f[0]]))

    def spoke_net(lines, odd, poles, along, sheets):
        """The three curves from the middle of an odd triangle to its
        sides' midpoints, centre to side, and the normals along them."""
        n = 2 * gpatch.K - 1
        P = evenly(lines, n)
        def normals(Q):
            S = normal_at(Q.reshape(-1, 3)).reshape(Q.shape)
            for q, sh in enumerate(sheets):
                if sh:
                    S[3 * q:3 * q + 3] = sh.normal(Q[3 * q:3 * q + 3].reshape(-1, 3)).reshape(3, -1, 3)
            return S

        n0 = np.repeat(normals(P[:, :1])[::3, 0], 3, axis=0)
        n1 = normals(P[:, -1:] + 0.02 * (P[:, :1] - P[:, -1:]))[:, 0]
        mid = gpatch.slope([0.5])[0]
        for i, e in enumerate(e for o in odd for e in o[3]):
            if e in along:
                n1[i] = along[e][gpatch.K - 1]
            else:
                d = gpatch.unit(mid @ poles[e])
                n1[i] = gpatch.unit(n1[i] - (n1[i] @ d) * d)
        C = gpatch.net_curves(P, n0, n1)
        # each spoke's own two nodes: the centre, shared by three, and the
        # side's midpoint, where the side says how the surface turns along it
        m = len(P)
        node = np.stack([np.arange(m) // 3, m // 3 + np.arange(m)], axis=1)
        nn = np.concatenate([n0[::3], n1])
        Q = np.einsum("ni,mik->mnk", gpatch.bern(np.linspace(0, 1, n)), C)
        S = normals(Q)
        S[:, 0], S[:, -1] = n0, n1
        halves, hn, hnode = [], [], []
        for i, e in enumerate(e for o in odd for e in o[3]):
            for c, x in zip(casteljau(poles[e]), (slice(0, gpatch.K), slice(gpatch.K - 1, None))):
                first = x.start == 0
                halves.append(c)
                hnode.append((-1, m // 3 + i) if first else (m // 3 + i, -1))
                hn.append(along[e][x] if e in along else np.full((gpatch.K, 3), np.nan))
        both = lambda a, b: np.concatenate([a, b])
        W = gpatch.corner_shape(both(node, hnode), nn, both(C, halves), both(S[:, ::2], hn),
                                np.r_[np.ones(m), np.full(len(halves), SIDE)], points=P)
        C, end = gpatch.settle(C, node, nn, W)
        return C, gpatch.along(C, S, end)

    def build(attempt, refine=False):
        """Edges and faces from the coarse layout: (sewing, counts), or
        (None, regions to demote) when an exact region needs patches."""
        # every coarse edge: a polyline over the surface
        poly, split, fl_edge = {}, {}, {}
        cfn = np.cross(CV[F[:, 1]] - CV[F[:, 0]], CV[F[:, 2]] - CV[F[:, 0]])
        cfn /= np.maximum(np.linalg.norm(cfn, axis=1, keepdims=True), 1e-300)
        # seam paths over the seam vertices alone (a small graph: fast Dijkstra)
        sv = np.unique(Ef[seam_e])
        loc = np.full(len(V), -1)
        loc[sv] = np.arange(len(sv))
        w = np.linalg.norm(V[Ef[seam_e, 0]] - V[Ef[seam_e, 1]], axis=1)
        Gs = sp.coo_matrix((w, (loc[Ef[seam_e, 0]], loc[Ef[seam_e, 1]])), shape=(len(sv), len(sv))).tocsr()
        inner, t17 = [], np.linspace(0, 1, 17)[:, None]
        for (a, b), la, lb, f0e, f1e in zip(CE, flab[cf0], flab[cf1], cf0, cf1):
            a, b = int(a), int(b)
            pa, pb = CV[a], CV[b]
            L = float(np.linalg.norm(pa - pb))
            if la == lb and la < O:
                t = np.linspace(0, 1, 9)[:, None]
                P = _onto(geo[int(la)], pa * (1 - t) + pb * t)
                P[0], P[-1] = pa, pb
            elif la == lb:
                # inside the organic body: the chord draped over the surface (the
                # shortest path over the mesh's edges is a staircase, and two
                # from one corner can share their first half); below, all at once
                nn = cfn[f0e] + cfn[f1e]
                inner.append(((a, b), pa * (1 - t17) + pb * t17, nn / max(np.linalg.norm(nn), 1e-300)))
                P = None
            else:
                pth = _path(Gs, int(loc[vid[a]]), int(loc[vid[b]]), limit=4 * L + 1.0) if vid[a] >= 0 and vid[b] >= 0 else None
                if pth is not None:
                    P = V[sv[pth]]
                elif la >= O and lb >= O:            # between two patched regions: drape it
                    nn = cfn[f0e] + cfn[f1e]
                    inner.append(((a, b), pa * (1 - t17) + pb * t17, nn / max(np.linalg.norm(nn), 1e-300)))
                    P = None
                else:
                    raise RuntimeError(f"no surface path for a seam edge ({vid[a]}, {vid[b]}, labels {la}, {lb})")
            poly[(a, b)] = P
            split[(a, b)] = False                     # set below: next to a three-quad triangle, two half edges
            fl_edge[(a, b)] = la >= O or lb >= O      # organic on a side: a Bezier edge
        if inner:
            Pd = drape(np.stack([x[1] for x in inner]), np.stack([x[2] for x in inner]))
            for (e, _, _), P in zip(inner, Pd):
                poly[e] = P

        D = N - 1                                       # patch and edge degree
        Bm = _bernstein(D)                              # Bm[i, j]: j-th Bernstein at i / D
        Bi = np.linalg.inv(Bm)                          # points at even parameters -> poles
        Bint = np.linalg.inv(Bm[1:-1, 1:-1])

        poles, along, leave = {}, {}, None
        if G1:
            net(poly, fl_edge, poles, along)
            leave = {}
            for (a, b), c in poles.items():
                leave[a, b], leave[b, a] = c[1] - c[0], c[-2] - c[-1]

        # organic triangles pair up into quads (one patch for two triangles);
        # the rest split into three quads each
        pair = _pairs(CV, F, flab, O, leave)
        single = np.ones(len(F), bool)
        single[[i for i, j in pair]] = False
        single[[j for i, j in pair]] = False
        single &= flab >= O
        for i in np.flatnonzero(single):
            for k in range(3):
                a, b = int(F[i, k]), int(F[i, (k + 1) % 3])
                split[(min(a, b), max(a, b))] = True


        def shared(a, b, part=None):
            """The normals along coarse edge a -> b (part "h": its half at a),
            None on a crease."""
            n = along.get((min(a, b), max(a, b)))
            if n is None:
                return None
            n = n if a < b else n[::-1]
            return n[:gpatch.K] if part else n[::2]

        def curve(a, b):
            """Poles of coarse edge (a, b), from a to b."""
            e = (min(a, b), max(a, b))
            if e not in poles:
                poles[e] = Bi @ resample(poly[e], N)
            return poles[e] if a < b else poles[e][::-1]

        def half(a, b):
            """Poles from corner a to the midpoint of edge (a, b)."""
            return casteljau(curve(a, b))[0]

        def value(C, t):
            from math import comb

            t = np.atleast_1d(t)
            B = np.array([[comb(D, j) * x ** j * (1 - x) ** (D - j) for j in range(D + 1)] for x in t])
            return B @ C

        def make_curve(C):
            from OCP.Geom import Geom_BezierCurve
            from OCP.OCP.collections import Array1_gp_Pnt

            arr = Array1_gp_Pnt(1, len(C))
            for j, c in enumerate(C):
                arr.SetValue(j + 1, _pnt(c))
            return Geom_BezierCurve(arr)

        def coons(bottom, top, left, right):
            """Points of the Coons blend of a patch's four sides (poles: bottom,
            top along u; left, right along v; corners shared) at even parameters."""
            sb, st_, sl, sr = (Bs @ x for x in (bottom, top, left, right))
            U, W = np.meshgrid(us, us, indexing="ij")
            X = ((1 - W)[..., None] * sb[:, None] + W[..., None] * st_[:, None]
                 + (1 - U)[..., None] * sl[None] + U[..., None] * sr[None]
                 - ((1 - U) * (1 - W))[..., None] * sb[0] - (U * (1 - W))[..., None] * sb[-1]
                 - ((1 - U) * W)[..., None] * st_[0] - (U * W)[..., None] * st_[-1])
            return X

        def poles_of(bottom, top, left, right, X):
            """Poles of the Bezier patch with those sides through points X
            (N, N, 3): its inside poles solved for, so it passes through them."""
            C = np.zeros((N, N, 3))
            C[:, 0], C[:, -1], C[0, :], C[-1, :] = bottom, top, left, right
            Cb = C.copy()
            Cb[1:-1, 1:-1] = 0.0
            R = X[1:-1, 1:-1] - np.einsum("ia,abk,jb->ijk", Bm[1:-1], Cb, Bm[1:-1])
            C[1:-1, 1:-1] = np.einsum("ia,abk,jb->ijk", Bint, R, Bint)
            return C

        def patch(C):
            from OCP.Geom import Geom_BezierSurface
            from OCP.OCP.collections import Array2_gp_Pnt

            arr = Array2_gp_Pnt(1, N, 1, N)
            for i in range(N):
                for j in range(N):
                    arr.SetValue(i + 1, j + 1, _pnt(C[i, j]))
            return BRepBuilderAPI_MakeFace(Geom_BezierSurface(arr), 1e-7).Face()

        edge_cache = {}
        surf_geom = {}

        def edge(key, C=None, P=None):
            if key not in edge_cache:
                edge_cache[key] = BRepBuilderAPI_MakeEdge(make_curve(C) if C is not None else _fit(P, 1e-5)).Edge()
            return edge_cache[key]

        sew = BRepBuilderAPI_Sewing(SEW)
        M = 9 if G1 else N                               # points per side a patch is fitted to
        us = np.linspace(0, 1, M)
        Bs = gpatch.bern(us, D)
        nq = 0
        def side(a, b):
            """[(edge, reversed?)] along coarse edge a -> b."""
            e = (min(a, b), max(a, b))
            if split[e]:
                return [(edge(("h", a, e), half(a, b)), False), (edge(("h", b, e), half(b, a)), True)]
            if fl_edge[e]:
                return [(edge(("e", e), curve(e[0], e[1])), a > b)]
            return [(edge(("p", e), P=poly[e]), a > b)]

        # each connected exact region is one face, bounded by its seams
        import scipy.sparse as sp2
        from scipy.sparse.csgraph import connected_components as _cc

        n_region = n_fallback = 0
        why, demote = [], []
        exact = flab < O
        same = exact[cf0] & (flab[cf0] == flab[cf1])
        G = sp2.coo_matrix((np.ones(same.sum()), (cf0[same], cf1[same])), shape=(len(F), len(F)))
        _, comp = _cc(G, directed=False)
        comp = np.where(exact, comp, -1)
        for c in np.unique(comp[exact]):
            tris = np.flatnonzero(comp == c)
            lf = int(flab[tris[0]])
            if lf not in surf_geom:
                surf_geom[lf] = geo[lf].geom()
            inside = {int(t) for t in tris}
            out_edges = {}
            for t in tris:
                f = [int(x) for x in F[t]]
                for k in range(3):
                    a, b = f[k], f[(k + 1) % 3]
                    e = (min(a, b), max(a, b))
                    pos = int(np.searchsorted(ckey, e[0] * (int(F.max()) + 1) + e[1]))
                    other = int(cf1[pos]) if int(cf0[pos]) == t else int(cf0[pos])
                    if other not in inside:
                        out_edges.setdefault(a, []).append(b)
            # a seam path running through another corner of this boundary
            # doubles back: those corners' triangles go to patches first
            bv = sorted(set(out_edges) | {b for bs in out_edges.values() for b in bs})
            spikes = set()
            if attempt < 4:
                from scipy.spatial import cKDTree as _KD

                kd = _KD(CV[bv])
                for a, bs in out_edges.items():
                    for b in bs:
                        Pp = poly[(min(a, b), max(a, b))]
                        if Pp is None or len(Pp) < 3:
                            continue
                        for hit in kd.query_ball_point(Pp[1:-1], 1e-6):
                            spikes.update(bv[h] for h in hit if bv[h] not in (a, b))
            loops = []
            while out_edges:
                a0 = next(iter(out_edges))
                loop, a = [], a0
                while True:
                    b = out_edges[a].pop()
                    if not out_edges[a]:
                        del out_edges[a]
                    loop += side(a, b)
                    a = b
                    if a == a0 or a not in out_edges:
                        break
                loops.append(loop)
            T = CV[F[tris]]
            tn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            flip = float(np.einsum("ij,ij->", tn, geo[lf].normal(T.mean(axis=1)))) < 0
            try:
                sew.Add(_region_face(geo[lf], surf_geom[lf], loops, flip))
                n_region += 1
                continue
            except Exception as e:  # noqa: BLE001 - patches or one face per triangle still work
                why.append(f"{geo[lf].kind} with {len(loops)} loops: {e}"[:200])
            if attempt < 4:
                near = np.isin(F[tris], list(spikes)).any(axis=1) if spikes else np.zeros(len(tris), bool)
                demote.append(tris[near] if near.any() and attempt == 0 else tris)
                continue
            n_fallback += 1
            for t in tris:                       # one face per triangle, merged later
                f = [int(x) for x in F[t]]
                loop = side(f[0], f[1]) + side(f[1], f[2]) + side(f[2], f[0])
                sew.Add(_exact_face(geo[lf], surf_geom[lf], loop, CV[f].mean(axis=0)))
        if demote:
            # a region whose boundary will not make one valid face (a seam
            # that doubles back on itself): smooth patches there instead,
            # flat on its plane, and build again
            return None, demote
        held = []                                    # the normals its sides carry
        todo, owner = [], []                         # (sides, normal) of every patch, its triangles
        # pairs: one patch over the quad a, c, b, d (shared edge a-b, c and d the far corners)
        for i, j in pair:
            fi, fj = [int(x) for x in F[i]], [int(x) for x in F[j]]
            a, b = sorted(set(fi) & set(fj))
            c = (set(fi) - {a, b}).pop()
            d = (set(fj) - {a, b}).pop()
            n = cfn[i] + cfn[j]
            n /= max(np.linalg.norm(n), 1e-300)
            # corners 00 = a, 10 = c, 01 = d, 11 = b
            todo.append(((curve(a, c), curve(d, b), curve(a, d), curve(c, b)), n))
            held.append((shared(a, c), shared(d, b), shared(a, d), shared(c, b)))
            owner.append((i, j))
            nq += 1
        # odd triangles: three patches each, centroid to edge midpoints;
        # the centroids and spokes of all of them pulled in one go
        odd = []
        for i in np.flatnonzero(single):
            f = [int(x) for x in F[i]]
            H = {(x, y): half(x, y) for x in f for y in f if x != y}
            Mid = {(min(x, y), max(x, y)): H[(x, y)][-1] for (x, y) in H}
            odd.append((i, f, H, Mid, np.mean([*CV[f], *Mid.values()], axis=0)))
        if odd:
            Gc = pull(np.stack([o[4] for o in odd]), cfn[[o[0] for o in odd]],
                      np.array([0.5 * np.ptp(CV[o[1]], axis=0).max() for o in odd]) + TOL)
            t = np.linspace(0, 1, 13)[:, None]
            lines = np.stack([Gc[q] * (1 - t) + M * t for q, o in enumerate(odd) for M in o[3].values()])
            lines = drape(lines, np.repeat(cfn[[o[0] for o in odd]], 3, axis=0))
            if G1:
                sheets = [sheet(o, lines[3 * q:3 * q + 3], poles, along) for q, o in enumerate(odd)]
                for q, sh in enumerate(sheets):
                    if sh:
                        lines[3 * q:3 * q + 3, :-1] = sh.onto(lines[3 * q:3 * q + 3, :-1].reshape(-1, 3)).reshape(3, -1, 3)
                spokes, spoke_n = spoke_net(lines, odd, poles, along, sheets)
        for q, (i, f, H, Mid, _) in enumerate(odd):
            n = cfn[i]
            spoke = {e: spokes[3 * q + r] if G1 else Bi @ resample(lines[3 * q + r], N) for r, e in enumerate(Mid)}
            sn = {e: spoke_n[3 * q + r][::-2] for r, e in enumerate(Mid)} if G1 else {}
            for k in range(3):
                c, j, i2 = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
                e1, e2 = (min(c, j), max(c, j)), (min(c, i2), max(c, i2))
                # corners 00 = c, 10 = M(c, j), 01 = M(c, i), 11 = G
                todo.append(((H[(c, j)], spoke[e2][::-1], H[(c, i2)], spoke[e1][::-1]), n))
                held.append((shared(c, j, "h"), sn.get(e2), shared(c, i2, "h"), sn.get(e1)))
                owner.append((i,))
                nq += 1
        # every patch's inside onto the surface in one go
        if todo:
            X = np.stack([coons(*sd) for sd, _ in todo])
            inner = X[:, 1:-1, 1:-1].reshape(-1, 3)
            nrm = np.repeat(np.stack([n for _, n in todo]), (M - 2) ** 2, axis=0)
            # a point of the inside is never further off the surface than
            # its patch is across: a hit further than that is another sheet
            size = np.linalg.norm(X[:, 0, 0] - X[:, -1, -1], axis=1) + np.linalg.norm(X[:, 0, -1] - X[:, -1, 0], axis=1)
            reach = np.repeat(0.5 * size, (M - 2) ** 2)
            X[:, 1:-1, 1:-1] = pull(inner, nrm, reach).reshape(len(todo), M - 2, M - 2, 3)
            if G1:
                for q, sh in enumerate(sheets if odd else []):
                    if sh:
                        k = slice(len(pair) + 3 * q, len(pair) + 3 * q + 3)
                        X[k, 1:-1, 1:-1] = sh.onto(X[k, 1:-1, 1:-1].reshape(-1, 3)).reshape(3, M - 2, M - 2, 3)
                off = np.full((gpatch.K, 3), np.nan)
                Cs, ang = gpatch.fill(np.array([sd for sd, _ in todo]),
                                      np.array([[off if h is None else h for h in hs] for hs in held]), X, 0.5 * REFINE)
                turned[0] = ang.max(axis=1)
                laid[0] = Cs
            else:
                Cs = [poles_of(*sd, x) for (sd, _), x in zip(todo, X)]
            if refine:
                split = deviant(Cs, owner, edge_cache, poly, leave, cfn)
                if split:
                    return "split", (split, poly)
            for C in Cs:
                sew.Add(patch(C))
        sew.Perform()
        return sew, (nq, n_region, n_fallback, why)

    def close(sew):
        """The sewn faces as a solid; exact regions that fell back to one
        face per triangle merge back (patches stay patches)."""
        ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
        shells = []
        while ex.More():
            shells.append(TopoDS.Shell(ex.Current()))
            ex.Next()
        if not shells or sew.NbFreeEdges():
            from OCP.BRepAdaptor import BRepAdaptor_Curve

            at = []
            for k in range(1, min(sew.NbFreeEdges(), 3) + 1):
                c = BRepAdaptor_Curve(sew.FreeEdge(k))
                q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
                at.append([round(x, 2) for x in (q.X(), q.Y(), q.Z())])
            raise RuntimeError(f"patches did not close ({len(shells)} shells, {sew.NbFreeEdges()} free edges{f', at {at}' if at else ''})")
        # more than one shell: sealed voids inside (a sandwich's skin round
        # its lattice), the biggest is the outside
        size = [abs(_volume(BRepBuilderAPI_MakeSolid(sh).Solid())) for sh in shells]
        order = np.argsort(size)[::-1]
        mk = BRepBuilderAPI_MakeSolid(shells[int(order[0])])
        for k in order[1:]:
            mk.Add(shells[int(k)])
        fx = ShapeFix_Solid(mk.Solid())
        fx.Perform()
        solid = fx.Solid()
        if _volume(solid) < 0:
            solid.Reverse()
        u = ShapeUpgrade_UnifySameDomain(solid, False, True, False)
        fe = TopExp_Explorer(solid, TopAbs_FACE)
        while fe.More():
            if BRepAdaptor_Surface(TopoDS.Face(fe.Current())).GetType() == GeomAbs_BezierSurface:
                ee = TopExp_Explorer(fe.Current(), TopAbs_EDGE)
                while ee.More():
                    u.KeepShape(ee.Current())
                    ee.Next()
            fe.Next()
        u.Build()
        merged = u.Shape()
        if not BRepCheck_Analyzer(merged).IsValid():
            sf = ShapeFix_Shape(merged)
            sf.Perform()
            merged = sf.Shape()
        return merged if BRepCheck_Analyzer(merged).IsValid() or not BRepCheck_Analyzer(solid).IsValid() else solid

    def bad_regions(solid):
        """Coarse triangles of the exact regions behind the solid's invalid
        faces (sewing can still tangle a boundary a lone face had right)."""
        from scipy.spatial import cKDTree

        ex_t = np.flatnonzero(flab < O)
        if not len(ex_t):
            return []
        kd = cKDTree(CV[F[ex_t]].mean(axis=1))
        out = []
        fe = TopExp_Explorer(solid, TopAbs_FACE)
        while fe.More():
            f = TopoDS.Face(fe.Current())
            if BRepAdaptor_Surface(f).GetType() != GeomAbs_BezierSurface and not BRepCheck_Analyzer(f).IsValid():
                tm = shape_to_trimesh(f, deflection=0.05, angle=0.3)
                if len(tm.faces):
                    _, i = kd.query(tm.triangles_center[np.argmax(tm.area_faces)])
                    t = ex_t[i]
                    out.append(np.flatnonzero(comp_of(t)))
            fe.Next()
        return out

    def comp_of(t):
        """Mask of the exact region (connected, one label) holding triangle t."""
        import scipy.sparse as sp3
        from scipy.sparse.csgraph import connected_components

        same = (flab[cf0] == flab[cf1]) & (flab[cf0] == flab[t])
        G = sp3.coo_matrix((np.ones(same.sum()), (cf0[same], cf1[same])), shape=(len(F), len(F)))
        _, c = connected_components(G, directed=False)
        return (c == c[t]) & (flab == flab[t])

    from math import comb as _comb

    from .sharp import mesh_distance
    from .step import shape_to_trimesh

    g9 = np.linspace(0, 1, 9)
    B9 = np.array([[_comb(N - 1, j) * x ** j * (1 - x) ** (N - 1 - j) for j in range(N)] for x in g9])

    vn = np.asarray(mesh.vertex_normals)

    def bend(e):
        """How much the surface turns along coarse edge e, times its length:
        the edge to split across a tight bend (the longest one would cut along it)."""
        _, i = vtree.query(CV[list(e)])
        c = float(np.clip(vn[i[0]] @ vn[i[1]], -1, 1))
        return (np.arccos(c) + 0.05) * float(np.linalg.norm(CV[e[0]] - CV[e[1]]))

    worst = [0.0]

    def deviant(Cs, owner, edges, poly, leave=None, cfn=None):
        """Coarse edges to split: those whose curve misses the mesh by more
        than REFINE, the longest edge of each triangle under a patch that
        does, and all three under one that turns off its normals by KINK. Edges shorter than MIN_SPLIT stay."""
        from OCP.BRep import BRep_Tool

        S = np.einsum("ua,nabk,vb->nuvk", B9, np.stack(Cs), B9).reshape(len(Cs), -1, 3)
        dp = mesh_distance(mesh, S.reshape(-1, 3), cap=2.0).reshape(len(Cs), -1).max(axis=1)
        keys = list(edges)
        P = []
        for k in keys:
            c = BRep_Tool.Curve_s(edges[k], 0.0, 1.0)
            t = np.linspace(c.FirstParameter(), c.LastParameter(), 12)
            P.append([[q.X(), q.Y(), q.Z()] for q in (c.Value(x) for x in t)])
        de = mesh_distance(mesh, np.array(P, float).reshape(-1, 3), cap=2.0).reshape(len(keys), -1).max(axis=1) if keys else []
        out = {k[-1] for k, d in zip(keys, de) if d > REFINE}
        worst[0] = float(dp.max()) if len(dp) else 0.0
        # and every edge whose draped path is off the surface (a coarse
        # triangle bridging a groove: its chord found no surface to fall on).
        # Not one inside an exact face: that face is made from its outline, and
        # an edge drawn across a hole in it was halved without end.
        inner = set(ckey[(flab[cf0] == flab[cf1]) & (flab[cf0] < O)].tolist())
        pe = [e for e, P in poly.items() if P is not None and e[0] * (int(F.max()) + 1) + e[1] not in inner]
        if pe:
            dl = mesh_distance(mesh, np.concatenate([poly[e] for e in pe]), cap=2.0)
            cut = np.cumsum([len(poly[e]) for e in pe])[:-1]
            out |= {e for e, d in zip(pe, np.split(dl, cut)) if d.max() > REFINE}
        kink = turned[0] > KINK if len(turned[0]) == len(dp) else np.zeros(len(dp), bool)
        kinks[0] = int(kink.sum())
        over = (dp > REFINE) | kink
        if leave:
            # a crease running straight on through a triangle's corner leaves
            # the patch there no direction of its own: cut through the corner
            for t in {i for o in owner if len(o) == 1 for i in o}:
                f = [int(x) for x in F[t]]
                for k in range(3):
                    a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
                    x, y = gpatch.unit(leave[a, b]), gpatch.unit(leave[a, c])
                    if x @ y < np.cos(np.radians(FLAT)) or np.cross(x, y) @ cfn[t] < 0:
                        out.add((min(b, c), max(b, c)))
        for C_owner, d, turns in zip(owner, over, kink):
            if d:
                for t in C_owner:
                    f = [int(x) for x in F[t]]
                    es = [(min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3])) for k in range(3)]
                    # halving one side again and again leaves needles, and a
                    # patch on a needle keeps to no normal
                    out |= set(es) if turns else {max(es, key=bend)}
        return {e for e in out if np.linalg.norm(CV[e[0]] - CV[e[1]]) > MIN_SPLIT and e in poly and poly[e] is not None}

    from scipy.spatial import cKDTree as _KDT

    vtree = _KDT(V)

    def split_edges(split, poly):
        """The coarse mesh with those edges cut at their middle on the
        surface (a seam's at its mesh vertex), triangles split to match."""
        nonlocal CV, vid, F, flab
        mid, cuts = {}, {}
        kq = {int(k): (int(a), int(b)) for k, a, b in zip(ckey, cf0, cf1)}
        split = cut_long(split, CV, F, lambda e: kq[e[0] * (int(F.max()) + 1) + e[1]],
                         lambda t, e: flab[t] >= O and poly.get(e) is not None)
        for e in split:
            P = poly[e]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            i = int(np.argmin(np.abs(d - 0.5 * d[-1])))
            g0, g1 = kq[e[0] * (int(F.max()) + 1) + e[1]]
            seam = flab[g0] != flab[g1]
            if seam and not 0 < i < len(P) - 1:
                continue                         # a seam splits only at one of its mesh vertices
            if 0 < i < len(P) - 1:
                q = P[i]
            else:
                w = 0.5 * d[-1]
                j = min(max(int(np.searchsorted(d, w)), 1), len(P) - 1)
                q = P[j - 1] + (P[j] - P[j - 1]) * (w - d[j - 1]) / max(d[j] - d[j - 1], 1e-300)
            cuts[e] = (q, d[-1], g0, g1)
        F, flab, gone = needles(CV, F, flab, cuts, O)
        for e, (q, *_) in cuts.items():
            if e in gone:
                continue
            dd, vi = vtree.query(q)
            mid[e] = (q, int(vi) if dd < 1e-9 else -1)
        idx = {}
        CVl, vidl = list(CV), list(vid)
        for e, (q, vi) in mid.items():
            idx[e] = len(CVl)
            CVl.append(q)
            vidl.append(vi)
        nF, nL = [], []
        for f, lf in zip(F, flab):
            v = [int(x) for x in f]
            m = [idx.get((min(v[k], v[(k + 1) % 3]), max(v[k], v[(k + 1) % 3]))) for k in range(3)]
            cnt = sum(x is not None for x in m)
            if cnt == 0:
                tri = [v]
            elif cnt == 3:
                tri = [[v[0], m[0], m[2]], [m[0], v[1], m[1]], [m[2], m[1], v[2]], [m[0], m[1], m[2]]]
            else:
                r = 0
                if cnt == 1:
                    r = next(k for k in range(3) if m[k] is not None)
                else:
                    r = (next(k for k in range(3) if m[k] is None) + 1) % 3
                v = v[r:] + v[:r]
                m = m[r:] + m[:r]
                if cnt == 1:
                    tri = [[v[0], m[0], v[2]], [m[0], v[1], v[2]]]
                elif longest(CV, v) == (min(v[0], v[1]), max(v[0], v[1])):
                    tri = [[m[0], v[1], m[1]], [v[0], m[0], v[2]], [m[0], m[1], v[2]]]
                else:                          # m[0] on v0-v1, m[1] on v1-v2, v2-v0 whole
                    tri = [[m[0], v[1], m[1]], [v[0], m[0], m[1]], [v[0], m[1], v[2]]]
            nF += tri
            nL += [int(lf)] * len(tri)
        CV, vid = np.array(CVl, float), np.array(vidl)
        F, flab = np.array(nF, np.int64), np.array(nL, np.int64)
        F = round_out(mesh, CV, F, flab, O, own=own)

    def snap():
        """A vertex inside the organic body that is off the mesh (one of an
        exact region's, slid along its surface's extension past the region,
        until the region became patches): onto the mesh, or every patch
        round it misses by as much and no splitting can help."""
        nonlocal CV, vid
        _, _, nl, _, one = _vertex_sets(F, flab, len(CV))
        o = np.flatnonzero((nl == 1) & (one >= O))
        if len(o):
            cp, _ = _closest(mesh, CV[o])
            far = np.flatnonzero(np.linalg.norm(cp - CV[o], axis=1) > TOL)
            if len(far):
                CV, vid = CV.copy(), vid.copy()
                CV[o[far]] = cp[far]
                vid[o[far]] = -1
        unfold()

    def unfold(passes=4):
        """Flip edges of organic coarse triangles that face against the
        surface under them (a collapse or a split folded the layout there):
        the pulls along a backwards normal miss, and the patch folds over
        its neighbours."""
        nonlocal F
        for _ in range(passes):
            org = np.flatnonzero(flab >= O)
            fn = lambda T: np.cross(T[..., 1, :] - T[..., 0, :], T[..., 2, :] - T[..., 0, :])
            T = CV[F[org]]
            n = fn(T)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            _, sn = _closest(mesh, T.mean(axis=1))
            bad = org[np.einsum("ij,ij->i", n, sn) < 0.3]
            if not len(bad):
                return
            owner_e = {}
            for t, f in enumerate(F):
                for k in range(3):
                    owner_e.setdefault((min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3])), []).append(t)
            done, changed = set(), False
            for t in bad:
                if t in done:
                    continue
                f = [int(x) for x in F[t]]
                best = None
                for k in range(3):
                    a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
                    ts = owner_e[(min(a, b), max(a, b))]
                    if len(ts) != 2:
                        continue
                    u = ts[0] if ts[1] == t else ts[1]
                    if u in done or flab[u] != flab[t]:
                        continue
                    d = next(int(x) for x in F[u] if x not in (a, b))
                    if (min(c, d), max(c, d)) in owner_e:
                        continue                        # the flipped edge exists already
                    new = np.array([[c, a, d], [c, d, b]])
                    Tn = CV[new]
                    nn = fn(Tn)
                    area = np.linalg.norm(nn, axis=1)
                    if area.min() < 1e-9:
                        continue
                    _, s2 = _closest(mesh, Tn.mean(axis=1))
                    q = np.einsum("ij,ij->i", nn / area[:, None], s2).min()
                    if q > 0.5 and (best is None or q > best[0]):
                        best = (q, u, new)
                if best is not None:
                    _, u, new = best
                    F = F.copy()
                    F[t], F[u] = new[0], new[1]
                    done |= {t, int(u)}
                    changed = True
            if not changed:
                return

    # refine while it helps: a split can also fold the layout somewhere
    # (a big triangle wrapped round a thin wall's edge), so the best layout
    # so far, by its worst patch, is kept and refining stops once three
    # rounds in a row are no better
    refined, best, worse = 0, None, 0
    for r in range(REFINE_ROUNDS + 1):
        snap()
        CE, ckey, cf0, cf1 = _edge_faces(F)
        sew, got = build(0, refine=True)
        if sew is None:                          # a region to patch first
            for tris in got:
                flab[tris] = int(flab.max()) + 1
            best, worse = None, 0
            continue
        if not isinstance(sew, str):
            best = None                          # nothing left to split: this one
            break
        split, poly_ = got
        score = (max(worst[0], REFINE), kinks[0], worst[0])
        if best is None or score < best[0]:
            best, worse = (score, CV, vid, F, flab, refined), 0
        else:
            worse += 1
        if r == REFINE_ROUNDS or worse >= 3:
            break
        split_edges(split, poly_)
        refined += len(split)
    if best is not None:
        _, CV, vid, F, flab, refined = best
    CE, ckey, cf0, cf1 = _edge_faces(F)

    demoted = 0
    for attempt in range(5):
        snap()
        CE, ckey, cf0, cf1 = _edge_faces(F)
        sew, got = build(attempt)
        if sew is None:
            for tris in got:
                flab[tris] = int(flab.max()) + 1
            demoted += len(got)
            continue
        solid = close(sew)
        bad = bad_regions(solid) if not BRepCheck_Analyzer(solid).IsValid() and attempt < 4 else []
        if not bad:
            break
        for tris in bad:
            flab[tris] = int(flab.max()) + 1
        demoted += len(bad)
    nq, n_region, n_fallback, why = got
    solid = _forward(solid)
    t3 = time.time()
    rep = {"patches": nq, "degree": N - 1, **({"offNormal": [round(float(np.percentile(turned[0], q)), 3) for q in (50, 95, 100)]} if len(turned[0]) else {}), "exactFaces": n_region, "refinedEdges": refined, "exactDemoted": demoted, "exactFallbacks": n_fallback, "reasons": why[:5],
           **({"tilt": tilt(mesh, laid[0])} if laid[0] is not None else {}),
           "triangles": int((flab >= O).sum()), "exactTriangles": int((flab < O).sum()),
           "exactSurfaces": len({int(x) for x in np.unique(lab) if x < O}),
           "smoothRegions": len({int(x) for x in np.unique(lab) if x >= O}),
           "seconds": {"coarsen": round(t1 - t0, 1), "patches": round(t3 - t1, 1),
                       "solid": round(time.time() - t3, 1)}}
    return solid, rep


def _forward(solid, tries=20):
    """The solid rebuilt with every face carrying its own outward
    orientation: STEP keeps faces' orientations but not a reversed shell's
    or solid's, so an inside-out shell would read back inside out. Readers
    then check the orientation with OpenCascade's infinite-point test,
    which shoots from the first face and can misjudge a patch; the faces go
    in an order it gets right, or a reader would turn the part inside out."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_FACE, TopAbs_OUT, TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid

    from .step import _volume

    shells = []                                  # faces of each shell, outside first
    es = TopExp_Explorer(solid, TopAbs_SHELL)
    while es.More():
        fs, ex = [], TopExp_Explorer(es.Current(), TopAbs_FACE)
        while ex.More():
            fs.append(ex.Current())
            ex.Next()
        shells.append(fs)
        es.Next()
    if not shells:
        return solid

    def shell_of(fs):
        bb = BRep_Builder()
        shell = TopoDS_Shell()
        bb.MakeShell(shell)
        for f in fs:
            bb.Add(shell, f)
        shell.Closed(True)
        return shell

    def make(fs, rest):
        bb = BRep_Builder()
        out = TopoDS_Solid()
        bb.MakeSolid(out)
        bb.Add(out, shell_of(fs))
        for r in rest:
            bb.Add(out, shell_of(r))
        return out

    if len(shells) > 1:                          # the outside first
        vols = [_volume(make(fs, [])) for fs in shells]
        k = int(np.argmax(vols))
        shells = [shells[k]] + shells[:k] + shells[k + 1:]
    faces, rest = shells[0], shells[1:]
    out = make(faces, rest)
    if _volume(out) <= 0:
        return solid
    for k in range(min(tries, len(faces))):
        cand = make(faces[k:] + faces[:k], rest) if k else out
        cl = BRepClass3d_SolidClassifier(cand)
        cl.PerformInfinitePoint(1e-6)
        if cl.State() == TopAbs_OUT:
            return cand
    return out


def _pairs(V, F, lab, O, leave=None, cos_min=0.5, angle_max=FLAT):
    """Organic triangles matched in pairs across an edge inside one region,
    as many as will go, best-shaped quads first: [(i, j)]: one left over is
    cut in three, and its patches, a sixth of a pair's, take after the
    facets and ripple. A pair must be convex, with corner
    angles under `angle_max` degrees and the two normals within ~60 degrees.
    `leave`: the direction each edge's curve leaves its first vertex in, for
    those that are curves (else the chord's)."""
    E, _, f0, f1 = _edge_faces(F)
    ok = (lab[f0] == lab[f1]) & (lab[f0] >= O)
    E, f0, f1 = E[ok], f0[ok], f1[ok]
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    a, b = E[:, 0], E[:, 1]
    c = F[f0].sum(axis=1) - a - b
    d = F[f1].sum(axis=1) - a - b
    Q = np.stack([V[a], V[c], V[b], V[d]], axis=1)          # around the quad
    p = np.roll(Q, 1, axis=1) - Q
    q = np.roll(Q, -1, axis=1) - Q
    if leave:
        R = np.stack([a, c, b, d], axis=1)
        for w, W in ((p, np.roll(R, 1, axis=1)), (q, np.roll(R, -1, axis=1))):
            for i, j in np.ndindex(R.shape):
                w[i, j] = leave.get((int(R[i, j]), int(W[i, j])), w[i, j])
    cosang = np.einsum("ikj,ikj->ik", p, q) / np.maximum(np.linalg.norm(p, axis=2) * np.linalg.norm(q, axis=2), 1e-300)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    nn = n[f0] + n[f1]
    turn = np.einsum("ikj,ij->ik", np.cross(q, p), nn)       # convex: every corner turns the same way
    good = ((np.einsum("ij,ij->i", n[f0], n[f1]) > cos_min) & (ang.max(axis=1) < angle_max)
            & ((turn > 0).all(axis=1) | (turn < 0).all(axis=1)))
    score = np.abs(ang - 90.0).max(axis=1)
    k = np.flatnonzero(good)[np.argsort(score[good], kind="stable")]
    return _matched(list(zip(f0[k].tolist(), f1[k].tolist())))


def _matched(E):
    """As many of the pairs E [(i, j)], best first, as can be had with
    nothing in two of them. Taking the best that is left over and over strands
    a quarter of a layout's triangles between pairs; each of those then looks for
    a chain of pairs to shift along (Edmonds' blossom search, nearest first,
    so the rest stay as they were)."""
    to, mate = {}, {}
    for i, j in E:
        to.setdefault(i, []).append(j)
        to.setdefault(j, []).append(i)
        if i not in mate and j not in mate:
            mate[i], mate[j] = j, i
    dead = set()                                    # a search that failed: no later one gets through it either
    for root in [i for i in to if i not in mate]:
        if root in mate:
            continue
        up, base, outer, queue = {}, {}, {root}, [root]
        at = lambda v: base.get(v, v)

        def meet(a, b):
            seen = set()
            while True:
                a = at(a)
                seen.add(a)
                if a == root:
                    break
                a = up[mate[a]]
            while at(b) not in seen:
                b = up[mate[at(b)]]
            return at(b)

        def round_to(v, top, child, loop):
            while at(v) != top:
                loop |= {at(v), at(mate[v])}
                up[v] = child
                child = mate[v]
                v = up[child]

        end = None
        for v in queue:                             # (grows as it goes)
            for w in to[v]:
                if w in dead or at(v) == at(w) or mate.get(v) == w:
                    continue
                if w == root or (w in mate and mate[w] in up):
                    top, loop = meet(v, w), set()
                    round_to(v, top, w, loop)
                    round_to(w, top, v, loop)
                    for x in {*up, *outer, *(mate[y] for y in up if y in mate)}:
                        if at(x) in loop:
                            base[x] = top
                            if x not in outer:
                                outer.add(x)
                                queue.append(x)
                elif w not in up:
                    up[w] = v
                    if w not in mate:
                        end = w
                        break
                    outer.add(mate[w])
                    queue.append(mate[w])
            if end is not None:
                break
        if end is None:
            dead |= outer | set(up)
        while end is not None:
            v = up[end]
            mate[end], mate[v], end = v, end, mate.get(v)
    return [(i, j) for i, j in E if mate.get(i) == j]


def _uv(s, P, ref=None):
    """(u, v) of points on exact surface `s` in OpenCascade's parameters for
    s.geom(): planes and cylinders (angle unwrapped around `ref`)."""
    if hasattr(s, "uv"):
        return s.uv(P)
    if s.kind == "plane":
        X, Y = _frame(s.n)
        d = P - s.p
        return np.stack([d @ X, d @ Y], axis=1)
    X, Y = _frame(s.axis)
    d = P - s.p0
    u = np.arctan2(d @ Y, d @ X)
    if ref is not None:
        u = ref + (u - ref + np.pi) % (2 * np.pi) - np.pi
    return np.stack([u, d @ s.axis], axis=1)


def _frame(n):
    """The X and Y directions OpenCascade gives gp_Ax3(origin, n)."""
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

    ax = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(*map(float, n)))
    x, y = ax.XDirection(), ax.YDirection()
    return np.array([x.X(), x.Y(), x.Z()]), np.array([y.X(), y.Y(), y.Z()])


def _exact_face(s, geom, loop, centre, tol=0.01):
    """A face on exact surface `s` (its OpenCascade surface `geom`) bounded by
    `loop`, [(edge, reversed)], with each edge's curve on the surface given
    explicitly (sampled, mapped to (u, v), fitted), so a bore's face covers
    the arc it should and not the rest of the cylinder."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepLib import BRepLib
    from OCP.Geom2dAPI import Geom2dAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt2d
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopoDS import TopoDS_Face, TopoDS_Wire

    if s.kind == "sphere":
        raise RuntimeError("spherical exact faces are not built yet")
    ref = None
    if s.kind == "cylinder":
        ref = float(_uv(s, centre[None])[0, 0])
    bb = BRep_Builder()
    face = TopoDS_Face()
    bb.MakeFace(face, geom, 1e-7)
    wire = TopoDS_Wire()
    bb.MakeWire(wire)
    ring = []
    for e, rev in loop:
        c = BRep_Tool.Curve_s(e, 0.0, 1.0)
        t = np.linspace(c.FirstParameter(), c.LastParameter(), 12)
        P = np.array([[p.X(), p.Y(), p.Z()] for p in (c.Value(x) for x in t)])
        UV = _uv(s, P, ref)
        pts, par = Array1_gp_Pnt2d(1, len(t)), Array1_double(1, len(t))
        for j, (q, x) in enumerate(zip(UV, t)):
            pts.SetValue(j + 1, gp_Pnt2d(float(q[0]), float(q[1])))
            par.SetValue(j + 1, float(x))
        pc = Geom2dAPI_PointsToBSpline(pts, par, 1, 3, GeomAbs_C2, 1e-7).Curve()
        bb.UpdateEdge(e, pc, face, tol)
        bb.Add(wire, e.Oriented(TopAbs_REVERSED) if rev else e)
        ring.append(UV[::-1] if rev else UV)
    R = np.vstack(ring)
    area = 0.5 * np.sum(R[:, 0] * np.roll(R[:, 1], -1) - np.roll(R[:, 0], -1) * R[:, 1])
    if area < 0:
        wire.Reverse()
    bb.Add(face, wire)
    BRepLib.SameParameter_s(face, tol)
    from OCP.ShapeFix import ShapeFix_Face

    fx = ShapeFix_Face(face)                     # the wire's own checks (uv gaps at the corners)
    fx.Perform()
    return fx.Face()


def _region_face(s, geom, loops, flip, tol=0.01):
    """One face on exact surface `s` bounded by `loops` ([(edge, reversed)]
    each, counterclockwise about the part's outward normal; `flip` when that
    is against the surface's own normal). Each edge gets its curve on the
    surface, the angle around a cylinder unwrapped along the loop, so a ring
    round a bore closes in 3D but not in (u, v): ShapeFix adds the seam."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.Geom2dAPI import Geom2dAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt2d
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopoDS import TopoDS_Face, TopoDS_Wire

    if s.kind == "sphere":
        raise RuntimeError("spherical exact faces are not built yet")
    bb = BRep_Builder()
    face = TopoDS_Face()
    bb.MakeFace(face, geom, 1e-7)
    for loop in loops:
        if flip:
            loop = [(e, not r) for e, r in reversed(loop)]
        parts = []
        for e, rev in loop:
            c = BRep_Tool.Curve_s(e, 0.0, 1.0)
            t = np.linspace(c.FirstParameter(), c.LastParameter(), 12)
            P = np.array([[p.X(), p.Y(), p.Z()] for p in (c.Value(x) for x in t)])
            parts.append((t, P[::-1] if rev else P))
        UV = _uv(s, np.vstack([P for _, P in parts]))
        if s.kind == "cylinder":
            UV[:, 0] = np.unwrap(UV[:, 0])
        wire = TopoDS_Wire()
        bb.MakeWire(wire)
        for k, ((e, rev), (t, _)) in enumerate(zip(loop, parts)):
            uv = UV[12 * k:12 * (k + 1)]
            if rev:
                uv = uv[::-1]
            pts, par = Array1_gp_Pnt2d(1, len(t)), Array1_double(1, len(t))
            for j, (q, x) in enumerate(zip(uv, t)):
                pts.SetValue(j + 1, gp_Pnt2d(float(q[0]), float(q[1])))
                par.SetValue(j + 1, float(x))
            pc = Geom2dAPI_PointsToBSpline(pts, par, 1, 3, GeomAbs_C2, 1e-7).Curve()
            bb.UpdateEdge(e, pc, face, tol)
            bb.Add(wire, e.Oriented(TopAbs_REVERSED) if rev else e)
        bb.Add(face, wire)
    BRepLib.SameParameter_s(face, tol)
    fx = ShapeFix_Face(face)
    fx.Perform()
    out = fx.Face()
    if not BRepCheck_Analyzer(out).IsValid():
        raise RuntimeError("exact region face is not valid")
    return out


def _bernstein(d):
    """B[i, j] = j-th Bernstein polynomial of degree d at i / d."""
    from math import comb

    t = np.linspace(0, 1, d + 1)
    return np.array([[comb(d, j) * x ** j * (1 - x) ** (d - j) for j in range(d + 1)] for x in t])


def _onto(s, P):
    """Points pulled onto exact surface `s`."""
    if s.kind == "plane":
        return P - ((P - s.p) @ s.n)[:, None] * s.n
    if s.kind == "cylinder":
        d = P - s.p0
        t = d @ s.axis
        r = d - t[:, None] * s.axis
        return s.p0 + t[:, None] * s.axis + r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12) * s.r
    d = P - s.c
    return s.c + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12) * s.r
