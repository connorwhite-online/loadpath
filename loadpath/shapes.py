"""
Primitive shapes for study regions: the design space, preserved geometry,
keep-outs, and where supports and loads attach.

Every shape answers two questions, and they are deliberately separate:

- `sdf(points)`: signed distance in mm (negative inside). The voxel solver
  classifies elements and picks load/support nodes with it, so it must be
  vectorized over (N, 3) arrays.
- `to_manifold()`: the exact solid, for the final booleans. Marching cubes
  cannot hold a crease, so a bore cut from the density field comes out
  rounded and undersized; subtracting the exact cylinder afterwards is what
  keeps a bearing seat a bearing seat.

Shapes are plain JSON dicts on the wire (`shape_from_spec`), so an agent can
write a study without importing anything.
"""
from __future__ import annotations

import os
import threading
import weakref

import numpy as np

__all__ = [
    "Box", "Cylinder", "Sphere", "Streams", "MeshShape", "Union", "Offset", "Shell", "Sweep", "grow", "shrink", "sweep",
    "shape_from_spec",
    "manifold_from_trimesh", "trimesh_from_manifold",
]

# Segments per full circle for exact cylinders. 96 keeps a 22mm bore's
# polygonal error at ~0.012mm, well inside any printer's tolerance.
_CIRCLE_SEGMENTS = 96



def _load_mesh_file(source, **kw):
    from .exterior import load_mesh
    return load_mesh(source, **kw)

def _vec(v, n=3, name="value"):
    a = np.asarray(v, float).reshape(-1)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be {n} finite numbers, got {v!r}")
    return a


class Shape:
    kind = "shape"

    def sdf(self, p: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover
        raise NotImplementedError

    def to_manifold(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def contains(self, p: np.ndarray) -> np.ndarray:
        return self.sdf(p) <= 0.0

    def to_spec(self) -> dict:  # pragma: no cover - abstract
        raise NotImplementedError


class Box(Shape):
    """Axis-aligned box: {"type": "box", "min": [..], "max": [..]} or
    {"type": "box", "center": [..], "size": [..]}."""

    kind = "box"

    def __init__(self, lo, hi):
        self.lo = _vec(lo, name="box min")
        self.hi = _vec(hi, name="box max")
        if np.any(self.hi <= self.lo):
            raise ValueError(f"box max {self.hi.tolist()} must exceed min {self.lo.tolist()}")

    def sdf(self, p):
        # column by column: ~10x faster than the (n, 3) array form, and the
        # field graphs evaluate primitives tens of millions of times
        from . import trilerp
        p = np.asarray(p, float)
        if trilerp.many(p):
            return trilerp.box(p, self.lo, self.hi)
        c = 0.5 * (self.lo + self.hi)
        h = 0.5 * (self.hi - self.lo)
        q0 = np.abs(p[..., 0] - c[0]) - h[0]
        q1 = np.abs(p[..., 1] - c[1]) - h[1]
        q2 = np.abs(p[..., 2] - c[2]) - h[2]
        a, b, d = np.maximum(q0, 0.0), np.maximum(q1, 0.0), np.maximum(q2, 0.0)
        return np.sqrt(a * a + b * b + d * d) + np.minimum(np.maximum(np.maximum(q0, q1), q2), 0.0)

    def bounds(self):
        return self.lo.copy(), self.hi.copy()

    def to_manifold(self):
        import manifold3d as m3d
        return m3d.Manifold.cube(tuple(self.hi - self.lo)).translate(tuple(self.lo))

    def to_spec(self):
        return {"type": "box", "min": self.lo.tolist(), "max": self.hi.tolist()}


class OrientedBox(Shape):
    """A box turned to any frame: {"type": "box", "center": [..], "size":
    [..], "axes": [[x axis], [y axis]]}, size measured along the two given
    axes and their cross product. A snap-fit hook on a curved wall, a rib
    across a seam: features that follow a surface, not the grid."""

    kind = "box"

    def __init__(self, center, size, axes):
        self.center = _vec(center, name="box center")
        self.size = _vec(size, name="box size")
        if np.any(self.size <= 0):
            raise ValueError(f"box size {self.size.tolist()} must be positive")
        ax = np.asarray(axes, float)
        if ax.shape != (2, 3):
            raise ValueError("box axes are two direction vectors [[x], [y]]; the third is their cross product")
        e0 = ax[0] / np.linalg.norm(ax[0])
        e1 = ax[1] - (ax[1] @ e0) * e0
        if np.linalg.norm(e1) < 1e-9:
            raise ValueError("box axes must not be parallel")
        e1 = e1 / np.linalg.norm(e1)
        self.R = np.stack([e0, e1, np.cross(e0, e1)])      # rows: the box's axes in world coordinates

    def sdf(self, p):
        p = np.asarray(p, float)
        q = np.abs((p - self.center) @ self.R.T) - 0.5 * self.size
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        return outside + np.minimum(q.max(axis=-1), 0.0)

    def bounds(self):
        ext = np.abs(self.R.T) @ (0.5 * self.size)
        return self.center - ext, self.center + ext

    def to_manifold(self):
        import manifold3d as m3d
        m = np.zeros((3, 4))
        m[:, :3] = self.R.T
        m[:, 3] = self.center
        return m3d.Manifold.cube(tuple(self.size), center=True).transform(m)

    def to_spec(self):
        return {"type": "box", "center": self.center.tolist(), "size": self.size.tolist(),
                "axes": self.R[:2].tolist()}


class HeightField(Shape):
    """One side of a surface that is a height over a plane: the points
    with n.x below (or above) h(u, v), h sampled on a square grid in the
    plane's (u, v) = (e1.x, e2.x) and bilinear between samples, held at the
    edge value past the grid. A stepped or design-line-following parting
    surface (shells.py): any such surface parts along n.

    {"type": "heightfield", "normal": [..], "axes": [[e1], [e2]],
     "origin": [u0, v0], "step": d, "heights": [[h(u0, v0), h(u0, v0 + d),
     ..], ..], "side": "below" | "above", "offset"?: mm, "depth": mm}

    `offset` moves the surface along n. `depth` bounds the region: how
    far it reaches past the surface. The distance is the height gap over
    sqrt(1 + |grad h|^2): exact on a plane, close where the surface tilts
    smoothly, an overestimate beside a steep step."""

    kind = "heightfield"

    def __init__(self, normal, axes, origin, step, heights, side="below", offset=0.0, depth=1000.0):
        n = np.asarray(normal, float)
        self.n = n / np.linalg.norm(n)
        ax = np.asarray(axes, float)
        e1 = ax[0] - (ax[0] @ self.n) * self.n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(self.n, e1)
        if ax[1] @ e2 < 0:
            e2 = -e2
        self.e1, self.e2 = e1, e2
        self.origin = np.asarray(origin, float).reshape(2)
        self.step = float(step)
        self.H = np.atleast_2d(np.asarray(heights, float))
        if self.H.shape[0] < 2 or self.H.shape[1] < 2:
            raise ValueError("heightfield heights need at least a 2 x 2 grid")
        if side not in ("below", "above"):
            raise ValueError("heightfield side is 'below' or 'above'")
        self.side = side
        self.offset = float(offset)
        self.depth = float(depth)
        gy, gx = np.gradient(self.H, self.step)
        self._G = (gy, gx)

    def _interp(self, P, F):
        uv = np.stack([P @ self.e1, P @ self.e2], -1)
        f = (uv - self.origin) / self.step
        nu, nv = self.H.shape
        fi = np.clip(f[..., 0], 0.0, nu - 1.000001)
        fj = np.clip(f[..., 1], 0.0, nv - 1.000001)
        i, j = np.floor(fi).astype(int), np.floor(fj).astype(int)
        a, b = fi - i, fj - j
        return ((1 - a) * (1 - b) * F[i, j] + a * (1 - b) * F[i + 1, j] + (1 - a) * b * F[i, j + 1]
                + a * b * F[i + 1, j + 1])

    def height(self, P):
        return self._interp(np.asarray(P, float), self.H) + self.offset

    def sdf(self, p):
        from . import trilerp
        P = np.asarray(p, float)
        if trilerp.many(P):
            h, g0, g1 = trilerp.bilinear((self.H, *self._G), P @ self.e1, P @ self.e2, self.origin, self.step)
            gap = P @ self.n - (h + self.offset)
        else:
            gap = P @ self.n - self.height(P)
            g0, g1 = self._interp(P, self._G[0]), self._interp(P, self._G[1])
        g2 = g0 ** 2 + g1 ** 2
        d = gap / np.sqrt(1.0 + g2)
        d = d if self.side == "below" else -d
        # bounded: `depth` past the surface
        far = (-gap - self.depth) if self.side == "below" else (gap - self.depth)
        return np.maximum(d, far)

    def _corners(self):
        nu, nv = self.H.shape
        u = self.origin[0] + np.array([0.0, (nu - 1) * self.step])
        v = self.origin[1] + np.array([0.0, (nv - 1) * self.step])
        lo_h, hi_h = float(self.H.min()) + self.offset, float(self.H.max()) + self.offset
        hs = (lo_h - self.depth, hi_h) if self.side == "below" else (lo_h, hi_h + self.depth)
        return np.array([uu * self.e1 + vv * self.e2 + hh * self.n for uu in u for vv in v for hh in hs])

    def bounds(self):
        c = self._corners()
        return c.min(axis=0), c.max(axis=0)

    def to_manifold(self):
        import manifold3d as m3d
        nu, nv = self.H.shape
        U = self.origin[0] + np.arange(nu) * self.step
        V = self.origin[1] + np.arange(nv) * self.step
        top = self.H + self.offset
        far = (top.min() - self.depth) if self.side == "below" else (top.max() + self.depth)
        uu, vv = np.meshgrid(U, V, indexing="ij")
        surf = uu[..., None] * self.e1 + vv[..., None] * self.e2 + top[..., None] * self.n
        flat = uu[..., None] * self.e1 + vv[..., None] * self.e2 + far * self.n
        verts = np.concatenate([surf.reshape(-1, 3), flat.reshape(-1, 3)])
        off = nu * nv
        idx = np.arange(off).reshape(nu, nv)
        tris = []
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        tris += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
        tris += [np.stack([a, c, b], 1) + off, np.stack([a, d, c], 1) + off]
        ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
        r1 = np.roll(ring, -1)
        tris += [np.stack([ring, ring + off, r1], 1), np.stack([r1, ring + off, r1 + off], 1)]
        F = np.concatenate(tris).astype(np.uint32)
        mesh = m3d.Mesh(vert_properties=np.asarray(verts, np.float32), tri_verts=F)
        man = m3d.Manifold(mesh)
        if man.is_empty() or man.volume() <= 0:
            mesh = m3d.Mesh(vert_properties=np.asarray(verts, np.float32), tri_verts=F[:, ::-1].copy())
            man = m3d.Manifold(mesh)
        return man

    def to_spec(self):
        return {"type": "heightfield", "normal": self.n.tolist(), "axes": [self.e1.tolist(), self.e2.tolist()],
                "origin": self.origin.tolist(), "step": self.step,
                "heights": np.round(self.H, 4).tolist(), "side": self.side, "offset": self.offset,
                "depth": self.depth}


class Cylinder(Shape):
    """Flat-capped cylinder from p0 to p1 with radius r. With `rInner` it is a
    tube (a bearing boss, a bolt collar): material between rInner and r.
    {"type": "cylinder", "p0": [..], "p1": [..], "r": 11, "rInner"?: 6}.
    {"center", "axis": "x"|"y"|"z"|[..], "length", "r"} is accepted too."""

    kind = "cylinder"

    def __init__(self, p0, p1, r, r_inner=0.0):
        self.p0 = _vec(p0, name="cylinder p0")
        self.p1 = _vec(p1, name="cylinder p1")
        self.r = float(r)
        self.r_inner = float(r_inner or 0.0)
        self.length = float(np.linalg.norm(self.p1 - self.p0))
        if self.length <= 0:
            raise ValueError("cylinder p0 and p1 must differ")
        if self.r <= 0 or not (0 <= self.r_inner < self.r):
            raise ValueError("cylinder needs r > 0 and 0 <= rInner < r")
        self.axis = (self.p1 - self.p0) / self.length

    def sdf(self, p):
        p = np.asarray(p, float)
        ax = self.axis
        k = int(np.argmax(np.abs(ax)))
        if abs(ax[k]) == 1.0:
            # along x, y or z (the usual bore, boss or channel): two columns
            i, j = [x for x in range(3) if x != k]
            t = (p[..., k] - self.p0[k]) * ax[k]
            u, v = p[..., i] - self.p0[i], p[..., j] - self.p0[j]
            radial = np.sqrt(u * u + v * v)
        else:
            d = p - self.p0
            t = d @ ax
            radial = np.sqrt(np.maximum(np.einsum("...i,...i->...", d, d) - t * t, 0.0))
        half = 0.5 * self.length
        # 2D (radial, axial) box SDF; a tube is the band rInner..r.
        if self.r_inner > 0:
            mid = 0.5 * (self.r + self.r_inner)
            rad_q = np.abs(radial - mid) - 0.5 * (self.r - self.r_inner)
        else:
            rad_q = radial - self.r
        ax_q = np.abs(t - half) - half
        a, b = np.maximum(rad_q, 0.0), np.maximum(ax_q, 0.0)
        return np.sqrt(a * a + b * b) + np.minimum(np.maximum(rad_q, ax_q), 0.0)

    def bounds(self):
        # Exact AABB of a capped cylinder: each cap disc extends r*sqrt(1-a_i^2)
        # along axis i.
        ext = self.r * np.sqrt(np.clip(1.0 - self.axis ** 2, 0.0, 1.0))
        lo = np.minimum(self.p0, self.p1) - ext
        hi = np.maximum(self.p0, self.p1) + ext
        return lo, hi

    def _align(self, man):
        """Map a +Z cylinder standing on the origin onto p0 -> p1."""
        z = np.array([0.0, 0.0, 1.0])
        a = self.axis
        v = np.cross(z, a)
        s = np.linalg.norm(v)
        c = float(z @ a)
        if s < 1e-12:
            rot = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            rot = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
        mat = np.hstack([rot, self.p0[:, None]])
        return man.transform(mat)

    def to_manifold(self):
        import manifold3d as m3d
        outer = m3d.Manifold.cylinder(self.length, self.r, self.r, _CIRCLE_SEGMENTS)
        if self.r_inner > 0:
            # Overshoot the inner cut so its caps never coincide with the outer.
            inner = m3d.Manifold.cylinder(self.length + 2.0, self.r_inner, self.r_inner,
                                          _CIRCLE_SEGMENTS).translate((0, 0, -1.0))
            outer = outer - inner
        return self._align(outer)

    def to_spec(self):
        out = {"type": "cylinder", "p0": self.p0.tolist(), "p1": self.p1.tolist(), "r": self.r}
        if self.r_inner > 0:
            out["rInner"] = self.r_inner
        return out


class Slot(Shape):
    """A slot with round ends (a stadium), straight through along `axis`: a USB-C port, a pill of a button, an air slot.
    {"type": "slot", "center": [..], "axis": "x"|"y"|"z"|[..], "size": [long, short], "length": along the axis,
    "long"?: the way its long side runs, by default the first of x, y, z across the axis}. `size` is overall, round
    ends included; the ends' radius is half the short side. The distance is exact everywhere, and the solid's ends
    have a corner every 3 degrees or closer, on the tangent points too, so its flats run into its ends without a step."""

    kind = "slot"

    def __init__(self, center, axis, size, length, long=None):
        self.center = _vec(center, name="slot center")
        a = _vec(_AXES[axis] if isinstance(axis, str) and axis in _AXES else axis, name="slot axis")
        if long is None:
            long = np.eye(3)[next(k for k in range(3) if abs(a[k]) < 0.9 * np.linalg.norm(a))]
        u = _vec(_AXES[long] if isinstance(long, str) and long in _AXES else long, name="slot long")
        a = a / np.linalg.norm(a)
        u = u - (u @ a) * a
        if np.linalg.norm(u) < 1e-9:
            raise ValueError("slot 'long' runs across its axis, not along it")
        u = u / np.linalg.norm(u)
        self.size, self.length = _vec(size, 2, name="slot size"), float(length)
        if self.size.min() <= 0 or self.length <= 0:
            raise ValueError("slot needs size and length > 0")
        if self.size[0] < self.size[1]:
            raise ValueError(f"slot size is [long, short], got {self.size.tolist()}; `long` says which way the long side runs")
        self.r = 0.5 * float(self.size[1])
        self.span = 0.5 * float(self.size[0]) - self.r                  # from its middle to an end's own centre
        self.axis, self.long = a, u
        self.R = np.stack([u, np.cross(a, u), a])                       # rows: long, short, axis

    def sdf(self, p):
        q = np.abs((np.asarray(p, float) - self.center) @ self.R.T)
        across = np.hypot(np.maximum(q[..., 0] - self.span, 0.0), q[..., 1]) - self.r
        along = q[..., 2] - 0.5 * self.length
        return np.hypot(np.maximum(across, 0.0), np.maximum(along, 0.0)) + np.minimum(np.maximum(across, along), 0.0)

    def bounds(self):
        ext = self.span * np.abs(self.long) + self.r * np.sqrt(np.clip(1.0 - self.axis ** 2, 0.0, 1.0)) + 0.5 * self.length * np.abs(self.axis)
        return self.center - ext, self.center + ext

    def outline(self):
        """Its section as [long, short] corners, counterclockwise about its middle."""
        from .sharp import segments_for
        n = max(60, int(np.ceil(segments_for(self.r) / 2)))
        t = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n + 1)
        end = self.r * np.column_stack([np.cos(t), np.sin(t)])
        ring = np.vstack([end + [self.span, 0.0], -end - [self.span, 0.0]])
        return ring if self.span > 0 else np.delete(ring, [n, 2 * n + 1], axis=0)

    def to_manifold(self):
        import manifold3d as m3d
        man = m3d.Manifold.extrude(m3d.CrossSection([self.outline()]), self.length).translate((0.0, 0.0, -0.5 * self.length))
        return man.transform(np.hstack([self.R.T, self.center[:, None]]))

    def ends(self):
        """Its two round ends as the cylinders they are part of (for what reads surfaces off a shape)."""
        e, a = self.span * self.long, 0.5 * self.length * self.axis
        return [Cylinder(self.center + x * e - a, self.center + x * e + a, self.r) for x in ((1.0, -1.0) if self.span > 0 else (0.0,))]

    def to_spec(self):
        return {"type": "slot", "center": self.center.tolist(), "axis": self.axis.tolist(), "long": self.long.tolist(),
                "size": self.size.tolist(), "length": self.length}


class Sphere(Shape):
    kind = "sphere"

    def __init__(self, center, r):
        self.center = _vec(center, name="sphere center")
        self.r = float(r)
        if self.r <= 0:
            raise ValueError("sphere r must be > 0")

    def sdf(self, p):
        p = np.asarray(p, float)
        x, y, z = (p[..., i] - self.center[i] for i in range(3))
        return np.sqrt(x * x + y * y + z * z) - self.r

    def bounds(self):
        return self.center - self.r, self.center + self.r

    def to_manifold(self):
        import manifold3d as m3d
        return m3d.Manifold.sphere(self.r, _CIRCLE_SEGMENTS).translate(tuple(self.center))

    def to_spec(self):
        return {"type": "sphere", "center": self.center.tolist(), "r": self.r}


class Streams(Shape):
    """A body shaped by the flows through it: each stream is a centreline (a cubic spline through
    `path`, leaving straight along its first and last segment so the ends are square) and a round
    section that grows from `r_end` at both ends to `r_mid` between, as a raised sine (zero
    second derivative at the ends when `sharp` is 1; at 0.5 it narrows steadily into the end).
    Streams join with a curvature-continuous union of reach `blend`. Each end is cut flat, where a
    port or plenum sits. Assumption: this shape's own `sdf` is a distance to the nearest of 0.25 mm
    samples of the centreline less the radius there, so it is exact on the centreline's normals
    and a shade short where the section changes fast."""

    kind = "streams"

    def __init__(self, streams, blend=6.0):
        from scipy.interpolate import CubicSpline
        from scipy.spatial import cKDTree
        self.blend = float(blend)
        self.tubes, self._spec = [], []
        for st in streams:
            path = np.asarray(st["path"], float).reshape(-1, 3)
            if len(path) < 2:
                raise ValueError("a stream's path needs at least 2 points")
            r_end, r_mid = float(st["rEnd"]), float(st.get("rMid", st["rEnd"]))
            sharp = float(st.get("sharp", 0.5))
            if min(r_end, r_mid) <= 0:
                raise ValueError("stream radii must be > 0")
            chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            d0 = (path[1] - path[0]) / np.linalg.norm(path[1] - path[0])
            d1 = (path[-1] - path[-2]) / np.linalg.norm(path[-1] - path[-2])
            spl = CubicSpline(chord, path, bc_type=((1, d0), (1, d1)))
            s = np.linspace(0.0, chord[-1], max(int(chord[-1] / 0.25), 16))
            pts = spl(s)
            u = s / chord[-1]
            r = r_end + (r_mid - r_end) * (0.5 - 0.5 * np.cos(2 * np.pi * u)) ** sharp
            tan = spl(s, 1)
            tan /= np.linalg.norm(tan, axis=1)[:, None]
            self.tubes.append((cKDTree(pts), r, pts, tan, s))
            self._spec.append({"path": path.tolist(), "rEnd": r_end, "rMid": r_mid, "sharp": sharp})
        self._lo = np.min([p.min(axis=0) - r.max() for _, r, p, _, _ in self.tubes], axis=0)
        self._hi = np.max([p.max(axis=0) + r.max() for _, r, p, _, _ in self.tubes], axis=0)

    def _one(self, q, tube):
        tree, r, pts, tan, arc = tube
        d, i = tree.query(q)
        # the section at the point's own place along the centreline, not its nearest sample's
        d = d - np.interp(arc[i] + np.einsum("ij,ij->i", q - pts[i], tan[i]), arc, r)
        # flat ends: past the last sample's plane, or before the first's
        return np.maximum(d, np.maximum((q - pts[-1]) @ tan[-1], -((q - pts[0]) @ tan[0])))

    def sdf(self, p):
        from .reconstruct import G2_SCALE, _g2_union
        p = np.asarray(p, float)
        q = p.reshape(-1, 3)
        d = self._one(q, self.tubes[0])
        for t in self.tubes[1:]:
            d = _g2_union(d, self._one(q, t), self.blend * G2_SCALE)
        return d.reshape(p.shape[:-1])

    def bounds(self):
        return self._lo.copy(), self._hi.copy()

    def to_spec(self):
        return {"type": "streams", "streams": self._spec, "blend": self.blend}


_TREES = weakref.WeakKeyDictionary()     # MeshShape -> its libigl trees, beside it so a shape still pickles


def _oldest_out(root, cap):
    """Files in `root` deleted, longest unread first, until what is left is
    within `cap` bytes. (Two days of enclosures left 48 GB of distance grids
    and filled the disk, which ended a design, 2027-01-02.)"""
    with os.scandir(root) as it:
        files = [(f.stat(), f.path) for f in it if f.is_file()]
    over = sum(s.st_size for s, _ in files) - cap
    for s, path in sorted(files, key=lambda q: q[0].st_mtime):
        if over <= 0:
            break
        try:
            os.remove(path)
        except FileNotFoundError:
            pass                                            # another run got there first
        over -= s.st_size


class MeshShape(Shape):
    """An arbitrary closed mesh (STL/3MF/OBJ path, or a trimesh in code): the
    way an agent hands over geometry it already modeled — a motor body as a
    keep-out, a flange it drew in build123d as preserved material.

    Signed distance comes from a voxel grid built once (ray-parity occupancy
    plus distance transforms, trilinearly interpolated), so it costs the same
    per point as the analytic shapes. Accuracy is about half a grid cell,
    1/160 of the mesh's largest extent, which is far below the optimizer's
    resolution; the exact mesh is still what the final booleans use."""

    kind = "mesh"
    _GRID_CELLS = 160
    _GRIDS = weakref.WeakValueDictionary()             # what the grid is made of: a live shape that built it
    # one build at a time: verify's geometry thread and its analysis ask the same shape for its first distance together,
    # and two threads' ray queries on one mesh's rtree crash the process (half the runs of a small plate, 2026-12-31)
    _BUILDING = threading.RLock()

    def __init__(self, mesh, path=None):
        import trimesh
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("MeshShape needs a trimesh.Trimesh")
        if not mesh.is_watertight:
            raise ValueError("mesh shape must be watertight (closed) to have an inside")
        if mesh.volume < 0:
            # an inside-out file (marching cubes of a void, an exporter's flipped normals) is still the solid it
            # encloses: its distance field never knew the difference, but a boolean with its exact manifold read it as
            # the complement (the Dream Recorder's five grille cutters, volume -457 mm3 ... -90 mm3, cut nothing clean)
            mesh = mesh.copy()
            mesh.invert()
        self.mesh = mesh
        self.path = path
        self._grid = None
        self._band = 0.0
        self._out = 0.0

    def _grid_key(self):
        """Equal for two shapes only if their grid, and so their sdf, is the same: the mesh's own contents."""
        return ("mesh", hash(self.mesh), len(self.mesh.vertices), len(self.mesh.faces), self._GRID_CELLS, self._band, self._out)

    def _ready_grid(self):
        """The grid, made on first use; a second thread asking meanwhile waits for it."""
        grid = self._grid
        if grid is None:
            with self._BUILDING:
                if self._grid is None:
                    self._build_grid()
                grid = self._grid
        return grid

    def _build_grid(self):
        from .edtops import edt
        from .verify import voxelize

        # a study names its skin once per region cut from it, each read from the file as its own shape: the tool
        # grip built the same grid five times a reconstruction
        key = self._grid_key()
        twin = self._GRIDS.get(key)
        grid = None if twin is None else twin._grid
        if grid is not None and twin._grid_key() == key:
            self._grid = grid
            return
        size = float(np.max(self.mesh.extents))
        pitch = max(size, 0.5 * (size + 2.0 * self._out)) / self._GRID_CELLS     # at most twice the cells each way
        solid, origin = voxelize(self.mesh, pitch)
        # past the pad the sdf is only the distance to the box. A 6 mm light with a pin, grown 0.2 mm, passed its pad
        # (0.15 mm) and got a plate as wide as its flange level with the pin's tip, which cut the skin to a 0.02 mm film
        pad = max(4, int(np.ceil(self._out / pitch)) + 2)
        solid = np.pad(solid, pad)
        origin = origin - pad * pitch
        dist = (edt(~solid) - edt(solid)) * pitch
        dist -= 0.5 * pitch * np.sign(dist)   # EDT is centre to centre; the surface is between
        if self._band:
            dist = self._exact_band(dist, origin, pitch, self._band)
        self._grid = (dist, origin, pitch)
        self._GRIDS[key] = self

    def _exact_band(self, dist, origin, pitch, width):
        """The grid's distances within `width` mm of the surface made exact
        (closest point on the faces), cached on disk by mesh and grid. The
        voxel distances are good to half a cell, 0.37 mm on the touch
        microphone: a 1.0 mm skin offset from them printed 0.65-1.18 mm
        thick, in ridges a cell apart. Interpolated between exact nodes the
        error is about h^2 / 8R, a hundredth of a millimetre."""
        import hashlib
        key = hashlib.sha1(np.ascontiguousarray(self.mesh.vertices, np.float64).tobytes()
                           + np.ascontiguousarray(self.mesh.faces, np.int64).tobytes()
                           + np.array([pitch, width, *origin, *dist.shape], float).tobytes()).hexdigest()[:20]
        root = os.environ.get("LOADPATH_SDF_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "loadpath", "sdf"))
        path = os.path.join(root, key + ".npy")
        try:
            out = np.load(path)
            os.utime(path)                                  # read again is kept longest
            return out
        except (OSError, ValueError, EOFError):             # none, or one a full disk cut short
            pass
        band = np.abs(dist) <= width + pitch
        idx = np.argwhere(band)
        pts = origin + (idx + 0.5) * pitch
        coarse = dist[band]
        exact = self._band_by_faces(band, pts, coarse, origin, pitch, width)
        if exact is None:
            exact = self.exact_sdf(pts, grid_sign=coarse, cell=pitch)
        out = dist.copy()
        out[band] = exact
        try:
            os.makedirs(root, exist_ok=True)
            part = f"{path}.{os.getpid()}-{threading.get_ident()}.part"
            try:
                with open(part, "wb") as fh:
                    np.save(fh, out)
                os.replace(part, path)                      # whole or not at all, for a run that reads beside this one
            finally:
                if os.path.exists(part):
                    os.remove(part)
            _oldest_out(root, float(os.environ.get("LOADPATH_SDF_CACHE_MB", "10000")) * 1e6)
        except OSError:
            pass
        return out

    def _band_by_faces(self, band, pts, coarse, origin, pitch, width):
        """`exact_sdf` at a band of the grid's own nodes without libigl, compiled: trimesh's closest_point took minutes there, so
        callers left the band out and their distances half a cell off. None where libigl is there to do it, or numba is not."""
        from . import trilerp
        try:
            import igl  # noqa: F401
            return None
        except ImportError:
            if trilerp.nb is None:
                return None
        d, face, foot = trilerp.near_faces(self.mesh.vertices, self.mesh.faces, origin, pitch, band, width + 2.0 * pitch)
        sign = np.sign(coarse)
        near = (face >= 0) & (np.minimum(np.abs(coarse), d) < 1.5 * pitch)
        if near.any():
            sign[near] = self._side(pts[near], foot[near], face[near])
        return np.where(face >= 0, sign * d, coarse)

    def exact_band(self, width: float, out: float = 0.0):
        """Ask for exact distances within `width` mm of the surface (an
        offset surface that deep is traced on them), on a grid that reaches
        `out` mm past the mesh. Rebuilds the grid."""
        if width > self._band or out > self._out:
            self._band = max(self._band, float(width))
            self._out = max(self._out, float(out))
            self._grid = None

    def sdf(self, p):
        from . import trilerp
        dist, origin, pitch = self._ready_grid()
        p = np.asarray(p, float).reshape(-1, 3)
        if trilerp.many(p, dist, 1):
            return trilerp.grid_sdf(dist, p, origin, pitch, 0.5, *self.bounds(), 4 * pitch)
        coords = ((p - origin) / pitch - 0.5).T
        inside_grid = np.all((coords >= 0) & (coords <= (np.asarray(dist.shape)[:, None] - 1)), axis=0)
        out = trilerp.sample(dist, coords)
        # Beyond the padded grid, distance to the box is a fine lower bound.
        lo, hi = self.bounds()
        q = np.maximum(np.maximum(lo - p, p - hi), 0.0)
        return np.where(inside_grid, out, np.maximum(np.linalg.norm(q, axis=1), 4 * pitch))

    def contains(self, p):
        return self.sdf(p) <= 0.0

    def _trees(self, igl):
        """libigl's trees over the mesh, built once: a caller that asks about a few points at a time (the wall check
        climbing to the middle of each thin wall) otherwise built both again at every call."""
        got = _TREES.get(self)
        if got is None or got[0] is not self.mesh:
            V, F = np.asarray(self.mesh.vertices, float), np.asarray(self.mesh.faces, np.int64)
            if hasattr(igl, "AABB") and hasattr(igl, "FastWindingNumberBVH"):
                near, wind = igl.AABB(), igl.FastWindingNumberBVH()
                near.init(V, F)
                wind.init(V, F, 2)
                got = (self.mesh, V, F, lambda q: near.squared_distance(V, F, np.ascontiguousarray(q))[0],
                       lambda q: wind.winding_number(np.ascontiguousarray(q)))
            else:
                got = (self.mesh, V, F, lambda q: igl.point_mesh_squared_distance(q, V, F)[0],
                       lambda q: igl.fast_winding_number(V, F, q))
            _TREES[self] = got
        return got[1:]

    def exact_sdf(self, p, chunk=20_000, grid_sign=None, cell=None):
        """Signed distance to the mesh itself (closest point on its faces),
        for where half a grid cell matters: an offset surface 1 mm inside
        this mesh, which the grid sdf put up to a sixth of a millimetre off,
        in ridges a grid cell apart. Sign from the grid sdf, which is right
        away from the surface, and from ray parity within a cell of it."""
        from trimesh.proximity import closest_point
        p = np.asarray(p, float).reshape(-1, 3)
        out = np.empty(len(p))
        if grid_sign is None:
            g = self.sdf(p)
        else:
            g = np.asarray(grid_sign, float)
        if cell is None:
            cell = self._grid[2] if self._grid is not None else float(np.max(self.mesh.extents)) / self._GRID_CELLS
        try:
            import igl
        except ImportError:
            igl = None
        if igl is not None:
            # libigl (loadpath[exterior]): an AABB tree in C++, two orders
            # faster than trimesh's closest_point on a dense wrapped skin
            V, F, nearest, winding = self._trees(igl)
            for s in range(0, len(p), 1_000_000):
                q = p[s:s + 1_000_000]
                d = np.sqrt(np.maximum(nearest(q), 0.0))
                sign = np.sign(g[s:s + 1_000_000])
                # near by the grid or by the exact distance: the grid can miss a wall thinner than its cell
                near = np.minimum(np.abs(g[s:s + 1_000_000]), d) < 1.5 * cell
                if near.any():
                    sign[near] = np.where(winding(q[near]) > 0.5, -1.0, 1.0)
                out[s:s + 1_000_000] = sign * d
            return out
        for s in range(0, len(p), chunk):
            q = p[s:s + chunk]
            # one thread at a time on a mesh's rtree: two threads' queries on one tree corrupt memory (the segfault in
            # tests/test_skinribs.py on GitHub, where libigl is not installed and narrowband threads meet here)
            with _RTREE_LOCK:
                c, d, tid = closest_point(self.mesh, q)
            sign = np.sign(g[s:s + chunk])
            near = np.minimum(np.abs(g[s:s + chunk]), d) < 1.5 * cell
            if near.any():
                # the side of the closest face, where the point is clearly
                # off it (not beside an edge); ray parity for the rest, a
                # few at a time: without embree, trimesh holds every
                # candidate triangle of every ray at once (48M triangles for
                # 500 rays through a generated speaker's skin)
                sn = self._side(q[near], c[near], tid[near])
                sign[near] = sn
            out[s:s + chunk] = sign * d
        return out

    def _side(self, q, c, tid):
        """+1 outside / -1 inside for points q whose closest point on the
        mesh is c (on face tid): the sign of (q - c) against the pseudo-normal
        of the feature c lies on (face, edge or vertex; Baerentzen and Aanaes
        2005), which is exact for a closed manifold and costs no ray casts
        (trimesh's ray parity was 85% of an enclosure split's time)."""
        from trimesh.triangles import points_to_barycentric
        m = self.mesh
        if getattr(self, "_pn", None) is None:
            fn = np.asarray(m.face_normals, float)
            F = np.asarray(m.faces)
            vn = np.zeros((len(m.vertices), 3))
            ang = np.asarray(m.face_angles, float)
            for k in range(3):
                np.add.at(vn, F[:, k], fn * ang[:, k:k + 1])
            en = np.zeros((int(m.edges_unique_inverse.max()) + 1, 3))
            np.add.at(en, np.asarray(m.edges_unique_inverse), np.repeat(fn, 3, axis=0))
            self._pn = (fn, vn, en.reshape(-1, 3), np.asarray(m.edges_unique_inverse).reshape(-1, 3))
        fn, vn, en, e_of = self._pn
        tri = np.asarray(m.triangles, float)[tid]
        bary = points_to_barycentric(tri, c)
        eps = 1e-7
        low = bary < eps
        nlow = low.sum(axis=1)
        N = fn[tid].copy()
        # two coordinates ~0: the closest point is the vertex whose weight is ~1
        v = nlow == 2
        if v.any():
            k = np.argmax(bary[v], axis=1)
            N[v] = vn[np.asarray(m.faces)[tid[v], k]]
        e = nlow == 1
        if e.any():
            k = np.argmax(low[e], axis=1)         # the vertex whose weight is ~0
            edge = (k + 1) % 3                    # the edge opposite it: (v1,v2)=1, (v2,v0)=2, (v0,v1)=0
            N[e] = en[e_of[tid[e], edge]]
        return np.where(np.einsum("ij,ij->i", q - c, N) > 0, 1.0, -1.0)

    def bounds(self):
        b = np.asarray(self.mesh.bounds, float)
        return b[0].copy(), b[1].copy()

    def to_manifold(self):
        return manifold_from_trimesh(self.mesh)

    def to_spec(self):
        if getattr(self, "brep", None) is not None:
            return dict(self.brep)
        if self.path is None:
            raise ValueError("an in-memory mesh shape has no JSON form")
        return {"type": "mesh", "path": self.path}


_RTREE_LOCK = threading.Lock()


_AXES = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}


if hasattr(os, "register_at_fork"):      # a worker forked during a build must not wait for a thread it does not have
    os.register_at_fork(after_in_child=lambda: setattr(MeshShape, "_BUILDING", threading.RLock()))


class GridSDF(Shape):
    """A sampled signed distance field: {"type": "sdf", "path": "x.npz"}, the
    file `exterior.save_sdf` writes (distance in mm on a node grid, negative
    inside; origin; pitch). How an SDF tool's shape (libfive, the `sdf`
    package, a field graph) comes in without code in the study, and how an
    interior goes back out to one."""

    kind = "sdf"

    def __init__(self, grid, origin, pitch, path=None):
        self.grid = np.asarray(grid, np.float32)
        self.origin = np.asarray(origin, float)
        self.pitch = float(pitch)
        self.path = path
        self.body = None         # (fairbody.Body, mounting faces) the grid samples, when it is one
        self._mesh = None

    @classmethod
    def load(cls, path, name=None, grid=None):
        if str(path).lower().endswith(".vdb"):
            from .vdb import read_vdb
            gs = read_vdb(path)
            if grid is not None:
                gs = [g for g in gs if g["name"] == grid] or gs[:0]
            g = next((g for g in gs if g["class"] == "level set"), gs[0] if gs else None)
            if g is None:
                raise ValueError(f"sdf file {path!r} has no grid {grid!r}")
            return cls(g["values"], g["origin"], g["pitch"], name or path)
        z = np.load(path)
        for k in ("distance", "origin", "pitch"):
            if k not in z:
                raise ValueError(f"sdf file {path!r} has no {k!r} (see loadpath.exterior.save_sdf)")
        if "units" in z and str(z["units"]) != "mm":
            raise ValueError(f"sdf file {path!r}: units must be mm")
        out = cls(z["distance"], z["origin"], float(z["pitch"]), name or path)
        if "body" in z:
            from .fairbody import Body
            out.body = Body(z["body"], z["bodyAxis"]), [(int(i), int(sign), float(at)) for i, sign, at in z["walls"]]
        return out

    def sdf(self, p):
        from . import trilerp
        p = np.asarray(p, float).reshape(-1, 3)
        if trilerp.many(p, self.grid):
            return trilerp.grid_sdf(self.grid, p, self.origin, self.pitch, 0.0, *self.bounds(), self.pitch)
        coords = ((p - self.origin) / self.pitch).T
        n = np.asarray(self.grid.shape)[:, None]
        inside = np.all((coords >= 0) & (coords <= n - 1), axis=0)
        out = trilerp.sample(self.grid, coords)
        lo, hi = self.bounds()
        q = np.maximum(np.maximum(lo - p, p - hi), 0.0)
        return np.where(inside, out, np.maximum(np.linalg.norm(q, axis=1), self.pitch))

    def contains(self, p):
        return self.sdf(p) <= 0.0

    def bounds(self):
        return self.origin.copy(), self.origin + (np.asarray(self.grid.shape) - 1) * self.pitch

    def mesh(self):
        if self._mesh is None:
            from .exterior import _marching
            F = self.grid.copy()
            F[0], F[-1], F[:, 0], F[:, -1], F[:, :, 0], F[:, :, -1] = (3 * self.pitch,) * 6
            self._mesh = _marching(F, self.origin, self.pitch)
        return self._mesh

    def to_manifold(self):
        return manifold_from_trimesh(self.mesh())

    def to_spec(self):
        if self.path is None:
            raise ValueError("an in-memory SDF grid has no JSON form; save it with exterior.save_sdf")
        return {"type": "sdf", "path": self.path}


class Union(Shape):
    """Several shapes as one region: {"type": "union", "shapes": [..]}. For
    an interface that is several separate pieces, such as the four screw
    bosses a servo mounts on, so one load or support can act on all of them."""

    kind = "union"

    def __init__(self, shapes):
        if not shapes:
            raise ValueError("union needs at least one shape in 'shapes'")
        self.shapes = list(shapes)

    def sdf(self, p):
        return self._combined(lambda s: s.sdf(p))

    def _combined(self, read):
        """The sdf from `read(shape)`, the sdf of one of this shape's own (sdf_each)."""
        out = read(self.shapes[0])
        for s in self.shapes[1:]:
            out = np.minimum(out, read(s))
        return out

    def bounds(self):
        b = [s.bounds() for s in self.shapes]
        return np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0)

    def to_manifold(self):
        import manifold3d as m3d
        mans = [s.to_manifold() for s in self.shapes]
        return m3d.Manifold.batch_boolean(mans, m3d.OpType.Add) if len(mans) > 1 else mans[0]

    def to_spec(self):
        return {"type": "union", "shapes": [s.to_spec() for s in self.shapes]}


class Boolean(Shape):
    """The overlap of shapes ({"type": "intersect", "shapes": [..]}) or the
    first with the rest cut away ({"type": "subtract", "shapes": [..]}): a
    half ring is a tube intersected with a box, a ring with a gap a tube
    minus a box. Brief-eval agents built these as STLs by hand."""

    def __init__(self, op, shapes):
        if op not in ("intersect", "subtract"):
            raise ValueError(f"unknown boolean {op!r}")
        if len(shapes) < 2:
            raise ValueError(f"{op} needs at least two shapes in 'shapes'")
        self.kind = op
        self.parts = list(shapes)

    def sdf(self, p):
        return self._combined(lambda s: s.sdf(p))

    def _combined(self, read):
        """The sdf from `read(shape)`, the sdf of one of this shape's own (sdf_each)."""
        out = read(self.parts[0])
        for s in self.parts[1:]:
            out = np.maximum(out, read(s)) if self.kind == "intersect" else np.maximum(out, -read(s))
        return out

    def bounds(self):
        if self.kind == "subtract":
            return self.parts[0].bounds()
        b = [s.bounds() for s in self.parts]
        lo, hi = np.max([x[0] for x in b], axis=0), np.min([x[1] for x in b], axis=0)
        if np.any(hi <= lo):
            raise ValueError("intersect: the shapes do not overlap")
        return lo, hi

    def to_manifold(self):
        import manifold3d as m3d
        mans = [s.to_manifold() for s in self.parts]
        if self.kind == "intersect":
            out = m3d.Manifold.batch_boolean(mans, m3d.OpType.Intersect)
        else:
            out = mans[0] - m3d.Manifold.batch_boolean(mans[1:], m3d.OpType.Add)
        # slivers where cut faces nearly meet fold through each other once
        # an STL rounds them to float32 (a skin cut by a USB-C port): collapse
        # edges under _SLIVER (0.1 um), which moves no surface
        return out.simplify(_SLIVER)

    def to_spec(self):
        return {"type": self.kind, "shapes": [s.to_spec() for s in self.parts]}


class Offset(Shape):
    """Another shape grown (offset > 0) or shrunk (offset < 0) by a distance:
    the level set sdf = offset. `open` lists bounding-box faces, as
    (axis, sign), that a shrunk shape runs out through instead of stopping
    short of: the shape is extruded straight out of each one from a cross
    section taken 2|offset| inside it. That is how a skin is left off the
    face a cover's ribs stand on.

    Used where no exact primitive does it (`grow`, `shrink`); the exact solid
    is marching cubes of the level set at ~1/200 of the shape's size."""

    kind = "offset"
    _CELLS = 200

    def __init__(self, base: Shape, offset: float, open=()):
        self.base = base
        self.offset = float(offset)
        self.open = [(int(a), int(np.sign(s))) for a, s in open]
        if isinstance(base, MeshShape):
            # its level set is traced on the grid sdf this deep
            base.exact_band(abs(self.offset) + 0.5, max(self.offset, 0.0))

    def _clamp(self, p):
        if not self.open:
            return p
        p = np.array(p, float, copy=True)
        lo, hi = self.base.bounds()
        inset = 2.0 * abs(self.offset)
        for a, s in self.open:
            if s < 0:
                p[..., a] = np.maximum(p[..., a], lo[a] + inset)
            else:
                p[..., a] = np.minimum(p[..., a], hi[a] - inset)
        return p

    def sdf(self, p):
        return self.base.sdf(self._clamp(np.asarray(p, float))) - self.offset

    def bounds(self):
        lo, hi = self.base.bounds()
        lo, hi = lo - self.offset, hi + self.offset
        reach = 2.0 * abs(self.offset) + 1.0
        for a, s in self.open:
            if s < 0:
                lo[a] -= reach
            else:
                hi[a] += reach
        return lo, hi

    def to_manifold(self):
        import trimesh
        from skimage import measure

        lo, hi = self.bounds()
        step = float(np.max(hi - lo)) / self._CELLS
        pad = 2
        dims = np.ceil((hi - lo) / step).astype(int) + 1 + 2 * pad
        origin = lo - pad * step
        axes = [origin[i] + np.arange(dims[i]) * step for i in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        # the grid's own border counts as outside, so the surface closes
        vals = self.sdf(pts)
        vals = vals.reshape(tuple(dims))
        vals[[0, -1], :, :] = vals[:, [0, -1], :] = vals[:, :, [0, -1]] = step
        verts, faces, _, _ = measure.marching_cubes(vals, level=0.0, spacing=(step, step, step))
        mesh = trimesh.Trimesh(verts + origin, faces[:, ::-1], process=True)
        if mesh.volume < 0:
            mesh.invert()
        return manifold_from_trimesh(mesh)

    def to_spec(self):
        raise ValueError("an offset shape is derived from the study and has no JSON form of its own")


class Thickened(Offset):
    """An Offset shrunk further by a thickness field: sdf + extra(p), with
    extra(p) >= 0 in mm (a callable on points). A skin's inner surface moved
    inward where a design thickens the skin, as one smooth surface instead
    of the cells the design grid gave it (switch._skin_lining)."""

    kind = "thickened"

    def __init__(self, base: Offset, extra):
        super().__init__(base.base, base.offset, [(a, s) for a, s in base.open])
        if isinstance(base, Thickened):
            # a skin of zoned thickness thickened again by a lining: both hold
            first = base._more
            self._more = lambda p: first(p) + extra(p)
        else:
            self._more = extra

    def thickness_at(self, p):
        """The skin thickness at points (mm): the shrink plus the field."""
        return -self.offset + self._more(np.asarray(p, float))

    def sdf(self, p):
        p = np.asarray(p, float)
        return super().sdf(p) + self._more(p)


class Shell(Shape):
    """The material of `outer` that is not in `inner`, kept inside `clip`:
    a keep-out's wall (its grown copy minus itself, inside the design space)
    or a design space's skin (itself minus its shrunk copy)."""

    kind = "shell"

    def __init__(self, outer: Shape, inner: Shape, clip: Shape | None = None):
        self.outer = outer
        self.inner = inner
        self.clip = clip

    def sdf(self, p):
        # A grid of points that is read-only is the same grid for as long as
        # it lives, and a shell is asked for it again by each shape built on
        # it (a skin cut to a box: 96 per mesh on the Flipper One body, 1.8 s
        # each on 4.4M points). One result kept per shell, handed out as a copy.
        p_ = p if isinstance(p, np.ndarray) else None
        if p_ is not None and p_.size >= 300_000 and not p_.flags.writeable:
            hit = self.__dict__.get("_sdf_memo")
            if hit is not None and hit[0]() is p_:
                return hit[1].copy()
            d = self._sdf(p)
            self._sdf_memo = (weakref.ref(p_), d.copy())
            return d
        return self._sdf(p)

    def __getstate__(self):
        # the kept read-only-grid answer (`sdf`) holds a weakref, which does not pickle (the
        # design step sends shapes to worker processes and checkpoints), and is only a cache
        state = dict(self.__dict__)
        state.pop("_sdf_memo", None)
        return state

    def _sdf(self, p):
        d = np.maximum(self.outer.sdf(p), -self.inner.sdf(p))
        return d if self.clip is None else np.maximum(d, self.clip.sdf(p))

    def bounds(self):
        lo, hi = self.outer.bounds()
        if self.clip is not None:
            clo, chi = self.clip.bounds()
            lo, hi = np.maximum(lo, clo), np.minimum(hi, chi)
        return lo, hi

    def to_manifold(self):
        man = self.outer.to_manifold() - self.inner.to_manifold()
        return man if self.clip is None else man ^ self.clip.to_manifold()

    def to_spec(self):
        raise ValueError("a shell is derived from the study and has no JSON form of its own")


def _read_key(shape):
    """Equal for two shapes only if their sdf is the same: the same object, or
    the same box, mesh, union, intersect or subtract of such."""
    if type(shape) is Box:
        return ("box", shape.lo.tobytes(), shape.hi.tobytes())
    if type(shape) is MeshShape:
        return shape._grid_key()
    if type(shape) in (Boolean, Union):
        return (shape.kind, *(_read_key(s) for s in _operands(shape)))
    return id(shape)


def _operands(shape):
    return shape.parts if type(shape) is Boolean else shape.shapes if type(shape) is Union else ()


def sdf_each(shapes, p):
    """Yields (shape, its sdf at p) for each different one of `shapes`, an
    operand several of them share read once and let go after its last use;
    the values are the ones shape.sdf(p) gives. An enclosure's drop cases
    load it slice by slice, each slice the skin cut to a box: the tool
    grip's 128 load regions are 13 different ones and hold its skin 80
    times, minutes a mesh on its fine grid. Do not write into what it yields."""
    todo, uses, kept = {}, {}, {}
    for s in shapes:
        todo.setdefault(_read_key(s), s)

    def count(s):
        k = _read_key(s)
        uses[k] = uses.get(k, 0) + 1
        if uses[k] == 1:
            for x in _operands(s):
                count(x)

    def read(s):
        k = _read_key(s)
        v = kept.pop(k, None)
        if v is None:
            v = s._combined(read) if _operands(s) else s.sdf(p)
        uses[k] -= 1
        if uses[k]:
            kept[k] = v
        return v

    for s in todo.values():
        count(s)
    for s in todo.values():
        yield s, read(s)


def grow(shape: Shape, t: float) -> Shape:
    """`shape` grown outward by t mm. Boxes and cylinders stay sharp-edged
    (a little more than a true offset at their edges, never less)."""
    if isinstance(shape, Box):
        return Box(shape.lo - t, shape.hi + t)
    if isinstance(shape, OrientedBox):
        return OrientedBox(shape.center, shape.size + 2 * t, shape.R[:2])
    if isinstance(shape, Cylinder):
        a = shape.axis
        return Cylinder(shape.p0 - t * a, shape.p1 + t * a, shape.r + t, max(shape.r_inner - t, 0.0))
    if isinstance(shape, Sphere):
        return Sphere(shape.center, shape.r + t)
    if isinstance(shape, Union):
        return Union([grow(s, t) for s in shape.shapes])
    return Offset(shape, t)


def shrink(shape: Shape, t: float, open=()) -> Shape:
    """`shape` shrunk inward by t mm, running out through the `open`
    bounding-box faces ((axis, sign) pairs)."""
    open = list(open)
    if isinstance(shape, Box):
        lo, hi = shape.lo + t, shape.hi - t
        for a, s in open:
            if s < 0:
                lo[a] = shape.lo[a] - t
            else:
                hi[a] = shape.hi[a] + t
        if np.any(hi <= lo):
            raise ValueError(f"a {t:g} mm skin fills the whole box; make it thinner")
        return Box(lo, hi)
    if isinstance(shape, Sphere) and not open:
        if shape.r <= t:
            raise ValueError(f"a {t:g} mm skin fills the whole sphere; make it thinner")
        return Sphere(shape.center, shape.r - t)
    return Offset(shape, -t, open)


# boundary triangles Sweep.to_manifold unions per batch (exact either way)
# mm: a swept triangle's prism thinner than this is skipped (a wall along
# the motion; see Sweep.to_manifold)
_SWEEP_FLAT = 1e-3
# mm: edges a boolean or sweep leaves shorter than this are collapsed
# (manifold simplify). At 1e-5 a scanner cover's skin still folded in
# float32 at its window (6 crossing faces); 1e-4 cleared it, 0.0005 mm3 moved
_SLIVER = 1e-4
_SWEEP_PRISMS = 20_000
_SWEPT = weakref.WeakKeyDictionary()      # each sweep's solid, once: every shell drawn round a part asks for it


def _swept_patches(V, F, d, L):
    """(solids, faces left): the faces `F`, all facing along `d`, swept by `L` patch by patch as solids: the patch where it ends, itself
    turned over where it starts, and a wall along its rim. A patch that lies over itself seen along `d` is no solid that way:
    it is halved until none does, and what is down to one face comes back. It does not where its rims, seen
    so, neither cross nor touch and only one of them runs round outside: how many layers lie over a point is how many rims go
    round it, holes counted off. A Raspberry Pi's sockets as their makers draw them, 410,000 triangles, took 15 minutes one prism at a time."""
    import manifold3d as m3d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    Q = np.asarray(V @ np.linalg.svd(np.asarray(d, float)[None])[2].T)    # along the motion, and two axes across it
    solids, group, alone = [], np.zeros(len(F), np.int64), []
    while len(F):
        E = np.stack([F, np.roll(F, -1, axis=1)], -1).reshape(-1, 2)      # a -> b, three a face in turn
        of = np.repeat(np.arange(len(F)), 3)
        key, back = E[:, 0] * len(V) + E[:, 1], E[:, 1] * len(V) + E[:, 0]
        order = np.argsort(key)
        at = order[np.minimum(np.searchsorted(key[order], back), len(key) - 1)]
        met = (key[at] == back) & (group[of] == group[of[at]])            # the face over this edge is in the patch too
        k, label = connected_components(coo_matrix((np.ones(met.sum()), (of[met], of[at[met]])), shape=(len(F),) * 2), directed=False)
        rim = np.flatnonzero(~met)
        rim = rim[np.argsort(label[of[rim]], kind="stable")]
        faces = np.split(np.argsort(label, kind="stable"), np.cumsum(np.bincount(label))[:-1])
        rims = np.split(rim, np.cumsum(np.bincount(label[of[rim]], minlength=k))[:-1])
        again, half = [], []
        for f, r in zip(faces, rims):
            if len(f) == 1:
                alone.append(F[f])
                continue
            ids, T = np.unique(F[f], return_inverse=True)
            T, W, n = T.reshape(-1, 3), np.searchsorted(ids, E[r]), len(ids)
            if _one_layer(W, Q[ids][:, 1:]):
                a, b = W.T
                m = m3d.Manifold(m3d.Mesh64(np.vstack([V[ids], V[ids] + L]), np.vstack(
                    [T[:, ::-1], T + n, np.c_[b + n, a + n, a], np.c_[b + n, a, b]]).astype(np.uint64)))
                if m.status() == m3d.Error.NoError and not m.is_empty():
                    solids.append(m)
                    continue
            c = Q[F[f]].mean(1)
            c = c[:, np.argmax(np.ptp(c, axis=0))]
            again.append(f)
            half.append(2 * len(half) + (np.argsort(np.argsort(c)) >= len(f) // 2))
        F, group = (F[np.concatenate(again)], np.concatenate(half)) if again else (F[:0], group[:0])
    return solids, np.concatenate(alone) if alone else F


def _one_layer(W, view):
    """Whether the rims (segments a -> b of the points `view`) are one outer loop and holes, and meet only where one segment runs into the next."""
    from shapely import MultiLineString
    after = dict(zip(W[:, 0].tolist(), W[:, 1].tolist()))
    if len(after) < len(W):                                               # it touches itself at a corner
        return False
    loops = []
    while after:
        a, b = after.popitem()
        loop = [a, b]
        while loop[-1] in after:
            loop.append(after.pop(loop[-1]))
        loops.append(view[loop])
    area = np.array([np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]) for q in (p - p[0] for p in loops)])
    if (area * np.sign(area.sum()) > 0).sum() != 1:
        return False
    return bool(MultiLineString(loops).is_simple)


class Sweep(Shape):
    """The space a shape passes through moving `length` mm along `direction`
    from where it is drawn: a component's assembly path (a board slid in from
    below, a switch dropped onto it, a driver reaching a screw). As a
    keep-out it keeps generated structure out of the way of assembly, not
    only of the component's final place.

    Boxes and cylinders moving along an axis of their own are swept exactly
    (`sweep` returns a longer box or cylinder); anything else is the union of
    copies a fraction of a millimetre apart, so a curved shape moving
    sideways reads as a slightly scalloped slot."""

    kind = "sweep"

    def __init__(self, base: Shape, direction, length: float, step: float | None = None):
        d = np.asarray(direction, float)
        self.base = base
        self.direction = d / np.linalg.norm(d)
        self.length = float(length)
        n = max(int(np.ceil(self.length / (step or max(self.length / 200.0, 0.1)))), 1)
        self.offsets = np.linspace(0.0, self.length, n + 1)

        self._grid = None
        self._frame = None   # the grid's axes when the sweep is along a slant

    def _mesh_base(self):
        """(MeshShape, offset) when the base is a mesh, maybe moved."""
        b, off = self.base, np.zeros(3)
        if isinstance(b, Moved):
            b, off = b.base, b.offset
        return (b, off) if isinstance(b, MeshShape) else (None, None)

    def _build_grid(self):
        """A mesh swept along an axis: its distance grid's occupancy smeared
        along the axis, then a distance transform, once. Evaluating ~200
        shifted copies point by point instead took 14 GB and minutes in the
        delivered mesh's isosurface (a board's two-leg path on the touch
        microphone)."""
        from .edtops import edt
        m, off = self._mesh_base()
        dist, origin, pitch = m._ready_grid()
        # a small part swept a long way (a USB-C plug's way out across a
        # 160 mm product) on the part's own fine grid is billions of cells:
        # hold the cells along the sweep to a few times the base's own
        span = self.length + float(np.max(m.mesh.extents))
        coarse = span / pitch > 4 * m._GRID_CELLS
        if coarse:
            pitch = span / (4 * m._GRID_CELLS)
        n = int(round(self.length / pitch))
        if coarse or np.max(np.abs(self.direction)) <= 1 - 1e-9:
            # along a slant (a tilted board's slide): the same smear in a
            # frame whose first axis is the direction, the mesh read once
            # at that frame's cells. The copies point by point were 2.5 s
            # per 100k points for an 11 mm slide, and a delivered part's
            # check asks hundreds of times.
            d0 = self.direction
            e1 = np.cross(d0, np.eye(3)[int(np.argmin(np.abs(d0)))])
            e1 /= np.linalg.norm(e1)
            Q = np.stack([d0, e1, np.cross(d0, e1)])
            lo, hi = self.base.bounds()
            cn = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ Q.T
            org = cn.min(axis=0) - 8 * pitch
            dims = np.ceil((cn.max(axis=0) + 8 * pitch - org) / pitch).astype(int)
            ax = [org[i] + (np.arange(dims[i]) + 0.5) * pitch for i in range(3)]
            P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) @ Q
            value = np.pad(self.base.sdf(P).reshape(tuple(dims)), [(0, n), (0, 0), (0, 0)], constant_values=np.inf)
            solid = value <= 0
            c = np.cumsum(solid.astype(np.int32), axis=0)
            c = np.concatenate([np.zeros_like(c[:1]), c], axis=0)
            idx = np.arange(solid.shape[0])
            swept = (c[idx + 1] - c[np.maximum(idx - n, 0)]) > 0
            d = (edt(~swept) - edt(swept)) * pitch
            d -= 0.5 * pitch * np.sign(d)
            self._grid = (self._levelled(d, value, 0, n, 1, pitch), org, pitch)
            self._frame = Q
            return
        k = int(np.argmax(np.abs(self.direction)))
        solid = dist <= 0
        pad = [(0, 0)] * 3
        sg = 1 if self.direction[k] > 0 else -1
        pad[k] = (0, n) if sg > 0 else (n, 0)
        solid = np.pad(solid, pad)
        value = np.pad(dist, pad, constant_values=np.inf)
        org = origin.astype(float).copy() + off
        if sg < 0:
            org[k] -= n * pitch
        # a cell is in the sweep if the base covered it from up to n cells
        # back along the motion: a sliding window along the axis
        c = np.cumsum(solid.astype(np.int32), axis=k)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=k)), c], axis=k)
        N = solid.shape[k]
        idx = np.arange(N)
        if sg > 0:
            hi_i, lo_i = idx + 1, np.maximum(idx - n, 0)
        else:
            hi_i, lo_i = np.minimum(idx + n + 1, N), idx
        swept = (np.take(c, hi_i, axis=k) - np.take(c, lo_i, axis=k)) > 0
        d = (edt(~swept) - edt(swept)) * pitch
        d -= 0.5 * pitch * np.sign(d)
        self._grid = (self._levelled(d, value, k, n, sg, pitch), org, pitch)

    @staticmethod
    def _levelled(d, value, k, n, sg, pitch):
        """`d`, counted from which cells are in the sweep, with the base's own distances within two cells of the surface: the least over its
        copies along axis k. Counted cells put a round wall in steps, up to a cell off: a lens hole read 0.1 mm too narrow, and the wall a
        socket bears on came out in terraces."""
        from scipy import ndimage
        near = np.abs(d) <= 2.0 * pitch
        # the window [i - n, i] for a motion up the axis, [i, i + n] down it
        size = n + 1
        least = ndimage.minimum_filter1d(value, size, axis=k, mode="constant", cval=np.inf,
                                         origin=(size - 1) // 2 if sg > 0 else -(size // 2))
        near &= np.isfinite(least) & (np.sign(least) == np.sign(d))
        d[near] = least[near]
        return d

    def sdf(self, p):
        p = np.asarray(p, float)
        m, _ = self._mesh_base()
        if m is not None:
            from . import trilerp
            if self._grid is None:
                with MeshShape._BUILDING:           # as MeshShape._ready_grid: the speaker's check died here
                    if self._grid is None:
                        self._build_grid()
            dist, origin, pitch = self._grid
            p = p.reshape(-1, 3)
            if self._frame is None and trilerp.many(p, dist, 1):
                return trilerp.grid_sdf(dist, p, origin, pitch, 0.5, *self.bounds(), 4 * pitch)
            coords = (((p @ self._frame.T if self._frame is not None else p) - origin) / pitch - 0.5).T
            inside = np.all((coords >= 0) & (coords <= (np.asarray(dist.shape)[:, None] - 1)), axis=0)
            out = trilerp.sample(dist, coords)
            lo, hi = self.bounds()
            q = np.maximum(np.maximum(lo - p, p - hi), 0.0)
            return np.where(inside, out, np.maximum(np.linalg.norm(q, axis=1), 4 * pitch))
        out = None
        for t in self.offsets:
            v = self.base.sdf(p - t * self.direction)
            out = v if out is None else np.minimum(out, v)
        return out

    def bounds(self):
        lo, hi = self.base.bounds()
        end = self.length * self.direction
        return np.minimum(lo, lo + end), np.maximum(hi, hi + end)

    def to_manifold(self):
        if self not in _SWEPT:
            _SWEPT[self] = self._swept()
        return _SWEPT[self]

    def _swept(self):
        import manifold3d as m3d
        base = self.base.to_manifold()
        if _convex(self.base):
            # consecutive copies' hulls: exact for a convex shape
            mans = [m3d.Manifold.batch_hull([base.translate(tuple(a * self.direction)),
                                             base.translate(tuple(b * self.direction))])
                    for a, b in zip(self.offsets[:-1], self.offsets[1:])]
            return m3d.Manifold.batch_boolean(mans, m3d.OpType.Add) if len(mans) > 1 else mans[0]
        mesh = base.to_mesh()
        V, F = np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts, np.int64)
        tri = V[F]
        # exact for any solid: where it starts, where it ends, and the prism
        # each boundary triangle facing the motion sweeps. A point of the
        # sweep in neither copy lies on a segment along the motion that
        # starts inside the solid and ends outside, so it left through a
        # triangle whose outward normal has a positive share along the
        # motion; the triangles facing back add nothing. Copies along the
        # path instead (201 of a 44 mm speaker driver, or of a cased phone's
        # 29k triangles sliding into a cradle) took past 13 GB in the union.
        L = self.length * self.direction
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        # a wall running along the motion (a port's prism swept along its
        # axis) sweeps a prism of no thickness lying on the wall itself:
        # its faces cross the wall's and the union folds (132 crossing faces
        # at a scanner's USB-C opening). A triangle whose prism is thinner
        # than _SWEEP_FLAT mm adds nothing the two copies do not.
        front = F[n @ self.direction > max(_SWEEP_FLAT / max(self.length, 1e-9), 1e-9)
                  * np.linalg.norm(n, axis=1).clip(1e-30)]
        whole, loose = _swept_patches(V, front, self.direction, L)
        mans = [base, base.translate(tuple(L))] + whole
        loose = V[loose]
        for i in range(0, max(len(loose), 1), _SWEEP_PRISMS):
            # in batches, so a dense mesh's union stays within memory
            prisms = [m3d.Manifold.hull_points(np.vstack([t, t + L])) for t in loose[i:i + _SWEEP_PRISMS]]
            mans = [m3d.Manifold.batch_boolean(mans + prisms, m3d.OpType.Add)]
        out = mans[0]
        # the prisms' joins leave slivers an STL's float32 folds through each
        # other (13 crossing faces on a swept USB-C port): collapse edges
        # under _SLIVER (0.1 um), which moves no surface
        return out.simplify(_SLIVER)

    def to_spec(self):
        raise ValueError("a sweep is derived from a keep-out's insertFrom and has no JSON form of its own")


class Moved(Shape):
    """A shape moved by an offset (a leg of a multi-leg assembly path)."""

    kind = "moved"

    def __init__(self, base: Shape, offset):
        self.base = base
        self.offset = np.asarray(offset, float)

    def sdf(self, p):
        return self.base.sdf(np.asarray(p, float) - self.offset)

    def contains(self, p):
        return self.sdf(p) <= 0.0

    def bounds(self):
        lo, hi = self.base.bounds()
        return lo + self.offset, hi + self.offset

    def to_manifold(self):
        return self.base.to_manifold().translate(tuple(self.offset))

    def to_spec(self):
        raise ValueError("a moved shape is derived from a keep-out's insertFrom path and has no JSON form of its own")


class Posed(Shape):
    """A shape turned and moved: a point p of the base is at R p + t (a part
    part-way along an assembly path that turns it)."""

    kind = "posed"

    def __init__(self, base: Shape, R, t):
        self.base = base
        self.R = np.asarray(R, float)
        self.t = np.asarray(t, float)

    def sdf(self, p):
        return self.base.sdf((np.asarray(p, float).reshape(-1, 3) - self.t) @ self.R)

    def contains(self, p):
        return self.sdf(p) <= 0.0

    def bounds(self):
        lo, hi = self.base.bounds()
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        q = c @ self.R.T + self.t
        return q.min(axis=0), q.max(axis=0)

    def to_manifold(self):
        return self.base.to_manifold().transform(np.column_stack([self.R, self.t]))

    def to_spec(self):
        raise ValueError("a posed shape is derived from a keep-out's insertFrom path and has no JSON form of its own")


def posed(shape: Shape, R, t) -> Shape:
    """`shape` with each point p at R p + t. A mesh is turned as a mesh (its
    own distance grid, so sweeps of it stay cheap); with no turn it is Moved."""
    R, t = np.asarray(R, float), np.asarray(t, float)
    if np.allclose(R, np.eye(3), atol=1e-12):
        return shape if not np.any(t) else Moved(shape, t)
    if isinstance(shape, Moved):
        return posed(shape.base, R, R @ shape.offset + t)
    if isinstance(shape, MeshShape):
        m = shape.mesh.copy()
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, t
        m.apply_transform(M)
        return MeshShape(m)
    if isinstance(shape, Union):
        return Union([posed(s, R, t) for s in shape.shapes])
    return Posed(shape, R, t)


class Hull(Shape):
    """Convex hull of points: a taper, a wedge, a frustum with a square base.
    {"type": "hull", "points": [[x, y, z], ...]}. Its faces are exact planes,
    so a lattice or field clipped by it gets sharp, clean cut edges (sharp.py
    does the boolean exactly) instead of the nicked edge marching cubes leaves
    where a thin sheet meets a plane at a grazing angle. The distance is exact
    inside and on the surface and a lower bound outside (the largest plane
    distance), which is all a boolean needs."""

    kind = "hull"

    def __init__(self, points):
        from scipy.spatial import ConvexHull

        pts = np.asarray(points, float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 4 or not np.all(np.isfinite(pts)):
            raise ValueError("hull needs 'points': at least four [x, y, z] points that are not all in one plane")
        try:
            hull = ConvexHull(pts)
        except Exception as exc:  # noqa: BLE001 - qhull's own message is long
            raise ValueError("hull points must span a volume (not all in one plane or on one line)") from exc
        self.points = pts[hull.vertices]
        # one plane per distinct facet: outward unit normal n and offset c, inside is n.p <= c
        eq = np.unique(np.round(hull.equations, 9), axis=0)
        self.n, self.c = eq[:, :3], -eq[:, 3]
        self._hull = hull

    def sdf(self, p):
        p = np.asarray(p, float)
        return np.max(p @ self.n.T - self.c, axis=-1)

    def bounds(self):
        return self.points.min(axis=0), self.points.max(axis=0)

    def to_manifold(self):
        import manifold3d as m3d
        return m3d.Manifold.hull_points(self.points)

    def to_spec(self):
        return {"type": "hull", "points": self.points.tolist()}


class Cone(Shape):
    """Flat-capped cone (a frustum) from p0 (radius r0) to p1 (radius r1): a
    countersink, a taper. {"type": "cone", "p0": [..], "p1": [..], "r0": 3.2,
    "r1": 1.6}. Either radius may be 0 (a point)."""

    kind = "cone"

    def __init__(self, p0, p1, r0, r1):
        self.p0 = _vec(p0, name="cone p0")
        self.p1 = _vec(p1, name="cone p1")
        self.r0, self.r1 = float(r0), float(r1)
        self.length = float(np.linalg.norm(self.p1 - self.p0))
        if self.length <= 0:
            raise ValueError("cone p0 and p1 must differ")
        if self.r0 < 0 or self.r1 < 0 or max(self.r0, self.r1) <= 0:
            raise ValueError("cone needs radii r0, r1 >= 0, not both 0")
        self.axis = (self.p1 - self.p0) / self.length

    def sdf(self, p):
        # exact capped-cone distance (Inigo Quilez's sdCappedCone), in the
        # frame centred on the axis: y from -h (radius r0) to +h (radius r1)
        p = np.asarray(p, float)
        d = p - self.p0
        t = d @ self.axis
        qx = np.sqrt(np.maximum(np.einsum("...i,...i->...", d, d) - t * t, 0.0))
        h = 0.5 * self.length
        qy = t - h
        r1, r2 = self.r0, self.r1
        cax = qx - np.minimum(qx, np.where(qy < 0.0, r1, r2))
        cay = np.abs(qy) - h
        k1x, k1y, k2x, k2y = r2, h, r2 - r1, 2.0 * h
        tt = np.clip(((k1x - qx) * k2x + (k1y - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0)
        cbx = qx - k1x + k2x * tt
        cby = qy - k1y + k2y * tt
        sgn = np.where((cbx < 0.0) & (cay < 0.0), -1.0, 1.0)
        return sgn * np.sqrt(np.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby))

    def bounds(self):
        r = max(self.r0, self.r1)
        ext = r * np.sqrt(np.clip(1.0 - self.axis ** 2, 0.0, 1.0))
        return np.minimum(self.p0, self.p1) - ext, np.maximum(self.p0, self.p1) + ext

    def to_manifold(self):
        import manifold3d as m3d
        man = m3d.Manifold.cylinder(self.length, self.r0, self.r1, _CIRCLE_SEGMENTS)
        return Cylinder(self.p0, self.p1, 1.0)._align(man)

    def to_spec(self):
        return {"type": "cone", "p0": self.p0.tolist(), "p1": self.p1.tolist(), "r0": self.r0, "r1": self.r1}


class TurnSweep(Shape):
    """The space a shape passes through turning `angle` degrees about the
    line through `at` along `axis`, sliding `along` mm down it as it goes:
    the pivoting leg of an assembly path (a board's end in first under a
    rim, then laid flat). Copies of the shape a small turn apart: between
    two copies the shape's farthest point moves `step` mm, so a board
    1.6 mm thick swinging broadside leaves no gap between them (a step
    set by the arc's sag alone left 0.3 mm slots between copies of one,
    and the mesh through them was not a manifold). A convex shape's copies
    are joined by their hulls."""

    kind = "turn-sweep"

    def __init__(self, base: Shape, axis, at, angle: float, along: float = 0.0, step: float = 0.2):
        a = np.asarray(axis, float)
        self.base = base
        self.axis = a / np.linalg.norm(a)
        self.at = np.asarray(at, float)
        self.angle = float(angle)
        self.along = float(along)
        lo, hi = base.bounds()
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        q = c - self.at
        r = float(np.linalg.norm(q - np.outer(q @ self.axis, self.axis), axis=1).max())
        travel = max(abs(np.radians(self.angle)) * r, abs(self.along))
        n = int(min(max(np.ceil(travel / step), 1), 400))
        self.shares = np.linspace(0.0, 1.0, n + 1)
        self._box = None

    def pose(self, s: float):
        """(R, t) at the share s of the turn: a point x of the base is at R x + t."""
        from .motion import rotation
        Q = rotation(self.axis, s * self.angle)
        return Q, self.at - Q @ self.at + s * self.along * self.axis

    def sdf(self, p):
        p = np.asarray(p, float).reshape(-1, 3)
        # well outside the sweep's box the distance to the box is a fine
        # lower bound; the copies are only read near it
        lo, hi = self.bounds()
        q = np.maximum(np.maximum(lo - p, p - hi), 0.0)
        far = np.linalg.norm(q, axis=1)
        out = np.maximum(far, 1.0)
        near = np.nonzero(far < 2.0)[0]
        for i in range(0, len(near), 200_000):
            idx = near[i:i + 200_000]
            best = None
            # the base read through each pose (one distance grid, not a mesh per copy)
            for s in self.shares:
                Q, t = self.pose(s)
                v = self.base.sdf((p[idx] - t) @ Q)
                best = v if best is None else np.minimum(best, v)
            out[idx] = best
        return out

    def contains(self, p):
        return self.sdf(p) <= 0.0

    def bounds(self):
        if self._box is None:
            lo, hi = self.base.bounds()
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            q = np.vstack([c @ Q.T + t for Q, t in (self.pose(s) for s in self.shares)])
            # between two copies a corner bulges out by a hair
            self._box = (q.min(axis=0) - 0.05, q.max(axis=0) + 0.05)
        return self._box[0].copy(), self._box[1].copy()

    def to_manifold(self):
        import manifold3d as m3d
        base = self.base.to_manifold()
        mans = [base.transform(np.column_stack(self.pose(s))) for s in self.shares]
        if _convex(self.base):
            mans = [m3d.Manifold.batch_hull([a, b]) for a, b in zip(mans[:-1], mans[1:])]
        return m3d.Manifold.batch_boolean(mans, m3d.OpType.Add) if len(mans) > 1 else mans[0]

    def to_spec(self):
        raise ValueError("a turn sweep is derived from a keep-out's insertFrom and has no JSON form of its own")


def _convex(shape) -> bool:
    return isinstance(shape, (Box, Slot, Sphere)) or (isinstance(shape, Cylinder) and shape.r_inner == 0)


def sweep(shape: Shape, direction, length: float) -> Shape:
    """`shape` swept `length` mm along `direction` (see Sweep). Exact boxes
    and cylinders where the motion is along one of their own axes."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    end = length * d
    k = int(np.argmax(np.abs(d)))
    if isinstance(shape, Box) and abs(d[k]) > 1 - 1e-12:
        return Box(np.minimum(shape.lo, shape.lo + end), np.maximum(shape.hi, shape.hi + end))
    if isinstance(shape, Cylinder) and abs(abs(float(shape.axis @ d)) - 1.0) < 1e-12:
        if float(shape.axis @ d) > 0:
            return Cylinder(shape.p0, shape.p1 + end, shape.r, shape.r_inner)
        return Cylinder(shape.p0 + end, shape.p1, shape.r, shape.r_inner)
    if isinstance(shape, Slot) and abs(abs(float(shape.axis @ d)) - 1.0) < 1e-12:
        return Slot(shape.center + 0.5 * end, shape.axis, shape.size, shape.length + length, shape.long)
    if isinstance(shape, Union):
        return Union([sweep(s, d, length) for s in shape.shapes])
    return Sweep(shape, d, length)


def rotation_about(axis, degrees) -> np.ndarray:
    """The rotation of `degrees` about `axis` ('x', 'y', 'z' or a vector)."""
    if isinstance(axis, str) and axis.strip().lower().lstrip("+") in ("x", "y", "z"):
        a = np.zeros(3)
        a["xyz".index(axis.strip().lower().lstrip("+"))] = 1.0
    else:
        try:
            a = np.asarray(axis, float)
        except (TypeError, ValueError):
            a = np.zeros(1)
        if a.shape != (3,) or not np.linalg.norm(a) > 0:
            raise ValueError(f"about is an axis 'x', 'y', 'z' or a nonzero vector, got {axis!r}")
        a = a / np.linalg.norm(a)
    t = np.radians(float(degrees))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def _inside_study(path, base_dir, what):
    """A CAD path must stay inside the study's folder."""
    import os
    if base_dir is not None:
        root = os.path.realpath(base_dir)
        full = os.path.realpath(os.path.join(root, str(path).split(".py:")[0] + (".py" if ".py:" in str(path) else "")))
        if os.path.commonpath([root, full]) != root:
            raise ValueError(f"{what} path {path!r} must stay inside the study's folder")


def shape_from_spec(spec, base_dir=None) -> Shape:
    """Build a Shape from its JSON dict. Raises ValueError with a message an
    agent can act on."""
    if isinstance(spec, Shape):
        return spec
    if not isinstance(spec, dict) or "type" not in spec:
        raise ValueError(f"shape must be an object with a 'type', got {spec!r}")
    try:
        return _shape(spec, base_dir)
    except KeyError as exc:
        raise ValueError(f"{spec['type']} shape is missing {exc.args[0]!r}; "
                         "see `loadpath schema study` for each shape's fields") from None


def _shape(spec, base_dir):
    kind = spec["type"]
    if kind == "box":
        r = float(spec.get("radius", 0.0))
        if spec.get("axes") is not None:
            if r > 0:
                raise ValueError("a turned box (axes) can't take a radius yet; use an axis-aligned box")
            return OrientedBox(spec["center"], spec["size"], spec["axes"])
        if "min" in spec:
            lo, hi = _vec(spec["min"], name="box min"), _vec(spec["max"], name="box max")
        else:
            c, s = _vec(spec["center"], name="box center"), _vec(spec["size"], name="box size")
            lo, hi = c - s / 2, c + s / 2
        if r <= 0:
            return Box(lo, hi)
        if 2.0 * r > float(np.min(hi - lo)):
            raise ValueError(f"box radius {r:g} mm is more than half its smallest side ({float(np.min(hi - lo)):g} mm)")
        # every edge and corner rounded at `radius`: the exact distance, an inset box grown by r
        return Offset(Box(lo + r, hi - r), r)
    if kind in ("cylinder", "tube"):
        r_inner = spec.get("rInner", spec.get("r_inner", 0.0))
        if "p0" in spec:
            return Cylinder(spec["p0"], spec["p1"], spec["r"], r_inner)
        axis = spec.get("axis", "z")
        a = np.asarray(_AXES[axis] if isinstance(axis, str) else axis, float)
        a = a / np.linalg.norm(a)
        c = _vec(spec["center"], name="cylinder center")
        half = 0.5 * float(spec["length"]) * a
        return Cylinder(c - half, c + half, spec["r"], r_inner)
    if kind == "slot":
        return Slot(spec["center"], spec.get("axis", "z"), spec["size"], spec["length"], spec.get("long"))
    if kind == "hull":
        return Hull(spec["points"])
    if kind == "cone":
        return Cone(spec["p0"], spec["p1"], spec["r0"], spec["r1"])
    if kind == "sphere":
        return Sphere(spec["center"], spec["r"])
    if kind == "streams":
        return Streams(spec["streams"], float(spec.get("blend", 6.0)))
    if kind == "heightfield":
        return HeightField(spec["normal"], spec["axes"], spec["origin"], spec["step"], spec["heights"],
                           spec.get("side", "below"), spec.get("offset", 0.0), spec.get("depth", 1000.0))
    if kind == "turned":
        R = rotation_about(spec.get("about"), spec.get("degrees", 0.0))
        at = _vec(spec.get("at", [0, 0, 0]), name="turned at")
        return posed(shape_from_spec(spec["shape"], base_dir), R, at - R @ at)
    if kind == "union":
        parts = spec.get("shapes")
        if not isinstance(parts, list) or not parts:
            raise ValueError("union needs a non-empty 'shapes' list")
        return Union([shape_from_spec(x, base_dir) for x in parts])
    if kind in ("intersect", "subtract"):
        parts = spec.get("shapes")
        if not isinstance(parts, list) or len(parts) < 2:
            raise ValueError(f"{kind} needs a 'shapes' list of at least two shapes")
        return Boolean(kind, [shape_from_spec(x, base_dir) for x in parts])
    if kind == "mesh":
        import base64
        import io
        import os
        import trimesh
        if "stlBase64" in spec:
            # Inline geometry: how a remote caller (a remote endpoint, an
            # agent over HTTP) hands over a mesh without touching our disk.
            data = base64.b64decode(spec["stlBase64"], validate=True)
            mesh = _load_mesh_file(io.BytesIO(data), file_type="stl")
            return MeshShape(mesh)
        path = spec.get("path")
        if not path:
            raise ValueError("mesh shape needs 'path' (STL/3MF/OBJ/STEP) or 'stlBase64'")
        if base_dir is not None:
            # Paths resolve inside the study's own folder and never escape it,
            # so a study file cannot read arbitrary files off the host.
            root = os.path.realpath(base_dir)
            full = os.path.realpath(os.path.join(root, path))
            if os.path.commonpath([root, full]) != root:
                raise ValueError(f"mesh path {path!r} must stay inside the study's folder")
            path = full
        if not os.path.isfile(path):
            where = os.path.realpath(base_dir) if base_dir is not None else os.getcwd()
            raise ValueError(f"mesh file {spec['path']!r} not found in {where}: relative paths resolve against "
                             "the study file's folder (CLI) or base_dir (MCP tools)")
        if str(path).lower().endswith((".step", ".stp")):
            # CAD straight in: tessellated, healed if it was an open shell
            from .cadimport import load_part
            return MeshShape(load_part(path).mesh, spec["path"])
        mesh = _load_mesh_file(path)
        if not mesh.is_watertight and not str(path).lower().endswith(".stl"):
            # a solid that touches itself (a skin whose openings meet at an
            # edge) is closed as written, with the touching corners kept
            # apart; welding them on reading opened it
            raw = trimesh.load(path, force="mesh", process=False)
            if raw.is_watertight:
                mesh = raw
        return MeshShape(mesh, spec["path"])
    if kind == "brep":
        # an exact solid drawn in a B-rep kernel (build123d, CadQuery, STEP):
        # 'file.py:name' runs that file (brepio.load_brep)
        import os
        from .brepio import load_brep
        path = spec.get("path")
        if not path:
            raise ValueError("brep shape needs 'path' ('file.py:name', a STEP file or a mesh file)")
        _inside_study(path, base_dir, "brep")
        shape = MeshShape(load_brep(path, base_dir, tolerance=float(spec.get("tolerance", 0.005))).mesh, None)
        shape.brep = dict(spec)
        return shape
    if kind == "faces":
        # the faces of a CAD solid chosen by a named selector (select.py), thickened by pad
        from .brepio import load_brep
        from .select import FaceWindow, select
        path = spec.get("path")
        if not path or "select" not in spec:
            raise ValueError("faces shape needs 'path' (as a brep shape) and 'select' (a selector, `loadpath faces`)")
        _inside_study(path, base_dir, "faces")
        brep = load_brep(path, base_dir, tolerance=float(spec.get("tolerance", 0.005)))
        return FaceWindow(brep, select(brep, spec["select"]), float(spec["pad"]), bool(spec.get("rim", False)),
                          dict(spec))
    if kind == "sdf":
        import os
        if spec.get("shroud") is not None:
            # a generated exterior (shroud.py), by its cache key
            from .shroud import envelope_path
            full = envelope_path(spec["shroud"])
            return GridSDF.load(full, f"shroud:{spec['shroud']}")
        path = spec.get("path")
        if not path:
            raise ValueError("sdf shape needs 'path' (an .npz from loadpath.exterior.save_sdf)")
        full = path
        if base_dir is not None:
            root = os.path.realpath(base_dir)
            full = os.path.realpath(os.path.join(root, path))
            if os.path.commonpath([root, full]) != root:
                raise ValueError(f"sdf path {path!r} must stay inside the study's folder")
        if not os.path.isfile(full):
            raise ValueError(f"sdf file {path!r} not found")
        return GridSDF.load(full, path)
    raise ValueError(f"unknown shape type {kind!r} (box, cylinder, tube, slot, sphere, mesh, brep, faces, sdf, union, intersect, "
                     "subtract)")


def stl_weld(verts, faces):
    """The solid an STL of (verts, faces) holds: vertices rounded to float32
    and welded by position, triangles that collapse to a line dropped, and
    triangles that come to lie back to back cancelled. Two walls a rounding
    step apart (a preserved ring's bore over the part's own bore) are such
    pairs; left in, they read as edges on four faces and no kernel takes the
    mesh back. A closed solid stays closed: every edge keeps as many faces
    one way as the other. Returns (vertices, faces)."""
    from .meshops import unique_rows

    v, at = np.unique(np.asarray(verts, np.float32) + np.float32(0.0), axis=0, return_inverse=True)   # -0 is +0
    f = at.ravel()[np.asarray(faces, np.int64)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    if not len(f):
        return v.astype(float), f
    corners, copy_of = unique_rows(np.sort(f, axis=1), return_inverse=True)
    copy_of = copy_of.ravel()
    even = ((f[:, 0] < f[:, 1]).astype(int) + (f[:, 1] < f[:, 2]) + (f[:, 2] < f[:, 0])) == 2
    way = np.where(even, 1, -1)
    net = np.bincount(copy_of, weights=way, minlength=len(corners)).astype(int)
    if len(corners) < len(f):
        # of each set of copies, as many as one way outnumbers the other
        order = np.lexsort((-way * np.sign(net[copy_of]), copy_of))
        first = np.r_[True, copy_of[order][1:] != copy_of[order][:-1]]
        rank = np.arange(len(f)) - np.maximum.accumulate(np.where(first, np.arange(len(f)), 0))
        keep = np.zeros(len(f), bool)
        keep[order] = rank < np.abs(net[copy_of[order]])
        f = f[keep]
    return v.astype(float), f


def manifold_from_trimesh(mesh):
    """A manifold3d Manifold from a trimesh, in double precision where the
    library has it (Mesh64): rounding a lattice to float32 moves a vertex
    up to ~5e-6 mm at 100 mm, enough to push one sheet of a wall a few
    microns thick through the other."""
    import manifold3d as m3d
    if hasattr(m3d, "Mesh64"):
        # copies: the binding refuses read-only arrays (trimesh's caches)
        verts = np.array(mesh.vertices, dtype=np.float64, order="C", copy=True)
        faces = np.array(mesh.faces, dtype=np.uint64, order="C", copy=True).reshape(-1, 3)
        man = m3d.Manifold(m3d.Mesh64(vert_properties=verts, tri_verts=faces))
    else:
        verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
        man = m3d.Manifold(m3d.Mesh(vert_properties=verts, tri_verts=faces))
    if man.status() != m3d.Error.NoError:
        raise ValueError(f"mesh is not a valid manifold ({man.status()})")
    return man


def trimesh_from_manifold(man):
    import trimesh
    mesh = man.to_mesh64() if hasattr(man, "to_mesh64") else man.to_mesh()
    verts = np.asarray(mesh.vert_properties, float)[:, :3]
    faces = np.asarray(mesh.tri_verts, np.int64)
    return trimesh.Trimesh(verts, faces, process=False)


def sound(k):
    """A manifold as a mesh still closed after a round trip through STL. Its slivers under 0.005 mm are collapsed, and
    where two sheets touch the copies are moved 0.002 mm apart: the file's welding would join them and tear
    the mesh open (`loadpath enclosure` then wraps the whole mesh again, for minutes)."""
    import trimesh
    r = k.simplify(0.005).to_mesh()
    V, F, rng = np.array(r.vert_properties[:, :3], np.float32), r.tri_verts, np.random.default_rng(0)
    for _ in range(20):
        # one place as the reader has it: to 1e-8 mm (trimesh's merge), so a corner at 0 and one at 1e-9 are twins
        _, first, inv = np.unique(np.round(V.astype(float), 8), axis=0, return_index=True, return_inverse=True)
        twin = first[inv.ravel()] != np.arange(len(V))
        if not twin.any():
            break
        V[twin] += rng.uniform(-0.002, 0.002, (twin.sum(), 3)).astype(np.float32)
    t = trimesh.load(trimesh.util.wrap_as_stream(trimesh.Trimesh(V, F, process=False).export(file_type="stl")), file_type="stl")
    if not t.is_watertight:
        raise ValueError("a mesh does not survive a round trip through STL")
    specks = t.split(only_watertight=False)                     # a flat speck of no volume counts as a body, and wraps too
    return trimesh.util.concatenate([q for q in specks if abs(q.volume) > 1e-3]) if len(specks) > 1 else t


def unfolded(mesh, reach: float = 0.05):
    """A closed `mesh` whose surface passes through itself, made one that does not; any other comes back as it is.

    A maker's STEP solid can fold (one part on the TinyWATCH board has 98 crossing faces at any tessellation
    tolerance). A boolean has no rule for what such a body encloses there, so a drawn part cut by it came out with open
    edges and thousands of crossing faces at every fraction (#189). Each fold is closed by the hull of its own crossing
    faces, grown by the least that leaves no face crossing another: doubled from reach / 16 up to `reach`, mm (a part's
    mesh stands that far off its true surface anyway: buildcheck.INTRUDE). One that stays folded comes back as it was,
    for the soundness check to name."""
    import manifold3d as m3d
    import trimesh
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from .crease import crossing_faces

    def folds(v, f):
        return np.unique(crossing_faces(v, f, np.arange(len(f))))

    def stored(m):
        return np.asarray(m.vertices, np.float32).astype(float), np.asarray(m.faces)

    v, f = stored(mesh)
    x = folds(v, f)
    if not len(x):
        return mesh
    c = v[f[x]].mean(1)
    r = np.linalg.norm(v[f[x]] - c[:, None], axis=2).max(1)
    ij = cKDTree(c).query_pairs(2 * r.max(), output_type="ndarray")
    ij = ij[np.linalg.norm(c[ij[:, 0]] - c[ij[:, 1]], axis=1) <= r[ij[:, 0]] + r[ij[:, 1]]]
    lab = connected_components(sparse.coo_matrix((np.ones(len(ij)), ij.T), shape=(len(x),) * 2), directed=False)[1]
    spots = [v[np.unique(f[x[lab == k]])] for k in range(lab.max() + 1)]
    sides = np.vstack([np.eye(3), -np.eye(3)])
    for grow in reach / 2.0 ** np.arange(4, -1, -1):
        hulls = [m3d.Manifold.hull_points((q[:, None] + grow * sides).reshape(-1, 3)) for q in spots]
        try:
            out = trimesh_from_manifold(m3d.Manifold.batch_boolean([manifold_from_trimesh(mesh)] + hulls, m3d.OpType.Add))
        except ValueError:
            return mesh
        w = trimesh.Trimesh(*stl_weld(out.vertices, out.faces), process=False)
        if w.is_watertight and not len(folds(*stored(w))):
            return w
    return mesh


def main_piece(man):
    """The largest piece of a manifold as a trimesh, and the volume (mm^3) of all it leaves behind. A pocket shut inside is a
    piece of negative volume, so the largest comes back solid there. `decompose` copies every vertex for each piece: a room
    sensor's cover of 397,000 triangles with its flakes took over 10 GB and minutes, and takes a second here."""
    import trimesh
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    mesh = trimesh_from_manifold(man)
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if not len(F):
        return mesh, 0.0
    link = sparse.coo_matrix((np.ones(2 * len(F)), (F[:, [0, 1]].ravel(), F[:, [1, 2]].ravel())), shape=(len(V),) * 2)
    lab = connected_components(link, directed=False)[1][F[:, 0]]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.bincount(lab, weights=np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0)
    k = int(vol.argmax())
    used, inv = np.unique(F[lab == k], return_inverse=True)
    return trimesh.Trimesh(V[used], inv.reshape(-1, 3), process=False), float(np.abs(np.delete(vol, k)).sum())


def closed_in_file(mesh):
    """The mesh as it can be written to an STL and read back closed, or None
    where it is torn. STL keeps single precision, and a sliver whose corners
    meet once rounded leaves an edge with four faces. So does a solid that
    touches itself at a point (a lip that thins out beside a slot): there each
    of the two corners is drawn 0.005 mm back into its own side."""
    import trimesh

    def sound(m):
        return trimesh.Trimesh(np.asarray(m.vertices, np.float32), m.faces, process=True).is_watertight
    for tol in (0.0, 0.01, 0.03):
        try:
            m = _thinned(mesh, tol) if tol else mesh
        except ValueError:                           # torn, not a sliver
            return None
        if sound(m):
            return m
        m = _parted(m)
        if m is not None and sound(m):
            return m
    # where a solid touches itself along a line, corners drawn back from one meet the next: on, a little at a time
    for by in (0.01, 0.02):
        m = mesh
        for _ in range(3):
            m = _parted(m, by)
            if m is None:
                break
            if sound(m):
                return m
    return None


def _thinned(mesh, tol):
    """`mesh` simplified to `tol`, still one piece if it was: a film thinner than that goes, and what hung by nothing but the film
    (36 crumbs of 0.001 mm^3 along the front frame of a Raspberry Pi computer) goes with it."""
    man = manifold_from_trimesh(mesh)
    whole, lost = main_piece(man)
    out = man.simplify(tol)
    return trimesh_from_manifold(out) if lost else main_piece(out)[0]


def _parted(mesh, by=0.005):
    """`mesh` with the corners that meet at one point, each its own vertex,
    moved `by` toward the middle of their own neighbours."""
    import trimesh
    from scipy.spatial import cKDTree
    V, F = np.array(mesh.vertices, float), np.asarray(mesh.faces)
    twin = np.unique(cKDTree(V).query_pairs(2e-5, output_type="ndarray"))
    if not len(twin):
        return None
    # the neighbours of all of them in one pass over the faces (a scan of the mesh for each took minutes on a room sensor's cover)
    which = np.full(len(V), -1)
    which[twin] = np.arange(len(twin))
    pairs = np.vstack([F[:, [i, j]] for i in range(3) for j in range(3) if i != j])
    pairs = np.unique(pairs[which[pairs[:, 0]] >= 0], axis=0)
    at, near = which[pairs[:, 0]], V[pairs[:, 1]]
    n = np.maximum(np.bincount(at, minlength=len(twin)), 1)
    d = np.stack([np.bincount(at, near[:, k], minlength=len(twin)) / n for k in range(3)], 1) - V[twin]
    V[twin] += by * d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    out = trimesh.Trimesh(V, F, process=False)
    try:
        manifold_from_trimesh(out)
    except ValueError:
        return None
    return out
