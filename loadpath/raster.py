"""
A fixed camera and a z-buffer: the same view of a part on every build.

Comparing a part against a reference image needs the part drawn from the
camera the reference was drawn or rendered from, every time, to the pixel.
`Camera` is that camera (a position, what it looks at, a lens or an
orthographic width, an image size); `render` draws triangles through it
with a z-buffer (numba), returning per pixel the depth, the triangle and a
shaded grey: enough for silhouettes, outlines, depth comparisons and clay
images an agent or a person can judge. No GL context, so it runs headless
and in CI. Sparse zebra tiles were checked against dense depth and
triangle ownership on clipped overlaps and the previous raster on six
reopened Carrera STEP surfaces. Indexed triangle depths and owners
were checked against expanded triangles on those six panels and
six closed Carrera fixtures, including the sparse silhouette pass.
Camera workspace reuse was checked against the previous projection
on those patches and against analytic depths across the eye plane.
In-place projection of private zebra grids was checked against the
public projection on distant, automatically framed and fixed views.
Blockwise camera fitting was checked against a single world-space
projection on translated grids and six closed Carrera STEP fixtures.
Sparse patch and triangle group rejection were checked against full
traversal on clipped overlaps, refined boundaries and six Carrera fixtures.
Repeated patch layouts were checked against global triangle indices
on depth ties, sparse tiles and the same six reopened STEP fixtures.
Tighter dense zebra bounds were checked against the original inclusive
boxes on rotated samples, grazing edges and the Carrera fixtures.
Row clipping was checked against box traversal for depth and triangle
ownership on full Carrera mesh views with regular and rotated samples.
Early depth rejection was checked against full barycentric tests on
overlapping triangles and five Carrera mesh views with both lenses.

A camera in a spec:

    {"position": [-140, 150, 50], "lookAt": [0, 8, 6], "lens": 85,
     "width": 1344, "height": 768}                      perspective
    {"direction": "top", "width": 800, "height": 800}   orthographic, framed on the part

`lens` is a focal length in mm on a 36 mm sensor across the image's longer
side (Blender's default, and a full-frame camera's); `fov` (degrees across
the longer side) does the same job. `ortho` is the width in mm an
orthographic image spans. `direction` is one of top, bottom, front, back,
left, right, or a vector the camera looks along; with no `ortho` the view
is framed on what is drawn.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
except Exception:  # noqa: BLE001
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

__all__ = ["Camera", "render", "shade_image", "outline", "DIRECTIONS"]

# name: (the way the camera looks, image up)
DIRECTIONS = {
    "top": ((0, 0, -1), (0, 1, 0)), "bottom": ((0, 0, 1), (0, 1, 0)),
    "front": ((0, 1, 0), (0, 0, 1)), "back": ((0, -1, 0), (0, 0, 1)),
    "right": ((-1, 0, 0), (0, 0, 1)), "left": ((1, 0, 0), (0, 0, 1)),
}


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("a camera direction cannot be zero")
    return v / n


_FRAME_MARGIN = 1.12


class Camera:
    """A pinhole or orthographic camera. `project(P)` gives pixel x, y
    (x right, y down) and depth along the view (mm in front of the eye)."""

    def __init__(self, position=None, look_at=None, up=None, lens=None, fov=None, ortho=None, direction=None,
                 width=800, height=800, sensor=36.0):
        self.width, self.height = int(width), int(height)
        if self.width < 8 or self.height < 8:
            raise ValueError("a camera image is at least 8 x 8 pixels")
        self.ortho = None if ortho is None else float(ortho)
        self.frame = False
        if direction is not None:
            if isinstance(direction, str):
                if direction not in DIRECTIONS:
                    raise ValueError(f"camera.direction is one of {sorted(DIRECTIONS)} or a vector, got {direction!r}")
                fwd, up0 = DIRECTIONS[direction]
                up = up if up is not None else up0
            else:
                fwd = direction
            self.forward = _unit(fwd)
            self.position = None if position is None else np.asarray(position, float)
            if self.ortho is None and lens is None and fov is None:
                self.frame = True          # orthographic, framed on what is drawn
            if self.position is None and (lens is not None or fov is not None):
                raise ValueError("a perspective camera needs a position (and lookAt)")
        else:
            if position is None or look_at is None:
                raise ValueError("a camera is {position, lookAt, lens | fov | ortho} or {direction}")
            self.position = np.asarray(position, float)
            self.forward = _unit(np.asarray(look_at, float) - self.position)
        upv = np.asarray(up if up is not None else (0, 0, 1), float)
        if abs(float(np.dot(_unit(upv), self.forward))) > 0.999:
            upv = np.array([0.0, 1.0, 0.0])     # looking straight down the up axis
        self.right = _unit(np.cross(self.forward, upv))
        self.up = np.cross(self.right, self.forward)
        longer = max(self.width, self.height)
        if self.ortho is None and not self.frame:
            if fov is not None:
                self.focal = 0.5 * longer / math.tan(math.radians(float(fov)) / 2)
            else:
                self.focal = float(lens if lens is not None else 50.0) / float(sensor) * longer
        else:
            self.focal = None
        self._centre = np.zeros(3) if self.position is None else self.position

    @classmethod
    def from_spec(cls, d: dict):
        if not isinstance(d, dict):
            raise ValueError("camera is an object: {position, lookAt, lens} or {direction}")
        return cls(position=d.get("position"), look_at=d.get("lookAt"), up=d.get("up"), lens=d.get("lens"),
                   fov=d.get("fov"), ortho=d.get("ortho"), direction=d.get("direction"),
                   width=d.get("width", 800), height=d.get("height", 800), sensor=d.get("sensor", 36.0))

    @property
    def perspective(self) -> bool:
        return self.focal is not None

    def fit(self, points, margin: float = _FRAME_MARGIN):
        """An orthographic camera with no width frames these points."""
        if not self.frame and self.position is not None:
            return self
        P = np.asarray(points, float).reshape(-1, 3)
        return self._fit_blocks((P,), margin)

    def _fit_blocks(self, blocks, margin):
        """Frame all the points together, retaining only the five extrema."""
        def bounds(points, axis):
            values = points @ axis
            return values.min(), values.max()

        left = bottom = near = np.inf
        right = top = -np.inf
        for points in blocks:
            lo, hi = bounds(points, self.right)
            left, right = np.minimum(left, lo), np.maximum(right, hi)
            lo, hi = bounds(points, self.up)
            bottom, top = np.minimum(bottom, lo), np.maximum(top, hi)
            near = np.minimum(near, (points @ self.forward).min())
        cu, w = 0.5 * (left + right), right - left
        cv, h = 0.5 * (bottom + top), top - bottom
        if self.frame:
            self.ortho = margin * max(w, h * self.width / self.height, 1e-6)
            self.frame = False
        back = float(near) - 10.0
        self._centre = cu * self.right + cv * self.up + back * self.forward
        self.position = self._centre
        return self

    def project(self, P, *, origin=None):
        """Project world points or offsets from a shared world-space origin.

        Keep the camera position in world coordinates for subsequent views.
        Subtract it in the local frame to retain subpixel offsets on small
        patches far from the world origin.
        """
        return self._project(P, origin, reuse=False)

    def _project(self, P, origin, *, reuse, frame_block=0):
        """Only reuse a private vertex buffer after framing is complete.

        A positive frame_block requests automatic framing of private
        row-major zebra vertices relative to their shared origin.
        """
        P = np.asarray(P, float).reshape(-1, 3)
        if reuse and frame_block > 0:
            # Native zebra grids arrive here in raster order. Use the
            # original contiguous coordinate planes for both sets of dot
            # products, keeping any short vector tail at the very end.
            def blocks():
                start = 0
                while start < len(P):
                    stop = len(P) if len(P) - start < 2*frame_block else start + frame_block
                    yield P[start:stop]
                    start = stop

            self._fit_blocks((np.add(b, origin, order="F") for b in blocks()), _FRAME_MARGIN)
            eye = self.position - origin
            for b in blocks():
                b[:] = self._screen(np.subtract(b, eye, order="F"))
            return P
        if self.frame or self.position is None:
            self.fit(P if origin is None else P + origin)
        eye = self.position if origin is None else self.position - origin
        d = np.subtract(P, eye, out=P if reuse else None)
        return self._screen(d)

    def _screen(self, d):
        x, y, z = d @ self.right, d @ self.up, d @ self.forward
        # The dot products have finished reading the eye-relative points.
        # Reuse their private storage in memory order. Spline grids can
        # be column-major, but the rasterizer needs consecutive triples.
        screen = d.ravel(order="K").reshape(-1, 3)
        # Keep the actual depth for visibility before clamping the divisor.
        screen[:, 2] = z
        scale = self.focal if self.perspective else self.width / self.ortho
        x *= scale
        y *= scale
        if self.perspective:
            np.maximum(z, 1e-6, out=z)
            x /= z
            y /= z
        np.add(0.5 * self.width, x, out=screen[:, 0])
        np.subtract(0.5 * self.height, y, out=screen[:, 1])
        return screen

    def mm_per_pixel(self, depth: float) -> float:
        """What one pixel spans at `depth` mm in front of the camera."""
        if self.perspective:
            return float(depth) / self.focal
        return self.ortho / self.width

    def to_spec(self) -> dict:
        out = {"position": [round(float(x), 4) for x in self.position],
               "lookAt": [round(float(x), 4) for x in self.position + 100.0 * self.forward],
               "up": [round(float(x), 4) for x in self.up], "width": self.width, "height": self.height}
        if self.perspective:
            out["fov"] = round(math.degrees(2 * math.atan(0.5 * max(self.width, self.height) / self.focal)), 4)
        else:
            out["ortho"] = round(float(self.ortho), 4)
        return out


def _sample_xy(i, j, offsets):
    """Screen coordinates for a cell or arrays of cells. Rotated zebra
    samples use opposite row and column shifts, each under half a cell.
    Checked against selected centres of a denser regular raster."""
    if offsets is None:
        return i + .5, j + .5
    return i + .5 + offsets[j], j + .5 - offsets[i]


# Share the same sample locations between compiled triangle loops and
# vectorized camera rays without compiling separate array signatures.
_sample_xy_jit = njit(inline="always")(_sample_xy)


_EDGE_TOL = 1e-9
_EPS = np.finfo(np.float64).eps


@njit(cache=True)
def _raster(S, W, H, depth, owner, perspective=False, offsets=None, tiles=None, faces=None,
            face_map=None, early_depth=False):
    """Nearest depth wins. S holds projected triangles or vertices indexed by faces."""
    # The mesh renderer supplies consecutive triples. Zebra grids already
    # share projected vertices, so read their indices in triangle order.
    vertices = np.ascontiguousarray(S).reshape(-1, 3)
    count = S.shape[0] if faces is None else faces.shape[0]
    patches = 1
    if face_map is not None:
        count = face_map[0][-1]
        patches = len(face_map[0])
    # Build a lookup table only for a sparse selection with more
    # triangles than tiles. A fully selected sensor cannot skip a group.
    counts = None
    if (tiles is not None and faces is not None and 0 < tiles.size < count
            and owner.shape[0] < tiles.size * owner.shape[1]):
        counts = _tile_counts(tiles)
    # Each dense zebra sample stays at least margin from the cell edges.
    # Allow for rounding both the sample position and the box endpoints.
    margin = 0.
    if faces is not None and tiles is None and vertices.dtype == np.dtype(np.float64):
        margin = .5 - 4 * _EPS * max(W, H)
        if offsets is not None and offsets.size:
            margin -= max(abs(offsets.min()), abs(offsets.max()))
    # Dense mesh views often draw many layers at the same cell. Allow
    # for two barycentric weights down to -_EDGE_TOL. Orthographic depth
    # can undershoot the nearest vertex by at most twice that tolerance
    # times the largest depth. Perspective reciprocal depth can exceed
    # its maximum by at most the same fraction, so this bound also covers
    # the inverted result. Allow 32 eps for c, the sum and reciprocals.
    guard = None
    if early_depth and tiles is None and vertices.dtype == np.dtype(np.float64):
        guard = 2*_EDGE_TOL + 32*_EPS
    base = 0
    for patch in range(patches):
        if face_map is None:
            grid, indices, size = vertices, faces, count
        else:
            # Read the patch's local indices against its own vertices.
            # Keep the original draw order and global triangle IDs.
            ends, shifts, starts = face_map
            end = starts[patch+1] if patch+1 < patches else len(vertices)
            grid = vertices[starts[patch]:end]
            if counts is not None and not _patch_touches_tile(grid, counts, owner.shape[1]):
                base = ends[patch]
                continue
            size = ends[patch] - base
            first = base - shifts[patch]
            indices = faces[first:first + size]
        if counts is not None and indices is not None:
            # Groups of 32 balanced lookup cost and rejection on the 65
            # and 161 sample Carrera grids.
            group = 32
            for start in range(0, size, group):
                stop = min(start + group, size)
                if _touches_tile(grid, indices, start, stop, counts, owner.shape[1]):
                    _raster_range(grid, indices, start, stop, W, H, depth, owner,
                                  perspective, offsets, tiles, base, margin, guard)
        else:
            _raster_range(grid, indices, 0, size, W, H, depth, owner,
                          perspective, offsets, tiles, base, margin, guard)
        base += size


@njit
def _tile_counts(tiles):
    """Summed-area table of selected output pixels, with a zero border."""
    h, w = tiles.shape
    counts = np.zeros((h+1, w+1), np.int64)
    for y in range(h):
        row = 0
        for x in range(w):
            row += tiles[y, x] >= 0
            counts[y+1, x+1] = counts[y, x+1] + row
    return counts


@njit(inline="always")
def _patch_touches_tile(grid, counts, k):
    """Bound all triangles of a packed patch in one pass over its vertices."""
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for i in range(len(grid)):
        x, y = grid[i, 0], grid[i, 1]
        xmin, xmax = min(xmin, x), max(xmax, x)
        ymin, ymax = min(ymin, y), max(ymax, y)
    return _box_touches_tile(xmin, xmax, ymin, ymax, counts, k)


@njit(inline="always")
def _touches_tile(vertices, faces, start, stop, counts, k):
    """Can any triangle's inclusive raster box reach a selected tile?"""
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for t in range(start, stop):
        for column in range(3):
            i = faces[t, column]
            x, y = vertices[i, 0], vertices[i, 1]
            xmin, xmax = min(xmin, x), max(xmax, x)
            ymin, ymax = min(ymin, y), max(ymax, y)
    return _box_touches_tile(xmin, xmax, ymin, ymax, counts, k)


@njit(inline="always")
def _box_touches_tile(xmin, xmax, ymin, ymax, counts, k):
    # Clip in floating point before conversion, even for distant vertices.
    # Round out to sensor samples before dividing into k by k tiles.
    h, w = counts.shape[0] - 1, counts.shape[1] - 1
    left = int(math.floor(max(0., min(xmin, w*k-1)))) // k
    right = int(math.ceil(max(0., min(xmax, w*k-1)))) // k + 1
    top = int(math.floor(max(0., min(ymin, h*k-1)))) // k
    bottom = int(math.ceil(max(0., min(ymax, h*k-1)))) // k + 1
    return (counts[bottom, right] - counts[top, right]
            - counts[bottom, left] + counts[top, left]) > 0


@njit(inline="always")
def _sample_bounds(xmin, xmax, ymin, ymax, den, margin):
    """Inclusive cell bounds. Return the original box if the guard consumes the margin."""
    if margin > 0.:
        # Two weights may each reach -_EDGE_TOL. Also bound roundoff
        # when recovering the sample from the computed barycentrics.
        # For span d >= 1, edge differences are <= d and the original
        # box puts samples within 3d of a vertex. Each two-product
        # determinant has error <= 16 eps d². In den * (sample - v2)
        # the three determinant errors multiply differences <= 3d, d,
        # d respectively. Round up to 128 for division and subtraction.
        d = max(1., xmax - xmin, ymax - ymin)
        inset = margin - 2 * _EDGE_TOL * d
        if inset > 0.:
            inset -= 128 * _EPS * d**3 / abs(den)
        if inset > 0.:
            return (int(math.floor(xmin + inset)), int(math.floor(xmax - inset)),
                    int(math.floor(ymin + inset)), int(math.floor(ymax - inset)))
    return (int(math.floor(xmin)), int(math.ceil(xmax)),
            int(math.floor(ymin)), int(math.ceil(ymax)))


@njit(inline="always")
def _scan_edge(x0, y0, x1, y1, den, slack, margin):
    """Conservative column limit from one edge, relative to cell centres."""
    dy = y0 - y1
    if dy == 0.:
        return 0., 0., 0., 0
    slope = (x0 - x1) / dy
    # The sample can move by .5 - margin in either coordinate. Enclose
    # that square even when rotated samples change height across a row.
    pad = slack / abs(dy) + (.5 - margin) * (1. + abs(slope)) + 4 * _EPS * abs(x1)
    if not math.isfinite(slope) or not math.isfinite(pad):
        return 0., 0., 0., 0
    if (dy > 0.) == (den > 0.):
        return x1 - .5 - pad, y1, slope, 1
    return x1 - .5 + pad, y1, slope, -1


@njit(inline="always")
def _scan_edges(corners, den, margin):
    x0, y0, z0, x1, y1, z1, x2, y2, z2 = corners
    # A tolerated negative weight extends an edge by _EDGE_TOL * |den|
    # in determinant units. As in _sample_bounds, each determinant costs
    # at most 16 eps d². Allow for den, a, b, the subtraction for c and
    # evaluating the edge line. Leave the final barycentric test intact.
    d = max(1., max(x0, x1, x2) - min(x0, x1, x2), max(y0, y1, y2) - min(y0, y1, y2))
    slack = _EDGE_TOL * abs(den) + 128 * _EPS * d*d
    return (_scan_edge(x1, y1, x2, y2, den, slack, margin),
            _scan_edge(x2, y2, x0, y0, den, slack, margin),
            _scan_edge(x0, y0, x1, y1, den, slack, margin))


@njit(inline="always")
def _scan_bounds(edges, row, ia, ib):
    left, right = float(ia), float(ib)
    for x, y, slope, side in edges:
        at = x + (row + .5 - y) * slope
        if side > 0:
            left = max(left, at)
        elif side < 0:
            right = min(right, at)
    if left > right:
        return 1, 0
    return int(math.ceil(left)), int(math.floor(right))


@njit
def _raster_wide(corners, den, near, t, depth, owner, perspective, offsets, ia, ib, ja, jb, margin):
    edges = _scan_edges(corners, den, margin)
    for j in range(ja, jb + 1):
        lo, hi = _scan_bounds(edges, j, ia, ib)
        _raster_box(corners, den, t, depth, owner, perspective, offsets, lo, hi, j, j, 0, 0, near)


@njit
def _raster_range(vertices, faces, start, stop, W, H, depth, owner, perspective, offsets, tiles, base, margin, guard):
    for t in range(start, stop):
        if faces is None:
            a, b, c = 3*t, 3*t + 1, 3*t + 2
        else:
            a, b, c = faces[t, 0], faces[t, 1], faces[t, 2]
        x0, y0, z0 = vertices[a, 0], vertices[a, 1], vertices[a, 2]
        x1, y1, z1 = vertices[b, 0], vertices[b, 1], vertices[b, 2]
        x2, y2, z2 = vertices[c, 0], vertices[c, 1], vertices[c, 2]
        if z0 <= 1e-6 or z1 <= 1e-6 or z2 <= 1e-6:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        ia, ib, ja, jb = _sample_bounds(min(x0, x1, x2), max(x0, x1, x2),
                                        min(y0, y1, y2), max(y0, y1, y2), den, margin)
        ia, ib = max(ia, 0), min(ib, W - 1)
        ja, jb = max(ja, 0), min(jb, H - 1)
        if ia > ib or ja > jb:
            continue
        near = None
        if guard is not None:
            near = min(z0, z1, z2) - guard*max(z0, z1, z2)
        if perspective:  # reciprocal depth varies linearly in screen space
            z0, z1, z2 = 1.0 / z0, 1.0 / z1, 1.0 / z2
        corners = x0, y0, z0, x1, y1, z1, x2, y2, z2
        if tiles is None:
            # On Carrera meshes the three edge limits paid for themselves
            # from eight columns across, on both regular and rotated grids.
            if margin > 0. and ib - ia + 1 >= 8:
                _raster_wide(corners, den, near, base + t, depth, owner, perspective, offsets,
                             ia, ib, ja, jb, margin)
                continue
            _raster_box(corners, den, base + t, depth, owner, perspective, offsets, ia, ib, ja, jb, 0, 0, near)
            continue

        # Sparse zebra pixels map to vertically stacked k × k tiles.
        # Reject an entire tile before visiting any of its samples.
        k = owner.shape[1]
        for ty in range(ja // k, jb // k + 1):
            y = ty * k
            for tx in range(ia // k, ib // k + 1):
                tile = tiles[ty, tx]
                if tile < 0:
                    continue
                x = tx * k
                _raster_box(corners, den, base + t, depth, owner, perspective, offsets,
                            max(ia, x), min(ib, x+k-1), max(ja, y), min(jb, y+k-1),
                            -x, tile*k - y, None)


@njit(inline="always")
def _raster_box(corners, den, t, depth, owner, perspective, offsets, ia, ib, ja, jb, dx, dy, near):
    """Keep sample positions in sensor coordinates. Translate only the buffer addresses."""
    x0, y0, z0, x1, y1, z1, x2, y2, z2 = corners
    for j in range(ja, jb + 1):
        for i in range(ia, ib + 1):
            row, col = j + dy, i + dx
            if near is not None and depth[row, col] <= near:
                continue
            px, py = _sample_xy_jit(i, j, offsets)
            a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
            b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
            c = 1.0 - a - b
            if a < -_EDGE_TOL or b < -_EDGE_TOL or c < -_EDGE_TOL:
                continue
            z = a * z0 + b * z1 + c * z2
            if perspective:
                if z <= 0:
                    continue
                z = 1.0 / z
            if z < depth[row, col]:
                depth[row, col] = z
                owner[row, col] = t


def render(meshes, camera: Camera):
    """Draw one mesh or a list through `camera`. Returns {"depth" (H, W; inf
    where nothing is), "mask", "owner" (triangle index into the stacked
    meshes, -1 for none), "which" (mesh index per pixel), "normal" (H, W, 3
    in world axes), "camera"}."""
    if not isinstance(meshes, (list, tuple)):
        meshes = [meshes]
    tris, norms, which = [], [], []
    for k, m in enumerate(meshes):
        V = np.asarray(m.vertices, float)[np.asarray(m.faces)]
        tris.append(V)
        norms.append(np.asarray(m.face_normals, float))
        which.append(np.full(len(V), k))
    T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    N = np.concatenate(norms) if norms else np.zeros((0, 3))
    which = np.concatenate(which) if which else np.zeros(0, int)
    if camera.frame or camera.position is None:
        camera.fit(T.reshape(-1, 3))
    S = camera.project(T.reshape(-1, 3)).reshape(-1, 3, 3)
    depth = np.full((camera.height, camera.width), np.inf)
    owner = np.full((camera.height, camera.width), -1, np.int64)
    if len(S):
        _raster(np.ascontiguousarray(S), camera.width, camera.height, depth, owner, camera.perspective)
    mask = owner >= 0
    normal = np.zeros((camera.height, camera.width, 3))
    normal[mask] = N[owner[mask]]
    wh = np.full(owner.shape, -1)
    wh[mask] = which[owner[mask]]
    return {"depth": depth, "mask": mask, "owner": owner, "which": wh, "normal": normal, "camera": camera}


def shade_image(r, colors=None, background=(246, 245, 242), light=(-0.45, -0.6, 0.66)):
    """A clay image (H, W, 3 uint8) of a render: lambert from a key light
    fixed to the camera, plus a soft fill, with the silhouette and depth
    steps drawn darker so a hole or a step reads. `colors`: an RGB per mesh."""
    cam = r["camera"]
    mask = r["mask"]
    n = r["normal"]
    # the light rides with the camera: left, above and behind it
    L = _unit(light[0] * cam.right + light[2] * cam.up + light[1] * cam.forward)
    facing = -(n @ cam.forward)
    nn = np.where((facing < 0)[..., None], -n, n)        # a back face seen through a cut still shades
    lam = np.clip(nn @ L, 0, 1)
    rim = np.clip(-(nn @ cam.forward), 0, 1)
    val = 0.30 + 0.55 * lam + 0.15 * rim
    img = np.empty(mask.shape + (3,), float)
    img[:] = np.asarray(background, float)
    base = np.full(mask.shape + (3,), 214.0)
    if colors is not None:
        for k, c in enumerate(colors):
            base[r["which"] == k] = np.asarray(c, float)
    img[mask] = (base * val[..., None])[mask]
    # depth steps: an edge where the depth jumps by more than a few pixels' worth
    d = np.where(mask, r["depth"], np.nan)
    with np.errstate(invalid="ignore"):
        gx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
        gy = np.abs(np.diff(d, axis=0, prepend=d[:1]))
    scale = np.nanmedian(d[mask]) if mask.any() else 1.0
    px = cam.mm_per_pixel(scale if np.isfinite(scale) else 1.0)
    # a surface seen at a slant changes depth from pixel to pixel by px * tan
    # of its slant: only a jump well past that is a step
    cosv = np.clip(np.abs(n @ cam.forward), 0.05, 1.0)
    slope = np.sqrt(1.0 - cosv ** 2) / cosv
    step = np.maximum(np.nan_to_num(gx), np.nan_to_num(gy)) > px * (4.0 + 3.0 * slope)
    img[step & mask] *= 0.55
    img[outline(mask)] = (40, 40, 40)
    return np.clip(img, 0, 255).astype(np.uint8)


def outline(mask):
    """The pixels of a mask that touch what is outside it."""
    m = np.asarray(mask, bool)
    inner = m.copy()
    inner[1:] &= m[:-1]
    inner[:-1] &= m[1:]
    inner[:, 1:] &= m[:, :-1]
    inner[:, :-1] &= m[:, 1:]
    return m & ~inner
