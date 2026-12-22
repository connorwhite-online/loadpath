"""Holes of a mesh read as machined features: drilled, counterbored, square or obround.

A smooth quad cage is the wrong carrier for a hole. A 3 mm screw hole asks for quads under a millimetre
round it, the cage has none to spare, and what it lays instead (a dimple, a funnel, a bridge) is the
largest error of the whole surface: on the SO-ARM101 under arm (20 openings, `loadpath/evals/truth`) the
result read 0.26 mm from the truth where the input read 0.37, farther than 8 mm from any sharp edge,
and 0.73-0.86 where the input read 0.42-0.65, within 4 mm of one. A surfacer lays the skin as if the
hole were not there and trims the hole after. `find` reads the holes, `fill` closes them in the mesh the
skin is fitted to, `cut` takes them back out of the solid as exact cylinders and prisms.

Reading (`find`):

1. seeds. A ray from every sample of the surface into the air it faces: across a hole it meets the
   opposite wall square on, and its midpoint lies on the hole's axis whatever the hole's size, so the
   midpoints of a hole's wall heap up on its axis and those of anything else do not. A seed is a heap
   holding a share of a full ring of wall (RING); its axis is the direction its walls' normals avoid;
2. axes. Parts are drilled from a few directions: seeds whose axes agree within what lumps can tilt a
   wall that short are given their mean (each weighted by its wall's area);
3. rings. From points along the axis, rays all round: the wall's radius r(t, angle), the mouths where
   the rays start to escape, the floor of a blind hole on the axis;
4. steps. r(t) cut into at most STEPS spans of one section (drill, counterbore) by the Bayesian
   criterion at the lumps' size and correlation length: a lump offsets a small hole's whole wall by about
   its own height, so the radii along a hole carry only length / correlation length independent readings;
5. sections. A rounded rectangle (half sides, corner radius, turn) covers them all: a circle when it is
   as good by the same criterion, else a square or slot. A hole whose wall no section carries within the
   lumps (a cone, a cast recess) is left to the cage.

Assumed: the mesh is closed and faces outward; a hole's wall is parallel to its axis; the lumps offset
the surface along its normal (a decoder's field error), one at a time over a correlation length.
Checked against (2026-12-22): the under arm's STEP, 18 of 18 drilled and square holes read from its clean
mesh and from its mesh at 0.40 mm lumps, no false one; tests/test_bores.py holds a synthetic plate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLES = 250000    # rays: one per 0.09 mm^2 on a 220 cm^2 part, 400 on the wall of a 3 mm hole 4 mm deep
RING = 0.35         # share of a full ring's wall a heap must hold: a half cylinder's walls face nothing
RAYS = 48           # rays round a ring
STEPS = 3           # spans of one hole: counterbore, drill, counterbore


@dataclass(eq=False)
class Bore:
    """One hole. `spans`: [(t0, t1, section)] along `axis` from `centre`, section = (a, b, r, turn): half
    sides, corner radius (mm), turn (rad) in the frame `_frame(axis)`; a circle has a = b = r. `ends`:
    for the low and high end, None (blind: it stops at t0 / t1) or the skin's height over the mouth as a
    quadratic's coefficients (1, x, y, x^2, xy, y^2) in that frame."""
    centre: np.ndarray
    axis: np.ndarray
    spans: list
    ends: list
    rms: float = 0.0
    cover: list = field(default_factory=list)   # per span: how far out the mesh's own wall reaches at each of RAYS angles, mm

    def report(self):
        at = self.centre @ self.axis
        return dict(axis=np.round(self.axis, 5).tolist(), centre=np.round(self.centre, 4).tolist(),
                    blind=[e is None for e in self.ends], rms=round(self.rms, 4),
                    spans=[dict(at=[round(t0 + at, 3), round(t1 + at, 3)], sides=[round(2 * s[0], 4), round(2 * s[1], 4)],
                                corner=round(s[2], 4), turn=round(s[3], 4), round=s[0] == s[1] == s[2]) for t0, t1, s in self.spans])

    @property
    def round(self):
        return all(s[2][0] == s[2][1] == s[2][2] for s in self.spans)


def _frame(a):
    k = int(np.argmin(np.abs(a)))
    u = np.cross(a, np.eye(3)[k])
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


class _Rays:
    def __init__(self, mesh):
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        self.mesh, self.r = mesh, RayMeshIntersector(mesh)
        self.normals = np.asarray(mesh.face_normals)

    def __call__(self, O, D):
        """(distance (inf: none), cosine of the ray to the hit face's outward normal)."""
        return self.hits(O, D)[:2]

    def hits(self, O, D):
        """`__call__`'s, and each ray's face (-1: none)."""
        t, c = np.full(len(O), np.inf), np.zeros(len(O))
        X, i, f = self.r.intersects_location(O, D, multiple_hits=False)
        t[i] = np.linalg.norm(X - O[i], axis=1)
        c[i] = np.einsum("ij,ij->i", self.normals[f], D[i])
        face = np.full(len(O), -1)
        face[i] = f
        return t, c, face

    def rings(self, c, a, ts):
        """(r(t, angle), inf where a ray escapes or leaves through a back face (it started in the solid);
        which rays meet a wall of a hole along `a`: a face nearer along the axis than square to it, so no
        step's floor and no rim's flare)."""
        u, v = _frame(a)
        th = 2 * np.pi * np.arange(RAYS) / RAYS
        D = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
        O = np.repeat(c + np.asarray(ts)[:, None] * a, RAYS, axis=0)
        d, s, f = self.hits(O, np.tile(D, (len(ts), 1)))
        d[s > 0] = np.inf
        wall = np.isfinite(d) & (np.abs(self.normals[f] @ a) < np.sqrt(0.5))
        return d.reshape(len(ts), RAYS), wall.reshape(len(ts), RAYS)


def _chords(mesh, rays):
    """Rays from samples of the surface into the air they face, those that meet a wall about square on:
    (sample, normal, length)."""
    import trimesh

    P, f = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)
    n = rays.normals[f]
    eps = 1e-6 * float(np.linalg.norm(mesh.extents))
    d, c = rays(P + eps * n, n)
    ok = np.isfinite(d) & (c < -0.8)
    return P[ok], n[ok], d[ok]


def _seeds(mesh, chords, widest):
    """The heaps of midpoints of chords shorter than `widest`."""
    from scipy.spatial import cKDTree

    P, n, d = chords
    ok = d < widest
    if ok.sum() < 8:
        return []
    M, rho, n = P[ok] + n[ok] * d[ok, None] / 2, d[ok] / 2, n[ok]
    each = float(mesh.area) / SAMPLES
    tree = cKDTree(M)
    heap = tree.query_ball_point(M, 0.35 * rho, workers=-1, return_length=True) * each
    ring = heap / (2 * np.pi * rho * 0.7 * rho)          # the wall of a hole of that radius over the heap's own length
    used, out = np.zeros(len(M), bool), []
    for i in np.argsort(-ring, kind="stable"):
        if ring[i] < RING:
            break
        if used[i]:
            continue
        j = np.asarray(tree.query_ball_point(M[i], 0.5 * rho[i]))
        j = j[np.abs(rho[j] / rho[i] - 1) < 0.35]
        used[i] = True
        if len(j) < 8:
            continue
        w, E = np.linalg.eigh(n[j].T @ n[j] / len(j))
        if w[1] < 0.25 or w[0] > 0.5 * w[1]:             # two walls and no more (a groove), or a hollow with no axis
            continue
        a = E[:, 0] * np.sign(E[np.argmax(np.abs(E[:, 0])), 0])
        v = M - M[j].mean(0)
        t = v @ a
        used |= (np.linalg.norm(v - t[:, None] * a, axis=1) < 0.6 * rho[i]) & (np.abs(t) < rho[i])
        out.append(dict(c=M[j].mean(0), a=a, r=float(np.median(rho[j])), w=len(j) * each))
    return out


def _share_axes(seeds, sigma):
    """Seeds whose axes agree within the lumps' tilt share their mean: a lump of height sigma tilts a wall
    one radius to a side of the seed by atan(sigma / r)."""
    left = sorted(seeds, key=lambda s: -s["w"])
    while left:
        a = left[0]["a"]
        for _ in range(5):
            near = [s for s in left if np.arccos(min(1.0, abs(s["a"] @ a))) <= 2 * np.arctan(max(sigma, 1e-6) / s["r"]) + 0.02]
            if not near:
                near = [left[0]]
            b = sum(s["w"] * s["a"] * np.sign(s["a"] @ a) for s in near)
            a = b / np.linalg.norm(b)
        for s in near:
            s["axis"], s["mates"] = a, len(near)
        ids = {id(s) for s in near}
        left = [s for s in left if id(s) not in ids]
    return seeds


def _box(P, s):
    """Signed distance of 2D points to a rounded rectangle (a, b, r, turn)."""
    a, b, r, q = s
    c, z = np.cos(q), np.sin(q)
    X = np.abs(np.stack([P[:, 0] * c + P[:, 1] * z, -P[:, 0] * z + P[:, 1] * c], 1)) - [a - r, b - r]
    return np.linalg.norm(np.maximum(X, 0), axis=1) + np.minimum(X.max(1), 0) - r


def _section(P, noise, neff):
    """(section, rms) of wall points about the axis: a circle, or the rounded rectangle that beats it."""
    from scipy.optimize import least_squares

    def off(s):                                           # robust: a rim's flare or a slice across a step is a few rays
        return 1.4826 * float(np.median(np.abs(_box(P, s))))

    r = float(np.median(np.linalg.norm(P, axis=1)))
    best = (r, r, r, 0.0)
    e = off(best)
    score = neff * (e / noise) ** 2 + np.log(max(neff, 2.0))
    if score > 4 * np.log(max(neff, 2.0)):                # else no section of four parameters can win
        P = P[::max(1, len(P) // 384)]
        for q0 in (0.0, np.pi / 4):
            c, s = np.cos(q0), np.sin(q0)
            X = np.abs(np.stack([P[:, 0] * c + P[:, 1] * s, -P[:, 0] * s + P[:, 1] * c], 1))
            a0, b0 = np.percentile(X, 90, axis=0)
            got = least_squares(lambda x: _box(P, (x[0], x[1], np.clip(x[2], 0, min(x[0], x[1])), x[3])),
                                [a0, b0, 0.3 * min(a0, b0), q0], loss="soft_l1", f_scale=max(noise, 1e-3 * r), xtol=1e-5, ftol=1e-6)
            x = got.x
            if min(x[0], x[1]) <= 0:
                continue
            sec = (float(x[0]), float(x[1]), float(np.clip(x[2], 0, min(x[0], x[1]))), float(x[3]))
            e1 = off(sec)
            sc = neff * (e1 / noise) ** 2 + 4 * np.log(max(neff, 2.0))
            if sc < score:
                best, e, score = sec, e1, sc
    return best, e


def _spans(ts, r, noise, ell, least):
    """r(t) as at most STEPS constants: [(i0, i1)], by BIC with one reading per correlation length."""
    n, dt = len(ts), float(ts[1] - ts[0])
    S1, S2 = np.r_[0, np.cumsum(r)], np.r_[0, np.cumsum(r * r)]
    m = max(1, int(np.ceil(least / dt)))

    k = np.arange(n + 1)
    size = np.maximum(k[None] - k[:, None], 1)
    C = np.maximum(S2[None] - S2[:, None] - (S1[None] - S1[:, None]) ** 2 / size, 0.0) * dt / ell / noise ** 2
    C[k[None] - k[:, None] < m] = np.inf                  # C[i, j]: slices i to j as one constant
    pen = 2 * np.log(max(n * dt / ell, 2.0))              # a level and a place each
    at, back, got = np.where(k == 0, 0.0, np.inf), [], []
    for q in range(1, STEPS + 1):
        T = at[:, None] + C
        back.append(T.argmin(0))
        at = T.min(0)
        if np.isfinite(at[n]):
            got.append((at[n] + q * pen, q))
    if not got:
        return [(0, n)]
    out, j = [], n
    for q in range(min(got)[1], 0, -1):
        i = int(back[q - 1][j])
        out.append((i, j))
        j = i
    return out[::-1]


def _mouth(mesh, tree, c, a, t, out, r, melt):
    """The skin's height over the mouth at `t` (`out` +1 or -1 along a): a quadratic through the mesh on
    the ring just past the rim; a plane, then the square cut, where the ring is not whole."""
    u, v = _frame(a)
    q = c + t * a
    lo, hi = r + melt, 2 * r + 2 * melt
    j = np.asarray(tree.query_ball_point(q, 1.5 * hi), int)
    X = np.asarray(mesh.vertices)[j] - c
    x, y, z = X @ u, X @ v, X @ a
    rad = np.hypot(x, y)
    k = (rad > lo) & (rad < hi) & (np.asarray(mesh.vertex_normals)[j] @ a * out > 0.5) & (np.abs(z - t) < hi)
    x, y, z = x[k], y[k], z[k]
    sect = len(np.unique(np.floor((np.arctan2(y, x) + np.pi) / (np.pi / 4)).clip(0, 7)))
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    m = 6 if sect == 8 and len(x) >= 24 else 3 if sect >= 6 and len(x) >= 12 else 0
    if not m:
        return np.array([t, 0, 0, 0, 0, 0.0])
    w = np.ones(len(x))
    for _ in range(5):                                    # least absolute error: a step beside the mouth is no lump
        s, *_ = np.linalg.lstsq(A[:, :m] * w[:, None], z * w, rcond=None)
        w = 1 / np.sqrt(np.maximum(np.abs(z - A[:, :m] @ s), 1e-3 * r))
    return np.r_[s, np.zeros(6 - m)]


def _height(e, x, y):
    return e[0] + e[1] * x + e[2] * y + e[3] * x * x + e[4] * x * y + e[5] * y * y


def find(mesh, sigma=0.0, ell=None, floor=1e-3, widest=None, progress=None):
    """The holes of a closed mesh: [Bore], up to half its size across. Seeds are looked for at `widest` and
    at each octave over it (the wide chords of a part's outer form would hide a small hole's heap among
    them), and each is read as wide as a wall still fits: a drill with its counterbore before the drill
    alone. `sigma`: the lumps' RMS, mm; `ell`: their correlation length
    (default: a twentieth of the size); `floor`: the least noise read (the mesh's facets); `widest`: the
    first width looked at, mm (default: a tenth of the size)."""
    from scipy.spatial import cKDTree

    size = float(np.max(mesh.extents))
    noise = float(np.hypot(sigma or 0.0, floor))
    ell = float(ell or 0.05 * size)
    widest = float(widest or 0.1 * size)
    rays = _Rays(mesh)
    chords = _chords(mesh, rays)
    widths = [widest * 2 ** k for k in range(int(np.log2(max(0.5 * size / widest, 1.0))) + 1)]
    seeds = [s for w in widths for s in sorted(_seeds(mesh, chords, w), key=lambda s: -s["w"])]
    seeds = _share_axes(seeds, noise)
    tree = cKDTree(np.asarray(mesh.vertices))
    out = []
    for s in seeds:
        if inside(out, [s["c"]], 0.0)[0]:
            continue
        for w in widths[::-1]:
            b = _read(mesh, rays, tree, s["c"], s["axis"], s["r"], noise, ell, w) if w > 2 * s["r"] else None
            if b is not None:
                break
        if b is None:
            continue
        # one hole seeded at both its steps is one hole
        dup = False
        for o in out:
            v = b.centre - o.centre
            if abs(o.axis @ b.axis) > 0.99:
                t = v @ o.axis
                far = np.linalg.norm(v - t * o.axis)
                if far < 0.5 * max(max(x[2][:2]) for x in o.spans) and t + b.spans[0][0] < o.spans[-1][1] and t + b.spans[-1][1] > o.spans[0][0]:
                    dup = True
        if not dup:
            out.append(b)
    if progress:
        progress(f"holes: {len(out)} read from {len(seeds)} seeds")
    return out


def _read(mesh, rays, tree, c, a, r, noise, ell, widest):
    """The hole about the axis through `c` along `a`, of about radius `r`: a Bore, or None where the wall is
    no hole's (no mouth, a void inside, a wall no section carries)."""
    from .resurface import _normal_p99

    dt = r / 8
    u, v = _frame(a)
    th = 2 * np.pi * np.arange(RAYS) / RAYS
    for _ in range(4):                                    # the axis's place: the rings' centres' mean
        d, wall = rays.rings(c, a, np.linspace(-r, r, 9))
        g = np.where(wall & (d < 2 * r), d, np.nan)
        whole = np.isfinite(g).mean(1) > 0.8
        if whole.sum() < 3:
            return None
        g = g[whole]
        xy = []
        for row in g:
            k = np.isfinite(row)
            x, y = row[k] * np.cos(th[k]), row[k] * np.sin(th[k])
            xy.append(np.linalg.lstsq(np.stack([2 * x, 2 * y, np.ones_like(x)], 1), x * x + y * y, rcond=None)[0][:2])
        m = np.mean(xy, 0)
        c = c + m[0] * u + m[1] * v
    down, up = rays(np.stack([c, c]), np.stack([-a, a]))[0]
    n = int(np.ceil(widest / dt))
    ts = np.arange(-n, n + 1) * dt
    ts = ts[(ts > -down) & (ts < up)]
    d, wall = rays.rings(c, a, ts)
    round_ = (d <= widest / 2).mean(1) >= 0.75            # a mouth: a quarter of the ring gone
    inside = wall & (d <= widest / 2)
    whole = inside.mean(1) >= 0.75
    i0 = int(np.argmin(np.abs(ts)))
    if not whole[i0]:
        return None
    lo = hi = i0                                          # over a step's floor, as far as wall follows
    i = i0
    while i > 0 and round_[i - 1]:
        i -= 1
        lo = i if whole[i] else lo
    i = i0
    while i < len(ts) - 1 and round_[i + 1]:
        i += 1
        hi = i if whole[i] else hi
    if hi - lo < 4:
        return None
    blind = [lo == 0 and np.isfinite(down) and down < n * dt, hi == len(ts) - 1 and np.isfinite(up) and up < n * dt]
    if all(blind) or (lo == 0 and not blind[0]) or (hi == len(ts) - 1 and not blind[1]):
        return None                                       # a void inside, or no mouth within reach
    T, D = ts[lo:hi + 1], np.where(inside[lo:hi + 1], d[lo:hi + 1], np.nan)
    ok = np.flatnonzero(whole[lo:hi + 1])
    med = np.interp(np.arange(len(T)), ok, np.nanmedian(D[ok], axis=1))
    parts = _spans(T, med, noise, ell, least=max(noise, 2 * dt))

    def flare(i, step, n_):
        """From slice i outward over the rim's melted flare, no wider than melt opens it: where it ends."""
        at = np.nanmedian(d[i][inside[i]])
        while 0 <= i + step < n_ and (np.abs(d[i + step] - at) <= 2 * noise).mean() >= 0.75:
            i += step
        return float(ts[i] + step * dt / 2)
    spans, worst = [], 0.0
    for i, j in parts:
        k = np.isfinite(D[i:j])
        R = D[i:j][k]
        A = np.broadcast_to(th, (j - i, RAYS))[k]
        P = np.stack([R * np.cos(A), R * np.sin(A)], 1)
        s, e = _section(P, noise, max((T[j - 1] - T[i] + dt) / ell, 1.0))
        spans.append((float(T[i] - dt / 2), float(T[j - 1] + dt / 2), s))
        worst = max(worst, e)
    if worst > _normal_p99() * noise:                     # farther than lumps reach: no prism's wall, the cage's to carry
        return None
    spans[0] = (flare(lo, -1, len(ts)), *spans[0][1:])
    spans[-1] = (spans[-1][0], flare(hi, 1, len(ts)), spans[-1][2])
    if blind[0]:
        spans[0] = (-float(down), *spans[0][1:])
    if blind[1]:
        spans[-1] = (spans[-1][0], float(up), spans[-1][2])
    ends = []
    for k, sgn in ((0, -1), (1, 1)):
        s = spans[0] if k == 0 else spans[-1]
        ends.append(None if blind[k] else _mouth(mesh, tree, c, a, s[k], sgn, max(s[2][:2]), 2 * noise))
    cover = []                                            # the wall and its flares; 0 at an angle no ring meets one
    for t0, t1, q in spans:
        E = d[(ts >= t0) & (ts <= t1)]
        E = np.where(E <= max(q[:2]) + 4 * noise, E, 0.0)
        cover.append(np.percentile(E, 90, axis=0) if len(E) else np.zeros(RAYS))
    return Bore(c, a, spans, ends, worst, cover)


def _rim(s, th, grow=0.0):
    """The section's outline as a radius at each angle, `grow` mm further out."""
    s = (s[0] + grow, s[1] + grow, s[2] + grow, s[3])
    lo, hi = np.zeros(len(th)), np.full(len(th), np.hypot(s[0], s[1]))
    E = np.stack([np.cos(th), np.sin(th)], 1)
    for _ in range(40):
        m = (lo + hi) / 2
        inside = _box(E * m[:, None], s) < 0
        lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
    return hi


def _tube(b, t0, t1, rim, low=None, high=None):
    """Closed mesh of a plug: a disc fan at each end (rings, on the height `low` / `high` if given)."""
    import trimesh

    n, m = len(rim), 6
    th = 2 * np.pi * np.arange(n) / n
    u, v = _frame(b.axis)

    def disc(t, e):
        q = np.arange(1, m + 1) / m
        x = np.r_[0.0, (q[:, None] * rim * np.cos(th)).ravel()]
        y = np.r_[0.0, (q[:, None] * rim * np.sin(th)).ravel()]
        z = np.full(len(x), t) if e is None else _height(e, x, y)
        return np.stack([x, y, z], 1)

    A, B = disc(t0, low), disc(t1, high)
    k = np.arange(n)
    k1 = (k + 1) % n
    fan = [np.stack([np.zeros(n, int), 1 + k, 1 + k1], 1)]
    for r in range(m - 1):
        i, o = 1 + r * n, 1 + (r + 1) * n
        fan += [np.stack([i + k, o + k, o + k1], 1), np.stack([i + k, o + k1, i + k1], 1)]
    fan = np.concatenate(fan)
    last, N = 1 + (m - 1) * n, len(A)
    side = [np.stack([last + k, last + k1, N + last + k1], 1), np.stack([last + k, N + last + k1, N + last + k], 1)]
    P = np.concatenate([A, B])
    X = b.centre + P[:, :1] * u + P[:, 1:2] * v + P[:, 2:] * b.axis
    F = np.concatenate([fan[:, ::-1], fan + N] + side)
    if np.cross(u, v) @ b.axis < 0:
        F = F[:, ::-1]
    return trimesh.Trimesh(X, F, process=False)


def fill(mesh, holes, sigma=0.0, floor=1e-3):
    """The mesh with `holes` closed: each hole's plug, wide enough to cover its lumpy wall, united with it
    (manifold3d). The skin over a mouth is the height read round it (`_mouth`), so the fit sees no dent."""
    import manifold3d as mf
    import trimesh

    noise = float(np.hypot(sigma or 0.0, floor))
    th = 2 * np.pi * np.arange(RAYS) / RAYS

    def solid(m):
        return mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))

    out = [solid(mesh)]
    if out[0].status() != mf.Error.NoError:
        raise ValueError(f"the mesh bounds no solid ({out[0].status()})")
    rays = _Rays(mesh)
    for b in holes:
        for k, (t0, t1, s) in enumerate(b.spans):
            rim = np.maximum(_rim(s, th), b.cover[k] - noise)
            grow = 2 * noise
            # no plug through a thin wall beside the hole: half the metal behind the hole's own wall at most
            u, v = _frame(b.axis)
            D = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
            ts = np.linspace(t0, t1, 7)[1:-1]
            O = (b.centre + ts[:, None] * b.axis)[:, None] + D * (rim + noise)[:, None]
            back, side = rays(O.reshape(-1, 3), np.tile(D, (len(ts), 1)))
            metal = back[(side > 0) & np.isfinite(back)]
            if len(metal):
                grow = min(grow, noise + 0.5 * float(metal.min()))
            low = b.ends[0] if k == 0 else None
            high = b.ends[1] if k == len(b.spans) - 1 else None
            lap = 0.25 * (t1 - t0)
            a0 = t0 if k == 0 and low is not None else t0 - min(lap, noise)
            a1 = t1 if k == len(b.spans) - 1 and high is not None else t1 + min(lap, noise)
            out.append(solid(_tube(b, a0, a1, rim + grow, low, high)))
    o = mf.Manifold.batch_boolean(out, mf.OpType.Add).to_mesh()
    m = trimesh.Trimesh(np.asarray(o.vert_properties[:, :3], float), np.asarray(o.tri_verts, np.int64), process=False)
    # a pocket shut in between a plug and a lumpy wall is no part of the skin
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    m.update_faces(lab == np.argmax(np.bincount(lab, m.area_faces)))
    m.remove_unreferenced_vertices()
    return m


def solids(b, clear):
    """The hole as OpenCascade solids, one a span, `clear` mm past each open mouth."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

    u, v = _frame(b.axis)
    out = []
    for k, (t0, t1, s) in enumerate(b.spans):
        R = max(s[0], s[1])
        for side, e in ((0, b.ends[0]), (1, b.ends[1])):
            if k != (0 if side == 0 else len(b.spans) - 1):
                # a narrower span runs on into its wider neighbour, so no sliver is left at the step
                o = b.spans[k + (1 if side else -1)]
                if max(o[2][:2]) > R:
                    t0, t1 = (t0, t1 + 0.5 * (o[1] - o[0])) if side else (t0 - 0.5 * (o[1] - o[0]), t1)
            elif e is not None:
                q = 2 * np.pi * np.arange(16) / 16
                h = _height(e, np.r_[0, R * np.cos(q)], np.r_[0, R * np.sin(q)])
                t0, t1 = (t0, max(t1, h.max()) + clear) if side else (min(t0, h.min()) - clear, t1)
        at = b.centre + t0 * b.axis
        if s[0] == s[1] == s[2]:
            out.append(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*at), gp_Dir(*b.axis)), s[0], t1 - t0).Shape())
            continue
        A, B, r, q = s
        c, z = np.cos(q), np.sin(q)

        def pt(x, y):
            x, y = x * c - y * z, x * z + y * c
            return gp_Pnt(*(at + x * u + y * v))
        w = BRepBuilderAPI_MakeWire()
        tiny = 1e-4 * max(A, B)
        r = 0.0 if r < tiny else r
        for sx, sy, first in ((1, 1, 0), (-1, 1, 1), (-1, -1, 0), (1, -1, 1)):
            p = [(sx * A, sy * (B - r)), (sx * (A - r * (1 - np.sqrt(0.5))), sy * (B - r * (1 - np.sqrt(0.5)))), (sx * (A - r), sy * B)]
            if first:
                p = p[::-1]
            nx = (-sx * (A - r), sy * B) if not first else (sx * A, -sy * (B - r))
            if r:
                w.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pt(*p[0]), pt(*p[1]), pt(*p[2])).Value()).Edge())
            if np.hypot(nx[0] - p[2][0], nx[1] - p[2][1]) > tiny:
                w.Add(BRepBuilderAPI_MakeEdge(pt(*p[2]), pt(*nx)).Edge())
        out.append(BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire(), True).Face(), gp_Vec(*((t1 - t0) * b.axis))).Shape())
    return out


def cut(shape, holes, clear, progress=None):
    """`shape` with each hole cut out of it, `clear` mm past its mouths (how far the fitted skin may stand
    off the one the mouth was read on), all in one boolean (`booleans.cut_together`). A hole that leaves no
    valid solid stays filled and is reported. Returns (shape, holes cut)."""
    from . import booleans

    tools, of = [], []
    for k, b in enumerate(holes):
        for t in solids(b, clear):
            tools.append(t)
            of.append(k)
    if not tools:
        return shape, []
    shape, rep = booleans.cut_together(shape, tools)
    missed = {of[i]: rep["steps"][i].get("failed") for i in rep["skipped"]}
    for k, why in missed.items():
        if progress:
            progress(f"hole at {np.round(holes[k].centre, 1).tolist()} not cut whole ({why})")
    return shape, [b for k, b in enumerate(holes) if k not in missed]


def close(mesh, sigma=0.0, floor=1e-3, widest=None, progress=None):
    """The mesh a cage is laid on: its holes read and filled, and any handle narrower than `widest` that is
    left. Returns (filled mesh, holes, gaps). A handle no seed found (lumps closed it to a pinhole) is read
    again at its narrowest place, along the directions the other holes were drilled in; one that is no hole
    either (a cable's way under a bridge) is filled from the voxel field (handles.py), and `gaps` holds
    what cuts it back: closed meshes, collapsed to the lumps."""
    from scipy.spatial import cKDTree

    from . import handles as hd

    noise = float(np.hypot(sigma or 0.0, floor))
    wide = float(widest or globals()["widest"](mesh))
    holes = find(mesh, sigma, floor=floor, widest=2 * wide, progress=progress)
    out = fill(mesh, holes, sigma, floor) if holes else mesh
    if out.euler_number == 2:
        return out, holes, []
    hs, F, lo, pitch = hd.find(out.vertices, out.faces, wide)
    axes = []
    for b in holes:
        if not any(abs(a @ b.axis) > 0.999 for a in axes):
            axes.append(b.axis)
    rays, tree = _Rays(mesh), cKDTree(np.asarray(mesh.vertices))
    more, left = [], []
    for h in hs:
        got = None
        for a in axes:
            b = _read(mesh, rays, tree, h["centre"], a, 0.5 * h["width"], noise, 0.05 * float(mesh.extents.max()), 2 * wide)
            if b is not None and not inside(holes, [b.centre], 0.0)[0] and (got is None or b.rms < got.rms):
                got = b
        if got is None:
            left.append(h)
        elif not inside(more, [got.centre], 0.0)[0]:
            more.append(got)
    # a hole read again at one of its handles took the others with it
    left = [h for h in left if not (more and inside(more, [h["centre"]], noise)[0])]
    gaps = []

    def bridge(F, lo, pitch, hs):
        """The skin with `hs` filled; a nick between a plug and the lumpy wall behind it, no larger than a
        lump is high, is no gap of the part and is not cut back."""
        real = [h for h in hs if h["width"] > 2 * noise and len(h["voxels"]) * pitch ** 3 > (2 * noise) ** 3]
        gaps.extend(_collapsed(g, noise) for g in hd.tools(F, lo, pitch, real, 2 * noise))
        return hd.fill(F, lo, pitch, hs)[0]

    if left:
        out = bridge(F, lo, pitch, left)
    if more:
        holes = holes + more
        out = fill(out, more, sigma, floor)
        if out.euler_number != 2:                         # nicks round the new plugs, some finer than the grid
            hs, F, lo, pitch = hd.find(out.vertices, out.faces, wide)
            left = left + hs
            out = bridge(F, lo, pitch, hs)
    if progress:
        progress(f"holes: {len(more)} more read at narrow handles, {len(left)} other gaps filled, {len(gaps)} to cut back; "
                 f"genus {(2 - mesh.euler_number) // 2} -> {(2 - out.euler_number) // 2}")
    return out, holes, gaps


def _collapsed(tool, tol):
    """The gap's voxel skin in as few facets as stay within `tol` of it (each is a face of the solid)."""
    import igl
    import trimesh

    from .resurface import _nearest

    best = tool
    n = len(tool.faces)
    while n > 24:
        n //= 2
        V, F, *_ = igl.qslim(np.asfortranarray(best.vertices, dtype=float), np.asfortranarray(best.faces, dtype=np.int32), n, True)
        q = trimesh.Trimesh(V, F, process=False)
        if not q.is_volume or max(_nearest(q, tool.vertices)[1].max(), _nearest(tool, q.triangles_center)[1].max()) > tol:
            break
        best = q
    return best


def inside(holes, X, reach):
    """Which points lie in a hole or within `reach` mm of its wall or mouth."""
    X = np.asarray(X, float)
    r = np.zeros(len(X), bool)
    for b in holes:
        u, v = _frame(b.axis)
        Y = X - b.centre
        x, y, z = Y @ u, Y @ v, Y @ b.axis
        for t0, t1, s in b.spans:
            r |= (z > t0 - reach) & (z < t1 + reach) & (_box(np.stack([x, y], 1), s) < reach)
    return r


def count_faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    ex, n = TopExp_Explorer(shape, TopAbs_FACE), 0
    while ex.More():
        n += 1
        ex.Next()
    return n


def widest(mesh):
    """The widest hole worth taking off the cage: what its densest cage keeps open (handles.carried_width)."""
    from .handles import carried_width
    from .sparsecage import QUADS_DENSE
    return carried_width(float(mesh.area), QUADS_DENSE)
