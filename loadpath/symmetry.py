"""
Symmetry of a generated mesh: find the mirror planes and the axis of
revolution a generator meant, measure the lump level they imply, and
average the mesh with its images.

An image-to-3D generator makes the two halves of a symmetric form with
independent lumps (low-frequency, wavelength 5-20% of the size). So a
symmetry is both intent (where the planes are) and a measuring device: the
mismatch between the mesh and its image is the difference of two
independent lump fields, per-side sigma = mismatch RMS / sqrt(2).

Method
- Samples: N area-weighted points with face normals on the mesh, and a
  dense target sample (at most 100k points, every 4th for the search
  statistics) in KD trees, normals interpolated from the vertex normals (a
  sliver face of a marched mesh has a random face normal). The mismatch at a point is the point-to-plane distance of its image
  to the target (error second order in the target spacing and curvature).
  Under an isometry the mesh-to-image and image-to-mesh distances are the
  same set of numbers, so "both ways" costs nothing extra.
- Mirror candidates: the three principal axes of the volume (inertia
  tensor), plus a normal-pair Hough vote (for a mirror pair (p_i, n_i),
  (p_j, n_j): p_i - p_j and n_i - n_j are both along the plane normal; vote
  in (normal, offset)). The vote is only a candidate generator; it never
  decides.
- Axis candidate: all surface normals of a surface of revolution meet the
  axis, so the normal lines' Plucker coordinates are reciprocal to the
  axis's: a 6x6 eigenproblem (Pottmann and Wallner, line-complex fit); the
  smallest eigenvector is a linear complex, a revolution iff its pitch is
  zero.
- Refinement: ICP, point-to-plane, over the plane (or axis) parameters with
  a soft-L1 loss at scale = 1.4826 MAD of the current mismatch. The loss is
  the statistical argument for not trimming by hand: for Gaussian lumps it
  behaves as least squares inside the MAD scale, and a part with an
  asymmetric detail (no counterpart) cannot drag the plane.
- Accept/reject (the statistical test): the statistic of a candidate is the
  robust scale s0 = 1.4826 median|d| of its mismatch d BEFORE refinement
  (so the planes the candidate generators propose are tested as proposed;
  axis: the largest over three rotation angles, 1, 2 and pi rad, so a
  2-fold axis fails). The null is the same number for n = 48 random planes
  through the body (axis: random lines). Refined random starts are no null:
  measured, most of them converge onto the true plane. With ln s of the
  null roughly normal, a candidate is accepted when the one-sided
  prediction test t = (mean - ln s0) / (sd sqrt(1 + 1/n)) exceeds the
  Student-t quantile at alpha / m (alpha = 0.001, m = candidates tried,
  Bonferroni). `significance` is that t, `p` its p-value, `ratio` the null
  median over s0. Limits, measured: the null is of random planes, so a
  near-symmetric compact form (a pebble within a lump of a sphere) passes
  and a plane that is a near-symmetry within the lump level (the remote's
  mid plane z at typical and rough) cannot be told from a symmetry.
- coverage: the share of surface area whose mismatch is within
  k s, with k = Phi^-1(1 - 1/(2N)) so that fewer than one of N Gaussian
  points would fall outside; `rms` is over those points (a partial
  symmetry reports coverage < 1 and the rms of the part that matches).
- Gate: an RMS mismatch above MAX_MISMATCH (2%) of the bounding diagonal is
  no lump (assumption, see the constant).
- One noise level: a mesh has one lump field, so every true symmetry's
  mismatch measures the same sigma. Every candidate that beat its null and
  the gate, mirror or axis, goes into one competition: the worst ln scale
  is tested against the mean ln scale of the others, one-sided, and dropped
  when significantly larger (repeat on the rest). The spread comes from a
  block bootstrap of ln scale over 16 compact surface patches (a patch is
  several correlation lengths across, so the correlation of the lump field
  is inside it); t quantile on the 15 df, Bonferroni over the candidates
  left. Replaces an F test on the variance ratio with N_eff = area / (pi l^2),
  l the 1/e lag of the autocorrelation: that count is quantised by the lag
  bins (117 or 193 for one form), it ignores that the scale is a MAD (about
  2.7x the variance of the sample variance), and a floor taken as the
  minimum of m candidates is biased low by the selection (a normal-vote
  mirror is picked for matching): a true revolution lost its axis at pitch
  1.5, seed 1 (axis 0.532 against a floor of 0.396, p 1e-4). Checked
  against truth: 24 lumped revolutions (test_symmetry's form, pitch 1.5),
  D = ln s(axis at pi) - ln s(mirror through the axis): sd over seeds 0.071;
  the block bootstrap's sd 0.057 (RMS over seeds; 0.053 to 0.058 for 8 to
  128 blocks, so the block count is not a tuned number), a 20% underestimate
  the t quantile on 15 df answers. 20 of 20 revolutions keep their axis alone
  at pitch 1.0 and at 1.5 (19 of 20 at 1.5 before). The x plane of the mouse
  (narrower at the front) is a near-symmetry 2x worse than y; the remote's
  long axis (a 2-fold turn, not a revolution) is 18x worse than its mirrors.
  An axis is compared with every mirror, not only those through it: a
  generated character made mirror-exact by its generator (mirror scale 0.044
  mm, 0.04% of its size) had its plane 0.57 deg off the axis fit against a
  0.14 deg angle tolerance from the mirror's own scale, so nothing compared
  them and an axis 32x worse made the fit a spindle (pikmin, 2026-12-12).
  ASSUMED: lumps are not made symmetric by the generator about only some of
  a form's symmetries; where they are (a mirror-exact generator and a true
  revolution) the axis is dropped: a symmetry missed, never a false one
  imposed. Limit, measured: the mismatch of a mirror is a little smaller
  than 2 sigma^2 near its plane (the two lumps are correlated), so against
  an axis the mirrors read about 0.09 low in ln scale; the test has that
  much margin to spare against forms 2x or more worse, not against 10%.
- A lone axis (no mirror to compete with) used to face only the random-line
  null and the 2% gate, with noise read at pi alone: a twisted elliptic
  section (a 2-fold turn matches at pi, 3 to 6x worse at other angles; no
  mirror through the axis) was accepted at 0.37 mm "noise" for lumps of
  0.4 mm that carried a 2 mm lobe. Now the axis's scale must agree at all
  three rotation angles (`_turns_agree`: pairwise, larger against smaller
  ln scale, block bootstrap spread of the smaller, Bonferroni over the pairs).
  A revolution has one scale at every turn. Not fixed: the mirror planes through such
  a twisted form still beat the random-plane null (every plane is a mirror
  for a slab of z), reported with their true, large noise.
- Axis noise: the mismatch at rotation by pi (the sides are as far apart as
  they can be, arc pi r, so the lumps are independent when pi r exceeds
  the lump correlation length); same factor sqrt(2).

Checked against (bench, loadpath/benchmarks/generated.py, pitch 1.0): plane
and axis error against info["mirrors"] / info["axis"], `noise` against
info["lumps"]; tests/test_symmetry.py and the table in the commit message.
One noise level, against the same bench (mouse, bottle, remote at typical
seeds 0 and 1 and rough, pitch 0.5 and 1.0: the same symmetries as the
mirror-only competition found), a mirror-exact elongated figure that is
no revolution (test_symmetry, the pikmin's case: mirror kept, axis
dropped) and a lumped solid of revolution (axis kept).
The bench's warp (a bend of up to 1 mm) is a mismatch at the size of the
part, not a lump: it appears in the longest band of lump_spectrum and
inflates `noise` of the whole-surface number, which is why the spectrum is
the noise model to use.

symmetrize: the signed distance field of the mesh (point-to-plane against
the dense target, the sign from the normal, the far field by flood fill) is
averaged over the symmetry group's images, and marched. With mirrors
orthogonal to each other the grid is built in their frame with the planes
midway between nodes and the images are array flips, so the result is
symmetric to float rounding. An axis is done on the (rho, z) half plane: the
field averaged over a full turn, a profile contour, revolved in N facets.
The average of independent lump fields has half the variance per mirror.

lump_spectrum: the mismatch at the samples is smoothed by Gaussians of a
ladder of widths; the power in a band is the drop in mean square between
two widths (the Gaussian is a low pass of known shape, so band power is a
difference of the powers it passes); wavelength = 2 pi sigma / sqrt(ln 2)
(half power point).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats
from scipy.spatial import cKDTree

ALPHA = 0.001        # family-wise level of the symmetry test (a convention, Bonferroni over candidates)
MAX_MISMATCH = 0.02  # RMS mismatch / bounding diagonal above which no lump model explains it. ASSUMED: the brief puts
#                      generator lumps at 0.3-1% of the size (bench worst case 0.8% incl. warp); 2% leaves 2.5x.
#                      The null test alone accepted a 3%-off near-symmetry of a compact blob (nulls of compact
#                      forms are all small), which is why the gate is there.
N_SAMPLES = 20000    # points compared per mismatch
N_FIT = 5000         # points used inside the refinement loop
N_NULL = 48          # random planes/lines that make the null
ROT_ANGLES = (np.pi, 2.0, 1.0)   # axis test angles, rad; pi first (noise)


@dataclass
class Symmetry:
    kind: str                 # "mirror" | "axis"
    point: np.ndarray         # a point on the plane / the axis
    normal: np.ndarray        # plane normal / axis direction (unit)
    rms: float                # mm, RMS mismatch mesh vs image (over the matching part)
    noise: float              # mm, per-side lump sigma implied
    coverage: float           # share of surface area with a counterpart
    significance: float       # t statistic against the null of refined random planes (lines)
    p: float = float("nan")   # p-value of that t
    ratio: float = float("nan")   # null median scale / this scale
    scale: float = float("nan")   # robust scale s of the mismatch (the test statistic)

    def image(self, P, angle=np.pi):
        """The image of points P (mirror: reflection; axis: rotation by `angle`)."""
        return _image(self.kind, np.asarray(P, float), self.point, self.normal, angle)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _rodrigues(P, c, a, ang):
    q = P - c
    ca, sa = np.cos(ang), np.sin(ang)
    return c + q * ca + np.cross(a, q) * sa + np.outer(q @ a, a) * (1 - ca)


def _image(kind, P, point, normal, angle=np.pi):
    n = _unit(normal)
    if kind == "mirror":
        return P - 2 * ((P - point) @ n)[:, None] * n
    return _rodrigues(P, np.asarray(point, float), n, angle)


def _perp(n):
    n = _unit(n)
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(n, t))
    return u, np.cross(n, u)


class _Ctx:
    """Samples of the mesh and its dense target."""

    def __init__(self, mesh, n=N_SAMPLES, seed=0):
        import trimesh
        self.mesh = mesh
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.rng = rng
        area = float(mesh.area)
        nt = int(min(max(area / 0.09, 4 * n), 100_000))     # about 0.3-0.5 mm apart, capped
        pts, fi = trimesh.sample.sample_surface(mesh, nt + n, seed=seed)
        # normals interpolated from the vertex normals: a sliver face of the march has a random face normal
        tri = mesh.triangles[fi]
        bary = trimesh.triangles.points_to_barycentric(tri, pts)
        nrm = np.einsum("ij,ijk->ik", bary, mesh.vertex_normals[mesh.faces[fi]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        self.T = pts[:nt]
        self.TN = nrm[:nt]
        self.S = pts[nt:]
        self.SN = nrm[nt:]
        self.tree = cKDTree(self.T)
        # search statistics use every 4th target (queries far from the surface cost 10x; the point-to-plane
        # distance is insensitive to the target spacing), the final measures the full set
        self.tree_c = cKDTree(self.T[::4])
        self.T_c, self.TN_c = self.T[::4], self.TN[::4]
        self.area = area
        lo, hi = mesh.bounds
        self.L = float(np.linalg.norm(hi - lo))
        self.centre = np.asarray(mesh.center_mass if mesh.is_watertight else 0.5 * (lo + hi), float)
        self.fit = rng.choice(len(self.S), min(N_FIT, len(self.S)), replace=False)

    def nearest(self, Q, fine=False):
        """(target points, normals) nearest to each Q."""
        if fine:
            _, idx = self.tree.query(Q, workers=1)
            return self.T[idx], self.TN[idx]
        _, idx = self.tree_c.query(Q, workers=1)
        return self.T_c[idx], self.TN_c[idx]

    def mismatch(self, Q, fine=False):
        tp, tn = self.nearest(Q, fine)
        return ((Q - tp) * tn).sum(1)


def _mad_scale(median):
    return 1.4826 * median + 1e-9


def _scale(d):
    return _mad_scale(float(np.median(np.abs(d))))


def _k_cov(n):
    return float(stats.norm.isf(0.5 / n))


# ----------------------------------------------------------------- mirror

def _refine_mirror(ctx, n, d, iters=6, idx=None):
    S = ctx.S if idx is None else ctx.S[idx]
    n = _unit(n)
    for _ in range(iters):
        Q = S - 2 * (S @ n - d)[:, None] * n
        tp, tn = ctx.nearest(Q)
        s = _scale(((Q - tp) * tn).sum(1))
        u, v = _perp(n)

        def f(x, n=n, d=d, u=u, v=v, tp=tp, tn=tn):
            n1 = _unit(n + x[0] * u + x[1] * v)
            Q1 = S - 2 * (S @ n1 - d - x[2])[:, None] * n1
            return ((Q1 - tp) * tn).sum(1)

        sol = optimize.least_squares(f, np.zeros(3), loss="soft_l1", f_scale=s, x_scale=[0.01, 0.01, 0.1],
                                     max_nfev=15)
        n2 = _unit(n + sol.x[0] * u + sol.x[1] * v)
        d = d + sol.x[2]
        step = np.linalg.norm(sol.x)
        n = n2
        if step < 1e-5:
            break
    return n, d


def _mirror_stat(ctx, n, d, idx=None, fine=False):
    S = ctx.S if idx is None else ctx.S[idx]
    Q = S - 2 * (S @ n - d)[:, None] * n
    return ctx.mismatch(Q, fine)


def _pca_candidates(ctx):
    m = ctx.mesh
    try:
        if m.is_watertight:
            w, V = np.linalg.eigh(np.asarray(m.moment_inertia))
        else:
            raise ValueError
    except Exception:
        w, V = np.linalg.eigh(np.cov((ctx.S - ctx.centre).T))
    return [(V[:, i], float(V[:, i] @ ctx.centre)) for i in range(3)]


def _hough_candidates(ctx, n_pts=900, top=5):
    rng = np.random.default_rng(1)
    i = rng.choice(len(ctx.S), min(n_pts, len(ctx.S)), replace=False)
    P, N = ctx.S[i], ctx.SN[i]
    ia, ja = np.triu_indices(len(i), 1)
    votes = []
    for c in range(0, len(ia), 400_000):
        a, b = ia[c:c + 400_000], ja[c:c + 400_000]
        dn, dp = N[a] - N[b], P[a] - P[b]
        ln, lp = np.linalg.norm(dn, axis=1), np.linalg.norm(dp, axis=1)
        ok = (ln > 0.3) & (lp > 1e-6)
        cosang = np.abs((dn * dp).sum(1)) / np.maximum(ln * lp, 1e-12)
        ok &= cosang > 0.97          # candidate generator only; the statistical test decides
        m = dp[ok] / lp[ok, None]
        m *= np.where(m[:, [2]] < 0, -1.0, 1.0)
        off = (m * 0.5 * (P[a[ok]] + P[b[ok]])).sum(1)
        votes.append(np.column_stack([m, off]))
    if not votes:
        return []
    V = np.vstack(votes)
    if len(V) == 0:
        return []
    ab, ob = 0.05, 0.02 * ctx.L
    th, ph = np.arccos(np.clip(V[:, 2], -1, 1)), np.arctan2(V[:, 1], V[:, 0])
    key = np.column_stack([np.floor(th / ab), np.floor(ph / ab), np.floor(V[:, 3] / ob)]).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    out = []
    for j in np.argsort(-cnt)[:top]:
        sel = V[inv.ravel() == j]
        n = _unit(sel[:, :3].mean(0))
        out.append((n, float(np.median(sel[:, 3]))))
    return out


def _same_plane(ctx, a, b, tol):
    """Two reflections that move the samples apart by less than tol are one plane."""
    S = ctx.S[ctx.fit]
    Qa = S - 2 * (S @ a[0] - a[1])[:, None] * a[0]
    Qb = S - 2 * (S @ b[0] - b[1])[:, None] * b[0]
    return float(np.sqrt(((Qa - Qb) ** 2).sum(1).mean())) < tol


# ------------------------------------------------------------------- axis

def _axis_fit(ctx):
    P = (ctx.S - ctx.centre) / ctx.L
    N = ctx.SN
    M = np.cross(P, N)
    W = np.column_stack([N, M])           # (n, m); axis complex c = (abar, a), w . c = 0
    w, V = np.linalg.eigh(W.T @ W)
    c = V[:, 0]
    abar, a = c[:3], c[3:]
    la = np.linalg.norm(a)
    a = a / la
    abar = abar / la
    abar = abar - (a @ abar) * a
    pt = np.cross(a, abar)               # c_perp: closest point of the axis to the origin
    return ctx.centre + pt * ctx.L, a, float(w[0] / max(w[1], 1e-30))


def _axis_residual(ctx, S, pt, a, tp, tn, angles):
    return np.concatenate([((_rodrigues(S, pt, a, t) - tp[k]) * tn[k]).sum(1) for k, t in enumerate(angles)])


def _refine_axis(ctx, pt, a, angles=ROT_ANGLES, iters=5, idx=None):
    S = ctx.S if idx is None else ctx.S[idx]
    a = _unit(a)
    pt = np.asarray(pt, float)
    for _ in range(iters):
        tps, tns, ss = [], [], []
        for t in angles:
            Q = _rodrigues(S, pt, a, t)
            tp, tn = ctx.nearest(Q)
            tps.append(tp)
            tns.append(tn)
            ss.append(((Q - tp) * tn).sum(1))
        s = _scale(np.concatenate(ss))
        u, v = _perp(a)

        def f(x, pt=pt, a=a, u=u, v=v):
            a1 = _unit(a + x[0] * u + x[1] * v)
            p1 = pt + x[2] * u + x[3] * v
            return _axis_residual(ctx, S, p1, a1, tps, tns, angles)

        sol = optimize.least_squares(f, np.zeros(4), loss="soft_l1", f_scale=s, x_scale=[0.01, 0.01, 0.1, 0.1],
                                     max_nfev=12)
        a = _unit(a + sol.x[0] * u + sol.x[1] * v)
        pt = pt + sol.x[2] * u + sol.x[3] * v
        if np.linalg.norm(sol.x) < 1e-5:
            break
    pt = pt - (pt - ctx.centre) @ a * a        # the point of the axis nearest the centroid
    return pt, a


def _axis_stats(ctx, pt, a, idx=None, fine=False):
    """Scales and mismatch vectors per angle, starting at pi."""
    S = ctx.S if idx is None else ctx.S[idx]
    ds = [ctx.mismatch(_rodrigues(S, pt, a, t), fine) for t in ROT_ANGLES]
    return [_scale(d) for d in ds], ds


# ------------------------------------------------------------------- test

def _summ(ctx, d, s):
    k = _k_cov(len(d))
    inl = np.abs(d) <= k * s
    cov = float(inl.mean())
    rms = float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else float("nan")
    return rms, cov


def _null_mirror(ctx, n, rng):
    out = []
    for _ in range(n):
        v = rng.standard_normal(3)
        v /= np.linalg.norm(v)
        ext = np.ptp(ctx.mesh.vertices @ v)
        d = float(ctx.centre @ v + rng.uniform(-0.25, 0.25) * ext)
        out.append(((v, d), _scale(_mirror_stat(ctx, v, d, ctx.fit[:1500]))))
    return out


def _null_axis(ctx, n, rng):
    out = []
    for _ in range(n):
        v = rng.standard_normal(3)
        v /= np.linalg.norm(v)
        u, w = _perp(v)
        pt = ctx.centre + (rng.uniform(-0.2, 0.2) * u + rng.uniform(-0.2, 0.2) * w) * ctx.L
        out.append(((pt, v), max(_axis_stats(ctx, pt, v, ctx.fit[:1500])[0])))
    return out


def _test(s, null_scales, m):
    x = np.log(np.asarray(null_scales))
    n = len(x)
    t = (x.mean() - np.log(s)) / (x.std(ddof=1) * np.sqrt(1 + 1 / n) + 1e-12)
    p = float(stats.t.sf(t, n - 1))
    return float(t), p, p < ALPHA / m, float(np.exp(np.median(x)) / s)


def find_symmetries(mesh, seed=0, n_null=N_NULL) -> list[Symmetry]:
    """Mirror planes and the axis of revolution of `mesh` (see the module
    docstring for the test), best first; [] when there is none."""
    ctx = _Ctx(mesh, seed=seed)
    rng = np.random.default_rng(seed + 7)
    passed = []        # (Symmetry, its mismatch at ctx.S on the full target): beat the null, under the gate

    # ---- axis
    pt0, a0, gap = _axis_fit(ctx)
    sc0, _ = _axis_stats(ctx, pt0, a0, ctx.fit)
    nullA = _null_axis(ctx, n_null, rng)
    tA, pA, okA, rA = _test(max(sc0), [x for _, x in nullA], 1)
    if okA:
        pt, a = _refine_axis(ctx, pt0, a0, idx=ctx.fit)
        sc, turns = _axis_stats(ctx, pt, a, fine=True)
        rms, cov = _summ(ctx, turns[0], sc[0])
        if rms < MAX_MISMATCH * ctx.L and _turns_agree(ctx, turns):
            passed.append((Symmetry("axis", pt, a, rms, rms / np.sqrt(2), cov, tA, pA, rA, max(sc)), turns))

    # ---- mirrors: (plane n, d, refined scale, mismatch, unrefined scale)
    cands = []
    for n0, d0 in _pca_candidates(ctx) + _hough_candidates(ctx):
        s0 = _scale(_mirror_stat(ctx, n0, d0))
        n1, d1 = _refine_mirror(ctx, n0, d0, idx=ctx.fit)
        dm = _mirror_stat(ctx, n1, d1)
        s = _scale(dm)
        dup = [i for i, c in enumerate(cands) if _same_plane(ctx, (n1, d1), (c[0], c[1]), 0.5 * s)]
        if dup:
            if s0 < cands[dup[0]][4]:
                cands[dup[0]] = (n1, d1, s, dm, s0)
            continue
        cands.append((n1, d1, s, dm, s0))
    if cands:
        nullM = _null_mirror(ctx, n_null, rng)
        xs = [x for _, x in nullM]
        for n1, d1, s, dm, s0 in cands:
            t, p, ok, r = _test(s0, xs, len(cands))
            if not ok:
                continue
            dm = _mirror_stat(ctx, n1, d1, fine=True)
            s = _scale(dm)
            rms, cov = _summ(ctx, dm, s)
            if rms > MAX_MISMATCH * ctx.L:
                continue
            passed.append((Symmetry("mirror", n1 * d1, n1, rms, rms / np.sqrt(2), cov, t, p, r, s), [dm]))

    found = _one_noise_level(ctx, passed)
    ax = next((z for z in found if z.kind == "axis"), None)
    if ax is not None:
        # a revolution has every plane through its axis as a mirror: those are the axis, not reported apart
        found = [z for z in found if z is ax or not (
            abs(z.normal @ ax.normal) < 3 * z.scale / (0.5 * ctx.L)
            and abs(z.normal @ ax.point - z.normal @ z.point) < 3 * z.scale)]
    found.sort(key=lambda z: -z.significance)
    return found


def _blocks(P, n_blocks):
    """Index sets of a spatial partition of the sample points P into n_blocks compact patches (recursive
    bisection at the median of the longest extent; deterministic)."""
    parts = [np.arange(len(P))]
    while len(parts) < n_blocks:
        parts.sort(key=len)
        i = parts.pop()
        q = P[i]
        o = np.argsort(q[:, int(np.argmax(np.ptp(q, axis=0)))], kind="stable")
        h = len(o) // 2
        parts += [i[o[:h]], i[o[h:]]]
    return parts


N_BLOCKS = 16        # patches of the block bootstrap; 8 to 128 gave the same sd (see "One noise level")
N_BOOT = 100         # block resamples


def _boot_scales(points, fields, seed=0):
    """Exact block bootstrap medians without expanding repeated patches.
    Sort the absolute residuals once per field. At position i the prefix
    counts dotted with the block multiplicities give the rank in each
    resample. Search for both central ranks, including for unequal blocks.
    Checked against explicit block concatenation with odd and even sizes."""
    parts = _blocks(points, N_BLOCKS)
    block = np.empty(len(points), dtype=int)
    for j, idx in enumerate(parts):
        block[idx] = j
    draws = np.random.default_rng(seed).integers(0, len(parts), (N_BOOT, len(parts)))
    weights = np.zeros((N_BOOT, len(parts)), dtype=np.int32)
    np.add.at(weights, (np.arange(N_BOOT)[:, None], draws), 1)
    sizes = weights @ np.array(list(map(len, parts)))
    ranks = np.stack([(sizes - 1) // 2, sizes // 2], axis=1)
    boot = np.empty((N_BOOT, len(fields)))
    for j, field in enumerate(fields):
        values = np.abs(field)
        order = np.argsort(values)
        prefix = np.zeros((len(points), len(parts)), dtype=np.int32)
        prefix[np.arange(len(points)), block[order]] = 1
        np.cumsum(prefix, axis=0, out=prefix)
        lo = np.zeros_like(ranks)
        hi = np.full_like(ranks, len(points) - 1)
        while np.any(lo < hi):
            mid = (lo + hi) // 2
            count = np.einsum("ijk,ik->ij", prefix[mid], weights)
            lo, hi = np.where(count <= ranks, mid + 1, lo), np.where(count > ranks, mid, hi)
        median = values[order[lo]].mean(axis=1)
        boot[:, j] = _mad_scale(median)
    return boot


def _ln_stat_sd(ctx, fields, seed=0):
    """(ln of the test scale of a candidate, its standard error) from the candidate's mismatch fields at
    ctx.S (a mirror has one, an axis one per rotation angle; the scale is the largest, as in the accept
    test). The standard error is the spread of ln scale over a block bootstrap: the patches of the surface
    are resampled with replacement, so the spatial correlation of the lump field (a patch is several
    correlation lengths across) is inside the patch and the variance of the scale comes out as it is, not
    as a count of independent samples that has to be guessed from a correlation length."""
    x0 = np.log(max(_scale(f) for f in fields))
    out = np.log(_boot_scales(ctx.S, fields, seed).max(axis=1))
    return float(x0), float(out.std(ddof=1))


def _turns_agree(ctx, fields):
    """True when the mismatch scale of the axis is the same at every rotation angle in `fields` (the
    mismatch at ctx.S after each turn of ROT_ANGLES). A revolution with lumps has one scale whatever the
    angle (the lumps at two azimuths are independent once the chord is longer than their correlation
    length), so the fields' ln scales agree up to the sampling spread; a form that is only a revolution
    in a rough sense (an elliptic or lobed section, twisted: no mirror, a 2-fold turn that matches
    perfectly at pi) has a scale that depends on the angle. Each pair is tested one-sided (the larger ln
    scale against the smaller, t quantile on the block count, Bonferroni over the pairs) with the block
    bootstrap spread of the smaller one (under the null they share it), taking the two as independent
    (conservative). This is the mirror test's footing for a lone axis: the number it has to match is not
    random lines but the axis's own scale at the other turns."""
    x = np.log([_scale(f) for f in fields])
    boot = np.log(_boot_scales(ctx.S, fields))
    sd = boot.std(axis=0, ddof=1)
    n_pairs = len(fields) * (len(fields) - 1) // 2
    for i in range(len(fields)):
        for j in range(len(fields)):
            if x[i] > x[j]:
                se = np.sqrt(2.0) * sd[j]
                if stats.t.sf((x[i] - x[j]) / max(se, 1e-9), N_BLOCKS - 1) < ALPHA / n_pairs:
                    return False
    return True


def _one_noise_level(ctx, passed):
    """The symmetries in `passed` ((Symmetry, mismatch fields at ctx.S)) that
    agree with one lump level. Every accepted symmetry measures the same
    sigma, so ln scale of each is the same number up to the sampling
    spread of the lump field. The worst candidate is tested against the mean
    ln scale of the others (not the minimum: the floor of m candidates is
    biased low by the selection, and a mirror found by a normal vote is
    picked for matching), one-sided, with a t quantile on the block count
    and Bonferroni over the candidates left. The standard error is the
    others' (under the null the tested one has the same spread; its own is
    inflated by the asymmetry that is the evidence against it) and takes
    them as independent (conservative: they share the lump field, their
    errors are positively correlated). Dropped, the test
    repeats on the rest. See "One noise level" in the module docstring."""
    if len(passed) < 2:
        return [z for z, _ in passed]
    live = [(z, *_ln_stat_sd(ctx, f)) for z, f in passed]
    while len(live) > 1:
        w = max(range(len(live)), key=lambda i: live[i][1])
        rest = [c for i, c in enumerate(live) if i != w]
        d = live[w][1] - np.mean([c[1] for c in rest])
        se = np.sqrt(np.mean([c[2] ** 2 for c in rest]) * (1 + 1 / len(rest)))
        p = float(stats.t.sf(d / max(se, 1e-9), N_BLOCKS - 1))
        if p >= ALPHA / len(live):
            break
        live = rest
    return [z for z, _, _ in live]


# ---------------------------------------------------------------- spectrum

def lump_spectrum(mesh, sym: Symmetry, n=30000, seed=0) -> dict:
    """The mismatch between the two sides split by wavelength: returns
    {"wavelength": band centres mm, "edges": band edges mm, "rms": mismatch
    RMS per band, "noise": per-side lump RMS per band (rms / sqrt 2),
    "total": ..., "spacing": the sample spacing}. Bands are octaves from
    four sample spacings up to a quarter of the size; the power below the
    first edge (grid, jitter) and beyond the last (the form's bend, a real
    asymmetry) is in "below" and "above" (RMS, mm)."""
    ctx = _Ctx(mesh, n=n, seed=seed)
    ang = np.pi
    d = ctx.mismatch(sym.image(ctx.S, ang))
    k = _k_cov(len(d))
    P = ctx.S
    spacing = float(np.sqrt(ctx.area / len(P)))
    lam = [4 * spacing]
    while lam[-1] * 2 <= 0.25 * ctx.L:
        lam.append(lam[-1] * 2)
    lam.append(lam[-1] * 2)
    sig = np.array(lam) * np.sqrt(np.log(2)) / (2 * np.pi)
    # Gaussian smoothing (power passed exp(-sigma^2 k^2)) at each sigma: mean square of the smoothed field
    tree = cKDTree(P)
    ok = np.abs(d) <= k * _scale(d)         # points with a counterpart only
    d0 = np.where(ok, d, 0.0)
    w0 = ok.astype(float)
    V = [float((d0[ok] ** 2).mean())]
    for s in sig:
        step = max(s / 3, spacing)
        sub = rng_choice(len(P), min(len(P), int(ctx.area / step ** 2) + 1), seed)
        D = cKDTree(P[sub]).sparse_distance_matrix(tree, 3 * s, output_type="coo_matrix")
        w = np.exp(-0.5 * (D.data / s) ** 2) * w0[D.col]
        num = np.bincount(D.row, w * d0[D.col], len(sub))
        den = np.bincount(D.row, w, len(sub))
        sm = num / np.maximum(den, 1e-12)
        V.append(float((sm[ok[sub]] ** 2).mean()))
    V = np.maximum.accumulate(np.array(V)[::-1])[::-1]
    # a Gaussian smoother of width sigma passes power exp(-s^2 k^2); fine to coarse energy is the drop
    band = np.maximum(-np.diff(V), 0.0)
    centres = np.sqrt(np.array(lam[:-1]) * np.array(lam[1:]))
    assert len(centres) == len(band) - 1
    rms = np.sqrt(band[1:])
    return dict(wavelength=centres, edges=np.array(lam), rms=rms, noise=rms / np.sqrt(2),
                total=float(np.sqrt(V[0])), below=float(np.sqrt(band[0])), above=float(np.sqrt(V[-1])),
                spacing=spacing)


def rng_choice(n, m, seed):
    return np.random.default_rng(seed).choice(n, m, replace=False)


# --------------------------------------------------------------- symmetrize

def _flood_sign(F, band):
    """NaN nodes (no surface within the band) get +band if connected to the grid's edge, else -band."""
    from scipy import ndimage
    far = np.isnan(F)
    lab, _ = ndimage.label(far)
    faces = [lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]]
    edge = np.unique(np.concatenate([f.ravel() for f in faces]))
    out = np.isin(lab, edge[edge > 0])
    F = F.copy()
    F[far & out] = band
    F[far & ~out] = -band
    return np.clip(F, -band, band)


def symmetrize(mesh, syms, pitch=None):
    """The closed mesh averaged with its images under `syms`: the signed
    distance field averaged over the group, marched. Exactly symmetric when
    the mirrors are mutually orthogonal (a grid in their frame, images are
    array flips) or an axis (revolved profile); watertight. Mirrors that
    are not orthogonal are averaged one after the other by interpolation
    (close to, not exactly, symmetric)."""
    import trimesh
    from scipy import ndimage
    from skimage.measure import marching_cubes

    syms = list(syms)
    ctx = _Ctx(mesh)
    edge = float(mesh.edges_unique_length.mean())
    ax = next((s for s in syms if s.kind == "axis"), None)
    mir = [s for s in syms if s.kind == "mirror"]
    noise = max([s.noise for s in syms] + [edge])
    band = max(6 * noise, 4 * edge)          # the field is wanted where the averaged zero level can lie: lumps
    if ax is not None:
        return _symmetrize_axis(ctx, ax, [m for m in mir if abs(m.normal @ ax.normal) > 0.99], pitch or edge, band)
    ns = [_unit(m.normal) for m in mir]
    ortho = all(abs(ns[i] @ ns[j]) < 0.05 for i in range(len(ns)) for j in range(i))
    # frame whose first axes are the mirror normals (Gram-Schmidt), completed to a basis
    E = []
    for v in ns:
        v = v.copy()
        for e in E:
            v = v - (v @ e) * e
        if np.linalg.norm(v) > 0.1:
            E.append(_unit(v))
    for k in np.eye(3):
        if len(E) == 3:
            break
        v = k.copy()
        for e in E:
            v = v - (v @ e) * e
        if np.linalg.norm(v) > 0.1:
            E.append(_unit(v))
    R = np.array(E)
    o = np.asarray(ctx.centre, float)
    if mir:       # a point on every mirror plane: the one nearest the centroid
        A = np.array(ns)
        b = np.array([m.normal @ m.point for m in mir])
        o = o + np.linalg.pinv(A) @ (b - A @ o)
    V = (mesh.vertices - o) @ R.T
    p = pitch or max(edge, (np.prod(np.ptp(V, axis=0) + 2 * band) / 6e6) ** (1 / 3))
    half = np.ceil((np.abs(V).max(0) + band + 2 * p) / p) + 0.5
    shape = (2 * half).astype(int)             # nodes at (k + 1/2) p about the origin: planes midway between nodes
    org = -(half - 0.5) * p
    axes = [org[i] + np.arange(shape[i]) * p for i in range(3)]
    Gf = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    Gw = o + Gf @ R
    d, idx = ctx.tree.query(Gw, distance_upper_bound=band, workers=1)
    near = np.isfinite(d)
    F = np.full(len(Gw), np.nan)
    j = idx[near]
    F[near] = ((Gw[near] - ctx.T[j]) * ctx.TN[j]).sum(1)
    F = _flood_sign(F.reshape(shape), band)
    if ortho:
        Gs = [F]
        for i in range(len(ns)):
            Gs = Gs + [np.flip(g, axis=i) for g in Gs]
        Fs = sum(Gs) / len(Gs)
    else:
        Fs = F
        for m in mir:
            Im = ((Gw - m.point) - 2 * ((Gw - m.point) @ _unit(m.normal))[:, None] * _unit(m.normal) + m.point - o) @ R.T
            co = ((Im - org) / p).T.reshape(3, *shape)
            Fs = 0.5 * (Fs + ndimage.map_coordinates(Fs, co, order=1, mode="nearest"))
    Fp = np.pad(Fs, 1, constant_values=band)
    Vm, Tm, _, _ = marching_cubes(Fp, 0.0, spacing=(p,) * 3)
    out = trimesh.Trimesh((Vm + org - p) @ R + o, Tm, process=False)
    out.merge_vertices()
    if out.volume < 0:
        out.invert()
    return out


def _symmetrize_axis(ctx, ax, zmirrors, pitch, band):
    """Revolve the turn-averaged profile: F(rho, z) = mean over the full turn."""
    import trimesh
    from skimage.measure import find_contours
    a = ax.normal
    u, v = _perp(a)
    c = ax.point
    Vq = ctx.mesh.vertices - c
    z = Vq @ a
    rho = np.linalg.norm(Vq - np.outer(z, a), axis=1)
    p = pitch
    zlo, zhi = z.min() - band - p, z.max() + band + p
    rmax = rho.max() + band + p
    nz = int(np.ceil((zhi - zlo) / p)) + 1
    nr = int(np.ceil(rmax / p)) + 1
    zz = zlo + np.arange(nz) * p
    rr = np.arange(nr) * p
    # turn average at each profile node: K angles with arc <= p/2 at the largest radius, at least 8
    K = int(max(16, np.ceil(2 * np.pi * rho.max() / (2 * p))))      # arcs of 2 pitches: lumps are far longer
    th = 2 * np.pi * (np.arange(K) + 0.5) / K
    Z, R_ = np.meshgrid(zz, rr, indexing="ij")
    acc = np.zeros_like(Z)
    cnt = np.zeros_like(Z)
    for t in th:
        W = c + Z[..., None] * a + R_[..., None] * (np.cos(t) * u + np.sin(t) * v)
        Wf = W.reshape(-1, 3)
        d, idx = ctx.tree.query(Wf, distance_upper_bound=band, workers=1)
        near = np.isfinite(d)
        f = np.zeros(len(Wf))
        j = idx[near]
        f[near] = ((Wf[near] - ctx.T[j]) * ctx.TN[j]).sum(1)
        acc += f.reshape(Z.shape)
        cnt += near.reshape(Z.shape)
    from scipy import ndimage
    nanmask = cnt == 0
    # a node near the surface at some angles only: the others count as +-band with the sign of the rest
    Fm = np.where(nanmask, 0.0, (acc + (K - cnt) * band * np.sign(acc)) / K)
    lab, _ = ndimage.label(nanmask)
    edge_l = np.unique(np.concatenate([lab[0], lab[-1], lab[:, -1]]))
    outside = np.isin(lab, edge_l[edge_l > 0])
    Fm[nanmask & outside] = band
    Fm[nanmask & ~outside] = -band
    if zmirrors:
        # mirror perpendicular to the axis: average with the flipped profile about the plane
        m = zmirrors[0]
        z0 = (m.point - c) @ a
        zz_img = 2 * z0 - zz
        Fm = 0.5 * (Fm + ndimage.map_coordinates(Fm, [(zz_img - zlo) / p, np.tile(np.arange(nr), (nz, 1)).T.T], order=1,
                                                 mode="nearest"))
    Fm = np.clip(Fm, -band, band)
    Fp = np.pad(Fm, ((1, 1), (0, 1)), constant_values=band)      # ring of outside above, below and beyond rho max
    cont = find_contours(Fp, 0.0)
    cont = [q for q in cont if len(q) > 3]
    # profile points (z, rho)
    prof = max(cont, key=len)
    zp = zlo + (prof[:, 0] - 1) * p
    rp = prof[:, 1] * p
    closed = np.allclose(prof[0], prof[-1])
    if not closed:
        rp[0] = 0.0
        rp[-1] = 0.0
    N = int(max(16, np.ceil(np.pi / np.arccos(max(1 - 0.25 * p / max(rp.max(), 1e-9), 0.0)))))
    N = min(N, 720)
    ang = 2 * np.pi * np.arange(N) / N
    rp = rp * np.sqrt(2 * np.pi / (N * np.sin(2 * np.pi / N)))      # N-gon of the area of the circle
    nprof = len(zp)
    Vv = (c + zp[None, :, None] * a + rp[None, :, None] * (np.cos(ang)[:, None, None] * u + np.sin(ang)[:, None, None] * v)).reshape(-1, 3)
    I = np.arange(N * nprof).reshape(N, nprof)
    faces = []
    for k in range(nprof if closed else nprof - 1):
        k1 = (k + 1) % nprof
        a0, a1 = I[:, k], I[np.roll(np.arange(N), -1), k]
        b0, b1 = I[:, k1], I[np.roll(np.arange(N), -1), k1]
        faces.append(np.column_stack([a0, a1, b1]))
        faces.append(np.column_stack([a0, b1, b0]))
    m = trimesh.Trimesh(Vv, np.vstack(faces), process=False)
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    if m.volume < 0:
        m.invert()
    return m
