"""
The fit that trades distance against highlight smoothness by a principle.

`subd.fit_cage` lays a Catmull-Clark cage's limit surface on the mesh by
least squares with a small hand-set membrane: on a generated mesh (Tripo,
Meshy) it fits the lumps, because the lumps are the data. `fair_fit` fits
the same cage with

1. a fairness energy that is what a highlight shows: the variation of
   curvature (Moreton & Sequin 1992's minimum-variation surface), not the
   curvature itself: the integral of |grad A|^2 dA, A the second
   fundamental form and grad its covariant derivative (zero on a plane, a
   sphere, a cylinder; `energy="variation"`, the default), or of
   |grad H|^2 (`"mcv"`). It is evaluated on the limit surface itself: a
   fine face away from a star point is one bicubic B-spline span, whose
   derivatives up to the third are exact and linear in the control
   points (`_Exact`), and the energy is their rational function at the
   mid-point of every span. Each round solves a Gauss-Newton model of it
   about the surface as it is (the exact first variation, by complex
   step) and keeps the step as far as the round's objective falls.
   Residuals and noise transfer follow the accepted step with the
   round's pairs and step length held fixed (checked on an ellipsoid).
   Checked: the tensor against derivatives written out by hand (sphere
   and cylinder zero to rounding, a cubic graph's (a, b, c, d), the same
   through skewed parameters), the model's slope against a finite
   difference of the energy (1e-5), rigid motions free
   (tests/test_fairfit.py). The packed calculation was checked against
   the full curvature frame on skew charts and Carrera C3 grids.
   The packed tangent frame and second form were compared with NumPy
   on skew and rational grids and six reopened Carrera windows.
   Batched projections of point-major derivatives were checked against
   individual dot products and peak sweeps on the same six windows.
   Reusing the curvature rows for fixed-slope derivatives was checked
   against complex steps and the original systems on six Carrera scans.
   The separate graph tensor and lighting calculations were checked
   against the full variation residual and Carrera fairing trials.
   `"plate"` is thin-plate bending on the fine
   limit mesh (cotangent operators) and `"bending"` is
   `subd.cage_bending`'s Laplacian squared on the cage, both kept for
   the comparison (below). No energy point lies on a face that touches a
   crease or a star point: the faces either side are faired up to it.
   The energy this replaced (2026-12-12) was the Dirichlet integral of
   Y = A^-1 L X on the fine mesh with the metric lagged: Y = 2 H n turns
   with the normal, so it charged a sphere 2 sqrt(2) / R^2 and a sparse
   cage's surface got LESS fair as its weight rose (mouse, 48 quads, at
   weight 1e2: 1.7 mm to truth for 0.12). With this one, same case:
   curvature variation 0.086 at the start, 0.041 / 0.019 / 0.008 at
   weights 1e1 / 1e2 / 1e3, truth 0.18 / 0.37 / 0.83 mm.
   What it does NOT do is pass the Class-A ripple count (classa
   "wiggle"): the count is the same 3 faces at every weight on the
   mouse, and 3 on the mouse's clean truth mesh with no lumps at all:
   the top's section, single-peaked in the truth (0.027 -> 0.037 ->
   0.027 1/mm), comes out of four cubic spans M-shaped (0.029, 0.046,
   0.041, 0.043, 0.014). That is the spline's own ripple
   (`sparsecage.span_ripple`), a matter of spans and of where faces end
   (the bottle's side face runs base fillet to neck: six extrema that
   are the profile's own), not of fairing. On the sparse cages the risk
   rule still takes the weight to nothing (bottle, remote: 1e-12; there
   weight 1 is 2.4 times fairer at the same 0.140 mm on the bottle, and
   0.164 for 0.159 mm on the remote).

2. a weight chosen by the noise, not by hand. The lumps are a correlated
   field (wavelength 5-20% of the size), and that changes the textbook
   rules: a smoother passes the part of the lumps below its cutoff, so
   the residual a correct fit leaves is not sigma but sigma sqrt(phi),
   phi(lambda) the share of the lump power the fit does not follow
   (Morozov's rule at residual = sigma oversmooths until the form's bias
   makes up the difference; generalized cross-validation, which assumes
   white noise, undersmooths: Altman 1990, Opsomer, Wang & Yang 2001).
   phi is measured, not assumed: synthetic lump fields with the noise's
   covariance (a band-limited 3-D field read on the surface, which is how
   a field decoder's error reaches the mesh) are sent through the same
   linear solve as the data (Hutchinson probes: one more right-hand side
   on a factor already made). With sigma given the weight minimises the
   unbiased estimate of the distance to the truth (Mallows' C_L for
   correlated noise):

       risk(lambda) = rho^2 - sigma^2 phi + sigma^2 psi

   rho the residual RMS, psi the share of the lump power the fit passes
   (`rule="risk"`). `rule="discrepancy"` is Morozov's with the correlated
   residual: the smoothest fit whose residual is no larger than
   sigma sqrt(phi) by more than the sampling scatter of that statistic,
   sqrt(2 / N_eff), N_eff = area / correlation area (the effective sample
   count: a few hundred lumps, not 10^5 samples); `rule="morozov"` is the
   plain rho = sigma.
   With a symmetry the weight is set by the one measurement that needs
   no model of the lumps (`rule="cv"`, the default then; "risk" without
   a symmetry): mirror cross-validation. The symmetry cuts the mesh in
   two halves (`_sides`: the sides of one mirror plane, the one the
   mesh crosses least, or of a plane through the axis), two independent
   noisy copies of one form. Each half's data, completed by its own
   images, is fitted (the same rows and weights as the whole data's, so
   the round's factor serves: two more right-hand sides a weight) and
   scored against every pair of the other half. For a linear fit S:

       E |y_B - S y_A|^2 = |(I - S) f|^2 + V_half + sigma^2,

   the squared distance to the truth plus the held-out lumps, with no
   sigma, wavelength or threshold assumed. The half fit carries twice
   the variance of the fit to both halves, V_half = 2 V, which would
   set the weight too high for the whole data; but the two half fits
   differ by noise alone, E |S y_A - S y_B|^2 = 2 V_half = 4 V, so

       cv = |y_B - S y_A|^2 - |S y_A - S y_B|^2 / 4

   estimates bias^2 + V + sigma^2 of the fit that is kept (the
   correction is measured, not bounded; it holds as far as the round is
   linear). The weight taken is the least one whose score the held-out
   half cannot tell from the least score (their difference pair by
   pair, within one standard error of it, read between the cage's faces
   taken with their images: a face is wider than a lump): the cage was
   chosen by the same score (`sparsecage`). One exception: when that
   picks the nearly unregularised end of the search and increases
   curvature variation, try the other fits in the same one-error band.
   If the local search has no stronger fit, revisit the initial grid
   up to the first score outside that band. On the typical mouse (seed
   0, pitch 1, mirror images, 5 x 4 x 3 box), this cut variation energy
   from 29.70 to 15.79 1/mm^2 at 0.227 vs 0.215 mm RMS to truth.
   The actual energy on the limit surface decides, with a full step
   that decreases the round's objective and leaves no folds. Checked
   against the truth, mouse typical pitch 1.0, seed 0, one cage, weights
   1e-8 1e-4 1e-2 1e-1 1 1e1 1e2 1e3: cv above its least by 0.000 0.000
   0.000 0.002 0.013 0.123 0.82 4.2 mm^2, truth^2 above its least by
   0.000 0.000 0.001 0.004 0.022 0.176 1.05 5.0: the same order; differences under about 0.005 mm^2 are inside
   the standard error (a realisation's cross term of bias and lumps)
   and not resolved, by this or any estimate from one mesh.
   With sigma None both sigma and the wavelength are read from the data:
   see `_estimate_noise`.

3. the structure, held hard: exact symmetry by reduced unknowns for the
   planes the cage declares (`cage.mirrors`, `cage.mirror`: see
   `_cage_planes`), the mesh fitted together with its images under every
   symmetry given whether the cage declares it or not; creases
   (`cage.sharp`), a crease point on a given line held there as a
   constraint; families (targets on the ideal surface). The crease
   projection is checked against nearby lines with unequal sample spacing.

MEASURED (2026-12-12; loadpath/benchmarks/generated.py, seed 0, pitch 0.5:
170-370k faces; cage `subd.quad_cage(mesh, 600)`, which declares no
symmetry and follows no line; level 2; two runs side by side on a 4-core
machine shared with other jobs, 2 numba threads each). to_truth RMS mm
(pitch 0.5, n 20000) / `surfacequality.fairness` wobbleRMS 1/mm / seconds;
fair_fit's seconds are with the mesh's closest-point grid already built,
as it is in the pipeline (3-4 s more on a mesh nobody has queried):

    form   level    input        subd.fit_cage     fair_fit, symmetry given           fair_fit(cage, mesh)
                                                   sigma given        sigma None      alone
    mouse  typical  0.376/0.124  0.342/0.049/5.3   0.202/0.023/ 6.6   0.203/0.027/ 9.3  0.267/0.021/14.5
    bottle typical  0.400/0.118  0.332/0.023/6.4   0.115/0.017/16.5   0.114/0.016/14.5  0.270/0.014/13.9
    remote typical  0.388/0.121  0.359/0.055/3.0   0.205/0.044/ 5.2   0.206/0.043/ 6.7  0.352/0.034/11.5
    mouse  rough    0.872/0.296  0.758/0.088/6.0   0.367/0.016/ 9.3   0.457/0.034/ 8.6  0.653/0.049/14.2
    bottle rough    0.827/0.270  0.614/0.030/8.1   0.181/0.014/16.3   0.195/0.016/18.2  0.518/0.018/13.0
    remote rough    0.871/0.280  0.737/0.077/5.5   0.368/0.032/ 8.4   0.360/0.043/ 6.7  0.660/0.053/10.0

What the table says: the distance to the truth comes from the redundancy
(2, 4, 12 images: 0.6, 0.55, 0.3 of the least-squares fit's), the
fairness from the energy; alone, on one copy of the lumps, the fit is two
to three times fairer than least squares but only 0-25% closer, because
lumps as long as the form's own features cannot be told from it (the
remote alone: no closer at all). The lumps read from the images' mismatch
are 0.34-0.36 mm for 0.4 in the field (on the surface the mesh without
warp is 0.35 off) and 0.61 for 0.9 at rough: an under-reading there that
costs the rough mouse a quarter (0.457 for 0.367). The bottle's twelve
images take 13 s alone on the machine and 14-18 s shared: the
closest-point queries, one set per image per round. At 600 faces asked
`quad_cage` returned a cage with faces of no area on the rough mouse
(700 asked above): that cage is fitted with the cage's bending energy and
the report's note says so. The floor of to_truth is the warp, which no
fit removes (0.09 mm at typical on the mouse).
tests/test_fairfit.py holds the claims that are asserted (pitch 1, box
cages): closer than the mesh and than `subd.fit_cage`, the skin a cage
edge off the base 0.30 -> 0.21 mm, curvature variation a tenth, the
residual within 0.7-1.4 of what lumps of that size leave of themselves,
sigma and wavelength read to 25% / 40% from the mirror, exact symmetry
to 1e-9, a crease on its line to 0.06 mm RMS where the mesh's own edge
leaves it 0.79 off, a plane region flat.

Assumed: the lumps' covariance is Gaussian in distance (a band-limited
field with its knee at `wavelength`); the closest-point pairs are lagged
one round; the mid-point of each fine span is quadrature enough for the
energy (two-point Gauss moves a fitted mouse's energy by 1.3%); the
rounds stop at ROUNDS, the surface still moving about 0.1 mm a round at
the last.
"""
from __future__ import annotations

from functools import lru_cache
import os
import time

import numpy as np

from . import subd

__all__ = ["fair_fit", "fairness_matrix", "curvature_variation", "limit_mesh"]

_NONLINEAR = ("variation", "mcv", "highlight")
ENERGIES = _NONLINEAR + ("plate", "bending")
RULES = ("cv", "risk", "discrepancy", "morozov")
PROBES = 3          # Hutchinson probes per weight: each sees area / correlation-area independent lumps
LINE = 1e4          # a crease point on a given line is a constraint, not data with lumps: held by a penalty, this
                    # many times its area weight (1e2 gives the same fit to 0.001 mm on the remote: not a tuning)
READINGS = 3        # rounds in which the images' mismatch is read: later readings scatter about the third
                    # (mouse, typical: sigma 0.364, 0.356, 0.344, 0.353, 0.352, 0.350), each a tenth of a round
ROUNDS = 6          # closest-point / metric rounds at most (stops when the weight and the surface settle)
INITIAL_GRID = np.arange(-5.0, 5.01, 1.0)
CV_LIGHT = INITIAL_GRID[0]     # also probed on every later CV round


def _threads():
    """Cores this process may use (LOADPATH_THREADS caps it, as for PARDISO)."""
    env = os.environ.get("LOADPATH_THREADS")
    try:
        return max(1, int(env)) if env else len(os.sched_getaffinity(0))
    except (ValueError, AttributeError):
        return os.cpu_count() or 1


def _pardiso():
    from .nonlinear import _have_pardiso

    return _have_pardiso()


def _sp():
    import scipy.sparse as sp
    return sp


def limit_mesh(H, C=None):
    """The fine limit points as a triangle mesh (each fine quad split)."""
    import trimesh

    Q = H.fine.Q
    P = H.M @ (H.cage.V if C is None else C)
    return trimesh.Trimesh(P, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), process=False)


# ------------------------------------------------------------------ energy

def _fine_operators(H, P, qw=None, density=None):
    """The cotangent stiffness matrix of the fine limit mesh (each quad as
    both of its triangle pairs at half weight, so no diagonal is favoured),
    the same from the triangles that touch no crease (the energy's own:
    a sum of element matrices, so positive semidefinite whatever the
    angles), and the lumped vertex areas."""
    sp = _sp()
    F = H.fine
    Q = F.Q
    nf = len(P)
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]], Q[:, [0, 1, 3]], Q[:, [1, 2, 3]]])
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]

    def cot(u, v):
        s = np.linalg.norm(np.cross(u, v), axis=1)
        return np.einsum("ij,ij->i", u, v) / np.maximum(s, 1e-12 * (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
                                                               + 1e-300))
    w = 0.25 * np.stack([cot(b - a, c - a), cot(c - b, a - b), cot(a - c, b - c)], 1)   # half cot, half cover
    w = np.clip(w, -1e3, 1e3)       # a sliver's cotangent is not information
    area = 0.25 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    A = np.bincount(T.ravel(), weights=np.repeat(area / 3.0, 3), minlength=nf)
    smooth = (F.sharpness < 2) if F.crease.any() else np.ones(nf, bool)
    keep = smooth[T].all(1)

    def stiff(sel, tw=None):
        i = np.concatenate([T[sel, 1], T[sel, 2], T[sel, 0]])
        j = np.concatenate([T[sel, 2], T[sel, 0], T[sel, 1]])
        ws = w[sel] if tw is None else w[sel] * tw[sel, None]
        ww = np.concatenate([ws[:, 0], ws[:, 1], ws[:, 2]])
        return sp.csr_matrix((np.r_[ww, ww, -ww, -ww], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(nf, nf))
    if density is not None:
        # |grad Y|^2 on each fine quad (its four half-weight triangles' energy over its area)
        Y = density
        e = sum(w[:, k] * ((Y[T[:, (k + 1) % 3]] - Y[T[:, (k + 2) % 3]]) ** 2).sum(-1) for k in range(3))
        m = len(Q)
        return (np.maximum(e, 0) * keep).reshape(4, m).sum(0) / np.maximum(area.reshape(4, m).sum(0), 1e-300), \
            keep.reshape(4, m).all(0)
    return stiff(slice(None)), stiff(keep, None if qw is None else np.tile(qw, 4)), A, smooth


def fairness_matrix(H, C, energy="variation", qw=None, X=None):
    """The fairness energy about C as (R, coupled, f): the energy of
    control points c is c^T R c - 2 f^T c + const. `coupled` False: R is
    (n, n), one copy per coordinate, and f is None; True: R is (3n, 3n) on
    [x; y; z]. The nonlinear terms use a Gauss-Newton model of the
    nonlinear energy about C (|r0 + J (c - C)|^2, exact first variation);
    "plate" and "bending" are fixed quadratics. `qw`: a weight per Gauss
    point (variation, mcv, highlight); `X`: the `_Exact` of H when already made."""
    sp = _sp()
    cage = H.cage
    if energy == "bending":
        LL = subd.cage_bending(cage, subd.cage_laplacian(cage))
        return (LL.T @ LL).tocsr(), False, None
    if energy == "plate":
        P = H.M @ C
        Lc, Ls, A, smooth = _fine_operators(H, P)
        T = (sp.diags(1.0 / np.maximum(A, 1e-300)) @ Lc @ H.M).tocsr()       # curvature vector of each fine point
        return (T.T @ sp.diags(A * smooth) @ T).tocsr(), False, None
    if energy in _NONLINEAR:
        X = X or _Exact(H)
        r0, J = X.linearise(C, energy, qw)
        return (J.T @ J).tocsr(), True, J.T @ (J @ _v(C) - r0)
    raise ValueError(f"energy must be one of {ENERGIES}")


def curvature_variation(H, C=None, X=None):
    """What the energy measures, on a fitted surface, exactly (the limit
    surface's own derivatives at the Gauss points of its bicubic spans):
    {"variation": the RMS over the area of |grad A| (A the second
    fundamental form: zero on a plane, a sphere, a cylinder), 1/mm^2;
    "meanCurvatureVariation": the same of |grad H|; "bending": RMS mean
    curvature, 1/mm; "energy": the integral
    of |grad A|^2 dA, 1/mm^2 (what `energy="variation"` minimises)}. A
    highlight line's wiggle goes with all three."""
    C = H.cage.V if C is None else C
    X = X or _Exact(H)
    va, vh, w, area, h = X.measures(C)
    return {"variation": float(np.sqrt((w * va).sum() / area)),
            "bending": float(np.sqrt((w * h ** 2).sum() / area)),
            "meanCurvatureVariation": float(np.sqrt((w * vh).sum() / area)),
            "energy": float((w * va).sum())}

# ------------------------------------------------------------------ exact curvature variation

_GAUSS = {1: np.array([0.5]), 2: 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3.0)}       # Gauss rules on [0, 1]
ORDER = 1      # midpoint of each fine span (sixteen a cage face at level 2); two-point Gauss moves the energy of a fitted mouse by 1.3%
_DERIVS = ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))


def _grid_jets(surface, U, V, poles):
    """Pack first through third surface derivatives in the layout used by _Exact.tensor."""
    # Write the nine derivatives directly in tensor() order. Each
    # coordinate stays contiguous across the grid. The quotient rule
    # needs a weight plane per derivative until the last subtraction.
    channels = poles.shape[-1]
    count = channels + int(surface.weights is not None)
    planes = np.empty((len(_DERIVS), count, len(U[0]), len(V[0])),
                      dtype=np.result_type(poles, float))
    surface._partials(U, V, values=poles, order=3, include_lower=True,
                      planes_out=dict(zip(_DERIVS, planes)))
    return planes[:, :channels].reshape(len(_DERIVS), channels, -1).transpose(2, 0, 1)


def _cubic(t, d):
    """The four uniform cubic B-spline basis functions on one span, d-th derivative at t in [0, 1]."""
    t = np.asarray(t, float)
    if d == 0:
        return np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], -1) / 6.0
    if d == 1:
        return np.stack([-(1 - t) ** 2, 3 * t ** 2 - 4 * t, -3 * t ** 2 + 2 * t + 1, t ** 2], -1) / 2.0
    if d == 2:
        return np.stack([1 - t, 3 * t - 2, -3 * t + 1, t], -1)
    return np.stack([-np.ones_like(t), 3 * np.ones_like(t), -3 * np.ones_like(t), np.ones_like(t)], -1)


def _stencils(c):
    """For a closed quad mesh `c` (a `subd.Cage`): the faces on which the
    limit surface is one bicubic B-spline span, and their 4 x 4 control
    points (k, 16), index 4 i + j at (u, v) = (i - 1, j - 1) with the
    face's corners 0..3 at (0, 0), (1, 0), (1, 1), (0, 1). A face qualifies
    when its four corners have valence four and touch no crease. The
    outer ring may include crease vertices: the updated positions of
    those vertices lie two fine edges away after subdivision, outside
    every child span's stencil. Checked against dyadic limit points on
    curved panels with all four borders sharp (test_fairfit)."""
    Q = c.Q
    m, n = len(Q), c.n
    a, b = Q.ravel(), np.roll(Q, -1, axis=1).ravel()
    order = np.argsort(a * n + b)
    keys = (a * n + b)[order]
    twin = order[np.searchsorted(keys, b * n + a)]            # half-edge (f, k) = 4 f + k -> its twin
    tf, tk = twin // 4, twin % 4
    reg = (c.valence[Q] == 4).all(1)
    if c.crease.any():
        reg &= (c.sharpness[Q] == 0).all(1)
    f = np.flatnonzero(reg)
    S = np.full((len(f), 4, 4), -1, np.int64)
    pos = {0: (1, 1), 1: (2, 1), 2: (2, 2), 3: (1, 2)}
    for k in range(4):
        S[:, pos[k][0], pos[k][1]] = Q[f, k]
    # across edge k (from corner k to k + 1): the neighbour's far edge, then the diagonal face at corner k
    out = {0: ((1, 0), (2, 0), (0, 0)), 1: ((3, 1), (3, 2), (3, 0)), 2: ((2, 3), (1, 3), (3, 3)), 3: ((0, 2), (0, 1), (0, 3))}
    for k in range(4):
        g, j = tf[4 * f + k], tk[4 * f + k]
        beyond_k, beyond_k1 = Q[g, (j + 2) % 4], Q[g, (j + 3) % 4]
        S[:, out[k][0][0], out[k][0][1]] = beyond_k
        S[:, out[k][1][0], out[k][1][1]] = beyond_k1
        d, i = tf[4 * g + (j + 1) % 4], tk[4 * g + (j + 1) % 4]
        S[:, out[k][2][0], out[k][2][1]] = Q[d, (i + 3) % 4]
    return f, S.reshape(len(f), 16)


def _curvature_components(E, F, da, b, u, v, third):
    """Project the covariant derivative on one site or arrays of sites."""
    # The derivative of the second form is symmetric in all three slots
    # (Codazzi). Each pair of indices contributes one connection term.
    b0, b1, b2 = b
    u0, u1, u2 = u
    v0, v1, v2 = v
    c0 = third[0] - 3*(u0*b0 + v0*b1)
    c1 = third[1] - (u0*b1 + v0*b2) - 2*(u1*b0 + v1*b1)
    c2 = third[2] - (u2*b0 + v2*b1) - 2*(u1*b1 + v1*b2)
    c3 = third[3] - 3*(u2*b1 + v2*b2)

    # e = a Su, f = h Su + k Sv. Contract with f successively,
    # avoiding the zero terms and repeated mixed partials.
    a = 1 / np.sqrt(E)
    k = 1 / (da * a)
    h = -(F / E) * k
    d0, d1, d2 = h*c0 + k*c1, h*c1 + k*c2, h*c2 + k*c3
    g0, g1 = h*d0 + k*d1, h*d1 + k*d2
    return (a*a*a*c0, a*a*d0, a*g0, h*g0 + k*g1), (a, h, k)


def _second_form(b, a, h, k):
    """Change the second form to the same orthonormal frame as grad A."""
    b0, b1, b2 = b
    l, m = h*b0 + k*b1, h*b1 + k*b2
    return a*a*b0, a*l, h*l + k*m


@lru_cache(maxsize=1)
def _packed_tensor_kernel():
    """Fuse the frame and projections on coordinate-major C3 grids."""
    try:
        from numba import config, njit
        from numba.extending import register_jitable
    except Exception:  # As in raster, a broken JIT installation leaves NumPy available.
        return None
    if config.DISABLE_JIT:
        return None
    register_jitable(_curvature_components)
    register_jitable(_second_form)

    @njit(cache=True, error_model="numpy")
    def packed(D, E, F, N, da, normals=None, tangents=None, forms=None):
        def dot(x, y):
            return x[0]*y[0] + x[1]*y[1] + x[2]*y[2]

        def dual(x, y, area):
            return ((x[1]*y[2] - x[2]*y[1])/area,
                    (x[2]*y[0] - x[0]*y[2])/area,
                    (x[0]*y[1] - x[1]*y[0])/area)

        t = np.empty((len(D), 4))
        for i in range(len(D)):
            d, area = D[i], da[i]
            n = N[i, 0]/area, N[i, 1]/area, N[i, 2]/area
            su, sv = dual(d[1], n, area), dual(n, d[0], area)
            b = dot(n, d[2]), dot(n, d[3]), dot(n, d[4])
            u = dot(su, d[2]), dot(su, d[3]), dot(su, d[4])
            v = dot(sv, d[2]), dot(sv, d[3]), dot(sv, d[4])
            third = dot(n, d[5]), dot(n, d[6]), dot(n, d[7]), dot(n, d[8])
            row, (a, h, k) = _curvature_components(E[i], F[i], area, b, u, v, third)
            t[i, 0], t[i, 1], t[i, 2], t[i, 3] = row
            if normals is not None:
                for j in range(3):
                    normals[i, j] = n[j]
                    tangents[i, j] = d[0, j]*a
                forms[i, 0], forms[i, 1], forms[i, 2] = _second_form(b, a, h, k)
        return t

    return packed


class _Exact:
    """The limit surface's derivatives up to the third, exactly, at the
    Gauss points of every fine face that is one bicubic span (all but the
    faces touching a star point or crease), as sparse
    matrices of the cage's control points; and from them the covariant
    derivative of the second fundamental form in an orthonormal frame,
    the residual whose square is the curvature-variation energy."""

    def __init__(self, H, order=ORDER, highlights=None):
        self.highlights = highlights
        sp = _sp()
        self.faces, S = _stencils(H.fine)
        if not len(S) and H.level < 2:
            # Two subdivisions give every original quad a 4 x 4 grid
            # with interior spans, even if all its edges are sharp.
            # Refine the energy alone and retain the caller's face IDs.
            children = 4 ** (2 - H.level)
            H = subd.Hierarchy(H.cage, 2)
            faces, S = _stencils(H.fine)
            self.faces = faces // children
        k = len(S)
        nodes = _GAUSS[order]
        uu, vv = np.meshgrid(nodes, nodes, indexing="ij")
        uu, vv = uu.ravel(), vv.ravel()
        g = len(uu)
        self.n_pts, self.n = k * g, H.Pm.shape[1]
        self.face_of = np.repeat(self.faces, g)
        rows = np.repeat(np.arange(k * g), 16)
        cols = np.repeat(S, g, axis=0).ravel()
        B = []
        for du, dv in _DERIVS:
            w = np.einsum("gi,gj->gij", _cubic(uu, du), _cubic(vv, dv)).reshape(g, 16)
            Bf = sp.csr_matrix((np.tile(w, (k, 1)).ravel(), (rows, cols)), shape=(k * g, H.fine.n))
            B.append((Bf @ H.Pm).tocoo())
        self._compile_stencils(B)
        self.w = np.full(k * g, 1.0 / g)
        controls = H.cage.V
        self.highlight_size = 2 * np.linalg.norm(controls - controls.mean(0), axis=1).max()

    def _compile_stencils(self, B):
        """Pack the nine COO derivative operators for the local chain rule."""
        sp = _sp()
        # every point's control points once (a regular face away from a star point has sixteen) and its
        # nine derivative stencils on them, dense: a point's rows of the Jacobian are one small product
        U = sp.csr_matrix((np.ones(sum(len(b.data) for b in B)), (np.concatenate([b.row for b in B]),
                                                                 np.concatenate([b.col for b in B]))),
                          shape=(self.n_pts, self.n))
        U.sum_duplicates()
        U.sort_indices()
        count = np.diff(U.indptr)
        m = int(count.max()) if self.n_pts else 0
        slot = np.arange(U.nnz) - np.repeat(U.indptr[:-1], count)
        row = np.repeat(np.arange(self.n_pts), count)
        self.cols = np.zeros((self.n_pts, m), np.int64)
        self.cols[row, slot] = U.indices
        key = row * self.n + U.indices
        self.W = np.zeros((self.n_pts, len(_DERIVS), m))
        for d, b in enumerate(B):
            at = np.searchsorted(key, b.row.astype(np.int64) * self.n + b.col)
            np.add.at(self.W[:, d, :], (row[at], slot[at]), b.data)

    def derivs(self, C):
        return np.einsum("pdj,pjx->pdx", self.W, C[self.cols])          # (p, 9, 3)

    @staticmethod
    def _dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    @staticmethod
    def _cross(a, b, order="C"):
        """Cross products of paired 3-vectors, with a chosen output layout."""
        if a.dtype != np.float64 or b.dtype != np.float64:
            return np.cross(a, b)
        # The axes and vector lengths are fixed here, even on a search
        # with only two active sites. No axis moves or broadcasting needed.
        x, y, z = a.T
        u, v, w = b.T
        out = np.empty(a.shape, order=order)
        out[:, 0] = y*w - z*v
        out[:, 1] = z*u - x*w
        out[:, 2] = x*v - y*u
        return out

    @staticmethod
    def tensor(D, *, graph=False, frame=False, packed_frame=False):
        """(the four independent components of grad A in an orthonormal
        frame: 111, 112, 122, 222; the area element). Analytic in D, so a
        complex step differentiates it to rounding. For multi-light
        inspection, packed_frame enables compiled grid frames and
        grouped projections on contiguous rows of selected sites."""
        dot = _Exact._dot
        Su, Sv = D[:, 0], D[:, 1]
        E, F = dot(Su, Su), dot(Su, Sv)
        # On a skew span E G - F^2 loses the area to cancellation. Use
        # the cross product and reciprocal tangents directly, including
        # for the complex-step derivative of the connection.
        # Keep each normal together for the area dot product (packing
        # changes its reduction order). Then follow the derivative layout:
        # the C3 peak grids store a contiguous grid per coordinate.
        N = _Exact._cross(Su, Sv)
        da = np.sqrt(dot(N, N))
        order = "F" if Su.dtype == np.float64 and Su.flags.f_contiguous else "C"
        # Only the packed layout sums the three coordinates in order.
        # Keep NumPy's area reduction above, even on that layout. A
        # finite result can mask underflow, so respect its diagnostics.
        errors = np.geterr()
        if (order == "F" and not graph and (not frame or packed_frame) and len(D) > 1
                and type(D) is np.ndarray and D.flags.aligned and D.shape[1:] == (9, 3)
                and errors["under"] == "ignore" and set(errors.values()) <= {"ignore", "warn"}):
            packed = _packed_tensor_kernel()
            if packed is not None:
                if frame:
                    # Match the NumPy strides for subsequent ray dot products.
                    n = np.empty_like(N, order="F")
                    e = np.empty_like(N, order="F")
                    B = np.empty_like(N)
                    t = packed(D, E, F, N, da, n, e, B)
                    if all(np.isfinite(x).all() for x in (t, n, e, B)):
                        return t, da, (n, e, _Exact._cross(n, e), B)
                    del n, e, B
                else:
                    t = packed(D, E, F, N, da)
                    if np.isfinite(t).all():
                        return t, da
                del t
                # Replay degenerate sites with the usual NumPy diagnostics.
        n = np.divide(N, da[:, None], order=order)
        dual_u = _Exact._cross(Sv, n, order)
        dual_v = _Exact._cross(n, Su, order)
        dual_u /= da[:, None]
        dual_v /= da[:, None]
        # Local peak windows gather rows with contiguous XYZ triples.
        # Group projections by vector, keeping the same three-term
        # einsum reduction for every second and third derivative.
        grouped = (packed_frame and frame and not graph and type(D) is np.ndarray
                   and D.dtype == np.float64 and D.flags.c_contiguous and D.shape[1:] == (9, 3))
        if grouped:
            u = np.einsum("ij,ikj->ki", dual_u, D[:, 2:5])
            v = np.einsum("ij,ikj->ki", dual_v, D[:, 2:5])
            del N, dual_u, dual_v
            normal = np.einsum("ij,ikj->ki", n, D[:, 2:])
            b, third = normal[:3], normal[3:]
        else:
            b = tuple(dot(n, D[:, j]) for j in (2, 3, 4))
            u = tuple(dot(dual_u, D[:, j]) for j in (2, 3, 4))
            v = tuple(dot(dual_v, D[:, j]) for j in (2, 3, 4))
            # Release grid-sized intermediates before the next projections.
            del N, dual_u, dual_v
            third = tuple(dot(n, D[:, j]) for j in (5, 6, 7, 8))
        components, (a, h, k) = _curvature_components(E, F, da, b, u, v, third)
        del E, F, u, v, third
        t = np.stack(components, 1)
        del components
        if frame or graph:
            B = np.stack(_second_form(b, a, h, k), 1)
            if graph:
                # In the tangent graph the gradient and Christoffel symbols
                # vanish, so II and its covariant derivative are the jets.
                return np.column_stack((np.zeros_like(B[:, :2]), B, t)), da
            e = Su * a[:, None]
            return t, da, (n, e, _Exact._cross(n, e) if grouped else np.cross(n, e), B)
        return t, da

    def _highlight(self, D):
        """Four strip orientations centred on normal incidence at each point.

        A closed cage has no single shallow view. Use the local tangent
        frame, holding its view fixed while differentiating the phase.
        The initial control envelope sets the smallest visible frequency
        for every trial. Checked against a quadratic graph and the energy
        gradient on a closed cage.
        """
        from .highlightfit import zebra_field
        jets, da = self.tensor(D, graph=True)
        field = zebra_field(jets, self.highlight_size)
        return field.reshape(len(D), -1) / np.sqrt(field.shape[1]), da

    def residual(self, D, energy, qw=None, rows=slice(None)):
        """Rows r with sum r^2 = the energy: "variation" |grad A|^2 dA
        (components 111, 112 x 3, 122 x 3, 222), "mcv" |grad H|^2 dA."""
        w = self.w[rows] if qw is None else self.w[rows] * qw
        if energy == "highlight":
            r, da = self._highlight(D)
            return r * np.sqrt(w * da)[:, None]
        return variation_residual(D, energy, w, highlights=self.highlights)

    def linearise(self, C, energy, qw=None):
        """(r0, J): the residual at C and its exact Jacobian in the control
        points ([x; y; z] columns), by a complex step in the derivatives."""
        sp = _sp()
        D = self.derivs(C)
        p = len(D)
        h = 1e-30
        nd = len(_DERIVS)
        wq = None if qw is None else np.asarray(qw)
        r0 = None
        dr = None

        def chunk(sl):
            # the points are independent: a chunk small enough for the cache, each thread its own
            q = None if wq is None else wq[sl]
            Dk = D[sl]
            r = self.residual(Dk, energy, q, sl)
            out = np.empty((len(Dk), r.shape[1], nd, 3))
            Dc = Dk.astype(complex)
            for x in range(3):
                for d in range(nd):
                    Dc[:, d, x] += 1j * h
                    out[:, :, d, x] = self.residual(Dc, energy, q, sl).imag / h
                    Dc[:, d, x] -= 1j * h
            return sl, r, out

        step = 4096
        slices = [slice(a, min(a + step, p)) for a in range(0, p, step)]
        workers = min(len(slices), _threads())
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as ex:
                parts = list(ex.map(chunk, slices))
        else:
            parts = [chunk(sl) for sl in slices]
        K = parts[0][1].shape[1]
        r0 = np.empty((p, K))
        dr = np.empty((p, K, nd, 3))
        for sl, r, out in parts:
            r0[sl], dr[sl] = r, out
        Jv = np.einsum("pkdx,pdj->kpxj", dr, self.W)                  # row k p + point, column x n + control point
        m = self.cols.shape[1]
        rows = np.broadcast_to((np.arange(K)[:, None] * p + np.arange(p))[:, :, None, None], Jv.shape)
        cols = np.broadcast_to(np.arange(3)[None, None, :, None] * self.n + self.cols[None, :, None, :], Jv.shape)
        J = sp.csr_matrix((Jv.ravel(), (rows.ravel(), cols.ravel())), shape=(K * p, 3 * self.n))
        return r0.T.ravel(), J

    def energy(self, C, energy="variation", qw=None):
        """The energy itself at C (with `qw`: the reweighted one a round minimises)."""
        return float((self.residual(self.derivs(C), energy, qw) ** 2).sum())

    def measures(self, C):
        """Per point |grad A|^2 and |grad H|^2 (1/mm^4), the area it stands for, the area, and H (1/mm)."""
        D = self.derivs(C)
        t, da = self.tensor(D)
        w = self.w * da
        area = w.sum()
        va = (t ** 2 * np.array([1.0, 3.0, 3.0, 1.0])).sum(1)
        vh = 0.25 * ((t[:, 0] + t[:, 2]) ** 2 + (t[:, 1] + t[:, 3]) ** 2)
        dot = self._dot
        E, F, G = dot(D[:, 0], D[:, 0]), dot(D[:, 0], D[:, 1]), dot(D[:, 1], D[:, 1])
        n = np.cross(D[:, 0], D[:, 1]) / da[:, None]
        h = (dot(n, D[:, 2]) * G - 2.0 * dot(n, D[:, 3]) * F + dot(n, D[:, 4]) * E) / (2.0 * da ** 2)
        return va, vh, w, area, h


def _graph_metric(x, y):
    # Orthonormal tangent directions (a, 0), (b, c) in graph coordinates.
    E = 1 + x*x
    G = E + y*y
    return G, np.sqrt(G), 1 / np.sqrt(E), -x*y / np.sqrt(E*G), np.sqrt(E/G)


def _graph_frame(x, y, area, a, b, c):
    # Lift the tangent directions to the graph. The last coordinate of
    # f simplifies to a*y/area even when b*x and c*y nearly cancel.
    n = np.column_stack((-x, -y, np.ones_like(x))) / area[:, None]
    e = np.column_stack((a, np.zeros_like(a), a*x))
    f = np.column_stack((b, c, a*y/area))
    return n, e, f


def graph_variation(jet, weights=1., *, highlights=None):
    """variation_residual specialized to (x,y,z(x,y)).

    The normal has length factor sqrt(G), G = 1 + |grad z|². The second
    form is z_ij/sqrt(G) and each connection coefficient Gamma^k_ij is
    z_k z_ij/G. Contract the three symmetric correction terms once.
    Checked against fairfit's full tensor and first variation with
    oblique strip lights and on the six Carrera height scans.
    """
    # Release the connection and basis-change intermediates before the
    # light pass, particularly for the two complex slope perturbations.
    variation, lighting = _graph_terms(jet, weights, frame=highlights is not None)
    if lighting is None:
        return variation

    from .stripefield import Field

    t, n, e, f, B, area = lighting
    if type(highlights) is not Field:
        B, t = np.ascontiguousarray(B), np.ascontiguousarray(t)
    stripes = highlights.residual(t, (n, e, f, B))
    return np.column_stack((variation, stripes * np.sqrt(weights * area)[:, None]))


def _graph_factors(jet):
    """Share the connection and change of basis before applying any weights."""
    x, y, xx, xy, yy, xxx, xxy, xyy, yyy = jet.T
    G, area, a, b, c = _graph_metric(x, y)
    u = (x*xx + y*xy) / G
    v = (x*xy + y*yy) / G
    t0 = xxx - 3*u*xx
    t1 = xxy - 2*u*xy - v*xx
    t2 = xyy - 2*v*xy - u*yy
    t3 = yyy - 3*v*yy
    # Same orthonormal frame (a,0), (b,c) as _Exact.tensor.
    p = b*t0 + c*t1
    q = b*t1 + c*t2
    r = b*t2 + c*t3
    m = b*p + c*q
    last = b*m + c*(b*q + c*r)
    first = a**3*t0
    return (area, a, b, c), (first, p, m, last)


def _graph_tensor(metric, rates):
    """Unweighted curvature rates, with sites contiguous within each component."""
    area, a, _, _ = metric
    first, p, m, last = rates
    return (np.stack((first, a*a*p, a*m, last)) / area).T


def _graph_lighting(jet, metric, rates):
    """Supply the stripe field with the same oriented frame as _Exact.tensor."""
    x, y, xx, xy, yy = jet.T[:5]
    area, a, b, c = metric
    n, e, f = _graph_frame(x, y, area, a, b, c)
    B = (np.stack((a*a*xx, a*(b*xx + c*xy), b*b*xx + 2*b*c*xy + c*c*yy)) / area).T
    return _graph_tensor(metric, rates), n, e, f, B, area


def _graph_terms(jet, weights, *, frame):
    """Weighted curvature variation and optional unweighted lighting inputs."""
    metric, rates = _graph_factors(jet)
    area, a, _, _ = metric
    first, p, m, last = rates
    # Include the square root of the area weight in the normal factor.
    variation = np.column_stack((first, np.sqrt(3)*a*a*p, np.sqrt(3)*a*m, last))
    variation = variation * np.sqrt(weights / area)[:, None]
    return variation, _graph_lighting(jet, metric, rates) if frame else None


def _graph_partials(jet, highlights, out):
    """Differentiate graph_variation at fixed slopes, from xx through yyy.

    Write (sample, residual, derivative) in place. Keep samples on the
    last axis of the small tensor products to operate on whole columns.
    """
    x, y, xx, xy, yy = jet.T[:5]
    G, area, a, b, c = _graph_metric(x, y)
    # Change of basis for the four symmetric components of grad B.
    # At fixed slopes this is also its derivative w.r.t. the third jet.
    # The four transformed third derivatives are the last four columns
    # of dt. Fill the first three from the same transform below.
    # The first four residuals are dt itself up to row weights. Keep
    # them unweighted until every light has used the full transform.
    rows = out.transpose(1, 2, 0)
    dt = rows[:4]
    T = dt[:, 3:]
    T.fill(0.)
    T[0, 0] = a**3
    T[1, 0], T[1, 1] = a*a*b, a*a*c
    T[2, 0], T[2, 1], T[2, 2] = a*b*b, 2*a*b*c, a*c*c
    T[3, 0], T[3, 1], T[3, 2], T[3, 3] = b**3, 3*b*b*c, 3*b*c*c, c**3
    T /= area

    # Differentiate t0..t3 above w.r.t. xx, xy, yy before changing frame.
    p, q = x/G, y/G
    u, v = p*xx + q*xy, p*xy + q*yy
    d = np.zeros((4, 3, len(x)))
    d[0, 0], d[0, 1] = -3*(u+p*xx), -3*q*xx
    d[1, 0], d[1, 1], d[1, 2] = -2*p*xy-v, -2*(u+q*xy)-p*xx, -q*xx
    d[2, 0], d[2, 1], d[2, 2] = -p*yy, -2*(v+p*xy)-q*yy, -2*q*xy-u
    d[3, 1], d[3, 2] = -3*p*yy, -3*(v+q*yy)
    np.einsum("ijn,jkn->ikn", T, d, out=dt[:, :3])
    del d, p, q, u, v, G
    if highlights is not None:
        # B is linear in the three second derivatives.
        dB = np.zeros((3, 3, len(x)))
        dB[0, 0] = a*a
        dB[1, 0], dB[1, 1] = a*b, a*c
        dB[2, 0], dB[2, 1], dB[2, 2] = b*b, 2*b*c, c*c
        dB /= area
        B = np.einsum("ijn,jn->in", dB, jet.T[2:5])
        frame = _graph_frame(x, y, area, a, b, c)
        highlights._fixed_frame_partials(frame, B, dB, dt, rows[4:])
    dt[1:3] *= np.sqrt(3.)
    rows *= np.sqrt(area)


def variation_residual(D, energy="variation", weights=1., *, highlights=None):
    """Area-weighted curvature variation on arbitrary third-order surface jets."""
    if highlights is None:
        t, da = _Exact.tensor(D)
    else:
        t, da, frame = _Exact.tensor(D, frame=True)
    if energy == "mcv":
        r = 0.5 * np.stack([t[:, 0] + t[:, 2], t[:, 1] + t[:, 3]], 1)
    else:
        r = t * np.sqrt(np.array([1.0, 3.0, 3.0, 1.0]))
    if highlights is not None:
        r = np.column_stack((r, highlights.residual(t, frame)))
    return r * np.sqrt(weights * da)[:, None]


# ------------------------------------------------------------------ data

def _lump_fields(points, wavelength, rng, count):
    """`count` unit-variance random fields with the lumps' covariance, read
    at each array of `points`: white noise on a grid, Gaussian-filtered at
    sigma_g = wavelength / (2 pi) (the spectrum's knee at the wavelength:
    covariance exp(-d^2 / (4 sigma_g^2)) in distance), trilinear between
    nodes half a sigma_g apart."""
    from scipy import ndimage

    sg = wavelength / (2.0 * np.pi)
    allp = np.concatenate(points)
    lo, hi = allp.min(0), allp.max(0)
    pitch = max(0.5 * sg, float(np.prod(hi - lo + 8 * sg) / 2e6) ** (1.0 / 3.0))     # two million nodes at most
    lo = lo - 4 * sg
    n = np.ceil((hi + 4 * sg - lo) / pitch).astype(int) + 2
    out = [[] for _ in points]
    for _ in range(count):
        G = ndimage.gaussian_filter(rng.standard_normal(n), sg / pitch, mode="wrap")
        G /= G.std()
        for k, p in enumerate(points):
            out[k].append(ndimage.map_coordinates(G, ((p - lo) / pitch).T, order=1, mode="nearest"))
    return [np.stack(o, 1) for o in out]


def _get(o, name, default=None):
    return o.get(name, default) if isinstance(o, dict) else getattr(o, name, default)


def _isometries(symmetry, skip=(), turns=1):
    """The images a symmetric form's mesh gives of itself, as (R, t) with
    x -> R x + t: the group the mirrors generate, times `turns` rotations
    about each axis. `skip`: indices into `symmetry` left out (held by the
    cage itself). The identity comes first."""
    gens = []
    for k, s in enumerate(symmetry or []):
        if k in skip:
            continue
        p = np.asarray(_get(s, "point"), float)
        d = np.asarray(_get(s, "normal"), float)
        d = d / np.linalg.norm(d)
        if _get(s, "kind") == "mirror":
            gens.append([(np.eye(3) - 2.0 * np.outer(d, d), 2.0 * (p @ d) * d)])
        elif _get(s, "kind") == "axis" and turns > 1:
            K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
            rots = []
            for i in range(1, turns):
                a = 2.0 * np.pi * i / turns
                R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
                rots.append((R, p - R @ p))
            gens.append(rots)
    out = [(np.eye(3), np.zeros(3))]

    def new(R, t):
        return all(np.abs(R - R0).max() > 1e-9 or np.abs(t - t0).max() > 1e-9 for R0, t0 in out)
    grew = True
    while grew and len(out) < 64:
        grew = False
        for R1, t1 in list(out):
            for g in gens:
                for R2, t2 in g:
                    R, t = R2 @ R1, R2 @ t1 + t2
                    if new(R, t):
                        out.append((R, t))
                        grew = True
    return out


def _on_lines(P, lines):
    """Closest points on the crease polylines to P and the distances."""
    P = np.ascontiguousarray(P, dtype=float)
    A, B = [], []
    for ln in lines:
        pts = np.asarray(_get(ln, "points"), float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2 or not np.isfinite(pts).all():
            raise ValueError("a crease needs at least two finite 3D points")
        if _get(ln, "closed", False):
            pts = np.vstack([pts, pts[:1]])
        A.append(pts[:-1])
        B.append(pts[1:])
    A, B = np.concatenate(A), np.concatenate(B)
    # A long span can pass closer than any of the nearest midpoints.
    # Query the segments themselves, including the end of an open line.
    try:
        import igl
    except ImportError:
        best, bd = np.zeros_like(P), np.full(len(P), np.inf)
        for a, d in zip(A, B - A):
            t = np.clip(((P - a) @ d) / max(d @ d, 1e-300), 0, 1)
            q = a + t[:, None] * d
            dist = np.linalg.norm(P - q, axis=1)
            better = dist < bd
            best[better], bd[better] = q[better], dist[better]
        return best, bd
    vertices = np.stack([A, B], axis=1).reshape(-1, 3)
    segments = np.arange(len(vertices), dtype=np.int64).reshape(-1, 2)
    squared, _, closest = igl.point_mesh_squared_distance(P, vertices, segments)
    return closest, np.sqrt(np.maximum(np.asarray(squared).ravel(), 0))


class _Data:
    """What the mesh says, with the structure applied: the mesh's samples
    (and their images under the symmetry), which of them lie in a region
    whose ideal surface is known (moved onto it, and free of lumps), which
    lie on the melted round of a crease (dropped: the generator made that
    round, not the designer)."""

    def __init__(self, mesh, images, families, creases, samples, seed=0):
        from scipy.spatial import cKDTree

        self.mesh, self.images, self.families = mesh, images, families
        self.edge = subd._edge_for(mesh)
        X, NX = subd._samples(mesh, samples, seed=seed)
        self.creases = creases
        self.label = None
        exact = np.zeros(len(X), bool)
        if families is not None and len(_get(families, "regions", [])):
            self.label = np.asarray(_get(families, "labels"), np.int64)
            self.centres = cKDTree(np.asarray(mesh.triangles_center))
            X, exact = self.ideal(X)
        keep = np.ones(len(X), bool)
        if creases:
            keep = ~self.melted(X)
        m = len(images)
        self.Xm = np.tile(X[keep], (m, 1))              # where on the mesh each sample is (the lump it carries)
        self.X = np.concatenate([(X[keep] - t) @ R for R, t in images])       # g^-1 x: row vectors, R orthogonal
        self.NX = np.concatenate([NX[keep] @ R for R, t in images])
        self.exactX = np.tile(exact[keep], m)
        self.aX = np.full(len(self.X), float(mesh.area) / (len(X) * m))

    def ideal(self, Q):
        """Points of the mesh moved onto their region's ideal surface; True where one was."""
        lab = self.label[self.centres.query(Q)[1]]
        out, exact = Q.copy(), np.zeros(len(Q), bool)
        for k, reg in enumerate(_get(self.families, "regions")):
            if _get(reg, "kind") in (None, "freeform"):
                continue
            sel = lab == k
            if sel.any():
                out[sel] = np.asarray(self.families.project(Q[sel], k), float)
                exact[sel] = True
        return out, exact

    def melted(self, Q):
        """True within a crease line's melt radius of it (lines that carry one)."""
        out = np.zeros(len(Q), bool)
        for ln in self.creases:
            r = _get(ln, "radius", None)
            if r:
                out |= _on_lines(Q, [ln])[1] < float(r)
        return out


class _Round:
    """One linearisation: closest-point pairs and normals at the current
    control points C, and the normal equations of the data rows.

    Rows, as `subd.fit_cage`'s (two ways, so neither a spike of the mesh
    nor a bulge of the surface goes unseen), by area instead of by count:
    every fine limit point is drawn to its closest mesh point along the
    surface's normal with its own area as weight (to the mean over the
    mesh's symmetric images when there are any); every mesh sample draws
    its nearest limit point with the mesh area it stands for.
    Tangentially each point is held where it is (the pairs are this
    round's). A crease point goes to its line (or the mesh's edge) whole."""

    def __init__(self, H, C, data, A):
        from scipy.spatial import cKDTree

        sp = _sp()
        M = H.M
        self.H, self.M, self.MT, self.C, self.data = H, M, M.T.tocsr(), C, data
        P = M @ C
        NP = subd._limit_normals(H, P)
        nf = len(P)
        gap, cnt = np.zeros(nf), np.zeros(nf)
        self.Qm, self.okm, self.gaps = [], [], []
        for k, (R, t) in enumerate(data.images):
            qm, nm = subd._closest(data.mesh, P @ R.T + t, data.edge)
            exact = None
            if k == 0:
                q0 = qm
                if data.label is not None:
                    qi, exact = data.ideal(qm)
                    qm = qi
            q = (qm - t) @ R
            ok = np.einsum("ij,ij->i", nm @ R, NP) > 0.3
            if k == 0:
                self.exact1 = exact if exact is not None else np.zeros(nf, bool)
            # a point whose own region is ideal takes that target alone: its images' lumps are not wanted
            ok &= ~self.exact1 if k else True
            self.gaps.append(np.einsum("ij,ij->i", q - P, NP))
            gap += self.gaps[-1] * ok
            cnt += ok
            self.Qm.append(qm)
            self.okm.append(ok)
        self.cnt = np.maximum(cnt, 1)
        self.ok1 = cnt > 0
        self.g1 = gap / self.cnt
        self.w1 = A.copy()
        held = np.zeros(nf, bool)
        G1 = self.g1[:, None] * NP
        F = H.fine
        if F.crease.any():
            cf = np.flatnonzero(F.sharpness >= 2)
            tq = q0[cf]
            if data.creases:
                lq, ld = _on_lines(P[cf], data.creases)
                edge = np.linalg.norm(P[F.E[:, 0]] - P[F.E[:, 1]], axis=1).mean() * 2 ** H.level   # a cage edge
                near = ld < edge
                tq[near] = lq[near]
                held[cf[near]] = True
            G1[cf] = tq - P[cf]
            self.ok1[cf] = False            # not a normal residual: left out of the statistic
            self.g1[cf] = 0.0
        if data.creases:
            melt = data.melted(P) & (F.sharpness < 2)
            self.w1[melt] = 0.0
            self.ok1 &= ~melt
        j = cKDTree(P).query(data.X, workers=2)[1]
        Nj = NP[j]
        self.ok2 = np.einsum("ij,ij->i", data.NX, Nj) > 0.3
        self.g2all = np.einsum("ij,ij->i", data.X - P[j], Nj)
        self.g2 = self.g2all * self.ok2
        self.P, self.NP, self.j, self.Nj = P, NP, j, Nj
        self.aX = data.aX
        self.G1, self.G2 = G1, self.g2[:, None] * Nj
        w = self.w1 + np.bincount(j, weights=self.aX, minlength=nf)
        # the data alone (what the weight's scale is read from), then the lines' penalty
        self.Kd0 = (self.MT @ sp.diags(w) @ M).tocsr()
        self.Kd = self.Kd0
        if held.any():
            self.w1[held] *= LINE
            self.Kd = (self.Kd0 + self.MT @ sp.diags(held * (self.w1 - A)) @ M).tocsr()
        self.wsum = float((self.w1 * self.ok1).sum() + (self.aX * self.ok2).sum())

    def probes(self, wavelength, rng, count):
        """Unit lump fields as the rows would carry them: (z1 at the fine
        points: the mean over the images of the field where each image's
        pair lies on the mesh, none where the target is ideal; z2 at the
        samples)."""
        f = _lump_fields(self.Qm + [self.data.Xm], wavelength, rng, count)
        z1 = sum(fk * ok[:, None] for fk, ok in zip(f[:-1], self.okm)) / self.cnt[:, None]
        z1 *= (self.ok1 & ~self.exact1)[:, None]
        z2 = f[-1] * (self.ok2 & ~self.data.exactX)[:, None]
        return z1, z2

    def folds(self, side):
        """The data in two halves (`side`: +1 or -1 at points of the mesh,
        `_sides`), each completed by its own images: for either half the
        right-hand side of its fit (same rows and weights as the whole
        data's, so the same factors serve), and what scores a fit against
        that half: (gap at the fine points, which of them count, which
        samples are the half's own)."""
        d = self.data
        sk = [side(q) for q in self.Qm]
        sx = side(d.Xm)
        free = ~d.exactX
        g, has, score = {}, {}, {}
        for s in (1, -1):
            n = sum(ok & (k == s) for k, ok in zip(sk, self.okm))
            g[s] = sum(gk * ok * (k == s) for k, gk, ok in zip(sk, self.gaps, self.okm)) / np.maximum(n, 1)
            has[s] = n > 0
            # what a fit is scored against: every pair of the half, also those the fit's rows leave out (a
            # closest point whose normal is turned from the surface's, at an edge the surface rounds off)
            ns = sum(k == s for k in sk)
            score[s] = sum(gk * (k == s) for k, gk in zip(sk, self.gaps)) / np.maximum(ns, 1)
            has[s] = has[s] & (ns > 0)
        both = (sum(k == 1 for k in sk) > 0) & (sum(k == -1 for k in sk) > 0) & ~self.exact1 & (self.H.fine.sharpness < 2)
        out = {}
        for s in (1, -1):
            # where the half says nothing (a point of an ideal region, a crease point): the whole data's target
            d1 = np.where(has[s] & self.ok1, g[s] - self.g1, 0.0)
            mult = np.where(d.exactX, 1.0, 2.0 * (sx == s))
            out[s] = dict(load=self.load(self.G1 + d1[:, None] * self.NP, self.G2 * mult[:, None]), g1=score[s],
                          own=free & (sx == s))
        return out, both, free

    def load(self, G1, G2):
        """Right-hand side (n, 3) of offsets G1 at the fine points, G2 at the samples."""
        acc = np.stack([np.bincount(self.j, weights=self.aX * G2[:, k], minlength=len(self.w1)) for k in range(3)], 1)
        return self.MT @ (self.w1[:, None] * G1 + acc)

    def left(self, g1, g2, D):
        """The normal offsets (g1, g2) less what the control-point move D takes up."""
        MD = self.M @ D
        return (g1 - np.einsum("ij,ij->i", MD, self.NP) * self.ok1,
                g2 - np.einsum("ij,ij->i", MD[self.j], self.Nj) * self.ok2)

    def mean_square(self, e1, e2):
        return float((self.w1 * self.ok1 * e1 ** 2).sum() + (self.aX * self.ok2 * e2 ** 2).sum()) / self.wsum


def _collapsed(H, P):
    """True where a fine quad of the limit mesh has no area to rounding (its diagonals' cross product
    under 1e-9 of the median: coincident control points), so curvature there is 0 / 0."""
    Q = H.fine.Q
    a = np.linalg.norm(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]), axis=1)
    return bool((a < 1e-9 * np.median(a)).any())


def _v(X):          # (n, 3) -> [x; y; z]
    return np.asarray(X).T.ravel()


def _m(x):
    return x.reshape(3, -1).T


class _Solver:
    """(Z^T (Kd + lambda R) Z) c = Z^T b for many lambda: the reduced data
    and fairness matrices are formed once a round, each lambda is one
    sparse factorization (SuperLU in symmetric mode, the fill-reducing
    order of A + A^T) serving the data and every probe."""

    def __init__(self, Kd, R, coupled, Z=None, c0=None, scale=None):
        sp = _sp()
        I3 = sp.identity(3, format="csr")
        self.Kd3 = sp.kron(I3, Kd, format="csr")
        self.R3 = R if coupled else sp.kron(I3, R, format="csr")
        self.Z, self.c0 = Z, c0
        if Z is None:
            self.Kdz, self.Rz = self.Kd3, self.R3
        else:
            self.Kdz, self.Rz = (Z.T @ self.Kd3 @ Z).tocsr(), (Z.T @ self.R3 @ Z).tocsr()
        self.scale = scale or float(self.Kdz.diagonal().sum() / max(self.Rz.diagonal().sum(), 1e-300))
        self.factors = 0

    def factor(self, s):
        from scipy.sparse.linalg import splu

        self.lam = 10.0 ** s * self.scale
        K = self.Kdz + self.lam * self.Rz
        self.factors += 1
        if _pardiso() and not os.environ.get("LOADPATH_NO_PARDISO"):
            # PARDISO (the `fast` extra) on the Cholesky of K: the same symmetric system as the LU below, in a
            # nested-dissection order and on 4 cores, and across the weights of a round the layout is the one
            # (only lambda moves), so the analysis is made once and each weight is the numbers alone
            # (nonlinear._Pardiso.refactor). Measured on a 4270-quad cage (Z: 12.8k unknowns): 1.5 s a
            # factorization with SuperLU
            from .nonlinear import _Pardiso

            K = K.tocsr()
            K.sort_indices()
            try:
                prev = getattr(self, "_pd", None)
                if prev is not None and prev.refactor(K):
                    self.lu = prev
                else:
                    self.lu = self._pd = _Pardiso(K)
                return
            except (RuntimeError, MemoryError):
                self._pd = None
        self.lu = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))

    def solve(self, b3, affine=True):
        """C (as [x; y; z]) minimising the quadratic with right-hand side b3."""
        if self.Z is None:
            return self.lu.solve(b3)
        if affine and self.c0 is not None:
            b3 = b3 - (self.Kd3 @ self.c0 + self.lam * (self.R3 @ self.c0))
            return self.Z @ self.lu.solve(self.Z.T @ b3) + self.c0
        return self.Z @ self.lu.solve(self.Z.T @ b3)


# ------------------------------------------------------------------ symmetry

def _sides(symmetry, turns=1, points=None):
    """A function giving +1 or -1 at points: the two halves the symmetry
    cuts a form into, the sides of one plane: of the mirror planes the one
    `points` (the mesh's vertices) cross least (a lump across the plane is
    in both halves, and every further plane between the halves would add
    its own), else a plane through the axis. None without a symmetry."""
    axes = [s for s in (symmetry or []) if _get(s, "kind") == "axis"]
    mirrors = [s for s in (symmetry or []) if _get(s, "kind") == "mirror"]
    planes = []
    for s in mirrors:
        n = np.asarray(_get(s, "normal"), float)
        planes.append((np.asarray(_get(s, "point"), float), n / np.linalg.norm(n)))
    if not planes and axes and turns > 1:
        d = np.asarray(_get(axes[0], "normal"), float)
        u = np.cross(d, np.eye(3)[int(np.argmin(np.abs(d)))])
        planes.append((np.asarray(_get(axes[0], "point"), float), u / np.linalg.norm(u)))
    if not planes:
        return None
    if len(planes) > 1 and points is not None:
        P = np.asarray(points, float)
        near = [np.sort(np.abs((P - p) @ n))[len(P) // 100] for p, n in planes]      # how thin the mesh's nearest 1% lie
        planes = [planes[int(np.argmax(near))]]
    p, n = planes[0]
    return lambda X: np.where((np.asarray(X) - p) @ n >= 0, 1, -1)


def _block_error(e, w, blocks):
    """Standard error of the weighted mean of `e` (weights `w` summing to
    1) from its scatter between blocks (the cage face each value lies on,
    taken with the face's images: a face is wider than a lump, and what
    its images hold is not independent of it)."""
    n = np.bincount(blocks, weights=w)
    m = np.bincount(blocks, weights=w * e) / np.maximum(n, 1e-300)
    return float(np.sqrt((n ** 2 * (m - float(n @ m)) ** 2).sum()))


def _cv_choice(candidates, w, blocks, current, variation, admissible, probe=None):
    """Prefer the least weight within one paired standard error of the
    minimum. At the data-only end a spike in the third derivatives can
    be invisible to a distance score. In that case compare the actual
    variation of the fits, always against the same CV
    minimum (pairwise ties between neighbours need not be transitive)."""
    best = min(candidates, key=lambda e: e["J"])

    def tied(e):
        d = e["field"] - best["field"]
        return float(w @ d) <= _block_error(d, w, blocks)

    by_weight = sorted(candidates, key=lambda e: e["s"])
    light = next(e for e in by_weight if e is best or tied(e))
    if variation is None or light["s"] > CV_LIGHT:
        return light
    value = variation(light["C"])
    if not value > variation(current):
        return light
    # A later round searches near the last minimum. If it was at the
    # unregularised end, there may be no fairer trial at all. Revisit
    # the initial decades until the paired error band ends.
    if probe is not None and by_weight[-1]["s"] <= CV_LIGHT:
        for s in INITIAL_GRID[1:]:
            e = probe(s)
            if not tied(e):
                break
            by_weight.append(e)
            if e["J"] < best["J"]:
                best = e
        # A new minimum changes the reference for every tie.
        return _cv_choice(by_weight, w, blocks, current, variation, admissible)
    # Check the most promising first: each admissibility check also
    # evaluates the round's robust energy and scans all fine quads.
    ranked = [(variation(e["C"]), e) for e in by_weight if e["s"] > CV_LIGHT and tied(e)]
    for v, e in sorted(ranked, key=lambda pair: pair[0]):
        if v < value and admissible(e):
            return e
    return light


def _cage_planes(cage, symmetry):
    """The mirror planes a cage declares, as [(pair, point, normal, k)]:
    `cage.mirrors` ([{"point", "normal", "index"}], index[i] the control
    point that is point i's image in that plane, itself on the plane: what
    `sparsecage.sparse_cage` sets) read as it stands, each plane with its
    own point and normal; else `cage.mirror` (one such index array) with
    the first mirror of `symmetry`. k: the index in `symmetry` of the
    mirror the plane is (same normal), None when it is the cage's alone."""
    n = cage.n
    given = [(k, np.asarray(_get(s, "normal"), float)) for k, s in enumerate(symmetry or [])
             if _get(s, "kind") == "mirror"]
    out = []
    planes = getattr(cage, "mirrors", None)
    if planes:
        for pl in planes:
            d = np.asarray(_get(pl, "normal"), float)
            d = d / np.linalg.norm(d)
            # the same plane as a given one: normals parallel to rounding (1 - cos < 2e-4: a degree)
            k = next((k for k, g in given if abs(g @ d) / np.linalg.norm(g) > 0.9998), None)
            out.append((np.asarray(_get(pl, "index"), np.int64), np.asarray(_get(pl, "point"), float), d, k))
    elif getattr(cage, "mirror", None) is not None and given:
        k, d = given[0]
        out.append((np.asarray(cage.mirror, np.int64), np.asarray(_get(symmetry[k], "point"), float),
                    d / np.linalg.norm(d), k))
    for pr, _, _, _ in out:
        if len(pr) != n or not (pr[pr] == np.arange(n)).all():
            raise ValueError("a cage's mirror index must pair every control point with its image (index[index[i]] == i)")
    return out


def _group(cage, symmetry):
    """The group the cage's declared mirrors generate, as [(index, R, t)]:
    x -> R x + t sends control point i to control point index[i]. Empty
    without a declared plane. Also the indices of the given symmetries the
    cage holds."""
    planes = _cage_planes(cage, symmetry)
    if not planes:
        return [], ()
    n = cage.n
    gens = [(pr, np.eye(3) - 2.0 * np.outer(d, d), 2.0 * (p @ d) * d) for pr, p, d, _ in planes]
    held = [k for _, _, _, k in planes if k is not None]
    group = [(np.arange(n), np.eye(3), np.zeros(3))]
    seen = {group[0][0].tobytes()}
    grew = True
    while grew:
        grew = False
        for p1, R1, t1 in list(group):
            for p2, R2, t2 in gens:
                p = p2[p1]
                if p.tobytes() not in seen:
                    seen.add(p.tobytes())
                    group.append((p, R2 @ R1, R2 @ t1 + t2))
                    grew = True
    return group, tuple(held)


def _symmetry_basis(cage, symmetry):
    """Exact symmetry by fewer unknowns, for the planes the cage declares
    (`_cage_planes`). The control points are written C = Z u + c0 with
    one free point per orbit of the group the mirrors generate, a point
    on a plane (or on two) free only within it: every surface the solver
    can return is symmetric to rounding. Returns (Z, c0, held) with `held`
    the indices of the symmetries the cage holds, or (None, None, ())."""
    sp = _sp()
    group, held = _group(cage, symmetry)
    if not group:
        return None, None, ()
    n = cage.n
    img = np.stack([g[0] for g in group], 1)            # (n, |G|): where each element sends each point
    done = np.zeros(n, bool)
    rows, cols, vals = [], [], []
    c0 = np.zeros(3 * n)
    col = 0
    for i in range(n):
        if done[i]:
            continue
        stab = [g for g, v in zip(group, img[i]) if v == i]
        Pi = np.mean([g[1] for g in stab], axis=0)      # projector onto what the stabiliser leaves alone
        tau = np.mean([g[2] for g in stab], axis=0)
        w, U = np.linalg.eigh(0.5 * (Pi + Pi.T))
        B = U[:, w > 0.5]
        p0 = np.linalg.pinv(np.eye(3) - Pi) @ tau
        for g, v in zip(group, img[i]):
            if done[v]:
                continue
            done[v] = True
            RB = g[1] @ B
            for a in range(3):
                c0[a * n + v] = (g[1] @ p0 + g[2])[a]
                for b in range(B.shape[1]):
                    rows.append(a * n + v)
                    cols.append(col + b)
                    vals.append(RB[a, b])
        col += B.shape[1]
    return sp.csr_matrix((vals, (rows, cols)), shape=(3 * n, col)), c0, tuple(held)


SAME_PLANE = 0.9998     # normals parallel to a degree (1 - cos 1 deg = 1.5e-4): one plane read twice, as in `_cage_planes`


def _plane_basis(cage, H, P, data, Z, c0, symmetry):
    """Planes held hard. A control point all of whose faces lie in one
    "plane" region of the families (a cage face lies in a region when
    most of its limit samples, `H.G` labelled by the mesh face nearest,
    carry its label and none carries another region's: with a face that
    only mostly lies in the plane taken too, the fillet beside a base
    went rounder and the bench mouse, seed 1, 0.38 -> 0.46 mm off) is
    free only within that plane, so the bicubic faces whose sixteen control points
    are such points are flat exactly, and the fit's ripple on a flat (a
    soft target leaves the lumps' share the weight passes, and the
    fillet's overshoot beside it) is gone rather than damped. The plane is
    the region's, averaged with its images under the cage's own group
    where they are the same plane to a degree (a base read 0.1 degree off
    a mirror would otherwise pin its points to a line). Written as fewer
    unknowns, like the symmetry: returns (Z, c0, points held) composed
    with the basis given, or the basis as given when nothing is held."""
    sp = _sp()
    n = cage.n
    regions = _get(data.families, "regions", []) if data.families is not None and data.label is not None else []
    planes = {k: r for k, r in enumerate(regions) if _get(r, "kind") == "plane"}
    if not planes:
        return Z, c0, 0
    lab = data.label[data.centres.query(P)[1]][H.G].reshape(len(cage.Q), -1)
    # a face lies in a region when most of its samples carry the region's label and none another region's
    # (a sample with no region, label < 0, is a gap in the labelling and not a second region)
    first = np.where(lab >= 0, lab, lab.max(axis=1, keepdims=True)).min(axis=1)
    one = ((lab == first[:, None]) | (lab < 0)).all(axis=1) & ((lab == first[:, None]).sum(axis=1) > lab.shape[1] // 2)
    face_reg = np.where(one, first, -1)
    vert_reg = np.full(n, -2)
    for q, r in zip(cage.Q, face_reg):
        for v in q:
            vert_reg[v] = r if vert_reg[v] in (-2, r) else -1
    plane_of = {}
    for v in np.flatnonzero(vert_reg >= 0):
        r = planes.get(int(vert_reg[v]))
        if r is not None:
            nn = np.asarray(_get(r, "params")["normal"], float)
            nn = nn / np.linalg.norm(nn)
            plane_of[int(v)] = (nn, float(nn @ np.asarray(_get(r, "params")["point"], float)))
    if not plane_of:
        return Z, c0, 0
    group = _group(cage, symmetry)[0] or [(np.arange(n), np.eye(3), np.zeros(3))]
    if Z is None:
        Z, c0 = sp.identity(3 * n, format="csr"), np.zeros(3 * n)
    Zc = Z.tocsr()
    nu = Z.shape[1]
    blocks, yp, done, held = {}, np.zeros(nu), set(), 0
    for v, (nv, dv) in plane_of.items():
        # the plane at v as every image of v reads it: n'.(R x + t) = d'  ->  (R^T n').x = d' - n'.t
        ns, ds = [], []
        for idx, R, t in group:
            w = plane_of.get(int(idx[v]))
            if w is not None:
                m = R.T @ w[0]
                sg = 1.0 if m @ nv >= 0 else -1.0
                ns.append(sg * m)
                ds.append(sg * (w[1] - w[0] @ t))
        ns = np.asarray(ns)
        if (ns @ nv).min() < SAME_PLANE:
            continue                      # images of this point lie in planes that are not one plane: left to the data
        nb = ns.mean(0)
        ln = np.linalg.norm(nb)
        nb, db = nb / ln, float(np.mean(ds)) / ln
        rows = Zc[[v, n + v, 2 * n + v]]
        cols = np.unique(rows.indices)
        key = tuple(cols.tolist())
        a = nb @ rows[:, cols].toarray()
        if key in done or np.linalg.norm(a) < 1e-9:
            held += key in done
            continue
        done.add(key)
        held += 1
        a2 = a @ a
        yp[cols] = a * (db - nb @ c0[[v, n + v, 2 * n + v]]) / a2
        # the directions of the block left free: the null space of the one row a
        blocks[key] = np.linalg.svd(a[None])[2][1:].T
    if not blocks:
        return Z, c0, 0
    r_, c_, v_ = [], [], []
    col = 0
    taken = np.zeros(nu, bool)
    for key, B in blocks.items():
        taken[list(key)] = True
        for j in range(B.shape[1]):
            r_ += list(key)
            c_ += [col + j] * len(key)
            v_ += B[:, j].tolist()
        col += B.shape[1]
    free = np.flatnonzero(~taken)
    r_ += free.tolist()
    c_ += (col + np.arange(len(free))).tolist()
    v_ += [1.0] * len(free)
    N = sp.csr_matrix((v_, (r_, c_)), shape=(nu, col + len(free)))
    return (Z @ N).tocsr(), c0 + Z @ yp, held


# ------------------------------------------------------------------ noise

def _variogram(P, V, lags, rng, m=1500):
    """Robust semivariogram of each column of V over the points P at the
    lag bins `lags` (edges): from the median absolute difference of the
    pairs in a bin (for Gaussian differences (median / 0.6745)^2 / 2), so
    the pairs that straddle a feature the fit cut, a minority, do not set
    it. (len(lags) - 1, columns); nan where a bin has under 30 pairs."""
    idx = rng.choice(len(P), min(m, len(P)), replace=False)
    p, v = P[idx], V[idx]
    i, j = np.triu_indices(len(p), 1)
    b = np.digitize(np.linalg.norm(p[i] - p[j], axis=1), lags) - 1
    ok = (b >= 0) & (b < len(lags) - 1)
    o = np.argsort(b[ok], kind="stable")
    i, j, b = i[ok][o], j[ok][o], b[ok][o]
    cut = np.searchsorted(b, np.arange(len(lags)))
    out = np.full((len(lags) - 1, v.shape[1]), np.nan)
    d = np.abs(v[i] - v[j])
    for k in range(len(lags) - 1):
        if cut[k + 1] - cut[k] >= 30:
            out[k] = 0.5 * (np.median(d[cut[k]:cut[k + 1]], axis=0) / 0.6745) ** 2
    return out


def _match(gd, gm):
    """sigma^2 and relative misfit of gd ~ sigma^2 gm (least squares over the lags both have)."""
    ok = np.isfinite(gd) & np.isfinite(gm) & (gm > 0)
    if ok.sum() < 3:
        return 0.0, np.inf
    s2 = float((gd[ok] * gm[ok]).sum() / (gm[ok] ** 2).sum())
    return s2, float(((gd[ok] - s2 * gm[ok]) ** 2).sum() / (gd[ok] ** 2).sum())


def _best_wavelength(ws, misfit, s2):
    k = int(np.argmin(misfit))
    w = ws[k]
    if 0 < k < len(ws) - 1 and np.isfinite(misfit[k - 1]) and np.isfinite(misfit[k + 1]):
        a, b, c = misfit[k - 1], misfit[k], misfit[k + 1]
        den = a - 2 * b + c
        if den > 0:
            w = float(np.exp(np.log(ws[k]) + 0.5 * (a - c) / den * np.log(ws[1] / ws[0])))
    return float(np.sqrt(max(s2[k], 0.0))), float(w)


def _estimate_noise(rd, rng, solve=None, residual=None, sigma=None, wavelength=None):
    """The lumps' RMS and wavelength from the data, by matching a
    semivariogram to the model's over the candidate wavelengths (from four
    fine spacings to a third of the size, the range a fit at this density
    can tell apart).

    With symmetric images: the field is the difference between what an
    image and the mesh itself say at each limit point, where the two
    pairs lie farther apart on the mesh than the median (independent
    lumps: the form cancels exactly and what is left is lump minus lump,
    semivariogram 2 sigma^2 (1 - exp(-r^2 / (4 sigma_g^2)))). A smooth
    asymmetry (a lean of the whole form) adds only at long lags, where
    the model is flat, so it does not pass for lumps.

    Without: the field is the fit's residual, and the model is the
    residual the same solve leaves of a synthetic lump field of each
    wavelength (`solve`): filtered alike, the two semivariograms match
    at the true wavelength whatever the weight, as long as the fit's
    bias is rarer than its lumps (the robust semivariogram's
    assumption). The white scatter of the mesh's own sampling
    (`subd.noise`) is not modelled: it is a tenth of the lumps on a
    generated mesh.

    A value given (`sigma` or `wavelength`) is kept."""
    P = rd.P
    F = rd.H.fine
    h = float(np.linalg.norm(P[F.E[:, 0]] - P[F.E[:, 1]], axis=1).mean())
    size = float(np.linalg.norm(np.ptp(P, axis=0)))
    lags = np.geomspace(h, size / 4.0, 13)
    ws = np.geomspace(4.0 * h, size / 3.0, 10) if wavelength is None else np.array([float(wavelength)])
    mid = np.sqrt(lags[1:] * lags[:-1])
    if len(rd.Qm) > 1:
        sep = np.linalg.norm(rd.Qm[1] - rd.Qm[0], axis=1)
        both = rd.okm[0] & rd.okm[1] & ~rd.exact1 & rd.ok1
        far = both & (sep >= np.median(sep[both]))
        d = np.einsum("ij,ij->i", (rd.Qm[1] - rd.data.images[1][1]) @ rd.data.images[1][0] - rd.Qm[0], rd.NP)
        gd = _variogram(P[far], d[far, None], lags, rng)[:, 0]
        fits = [_match(gd, 2.0 * (1.0 - np.exp(-(mid * np.pi / w) ** 2))) for w in ws]
        how = "image mismatch"
    else:
        sel = rd.ok1 & ~rd.exact1
        gd = _variogram(P[sel], residual[sel, None], lags, np.random.default_rng(1))[:, 0]
        e = []
        for w in ws:
            z1, z2 = rd.probes(w, rng, 1)
            e.append(solve(z1[:, 0], z2[:, 0])[0])
        gm = _variogram(P[sel], np.stack(e, 1)[sel], lags, np.random.default_rng(1))
        fits = [_match(gd, gm[:, k]) for k in range(len(ws))]
        how = "residual semivariogram"
    s2, mis = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
    sg, w = _best_wavelength(ws, mis, s2)
    if wavelength is not None:
        w = float(wavelength)
    return (float(sigma) if sigma is not None else sg), w, how, float(np.nanmin(mis))


# ------------------------------------------------------------------ the fit

def _unfold(H, C, K, b, Z=None, rings=3):
    """(C with its folded spots relaxed, how many cage faces were): each connected spot of the faces
    `subd._folds` names is solved again alone, the control points of its faces and of up to `rings` rings
    round them free (in the fit's own planes, C = Z y + c0) and all others held, for the data's quadratic
    x' K x - 2 b' x (the round's rows, `K` n x n and `b` n x 3) plus a thin plate (the least squared umbrella
    second difference) at the least weight, in half decades about equal traces, that lays the spot flat; of
    the ring counts the one that leaves the data's quadratic least. A spot nothing here lays flat stays. A
    layout can leave a face or two of a few thousand pinched where no weight of the energy undoes it: each
    side of the fold is the closest surface to its own data.
    Checked against (2026-12-22) two layouts of an SO-ARM101 under arm (about 2000 quads, 0.44 mm lumps)
    left with 1 and 3 folded faces: both unfolded, the RMS to the mesh 0.292 -> 0.292 and 0.299 -> 0.301 mm,
    nothing past 1.3 mm. The plate without the data flattened 285 mm^2 round the three, 5.2 mm off."""
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    sp = _sp()
    folded = subd._folds(H, C)
    if not len(folded):
        return C, 0
    Q, n = np.asarray(H.cage.Q), len(C)
    e = np.concatenate([Q[:, [k, (k + 1) % 4]] for k in range(4)])
    G = sp.csr_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), shape=(n, n))
    G.data[:] = 1.0
    L = (sp.identity(n) - sp.diags(1.0 / np.maximum(np.asarray(G.sum(1)).ravel(), 1.0)) @ G).tocsr()
    Z = (sp.identity(3 * n) if Z is None else Z).tocsr()
    at = sp.csr_matrix((np.ones(4 * len(folded)), (np.repeat(np.arange(len(folded)), 4), Q[folded].ravel())),
                       shape=(len(folded), n))
    count, spot = connected_components(at @ at.T, directed=False)
    laid = 0
    for k in range(count):
        free = np.zeros(n, bool)
        free[Q[folded[spot == k]]] = True
        best = None
        for ring in range(rings + 1):
            if ring:
                free = free | (G @ free > 0)
            near = free | (G @ free > 0)
            faces = near[Q].any(axis=1)
            T = (L[near].T @ L[near]).tocsr()
            level = K.diagonal()[free].sum() / T.diagonal()[free].sum()
            # the unknowns that move free points and no other
            mine = np.tile(free, 3)
            cols = np.flatnonzero((abs(Z[mine]).sum(axis=0) > 0).A1 & ~(abs(Z[~mine]).sum(axis=0) > 0).A1)
            if not len(cols):
                continue
            Zf = Z[:, cols].tocsc()
            for s in np.arange(-3.0, 3.01, 0.5):
                B = K + 10.0 ** s * level * T
                step = splu((Zf.T @ sp.kron(sp.identity(3), B, format="csr") @ Zf).tocsc()).solve(Zf.T @ _v(b - B @ C))
                new = C + _m(Zf @ step)
                if not faces[subd._folds(H, new)].any():
                    left = float((new * (K @ new - 2.0 * b)).sum())
                    if best is None or left < best[0]:
                        best = (left, new)
                    break
        if best is not None:
            C = best[1]
            laid += int((spot == k).sum())
    return C, laid


def fair_fit(cage, mesh, sigma=None, symmetry=None, lines=None, families=None, *, wavelength=None,
             energy="variation", rule=None, robust=True, level=2, rounds=ROUNDS, weight=None, turns=None,
             planes=True, seed=0, progress=None, highlights=None):
    """Fit `cage` (a `subd.Cage`, its control points near `mesh`) so its
    limit surface is the fairest the mesh's lumps allow.

    sigma       the lumps' RMS, mm (from a mirror mismatch, a family's
                residual); None: estimated here (`_estimate_noise`)
    wavelength  the lumps' wavelength, mm (their spectrum's knee); None:
                estimated here
    symmetry    objects (or dicts) with kind "mirror" | "axis", point,
                normal (the axis' direction). The mesh is fitted together
                with its images (independent lumps average: m images,
                sigma / sqrt(m)). Held exactly where the cage declares
                planes (`cage.mirrors` / `cage.mirror`, `_cage_planes`);
                where it declares none the report's note says the surface
                is symmetric only as far as the cage's layout allows.
                None with a cage that declares planes: those planes
    lines       feature lines (points, closed, kind, radius). The cage's
                creases (`cage.sharp`) stay creases; with a "crease"
                line, crease points within a cage edge of it are held on
                the line (a constraint, `LINE`) instead of drawn to the
                mesh's melted edge, and mesh within
                the line's `radius` (its melt) is not fitted
    families    regions with kind and params, labels per mesh face,
                project(points, region): data in a region that is not
                "freeform" is moved onto the ideal surface and counted
                as free of lumps
    energy      "variation" | "mcv" | "plate" | "bending" | "highlight".
                The last minimises the variation of reflection stripe
                direction and log spacing in local normal views. To target
                a soft 0.5 mm data residual use sigma=.5, rule="morozov".
    highlights  optional stripefield.Field for "variation" or "mcv".
                Adds the rate of change of angular reflection direction
                and spacing in a fixed orthographic view.
    rule        "cv" | "risk" | "discrepancy" | "morozov" (module
                docstring); None: "cv" with a symmetry, "risk" without
    robust      the energy as an L1 norm of the curvature variation
                (reweighted each round): a designed form's curvature
                changes at a few lines and hardly elsewhere, a heavy-
                tailed distribution of which the sum of squares is the
                wrong likelihood; the L1 norm lets a fillet stay tight
                while the skin beside it is faired
    planes      hold the control points inside a "plane" region in its
                plane (`_plane_basis`); False: the region is a target only
    weight      log10 of the weight relative to the data (trace ratio)
                to use as given: no search
    turns       images about an axis (default: as many as are a
                correlation length apart at the median radius, 12 at most)

    level       subdivisions for the data fit; if no regular spans
                remain at that level the energy uses level 2
    rounds      closest-point / reweighting rounds at most
    seed        of the mesh's samples and of the probes
    progress    called with a line of text each round

    Returns (cage, H, report): cage.V fitted (the same object), the
    `subd.Hierarchy` at `level`, and what was chosen and why: energy, rule,
    robust, sigma, wavelength, noise (how they were read), weight, lam,
    residual, expectedResidual, lumpsPassed, lumpsLeft, effectiveSamples,
    risk (the estimated RMS distance to the truth), images, symmetric
    ("exact" | "images" | "none"), unknowns (when exact), creases, folds,
    rounds, factorizations, repaired, trail (per round), curvatureVariation
    {before, after}, level, seconds, note (when something was not held)."""
    t0 = time.time()
    if energy not in ENERGIES or rule not in RULES + (None,):
        raise ValueError(f"energy in {ENERGIES}, rule in {RULES}")
    if highlights is not None:
        from .stripefield import Field
        if not isinstance(highlights, Field) or energy not in ("variation", "mcv"):
            raise ValueError("highlights requires a stripefield.Field and variation or mcv energy")
    sp = _sp()
    rng = np.random.default_rng(seed)
    H = subd.Hierarchy(cage, level)
    M = H.M
    nf = M.shape[0]
    creases = [ln for ln in (lines or []) if _get(ln, "kind") == "crease"]
    Z, c0, held = _symmetry_basis(cage, symmetry)
    exact = Z is not None
    if not symmetry and Z is not None:
        # a cage built symmetric says what the form's mirrors are
        symmetry = [dict(kind="mirror", point=p, normal=d) for _, p, d, _ in _cage_planes(cage, None)]
    axes = [s for s in (symmetry or []) if _get(s, "kind") == "axis"]
    if axes and turns is None:
        turns = 12
        if wavelength:
            p, d = np.asarray(_get(axes[0], "point"), float), np.asarray(_get(axes[0], "normal"), float)
            v = np.asarray(mesh.vertices) - p
            rad = float(np.median(np.linalg.norm(v - np.outer(v @ d, d) / (d @ d), axis=1)))
            # exp(-d^2 / (4 sigma_g^2)) is under 2% at d = 4 sigma_g = 2 wavelength / pi
            turns = int(np.clip(np.floor(2 * np.pi * rad / (2.0 * wavelength / np.pi)), 2, 12))
    # the images are fitted even where the cage holds the symmetry itself: the rows are the same ones
    # twice over, and the mismatch between the images is what the lumps are read from
    images = _isometries(symmetry, (), turns or 1)
    data = _Data(mesh, images, families, creases, max(min(4 * nf, 400_000) // len(images), nf), seed)
    side = _sides(symmetry, turns or 1, mesh.vertices) if len(images) > 1 else None
    if rule in (None, "cv"):
        # the held-out half decides where there is one (module docstring)
        rule = "cv" if side is not None else "risk"
    C = np.array(cage.V, float)
    flat = 0
    if planes:
        Z, c0, flat = _plane_basis(cage, H, M @ C, data, Z, c0, symmetry)
    if Z is not None:
        # start symmetric: the least-squares projection of the cage onto the symmetric ones
        u = sp.linalg.lsqr(Z, _v(C) - c0, atol=1e-12, btol=1e-12)[0]
        C = _m(Z @ u + c0)
    # the metric the energy is written in: the surface as it starts (module docstring)
    P0 = M @ C
    Lc, Ls, A, smooth = _fine_operators(H, P0)
    note = None
    if _collapsed(H, P0) and energy != "bending":
        # control points on top of each other (Instant Meshes leaves pillows of such faces on a rough
        # mesh): no metric there and none after a fit, which holds each point where it is along the
        # surface (measured: areas 1e-4 of the median after three rounds, the weight run off to 1e13).
        # The cage's own bending needs no metric; the cage is the thing to mend
        energy = "bending"
        note = "the cage has faces of no area: fitted with the cage's bending energy, not Class-A; mend the cage"
    repaired = 0
    while repaired < 2 and len(subd._folds(H, C)):
        # a start folded over is first laid on the data with the energy that needs no metric, at equal traces
        rd = _Round(H, C, data, A)
        S = _Solver(rd.Kd, *fairness_matrix(H, C, "bending")[:2], Z, c0)
        S.factor(0.0)
        C = _m(S.solve(_v(rd.Kd @ C + rd.load(rd.G1, rd.G2))))
        P0 = M @ C
        Lc, Ls, A, smooth = _fine_operators(H, P0)
        repaired += 1
    area = float(A.sum())
    X = _Exact(H, highlights=highlights) if energy in _NONLINEAR else None
    before = curvature_variation(H, C, X)
    R, coupled, f = fairness_matrix(H, C, energy, X=X)
    qw = None
    scale = None
    s = None if weight is None else float(weight)
    sigma_in, wavelength_in = sigma, wavelength
    how = "given"
    trail, factors, ev = [], 0, None
    for rnd in range(rounds):
        rng = np.random.default_rng(seed)       # the same probes every round: the rounds differ by the fit alone
        rd = _Round(H, C, data, A)
        if scale is None:           # the trace ratio of the data (no penalty rows) to the energy, once
            scale = _Solver(rd.Kd0, R, coupled, Z, c0).scale
        S = _Solver(rd.Kd, R, coupled, Z, c0, scale)
        b = _v(rd.Kd @ C + rd.load(rd.G1, rd.G2))

        def probe_left(z1, z2, step=1.0):
            D = _m(S.solve(_v(rd.load(z1[:, None] * rd.NP, z2[:, None] * rd.Nj)), affine=False))
            return rd.left(z1, z2, step * D)

        if (sigma_in is None or wavelength_in is None) and (rnd < READINGS or len(images) == 1):
            # the noise from the data, at the weight the last round chose (the first: equal traces). From
            # the fit's residual it is read every round: the reading falls as the reweighted energy stops
            # cutting the form's tight features (remote: kept from the third round it stayed at 0.57 mm
            # for 0.4 and the fit came out farther from the truth than the mesh). From the images' mismatch
            # the form cancels whatever the fit, and the reading is kept after READINGS
            res = None
            if len(images) == 1:
                S.factor(0.0 if s is None else s)
                res = rd.left(rd.g1, rd.g2, _m(S.solve(b if f is None else b + S.lam * f)) - C)[0]
            sigma, wavelength, how, _ = _estimate_noise(rd, rng, probe_left, res, sigma_in, wavelength_in)
        z1, z2 = rd.probes(wavelength, rng, PROBES)
        if rule == "cv":
            half, both, free = rd.folds(side)
            base = rd.Kd @ C
            cvw = np.concatenate([rd.w1 * both, rd.aX * free])
            cvw /= cvw.sum()
            # a block: a cage face with its images (the lowest fine point among a point's images names it)
            from scipy.spatial import cKDTree
            tree = cKDTree(rd.P)
            first = np.min([tree.query(rd.P @ Ri.T + ti)[1] for Ri, ti in images], axis=0)
            face = np.zeros(nf, int)
            face[H.G.reshape(len(H.G), -1)] = np.arange(len(H.G))[:, None]
            blocks = np.concatenate([face[first], face[first][rd.j]])
        n_eff = area / (2.0 * np.pi * (wavelength / (2.0 * np.pi)) ** 2)       # area / integral of the squared correlation
        cache = {}

        def at(sv):
            sv = round(float(sv), 3)
            if sv not in cache:
                S.factor(sv)
                Cn = _m(S.solve(b if f is None else b + S.lam * f))
                rho2 = rd.mean_square(*rd.left(rd.g1, rd.g2, Cn - C))
                phi = psi = 0.0
                extra = {}
                if rule == "cv":
                    # each half's fit against the other half, less a quarter of the two fits' squared
                    # distance (the half fit's variance over the whole fit's: module docstring)
                    m = {}
                    for h in (1, -1):
                        MD = M @ (_m(S.solve(_v(base + half[h]["load"]) + (0.0 if f is None else S.lam * f))) - C)
                        m[h] = (np.einsum("ij,ij->i", MD, rd.NP), np.einsum("ij,ij->i", MD[rd.j], rd.Nj))
                    # at a fine point both halves are held out in turn; a sample of one half is held out of its own
                    held = np.concatenate([0.5 * ((half[-1]["g1"] - m[1][0]) ** 2 + (half[1]["g1"] - m[-1][0]) ** 2),
                                           (rd.g2all - np.where(half[1]["own"], m[-1][1], m[1][1])) ** 2])
                    apart = np.concatenate([m[1][0] - m[-1][0], m[1][1] - m[-1][1]]) ** 2
                    J = float(cvw @ (held - 0.25 * apart))
                    extra = dict(cvRaw=float(cvw @ held), halfVariance=0.5 * float(cvw @ apart), field=held - 0.25 * apart)
                for k in range(z1.shape[1] if rule != "cv" else 0):
                    e1, e2 = probe_left(z1[:, k], z2[:, k])
                    phi += rd.mean_square(e1, e2) / z1.shape[1]
                    psi += rd.mean_square(z1[:, k] - e1, z2[:, k] - e2) / z1.shape[1]
                if rule == "cv":
                    pass
                elif rule == "risk":
                    J = rho2 + sigma ** 2 * (psi - phi)
                elif rule == "discrepancy":
                    J = rho2 - sigma ** 2 * phi * (1.0 + 2.0 * np.sqrt(2.0 / n_eff))
                else:
                    J = rho2 - sigma ** 2
                cache[sv] = dict(s=sv, C=Cn, rho2=rho2, phi=phi, psi=psi, J=J, lam=S.lam, **extra)
            return cache[sv]

        def objective(Cx, lam):
            v = _v(Cx)
            return float(v @ (S.Kd3 @ v) - 2.0 * (b @ v)) + lam * X.energy(Cx, energy, qw)

        if weight is not None:
            ev = at(s)
        else:
            grid = INITIAL_GRID if s is None else np.array([s - 0.5, s, s + 0.5])
            if rule in ("risk", "cv"):
                # the estimate is smooth and single-dipped in log weight: grid, then golden section to 0.1
                k = min(grid, key=lambda g: at(g)["J"])
                while k in (grid[0], grid[-1]) and abs(k) < 9:
                    grid = np.array([k - 1.0, k, k + 1.0]) if s is None else np.array([k - 0.5, k, k + 0.5])
                    k = min(grid, key=lambda g: at(g)["J"])
                step = grid[1] - grid[0]
                lo, hi = k - step, k + step
                g = 0.5 * (np.sqrt(5.0) - 1.0)
                x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
                while hi - lo > 0.2:
                    if at(x1)["J"] < at(x2)["J"]:
                        hi, x2 = x2, x1
                        x1 = hi - g * (hi - lo)
                    else:
                        lo, x1 = x1, x2
                        x2 = lo + g * (hi - lo)
                if rule == "cv":
                    at(CV_LIGHT)

                    def admissible(e):
                        # A shortened step has no held-out score of its own.
                        return (not len(subd._folds(H, e["C"]))
                                and objective(e["C"], e["lam"]) <= objective(C, e["lam"]))

                    # Compare the physical variation before robust weights downweight a spike.
                    variation = None if X is None else lambda V: X.energy(V, energy)
                    ev = _cv_choice(cache.values(), cvw, blocks, C, variation, admissible, at)
                else:
                    ev = min(cache.values(), key=lambda e: e["J"])
            else:
                # the smoothest fit the residual allows: the largest weight with J <= 0, bisected to 0.1
                lo, hi = (-5.0, 5.0) if s is None else (s - 1.0, s + 1.0)
                while at(lo)["J"] > 0 and lo > -9:
                    lo -= 1.0
                while at(hi)["J"] <= 0 and hi < 9:
                    lo, hi = hi, hi + 1.0
                while hi - lo > 0.1:
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if at(mid)["J"] <= 0 else (lo, mid)
                ev = at(lo)
        factors += S.factors
        step = 1.0
        if X is not None:
            # the round solved a model of the energy about C; the step is kept as far as the round's own
            # objective (the data's quadratic and the energy itself, not its model) falls along it
            o0 = objective(C, ev["lam"])
            while objective(C + step * (ev["C"] - C), ev["lam"]) > o0:
                step *= 0.5
                if step < 1.0 / 16:
                    step = 0.0
                    break
            ev["C"] = C + step * (ev["C"] - C)
            if step < 1.0:
                # at() scored the full Gauss-Newton proposal, not the move kept.
                ev["rho2"] = rd.mean_square(*rd.left(rd.g1, rd.g2, ev["C"] - C))
        move = float(np.abs(M @ (ev["C"] - C)).max())
        ds = np.inf if s is None or weight is not None else abs(ev["s"] - s)
        s, C = ev["s"], ev["C"]
        trail.append(dict(round=rnd, weight=s, residual=float(np.sqrt(ev["rho2"])), move=move, sigma=float(sigma),
                          wavelength=float(wavelength), step=step))
        if X is not None:
            trail[-1]["energy"] = X.energy(C, energy)
        if progress:
            progress(f"fair_fit round {rnd}: weight 1e{s:+.2f}, residual {np.sqrt(ev['rho2']):.3f} mm, moved {move:.3f} mm (step {step:g}), sigma {sigma:.3f} wavelength {wavelength:.2f}")
        # settled: the weight to the search's own step and the surface to a tenth of the lumps
        if rnd >= 1 and (ds <= 0.1 or weight is not None) and move < 0.1 * sigma:
            break
        if X is not None and (rule == "cv" and weight is None or 10.0 ** s > np.sqrt(np.finfo(float).eps)):
            # CV can revisit the whole grid after a negligible weight,
            # so its next round still needs a current model.
            # (below that weight the energy's rows are lost in the rounding of the data's, by their traces:
            # the model is left as it is; an 800-quad cage spends a second a round on it)
            # the next round's model: the energy linearised about the surface as it now is, each Gauss
            # point's rows weighted by 1 / |its curvature variation| when robust (the L1 norm, reweighted)
            if robust:
                if energy == "highlight":
                    x = np.linalg.norm(X._highlight(X.derivs(C))[0], axis=1)
                elif highlights is not None:
                    D = X.derivs(C)
                    area = np.linalg.norm(np.cross(D[:, 0], D[:, 1]), axis=1)
                    rows = variation_residual(D, energy, 1/area, highlights=highlights)
                    x = np.linalg.norm(rows, axis=1)
                else:
                    va, vh = X.measures(C)[:2]
                    x = np.sqrt(vh if energy == "mcv" else va)
                qw = 1.0 / np.maximum(x / max(float(np.median(x)), 1e-300), 1e-3)
                qw /= qw.mean()
            R, coupled, f = fairness_matrix(H, C, energy, qw, X)
    unfolded = 0
    if weight is None and len(subd._folds(H, C)):
        rd_c = _Round(H, C, data, _fine_operators(H, M @ C)[2])         # the data's pairs at the surface as it ended
        C, unfolded = _unfold(H, C, rd_c.Kd, rd_c.Kd @ C + rd_c.load(rd_c.G1, rd_c.G2), Z)
    if rule == "cv" or step < 1.0:
        # CV skipped the probes even when the weight was supplied. A shortened
        # step passes only that fraction of each probe's fitted displacement.
        if weight is None:
            S.factor(ev["s"])
            factors += 1
        ev["phi"] = ev["psi"] = 0.0
        for k in range(z1.shape[1]):
            e1, e2 = probe_left(z1[:, k], z2[:, k], step)
            ev["phi"] += rd.mean_square(e1, e2) / z1.shape[1]
            ev["psi"] += rd.mean_square(z1[:, k] - e1, z2[:, k] - e2) / z1.shape[1]
    cage.V = C
    H.folds = int(len(subd._folds(H, C)))
    after = curvature_variation(H, C, X)
    report = dict(
        energy=energy, rule=rule if weight is None else "given", robust=bool(robust and X is not None),
        sigma=float(sigma), wavelength=float(wavelength), noise=how, weight=float(s), lam=float(ev["lam"]),
        residual=float(np.sqrt(ev["rho2"])), expectedResidual=float(sigma * np.sqrt(ev["phi"])),
        lumpsPassed=float(ev["psi"]), lumpsLeft=float(ev["phi"]), effectiveSamples=float(n_eff),
        risk=float(np.sqrt(max(ev["rho2"] + sigma ** 2 * (ev["psi"] - ev["phi"]), 0.0))),
        images=len(images), symmetric="exact" if exact else ("images" if len(images) > 1 else "none"),
        creases=int(cage.crease.sum()), folds=H.folds, rounds=len(trail), factorizations=int(factors),
        repaired=repaired, unfolded=unfolded, trail=trail, curvatureVariation=dict(before=before, after=after), level=level,
        seconds=round(time.time() - t0, 2))
    if highlights is not None:
        report["highlightStrength"] = highlights.strength
    if "cvRaw" in ev:
        report.update(cv=float(ev["J"]), cvRaw=float(ev["cvRaw"]), halfVariance=float(ev["halfVariance"]))
    for e in trail:
        e.pop("field", None)
    if note:
        report["note"] = note
    elif symmetry and not exact:
        report["note"] = ("the cage declares no symmetry (cage.mirror): fitted to the mesh and its "
                          f"{len(images) - 1} images, symmetric only as far as the cage's layout allows")
    if Z is not None:
        report["unknowns"] = int(Z.shape[1])
    report["planePoints"] = int(flat)
    return cage, H, report
