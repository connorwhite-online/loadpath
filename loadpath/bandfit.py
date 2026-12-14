"""
The fairest face inside a hard band round the samples.

A face fitted to a lumpy skin by least squares (with or without a soft
band) follows the lumps: on the CarConcept skin every face of the six-face
coarse layout and every one of 191 faces laid on a closed line network
fails the wiggle check (2026-12-14), the faces read the source to 0.07 mm
past the fine surface's own miss, and the 0.15 mm correlated lumps of the
sealed skin are what their combs turn on. A face that reads the samples
no closer than the noise does not need to follow them at all: within the
noise's own p99 band any surface is as good a reading of the skin as any
other, and among those the designer's choice is the fairest.

So, per face (a cubic B-spline over its own knots, as subdlayout writes
it): minimise the curvature-variation energy, the integrated squared third
derivative along both parameter directions (third divided differences of
the poles at their Greville abscissae, weighted by span length: the
`fairfit` energy written on the control net), subject to every sample's
offset along the face's normal staying within +-band, with the outer
`HOLD` rows of poles fixed (each side's own row and the ribbon row the
layout made for G1 with its neighbour). The tangential motion of each
pole is held by a small penalty (the parameterisation, not the shape).
It is a convex quadratic program, solved by ADMM (the OSQP splitting:
one sparse factorisation, then projections onto the band), no new
dependency.

`band`: the noise's p99, 2.576 sigma of the measured lump size
(resurface's sigma), not a fixed number: what the skin itself cannot
tell apart.

A sample the face already misses by more than the band (a crisp lip no
smooth face reaches) keeps its own miss as its limit, so standing still is
always feasible.

Checked against: a bump plus 0.1 mm ripple on a plane (tests/test_bandfit.py:
the ripple is removed, every sample stays in the band, the energy falls to
the clean bump's). On CarConcept (2026-12-14, band 0.39 = 2.576 x the
measured 0.152 sigma) it does NOT pass the wiggle check, and the reason is
not the interior: six-face layout, energy /12, source p99 0.49 -> about
equal, extrema 20-27 -> 20-25, unchanged at a 5 mm band (whole-side faces
cross the body's own shoulders and arches); 181-189 faces laid on the
linenet network, 15 -> 14 extrema at 0.39 mm and 13 with the interior
entirely free. The faces' edges are fair as space curves (median 2
extrema) but their normal curvature along the edge has a median of 8: the
held G1 ribbon row carries S's normal-field ripple into every face. This
fit is the interior half; the edges need a fair normal field.

Assumed: the face's own normals at the samples are the offset direction
(linearised about the starting face, one Gauss-Newton step; the band is
small against the face's radii of curvature).
"""
from __future__ import annotations

import time

import numpy as np

HOLD = 2              # pole rows held at each side: the side's row and its G1 ribbon row (subdlayout)
TANGENT = 1e-6        # penalty on a pole's motion along the face (relative to the energy's scale)
RHO = 1.0             # ADMM penalty (relative)
ITERS = 4000
PROGRESS = False
EPS = 1e-2            # ADMM stopping, relative to the band


def _sp():
    import scipy.sparse as sp
    return sp


def _greville(br):
    from .subdlayout import _knots
    g = _knots(br)
    return (g[1:-3] + g[2:-2] + g[3:-1]) / 3.0


def _divided(x, order):
    """Divided differences of `order` on points x: (len(x) - order, len(x)) sparse, with each row scaled
    by sqrt of its span (so the squared sum integrates)."""
    sp = _sp()
    n = len(x)
    D = sp.identity(n, format="csr")
    for k in range(1, order + 1):
        m = n - k
        h = x[k:] - x[:-k]
        Dk = sp.diags([-1.0 / h, 1.0 / h], [0, 1], shape=(m, m + 1))
        D = (Dk @ D).tocsr()
    w = np.sqrt(np.maximum(x[order:] - x[:-order], 1e-12) / order)
    return sp.diags(w) @ D


def energy(bu, bv):
    """Third divided differences along u and along v of a (mu x mv) net, as one sparse operator on the
    flattened poles (row-major, u outer)."""
    sp = _sp()
    gu, gv = _greville(bu), _greville(bv)
    mu, mv = len(gu), len(gv)
    Du = _divided(gu, 3) * float(np.ptp(gv) / max(mv - 1, 1)) ** 0.5
    Dv = _divided(gv, 3) * float(np.ptp(gu) / max(mu - 1, 1)) ** 0.5
    return sp.vstack([sp.kron(Du, sp.identity(mv)), sp.kron(sp.identity(mu), Dv)]).tocsr()


def evaluate(surface, u, v, d=(0, 0)):
    from .subdlayout import _ddesign, _design, _rowkron
    _, C, bu, bv = surface

    def basis(br, x, k):
        if k == 0:
            return _design(br, x)
        return _ddesign(br, x)
    A = _rowkron(basis(bu, u, d[0]), basis(bv, v, d[1]))
    return A @ C.reshape(-1, 3), A


def project(surface, X, n=200):
    """Parameters (u, v) and distances of points X on the face: nearest grid point, then Gauss-Newton."""
    from scipy.spatial import cKDTree
    _, C, bu, bv = surface
    us, vs = np.linspace(bu[0], bu[-1], n), np.linspace(bv[0], bv[-1], n)
    U, V = np.meshgrid(us, vs, indexing="ij")
    G = evaluate(surface, U.ravel(), V.ravel())[0]
    d, i = cKDTree(G).query(X)
    u, v = U.ravel()[i].copy(), V.ravel()[i].copy()
    for _ in range(4):
        S = evaluate(surface, u, v)[0]
        Su = evaluate(surface, u, v, (1, 0))[0]
        Sv = evaluate(surface, u, v, (0, 1))[0]
        r = X - S
        a, b, c = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
        p, q = (Su * r).sum(1), (Sv * r).sum(1)
        det = np.maximum(a * c - b * b, 1e-300)
        u = np.clip(u + (c * p - b * q) / det, bu[0], bu[-1])
        v = np.clip(v + (a * q - b * p) / det, bv[0], bv[-1])
    S = evaluate(surface, u, v)[0]
    return u, v, np.linalg.norm(X - S, axis=1)


def _admm(P, q, A, lo, hi, x0, rho, iters, eps):
    """min 1/2 x'Px + q'x s.t. lo <= Ax <= hi: OSQP's splitting with its adaptive rho (relative residuals)."""
    sp = _sp()
    from scipy.sparse.linalg import splu
    sigma = 1e-6 * max(P.diagonal().max(), 1e-30)
    AtA = (A.T @ A).tocsc()
    I = sp.identity(P.shape[0], format="csc")

    def factor(r):
        return splu((P + sigma * I + r * AtA).tocsc())

    lu = factor(rho)
    x = x0.copy()
    z = np.clip(A @ x, lo, hi)
    y = np.zeros(A.shape[0])
    it = 0
    for it in range(iters):
        x = lu.solve(sigma * x - q + A.T @ (rho * z - y))
        Ax = A @ x
        z = np.clip(Ax + y / rho, lo, hi)
        y = y + rho * (Ax - z)
        if it % 25 == 0:
            Px, Aty = P @ x, A.T @ y
            pri = np.abs(Ax - z).max()
            dua = np.abs(Px + q + Aty).max()
            pn = max(np.abs(Ax).max(), np.abs(z).max(), 1e-30)
            dn = max(np.abs(Px).max(), np.abs(Aty).max(), np.abs(q).max(), 1e-30)
            if PROGRESS and it % 200 == 0:
                print("admm", it, pri, dua / dn, rho, flush=True)
            if pri <= eps and dua <= eps * dn:
                break
            ratio = np.sqrt((pri / pn) / max(dua / dn, 1e-30))
            if ratio > 5 or ratio < 0.2:
                rho = float(np.clip(rho * ratio, 1e-12, 1e12))
                lu = factor(rho)
    return x, it + 1


def fair_face(surface, X, band, hold=HOLD, uv=None):
    """The fairest face inside +-band of the samples X (n, 3) along its own normals: (surface, report)."""
    sp = _sp()
    t0 = time.time()
    kind, C, bu, bv = surface
    mu, mv = C.shape[:2]
    if uv is None:
        u, v, _ = project(surface, X)
    else:
        u, v = uv
    S, A = evaluate(surface, u, v)
    Su = evaluate(surface, u, v, (1, 0))[0]
    Sv = evaluate(surface, u, v, (0, 1))[0]
    N = np.cross(Su, Sv)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
    free = np.zeros((mu, mv), bool)
    free[hold:mu - hold, hold:mv - hold] = True
    fi = np.flatnonzero(free.ravel())
    nf = len(fi)
    C0 = C.reshape(-1, 3)
    # unknowns: the free poles' moves, xyz interleaved
    Af = A[:, fi]
    # offset of each sample along its normal: n . (A (C0 + d) - X)
    G = sp.hstack([sp.diags(N[:, k]) @ Af for k in range(3)]).tocsr()        # (n, 3 nf), blocks x, y, z
    r0 = ((S - X) * N).sum(1)
    D = energy(bu, bv)
    Df = D[:, fi]
    Dx = sp.block_diag([Df, Df, Df]).tocsr()
    c0 = np.concatenate([D @ C0[:, k] for k in range(3)])
    P = (Dx.T @ Dx).tocsr()
    q = Dx.T @ c0
    # the poles' own normals (the face's at their Greville points): motion along the face is penalised
    gu, gv = np.meshgrid(_greville(bu), _greville(bv), indexing="ij")
    gu, gv = gu.ravel()[fi], gv.ravel()[fi]
    Nu = np.cross(evaluate(surface, gu, gv, (1, 0))[0], evaluate(surface, gu, gv, (0, 1))[0])
    Nu /= np.maximum(np.linalg.norm(Nu, axis=1, keepdims=True), 1e-300)
    scale = max(P.diagonal().mean(), 1e-30)
    Tm = sp.lil_matrix((3 * nf, 3 * nf))
    blocks = np.eye(3)[None] - Nu[:, :, None] * Nu[:, None, :]               # I - n n'
    for a in range(3):
        for b in range(3):
            Tm += sp.csr_matrix((blocks[:, a, b], (a * nf + np.arange(nf), b * nf + np.arange(nf))),
                                shape=(3 * nf, 3 * nf))
    P = (P + TANGENT * scale * Tm.tocsr() + 1e-9 * scale * sp.identity(3 * nf)).tocsr()
    # hard band, in units of the band
    # a sample the face already misses by more than the band keeps its miss as its own limit, so
    # standing still is always feasible (crisp lips a smooth face cannot reach)
    lo = (np.minimum(-band, -np.abs(r0)) - r0) / band
    hi = (np.maximum(band, np.abs(r0)) - r0) / band
    Gs = G / band
    x, iters = _admm(P, q, Gs, lo, hi, np.zeros(3 * nf), rho=RHO * scale, iters=ITERS, eps=EPS)
    d = np.stack([x[:nf], x[nf:2 * nf], x[2 * nf:]], 1)
    Cn = C0.copy()
    Cn[fi] += d
    Cn = Cn.reshape(C.shape)
    off = r0 + G @ x
    rep = dict(samples=len(X), poles=int(mu * mv), free=nf, iterations=iters, band=float(band),
               offsetMax=float(np.abs(off).max()), offsetP99=float(np.percentile(np.abs(off), 99)),
               energy=(float(np.sum((D @ C0) ** 2)), float(np.sum((D @ Cn.reshape(-1, 3)) ** 2))),
               seconds=round(time.time() - t0, 2))
    return (kind, Cn, bu, bv), rep
