"""
Large deflection and buckling, for parts that are meant to bend.

Everything in fem.py is linear: stiffness fixed at the undeformed shape,
strains small. That is right for a bracket and wrong for a TPU finger that
curls 60 degrees, a flexure hinge, a snap fit or a slender strut near
buckling. This module adds the two analyses those parts need, on the same
voxel hex mesh:

- `solve_nonlinear`: geometrically nonlinear static analysis. Total
  Lagrangian 8-node hexahedra (2x2x2 Gauss), a hyperelastic material
  (compressible neo-Hookean by default, St. Venant-Kirchhoff on request:
  both reduce to fem.py's linear element at small strain), and Newton's
  method on the residual with the full tangent (material + geometric
  stiffness). Load is applied in increments that grow when Newton converges
  quickly and halve when it does not; a Newton update that would turn a
  cell inside out is halved instead of failing the step. Elements are
  built by a compiled kernel on all cores (nlkernel.py). Loads are dead (they keep their
  direction as the part deforms). Supports can be pushed instead of loaded
  (`prescribed`), which follows a part through a snap-through that load
  control cannot pass, and reports the force it takes (`reaction`).
- `linear_buckling`: the classic eigenvalue estimate. Solve the linear
  problem, build the geometric stiffness of its stresses, and find load
  factors lambda with (K + lambda K_sigma) phi = 0. lambda < 1 means the
  load buckles the part; the modes say how.

Contact (contact.py: rigid planes, spheres, cylinders and boxes, fixed or
moving with the load, and the part's surface on itself) and tendons
(cables through guides at a tension, or wound in by a servo) go in as
`contact=` and `tendons=`; both follow the deformed part.
`large_deflection_report` runs all of it from a field graph's
`largeDeflection` block.

`verify_mechanism` puts both behind one call for a compliant mechanism
design from mechanism.py: the solid cells of the result, the real input
force, and the output's travel compared with what the linear model
promised.

Plain linear hexahedra are stiff in bending (shear locking): one or two
cells across a flexure overestimate its stiffness badly. As in fem.py, the
element carries Wilson's nine incompatible bubble modes, here as an enhanced
displacement gradient (Simo-Armero) condensed element by element at each
Newton iteration, which removes the locking; at small strain it is fem.py's
linear element exactly. `element="plain"` (or LOADPATH_HEX8=plain) gives the
old trilinear element. mechanism_nl.py's optimizer still uses the plain one. Validation against the elastica and Euler's column is in
tests/test_nonlinear.py.

Units as everywhere in loadpath: mm, N, MPa.
"""
from __future__ import annotations

import atexit
import os
import queue
import sys
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from .fem import CORNERS, HexMesh, Solver, Stiffness, _hex8_parts, hex8_element, von_mises

__all__ = ["NonlinearResult", "BucklingResult", "Tendon", "nodes_near", "solve_nonlinear", "linear_buckling", "stroke_mechanism",
           "large_deflection_report",
           "solid_submesh", "verify_mechanism"]

# Above this many dofs the Newton steps use CG + AMG instead of a direct
# factorization (SuperLU's fill on 3D hex meshes grows fast: 1.5 s at 20k
# dofs, 9 s at 40k). CG needs the tangent positive definite, so there a load
# step that lands on an unstable state is cut back, and the stability check
# runs LOBPCG with the multigrid preconditioner instead of shift-invert.
DIRECT_MAX_DOF = 30_000
# With PARDISO (pypardiso, loadpath[fast] / [crosscheck]) the factorization
# stays direct up to this size: its nested-dissection, threaded Cholesky
# factors a 48k-dof push pad in ~1 s where CG + AMG took 2.5-8 s a solve
# (a thin TPU skin at E x^3 next to solid cells is a hard contrast for
# AMG), and a direct factor also gives the stability check shift-invert
# and the branch switch (walk_off), which CG cannot do.
PARDISO_MAX_DOF = 400_000
# and from this size: a hex8 bar's tangent, factored and solved once on a
# 4-core box: 384 dofs 1.4 ms SuperLU, 2.2 PARDISO; 1,500 dofs 8.5 and 5.6;
# 4,900 dofs 109 and 23; 26,000 dofs 3,860 and 199 (symmetric or not, both
# to 1e-13).
PARDISO_MIN_DOF = 1_500
# Step control. A step that converged in at most GROW_NEWTON iterations
# (assemblies, the converged one included) lets the next one grow 1.5x.
# A retry with line search (after plain Newton failed a contact step) that
# has not halved its best residual in STALL_NEWTON iterations is chattering
# (contacts switching on and off) and gives up the step: a shorter step is
# cheaper than more iterations. (Plain Newton gets its full max_newton: a
# contact plateau of ten or more iterations often ends in convergence.)
GROW_NEWTON = 6
STALL_NEWTON = 8
_CHUNK = 1024   # elements per batch: big enough to vectorize, small enough to stay in cache
_VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]   # fem.py order: xx yy zz xy yz zx
_VI = np.array([p[0] for p in _VOIGT])
_VJ = np.array([p[1] for p in _VOIGT])


def _dn(xi, eta, zeta):
    """Shape function gradients (8, 3) of the unit cube at a natural point."""
    s = 2.0 * CORNERS - 1.0
    dn = np.empty((8, 3))
    dn[:, 0] = 0.25 * s[:, 0] * (1 + eta * s[:, 1]) * (1 + zeta * s[:, 2])
    dn[:, 1] = 0.25 * s[:, 1] * (1 + xi * s[:, 0]) * (1 + zeta * s[:, 2])
    dn[:, 2] = 0.25 * s[:, 2] * (1 + xi * s[:, 0]) * (1 + eta * s[:, 1])
    return dn


_G = 1.0 / np.sqrt(3.0)
_GAUSS = [_dn(a, b, c) for a in (-_G, _G) for b in (-_G, _G) for c in (-_G, _G)]
_CENTER = _dn(0.0, 0.0, 0.0)


def _lame(nu):
    return nu / ((1 + nu) * (1 - 2 * nu)), 1.0 / (2 * (1 + nu))   # at E = 1


def _linear_stress(eps, nu):
    """Stress (m, 3, 3) of symmetric strains eps (m, 3, 3) at unit modulus:
    isotropic for a Poisson's ratio, transversely isotropic for a
    fem.Layered (FDM parts; _lame alone can't take one)."""
    from .fem import Layered

    if isinstance(nu, Layered):
        c = nu.c()
        v = np.stack([eps[:, 0, 0], eps[:, 1, 1], eps[:, 2, 2],
                      2 * eps[:, 0, 1], 2 * eps[:, 1, 2], 2 * eps[:, 2, 0]], axis=1)
        sv = v @ c.T
        s = np.empty_like(eps)
        for a, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
            s[:, i, j] = s[:, j, i] = sv[:, a]
        return s
    lam, mu = _lame(nu)
    return lam * np.trace(eps, axis1=1, axis2=2)[:, None, None] * _I3 + 2 * mu * eps


_I3 = np.eye(3)
# Products of shape function gradients at each Gauss point, for the tangent
# as one matrix product: W[g][(l, n), (a, b)] = dN_a/dX_l dN_b/dX_n (unit cube).
_W = np.stack([np.einsum("al,bn->lnab", g, g).reshape(9, 64) for g in _GAUSS])
# The incompatible-mode element: three more "nodes" whose rows are the
# gradients of the bubbles 1 - xi_m^2 on the unit cube (-4 xi_m along axis m;
# fem._b_bubble's modes), so their amplitudes alpha (3 modes x 3 components)
# enter F like nodal displacements.
_GAUSS_IM = [np.vstack([dn, np.diag(-4.0 * np.array(p))]) for dn, p in
             zip(_GAUSS, [(a, b, c) for a in (-_G, _G) for b in (-_G, _G) for c in (-_G, _G)])]
_W_IM = np.stack([np.einsum("al,bn->lnab", g, g).reshape(9, 121) for g in _GAUSS_IM])


def _material(F, nu, kind):
    """2nd Piola-Kirchhoff stress S (m, 3, 3) and the material tangent
    dS/dE as a 4th-order tensor (m, 3, 3, 3, 3), at unit modulus."""
    lam, mu = _lame(nu)
    C = np.einsum("mki,mkj->mij", F, F)
    if kind == "svk":
        E = 0.5 * (C - _I3)
        tr = np.trace(E, axis1=1, axis2=2)
        S = lam * tr[:, None, None] * _I3 + 2 * mu * E
        A = (lam * np.einsum("ij,kl->ijkl", _I3, _I3)
             + mu * (np.einsum("ik,jl->ijkl", _I3, _I3) + np.einsum("il,jk->ijkl", _I3, _I3)))
        return S, np.broadcast_to(A, (len(F), 3, 3, 3, 3))
    J = np.linalg.det(F)
    lnJ = np.log(np.maximum(J, 1e-12))
    Ci = np.linalg.inv(C)
    S = mu * (_I3 - Ci) + (lam * lnJ)[:, None, None] * Ci
    a = Ci[:, :, None, :, None] * Ci[:, None, :, None, :]           # Ci_ik Ci_jl
    A = lam * Ci[:, :, :, None, None] * Ci[:, None, None, :, :] \
        + (mu - lam * lnJ)[:, None, None, None, None] * (a + a.transpose(0, 1, 2, 4, 3))
    return S, A


def _gauss_terms(ux, grads, wmat, h, nu, kind, tangent):
    """Internal force (m, 3n) and tangent (m, 3n, 3n) at unit modulus for
    elements with generalized displacements ux (m, n, 3), whose deformation
    gradient at Gauss point g is I + sum_a ux_a (x) grads[g][a] / h, and the
    smallest volume ratio J seen at a Gauss point.

    With P = F S the first Piola-Kirchhoff stress, f_ai = sum_g w P_il G_al,
    and the tangent is K_aibj = sum_g w G_al Q_iljn G_bn with
    Q_iljn = F_ik A_klpn F_jp + S_ln delta_ij (material + geometric): a
    (m*9, 9) x (9, n^2) matrix product per Gauss point instead of 3n x 3n
    products per element (all eight stacked into one)."""
    m, n = ux.shape[:2]
    w = h ** 3 / 8.0
    fint = np.zeros((m, n, 3))
    qall = np.empty((m, 9, 8, 9)) if tangent else None
    jmin = np.inf
    for g, dn0 in enumerate(grads):
        dn = dn0 / h
        F = _I3 + np.einsum("mai,aj->mij", ux, dn)
        jmin = min(jmin, float(np.linalg.det(F).min()))
        S, A = _material(F, nu, kind)
        P = F @ S
        fint += w * (P @ dn.T).transpose(0, 2, 1)
        if tangent:
            fa = (F @ A.reshape(m, 3, 27)).reshape(m, 3, 3, 3, 3)
            Q = np.einsum("milpn,mjp->mijln", fa, F, optimize=True)
            Q += _I3[None, :, :, None, None] * S[:, None, None, :, :]
            qall[:, :, g, :] = Q.reshape(m, 9, 9)
    kt = None
    if tangent:
        kq = qall.reshape(m * 9, 72) @ (wmat.reshape(72, n * n) * (w / h ** 2))
        kt = kq.reshape(m, 3, 3, n, n).transpose(0, 3, 1, 4, 2).reshape(m, 3 * n, 3 * n)
    return fint.reshape(m, 3 * n), kt, jmin


def _element(ue, h, nu, kind, tangent, alpha=None):
    """Internal force (m, 24) and tangent (m, 24, 24) at unit modulus for
    elements with nodal displacements ue (m, 8, 3), and the smallest volume
    ratio J seen at a Gauss point (<= 0 means an element turned inside out).

    alpha None: the plain trilinear hexahedron. Otherwise (m, 3, 3), the
    amplitudes of the nine incompatible modes (fem.hex8_element's bubbles,
    here as an enhanced displacement gradient, Simo-Armero): the element
    takes one local Newton step on them, condenses them out, and returns
    (fint, kt, jmin, alpha_new, R_alpha (m, 9)). fint is the condensed
    residual R_u - K_ua K_aa^-1 R_a, i.e. R_u at alpha_new to first order,
    so the global Newton on u stays quadratic. At u = 0 the condensed
    tangent is fem.py's linear incompatible-mode element exactly."""
    if alpha is None:
        return _gauss_terms(ue, _GAUSS, _W, h, nu, kind, tangent)
    m = len(ue)
    ux = np.concatenate([ue, alpha], axis=1)               # (m, 11, 3)
    fx, kx, jmin = _gauss_terms(ux, _GAUSS_IM, _W_IM, h, nu, kind, True)
    ru, ra = fx[:, :24], fx[:, 24:]
    kua, kaa = kx[:, :24, 24:], kx[:, 24:, 24:]
    sol = np.linalg.solve(kaa, np.concatenate([ra[:, :, None], kua.transpose(0, 2, 1)], axis=2))
    da, kaa_kau = sol[:, :, 0], sol[:, :, 1:]
    fint = ru - np.einsum("mij,mj->mi", kua, da)
    kt = kx[:, :24, :24] - kua @ kaa_kau if tangent else None
    alpha_new = alpha - da.reshape(m, 3, 3)
    return fint, kt, jmin, alpha_new, ra, kaa_kau


def _assemble(stiff, u, mod, nu, kind, tangent=True, alpha=None, coupling=None):
    """Global internal force and tangent; with alpha (n_elem, 3, 3), the
    incompatible-mode element, also (alpha_new, |R_alpha|) with R_alpha
    weighted by the element moduli as the forces are."""
    mesh = stiff.mesh
    from . import nlkernel
    if nlkernel.available():
        grads = np.stack(_GAUSS_IM if alpha is not None else _GAUSS)
        fe, ke, jm, a_new, ra, cpl = nlkernel.elements(u, mesh.edof, alpha, mod, mesh.pitch, nu, kind, tangent, grads)
        fint, data = nlkernel.scatter(mesh.n_dof, stiff.nnz, stiff._slots, mesh.edof, fe, ke, tangent)
        k = stiff.finish(data) if tangent else None
        jmin = float(jm.min()) if len(jm) else np.inf
        if alpha is None:
            return fint, k, jmin
        if coupling is not None:
            coupling[:] = cpl
        return fint, k, jmin, a_new, float(np.sqrt(((ra * mod[:, None]) ** 2).sum()))
    fint = np.zeros(mesh.n_dof)
    data = np.zeros(stiff.nnz) if tangent else None
    jmin = np.inf
    a_new = None if alpha is None else np.empty_like(alpha)
    ra2 = 0.0
    for s in range(0, mesh.n_elem, _CHUNK):
        el = np.arange(s, min(s + _CHUNK, mesh.n_elem))
        edof = mesh.edof[el]
        ue = u[edof].reshape(-1, 8, 3)
        me = mod[el]
        if alpha is None:
            fe, ke, j = _element(ue, mesh.pitch, nu, kind, tangent)
        else:
            fe, ke, j, a_new[el], ra, cpl = _element(ue, mesh.pitch, nu, kind, tangent, alpha[el])
            if coupling is not None:
                coupling[el] = cpl
            ra2 += float(((ra * me[:, None]) ** 2).sum())
        jmin = min(jmin, j)
        np.add.at(fint, edof.ravel(), (fe * me[:, None]).ravel())
        if tangent:
            stiff.add_elements(data, ke * me[:, None, None], el)
    k = stiff.finish(data) if tangent else None
    if alpha is None:
        return fint, k, jmin
    return fint, k, jmin, a_new, np.sqrt(ra2)


def nested_dissection(node_ijk: np.ndarray, leaf: int = 64) -> np.ndarray:
    """A fill-reducing order of a hex grid's nodes (integer coordinates
    node_ijk): split at the median plane across the longest extent, number
    each half the same way, then the plane. Nodes on either side of a plane
    share no element, so the plane is a separator however the part winds;
    on 3D grids this is the order direct solvers want (fill ~n^4/3)."""
    ijk = np.asarray(node_ijk)
    out = []
    stack = [(np.arange(len(ijk)), False)]
    while stack:
        idx, done = stack.pop()
        if done or len(idx) <= leaf:
            out.append(idx)
            continue
        p = ijk[idx]
        lo, hi = p.min(0), p.max(0)
        ax = int(np.argmax(hi - lo))
        v = p[:, ax]
        mid = min(max(int(np.median(v)), int(lo[ax]) + 1), int(hi[ax]))
        if hi[ax] - lo[ax] < 2:
            out.append(idx)
            continue
        # post-order: first half, second half, then the separator
        stack.append((idx[v == mid], True))
        stack.append((idx[v > mid], False))
        stack.append((idx[v < mid], False))
    return np.concatenate(out)


class _MixedLU:
    """Solves with a symmetric positive (semi)definite K from a single
    precision LU of its Jacobi-scaled form in nested-dissection order, used
    as the preconditioner of CG on the double precision K: CG converges in a
    handful of iterations to RTOL of the right-hand side, so the answers are
    double precision ones, from half the factor's memory. If the single
    precision factor will not do (non-finite, or CG stalls on a nearly
    singular K) it falls back to the double precision factor."""

    RTOL = 1e-12
    MAXITER = 60

    def __init__(self, k, node_ijk):
        self.k = k.tocsr()
        dg = self.k.diagonal()
        self.d = 1.0 / np.sqrt(np.where(dg > 0, dg, 1.0))
        dd = sp.diags(self.d)
        self.ks = (dd @ self.k @ dd).tocsr()
        nodes = nested_dissection(node_ijk)
        self.perm = (3 * nodes[:, None] + np.arange(3)).ravel()
        kp = self.ks[self.perm][:, self.perm].tocsc().astype(np.float32)
        self.lu = splu(kp, permc_spec="NATURAL", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        del kp
        self.lu64 = None
        self.last_iters = 0

    def _precond(self, r):
        y = np.empty(len(r))
        y[self.perm] = self.lu.solve(np.asarray(r, np.float32)[self.perm])
        return y

    def _fallback(self):
        if self.lu64 is None:
            self.lu = None
            kp = self.ks[self.perm][:, self.perm].tocsc()
            self.lu64 = splu(kp, permc_spec="NATURAL", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        return self.lu64

    def _one(self, b):
        from scipy.sparse.linalg import cg

        rhs = self.d * b
        if self.lu64 is None:
            m = LinearOperator(self.ks.shape, matvec=self._precond, dtype=float)
            count = [0]
            with np.errstate(all="ignore"):
                y, info = cg(self.ks, rhs, rtol=self.RTOL, maxiter=self.MAXITER, M=m,
                             callback=lambda _: count.__setitem__(0, count[0] + 1))
            self.last_iters = count[0]
            if info == 0 and np.all(np.isfinite(y)):
                return self.d * y
        y = np.empty(len(b))
        y[self.perm] = self._fallback().solve(rhs[self.perm])
        return self.d * y

    def solve(self, b):
        b = np.asarray(b, float)
        if b.ndim == 1:
            return self._one(b)
        return np.column_stack([self._one(b[:, j]) for j in range(b.shape[1])])


def _splu(k, node_ijk=None):
    """Solves with a symmetric-pattern K (`.solve`). With the grid's node
    coordinates (dofs 3 per node, node-major): _MixedLU, nested-dissection
    order and a single precision factor refined by CG. Wall bracket with
    fasteners, constrained grid, near-full box the search's design
    warm-starts (292k dofs): double precision LU in minimum degree order
    took the run past 13 GB, nested dissection alone 6.2 GB / 208 s.
    On a 128k-dof design: minimum degree 6.4 GB / 136 s, nested dissection
    2.1 GB / 36 s, mixed 1.4 GB / 21 s. Without coordinates: LU in minimum
    degree order on A^T + A, no pivoting off the diagonal."""
    if node_ijk is not None and k.shape[0] == 3 * len(node_ijk):
        return _MixedLU(k, node_ijk)
    return splu(k.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})


def _have_pardiso():
    try:
        import pypardiso  # noqa: F401
    except ImportError:
        return False
    return True


_KERNELS_STARTED = False


def mkl_threads(solver) -> int:
    """Give PARDISO the run's cores on the calling thread. loadpath sets
    MKL_NUM_THREADS=1 at import (for BLAS; see __init__.py), which left every
    PARDISO factor and solve on one core: the constrained method's buckling
    factor of the wrist yoke (395k dofs) took 42.7 s, 12.7 s on 4 threads.
    The budget is LOADPATH_THREADS (evals and the study's worker split set
    it), else the cores this process may use. Thread-local, so BLAS stays
    single-threaded.

    Every call into MKL comes through here first, so this is also where
    the compiled kernels' threads are started before MKL's. numba's OpenMP
    layer binds to whichever OpenMP runtime is loaded when it starts: MKL's
    own (libiomp5, loaded by MKL's first call) if that is there already,
    else GNU's. On MKL's, every kernel called from a pool thread (fem's load
    cases, verify's boxes: pools.pool makes threads per call) left a team of
    workers behind, as PARDISO did (on_mkl_thread): the wrist yoke gained 27
    threads and about 0.7 GB with each constrained part, 177 threads by its
    fifth. Started first, the kernels stay on GNU's runtime, which ends a
    team with its thread, as they always were before direct.py made a
    factorization the optimizer's first solve."""
    global _KERNELS_STARTED
    if not _KERNELS_STARTED:
        from .pools import threading_layer

        threading_layer()
        _KERNELS_STARTED = True
    env = os.environ.get("LOADPATH_THREADS")
    try:
        n = max(1, int(env)) if env else len(os.sched_getaffinity(0))
    except (ValueError, AttributeError):
        n = os.cpu_count() or 1
    try:
        solver.libmkl.MKL_Set_Num_Threads_Local(int(n))
    except Exception:  # noqa: BLE001 - an MKL without it: its own default
        pass
    return int(n)


# The thread count PARDISO's reproducible mode is laid out for (iparm(34)),
# at least. Left to itself PARDISO's solve is not repeatable where a pivot
# was perturbed and it refines the answer: a free part on its 3-2-1 hold
# (16,908 dofs, residual 4e-12) came back as ten different vectors from one
# matrix, some from one factor, and a frequency-held design grown on them
# rang at 410, 153 or 78 Hz from one run to the next, where the iterative
# solvers repeat to the bit. With iparm(34) set, the same answer every call,
# and for one right-hand side the same at 2, 3 and 4 threads when it is laid
# out for more threads than the machine has. It costs the solve its
# speed-up for a single right-hand side (0.15 to 0.35 s at 114k dofs, 0.6
# to 1.3 s at 317k, against 2 and 11 s to factor) and a block of several
# nothing; laid out for 16 on 4 threads the factorization took as long as
# laid out for 4.
CNR_THREADS = 16


def _reproducible(solver, mtype: int, threads: int) -> None:
    """PARDISO's own settings for this matrix type, with its reproducible
    mode on. Set afresh for every factorization: a handle that is reused
    (_Pardiso._pool) carries the last matrix type's settings and PARDISO's
    outputs in the same array."""
    import ctypes

    try:
        it = np.zeros(64, np.int32)
        pt = np.zeros(64, np.int64)
        solver.libmkl.pardisoinit(pt.ctypes.data_as(ctypes.c_void_p), ctypes.byref(ctypes.c_int32(int(mtype))),
                                  it.ctypes.data_as(ctypes.c_void_p))
        it[33] = max(CNR_THREADS, int(threads))
        solver.iparm[:] = it
    except Exception:  # noqa: BLE001 - a wrapper without them: PARDISO's defaults, as before
        pass


_MKL = None                  # (its thread's queue, its ident, the pid that made it, the thread)
_MKL_LOCK = threading.Lock()


def _mkl_loop(q):
    while (job := q.get()) is not None:
        fut, fn, args = job
        try:
            out, err = fn(*args), None
        except BaseException as e:  # noqa: BLE001 - the caller's, raised by its future
            out, err = None, e
        if fut is not None:
            fut.set_exception(err) if err is not None else fut.set_result(out)
        del job, fut, fn, args, out, err          # or the last factor's arrays wait here for the next call


def _mkl_stop(q, t, pid):
    if pid == os.getpid():
        q.put(None)
        t.join()


def on_mkl_thread(fn, *args):
    """fn(*args) on the one thread this process calls PARDISO from.

    Intel's OpenMP gives every thread that enters MKL a team of workers of
    its own and does not take the team back when that thread ends. The
    pools here are made per call (pools.pool), so each factorization from
    one left its three workers, and the buffers MKL keeps per thread,
    behind: the wrist yoke's search ended on 229 threads holding 5.9 GB
    (2.1 GB before direct.py sent the optimizer's and the check's solves
    here), which left too little free for the constrained method, and it
    was skipped. Eight 176k-dof factorizations from fresh threads ended on
    28 threads and growing; from this one thread, 8 and flat. Calls queue:
    two factorizations at once only shared the cores, and doubled the
    memory. (A forked child makes its own: the parent's thread is not
    there.)

    The thread reads a SimpleQueue of its own, not an executor's: every executor submits under one lock of the
    interpreter's, and a factor the garbage collector freed while another pool was submitting waited for it for ever
    (`_Pardiso.__del__`)."""
    global _MKL
    m = _MKL
    if m is None or m[2] != os.getpid():
        with _MKL_LOCK:
            m = _MKL
            if m is None or m[2] != os.getpid():
                q = queue.SimpleQueue()
                t = threading.Thread(target=_mkl_loop, args=(q,), name="loadpath-mkl", daemon=True)
                try:
                    t.start()
                except RuntimeError:     # the interpreter is shutting down: no new threads
                    return fn(*args)
                atexit.register(_mkl_stop, q, t, os.getpid())
                m = _MKL = (q, t.ident, os.getpid(), t)
    if threading.get_ident() == m[1] or sys.is_finalizing() or not m[3].is_alive():
        return fn(*args)
    fut = Future()
    m[0].put((fut, fn, args))
    try:
        return fut.result()
    finally:
        # an exception's traceback holds this frame, and this frame the future that holds the exception: the matrix of
        # a factor that did not fit stayed until the next full collection (1.5 GB through a shelf bracket's tet check)
        del fut, args


_NO_PERM = np.zeros(0, np.int32)     # (pypardiso's own: PARDISO orders)


def _node_graph(k):
    """The nodes a 3-dof-a-node stiffness couples, as a CSR matrix that is
    positive definite (its pattern is what is used), or None where k's dofs
    do not come in such triples. Read off each node's first row, made
    symmetric, as entries that came out exactly zero are missing from k here
    and there: k then fills 0.78-0.91 of the node pairs' 3x3 blocks (three
    of verify's systems). Where a roller's node is a dof short, the triples
    after it straddle two nodes, k fills 0.53-0.57 of the blocks and the
    order would double the factor: under 0.75 there is none."""
    n = k.shape[0]
    if n < 3 or n % 3 or not (sp.isspmatrix_csr(k) or isinstance(k, sp.csr_array)):
        return None
    if not k.has_sorted_indices:
        k = k.sorted_indices()
    m = n // 3
    start, end = k.indptr[0:-1:3], k.indptr[1::3]
    width = end - start
    at = np.repeat(start - np.concatenate([[0], np.cumsum(width)[:-1]]), width) + np.arange(width.sum())
    node = k.indices[at] // 3
    row = np.repeat(np.arange(m), width)
    new = np.ones(len(node), bool)
    new[1:] = (node[1:] != node[:-1]) | (row[1:] != row[:-1])
    g = sp.csr_matrix((np.ones(int(new.sum())), (row[new], node[new])), shape=(m, m))
    g = (g + g.T).tocsr()
    if k.nnz < 0.75 * 9 * g.nnz:
        return None
    g.data[:] = -1.0
    return (g + sp.diags(np.full(m, 2.0 + np.diff(g.indptr).max()))).tocsr()


def _node_order(k, solver, threads):
    """PARDISO's own fill-reducing order (METIS), found on k's nodes and
    given to each node's three dofs together: 1-based, as iparm(5)=1 takes
    it, or None where k has no such nodes or it did not come out. Three dofs
    of one node couple to the same others, so the order of the third-size
    graph is as good (a hotspot box of 56k dofs: 40.1M entries in the factor
    against 39.6M), and the analysis takes 0.19 s in place of 0.35."""
    g = _node_graph(k)
    if g is None or not (hasattr(solver, "_check_A") and hasattr(solver, "_call_pardiso")):
        return None
    m = g.shape[0]
    try:
        solver.set_matrix_type(2)
        _reproducible(solver, 2, threads)
        solver.iparm[4] = 2              # hand the order back in perm
        solver.perm = np.zeros(m, np.int32)
        solver.set_phase(11)
        a = sp.triu(g, format="csr")
        a.sort_indices()
        solver._call_pardiso(a, np.zeros((m, 1)))
        got = np.asarray(solver.perm).copy()
    except Exception:  # noqa: BLE001 - PARDISO orders the dofs itself, as before
        got = None
    finally:
        solver.free_memory(everything=True)
        solver.perm = _NO_PERM
    if got is None or len(got) != m or not np.array_equal(np.sort(got), np.arange(1, m + 1)):
        return None
    return (3 * (got[:, None] - 1) + np.arange(1, 4)).ravel().astype(np.int32)


class _Pardiso:
    """A PARDISO factorization of K (`.solve` takes one right-hand side or
    a block). Symmetric K: Cholesky-type (real symmetric positive definite),
    falling back to symmetric indefinite where a Newton tangent past a limit
    point has a negative pivot; unsymmetric K (sliding friction): LU. The
    factor's memory is released with the object. Every call into MKL runs
    on one thread (on_mkl_thread)."""

    # Solver handles, reused: a new PyPardisoSolver looks for MKL with a
    # recursive glob (0.4 s each, a third of a push pad's check when every
    # Newton iteration made one)
    _pool: list = []

    def __init__(self, k, symmetric=True, budget=None, refine=True, single=False, nodal=False):
        """`budget` (bytes): where the factor would take more, MemoryError
        before any of it is allocated. `refine` False: a Cholesky factor's
        solves skip PARDISO's iterative refinement (two steps by default,
        each a product with K and another pair of triangular solves: 2.4x
        the solve; without them the answer is K's to ~1e-12 relative, which
        is all an eigensolver's tolerance of 1e-3 asks). An indefinite
        factor, whose pivots may be perturbed, keeps it. PARDISO's analysis, a tenth of the
        work, says what the numeric factorization will hold, to a few
        percent: a solid block of 212k dofs 2.38 GB (2.26 measured), of
        300k dofs 3.76 GB (3.61). `nodal`: k's fill-reducing order is found
        on its nodes and not its dofs where every node keeps its three
        (_node_order): the same fill, the analysis in half the time."""
        self._s = None
        self.bytes = None           # what the factor holds, by PARDISO's analysis
        self._refine = refine
        self._single = bool(single)
        self._nodal = bool(nodal)
        on_mkl_thread(self._factor, k, symmetric, budget)

    # A sparse Cholesky factor of a 3D mesh's stiffness holds many times the
    # matrix (a solid block's: 35x its upper triangle's bytes). Where even
    # FILL_FLOOR times would pass the budget, PARDISO is not asked: its own
    # analysis, which says how much the factor needs, takes gigabytes on a
    # few million dofs (a bed riser's 2.4M-dof tet check: 5 to past 13 GB
    # in the analysis of a factor allowed 1.5 GB, and the run was killed).
    FILL_FLOOR = 5.0

    @classmethod
    def least_bytes(cls, k, single=False) -> float:
        """The least a factor of `k` holds (FILL_FLOOR times its upper triangle)."""
        return cls.FILL_FLOOR * 0.5 * (k.nnz + k.shape[0]) * (4.0 if single else 8.0)

    def _factor(self, k, symmetric, budget=None):
        import pypardiso

        if budget is not None:
            floor = self.least_bytes(k, self._single)
            if floor > budget:
                raise MemoryError(f"a factorization of these {k.shape[0]} dofs would hold over "
                                  f"{floor / 1e9:.1f} GB ({budget / 1e9:.1f} GB allowed)")

        s = _Pardiso._pool.pop() if _Pardiso._pool else pypardiso.PyPardisoSolver()
        threads = mkl_threads(s)
        over = None
        perm = _node_order(k, s, threads) if self._nodal and symmetric else None
        s.perm = _NO_PERM if perm is None else perm
        for mtype in ((2, -2) if symmetric else (11,)):
            a = self._upper(k) if mtype != 11 else k.tocsr()
            a.sort_indices()
            s.set_matrix_type(mtype)
            _reproducible(s, mtype, threads)
            if perm is not None:
                s.iparm[4] = 1           # the order is given (s.perm)
            if self._single:
                s.iparm[27] = 1          # single precision: the factor in half the memory
                s.iparm[7] = 0           # (a preconditioner's: no refinement steps)
            try:
                need = None
                if hasattr(s, "_check_A") and hasattr(s, "_call_pardiso"):
                    # analysis, then the numbers (pypardiso.factorize is both in one call)
                    b0 = np.zeros((a.shape[0], 1))
                    s._check_A(a)
                    if self._single:
                        a = sp.csr_matrix((a.data.astype(np.float32), a.indices, a.indptr), shape=a.shape)
                        a.has_sorted_indices = True
                        b0 = b0.astype(np.float32)
                    s.set_phase(11)
                    s._call_pardiso(a, b0)
                    need = 1024.0 * (float(s.get_iparm(16)) + float(s.get_iparm(17)))
                    if budget is not None and need > budget:
                        over = need
                        break
                    s.set_phase(22)
                    s._call_pardiso(a, b0)
                elif self._single:
                    raise RuntimeError("single precision needs pypardiso's phase calls")
                else:
                    s.factorize(a)
            except Exception:  # noqa: BLE001 - not positive definite: try the next type
                s.free_memory(everything=True)
                continue
            s.set_phase(33)
            if not self._refine and mtype == 2:
                s.iparm[7] = 0
            self._s, self._a, self.bytes, self._mtype = s, a, need, mtype
            break
        if self._s is None:
            if over is not None:
                s.free_memory(everything=True)
            _Pardiso._pool.append(s)
            if over is not None:
                raise MemoryError(f"a factorization of these {k.shape[0]} dofs would hold {over / 1e9:.1f} GB "
                                  f"({budget / 1e9:.1f} GB allowed)")
            raise RuntimeError("PARDISO could not factor the tangent")

    def refactor(self, k, budget=None) -> bool:
        """Factor `k` on this factor's symbolic analysis, in place of the
        matrix it held: True when done, False when `k` needs a factor of
        its own (another sparsity layout, an indefinite matrix, a budget
        the factor would pass), and this one is then released.

        An optimizer factors one layout many times over: the reduced system
        of the live cells stands for several iterations (simp._Analysis),
        the full grid for the whole run. The analysis (the fill-reducing
        order and the factor's structure) is a quarter to a third of a
        factorization there (28k dofs 0.19 s against 0.12 s, 81k dofs 0.99
        against 0.77 s, 4 threads) and for a positive definite matrix reads
        the layout alone, never the numbers: the order is the one a fresh
        analysis would find, and the factor and every solve come out the
        same to the bit."""
        if getattr(self, "_s", None) is None or getattr(self, "_mtype", None) != 2 or self._single:
            self.close()
            return False
        done = on_mkl_thread(self._refactor, k, budget)
        if not done:
            self.close()
        return done

    def _upper(self, k):
        """K's upper triangle, as sp.triu(k, format="csr") with sorted
        indices: the same entries, in the same order, the same bits. Read
        straight off a CSR K with sorted indices, and for a K on the layout
        the last one had (an optimizer's next design, simp._Analysis), the
        numbers alone taken through the kept selection: a tenth of
        sp.triu's time (100k dofs 0.18 s against 0.012 s), which ran on the
        one MKL thread (on_mkl_thread), so every other caller waited on it
        (8.5 s of the arm link's 350 s full-tier run, 2026-11-20)."""
        if not (sp.isspmatrix_csr(k) or isinstance(k, sp.csr_array)) or not k.has_sorted_indices:
            return sp.triu(k, format="csr")
        lay = getattr(self, "_layout", None)
        if lay is not None and (lay[0] is k.indptr or np.array_equal(lay[0], k.indptr)) \
                and (lay[1] is k.indices or np.array_equal(lay[1], k.indices)):
            _, _, sel, indptr, indices = lay
        else:
            ip = k.indptr
            rows = np.repeat(np.arange(k.shape[0], dtype=ip.dtype), np.diff(ip))
            keep = k.indices >= rows
            sel = np.flatnonzero(keep)
            if k.nnz < 2 ** 31 - 1:
                sel = sel.astype(np.int32)
            indptr = np.concatenate([[0], np.cumsum(keep)])[ip.astype(np.int64)].astype(ip.dtype)
            indices = k.indices[sel]
            self._layout = (k.indptr, k.indices, sel, indptr, indices)
        a = sp.csr_matrix((k.data[sel], indices, indptr), shape=k.shape)
        a.has_sorted_indices = True
        return a

    def _refactor(self, k, budget):
        a = self._upper(k)
        a.sort_indices()
        old = self._a
        if a.shape != old.shape or a.nnz != old.nnz or not np.array_equal(a.indptr, old.indptr) \
                or not np.array_equal(a.indices, old.indices):
            return False
        if budget is not None and self.bytes is not None and self.bytes > budget:
            return False        # (a factor of its own then says so: MemoryError)
        s = self._s
        mkl_threads(s)
        s.set_phase(22)
        try:
            s._call_pardiso(a, np.zeros((a.shape[0], 1)))
        except Exception:  # noqa: BLE001 - not positive definite: a fresh factor tries the indefinite type
            return False
        s.set_phase(33)
        self._a = a
        return True

    def solve(self, b):
        b = np.asarray(b, float)
        return on_mkl_thread(self._solve, b)

    def _solve(self, b):
        mkl_threads(self._s)
        # straight to the solve phase: pypardiso.solve() hashes the matrix
        # every call to see whether it is factored already
        dt = np.float32 if self._single else np.float64
        x = self._s._call_pardiso(self._a, np.asfortranarray(b, dt) if b.ndim == 2 else np.ascontiguousarray(b, dt))
        return np.asarray(x, np.float64).reshape(b.shape)

    @staticmethod
    def _release(s):
        s.free_memory(everything=True)
        _Pardiso._pool.append(s)

    def close(self):
        """Release the factor now (a 400k-dof one holds gigabytes) and hand
        the handle back for the next."""
        s = getattr(self, "_s", None)
        if s is not None:
            self._s = None
            try:
                on_mkl_thread(_Pardiso._release, s)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass

    def __del__(self):
        """Hand the factor to the MKL thread and go on. The collector runs this inside whatever a thread is doing, locks held, so it
        may take none and wait for nobody; SimpleQueue.put is safe there. The next factorization queues behind the release."""
        s, m = getattr(self, "_s", None), _MKL
        if s is not None and m is not None and m[2] == os.getpid():
            self._s = None
            m[0].put((None, _Pardiso._release, (s,)))


class _Linear:
    """Direct factorization for small and medium problems (SuperLU, and
    PARDISO from PARDISO_MIN_DOF to PARDISO_MAX_DOF when installed), CG +
    AMG above (the hierarchy is reused across Newton iterations until it
    goes stale)."""

    def __init__(self, mesh):
        n = mesh.n_dof
        self.pardiso = PARDISO_MIN_DOF < n <= PARDISO_MAX_DOF and _have_pardiso()
        self.direct = n <= DIRECT_MAX_DOF or self.pardiso
        self.iter = None if self.direct else Solver(mesh, rtol=1e-9, maxiter=2000)

    def factor(self, k, symmetric=True):
        """A direct factorization of k (`.solve`)."""
        if self.pardiso:
            return _Pardiso(k, symmetric)
        return _splu(k)

    def solve(self, k, r, symmetric=True):
        if self.direct:
            return self.factor(k, symmetric).solve(r)
        return self.iter.solve(k, r)

    def lowest_mode(self, k, n_modes=1):
        """Smallest eigenvalue of a (symmetric) tangent and its mode (with
        n_modes > 1, direct only: the smallest few, ascending)."""
        n = k.shape[0]
        if self.direct:
            lu = self.factor(k)
            op = LinearOperator((n, n), matvec=lu.solve, dtype=float)
            # a fixed start vector: ARPACK's random one made the branch
            # a perfect column takes vary run to run
            v0 = np.random.default_rng(0).standard_normal(n)
            vals, vecs = eigsh(k, k=n_modes, sigma=0.0, which="LM", OPinv=op, tol=1e-6, v0=v0)
            o = np.argsort(vals)
            if n_modes > 1:
                return vals[o], vecs[:, o]
            return float(vals[0]), vecs[:, 0]
        from scipy.sparse.linalg import lobpcg
        m = self.iter._precond(k)
        x0 = np.random.default_rng(0).standard_normal((n, 1))
        import warnings
        with warnings.catch_warnings():
            # only the sign matters here; a loose eigenvalue is fine
            warnings.simplefilter("ignore", UserWarning)
            vals, vecs = lobpcg(k, x0, M=m, largest=False, tol=1e-6, maxiter=300)
        return float(vals[0]), vecs[:, 0]


@dataclass
class NonlinearResult:
    u: np.ndarray                      # displacement per dof at the last converged load
    load_factor: float                 # fraction of the load (or stroke) reached; 1.0 when complete
    converged: bool                    # reached the full load
    history: list = field(default_factory=list)   # per converged step
    stress: np.ndarray | None = None   # element-center Cauchy von Mises, MPa
    strain: np.ndarray | None = None   # element-center largest principal stretch - 1
    message: str = ""
    alpha: np.ndarray | None = None    # incompatible-mode amplitudes at u (a warm start's state)
    force: np.ndarray | None = None    # the external force at u (the full load when converged)


def _post(mesh, u, mod, nu, kind):
    ue = u[mesh.edof].reshape(-1, 8, 3)
    F = np.eye(3) + np.einsum("mai,aj->mij", ue, _CENTER / mesh.pitch)
    S, _ = _material(F, nu, kind)
    J = np.linalg.det(F)
    sig = np.einsum("mik,mkl,mjl->mij", F, S, F) / J[:, None, None] * mod[:, None, None]
    vm = von_mises(sig[:, _VI, _VJ])
    C = np.einsum("mki,mkj->mij", F, F)
    stretch = np.sqrt(np.maximum(np.linalg.eigvalsh(C)[:, -1], 0.0))
    return vm, stretch - 1.0


@dataclass
class Tendon:
    """A cable at constant tension through guides on the part, like a
    tendon in its channel: each point of `path` is either a fixed point in
    space (a float array of 3, e.g. the servo's spool or a palm pulley) or
    a guide on the part (an int array of node ids; the guide sits at their
    mean and moves with them). The cable runs straight between consecutive
    points and slides freely through the guides, so each guide is pulled
    toward both its neighbours along the deformed cable and the last point
    (the knot) toward the one before it. The load follows the part as it
    curls, which a dead force does not: on a curling finger a fixed-
    direction force gains moment arm, a tendon's stays in its channel.

    Constant tension makes it conservative (potential T * cable length), so
    the load stiffness is symmetric and Newton keeps its tangent symmetric.
    Tension scales with the load factor like `force`. Each step records the
    tendon's travel (how much cable the actuator has pulled in, mm)."""
    tension: float
    path: list

    def _setup(self, mesh):
        pts = []
        for p in self.path:
            a = np.asarray(p)
            if a.dtype.kind in "iu":
                ids = np.unique(a.ravel()).astype(np.int64)
                if len(ids) == 0:
                    raise ValueError("Tendon: a guide with no nodes")
                w = np.full(len(ids), 1.0 / len(ids))
                rows = np.repeat(np.arange(3), len(ids))
                cols = (3 * ids[None, :] + np.arange(3)[:, None]).ravel()
                g = sp.csr_matrix((np.tile(w, 3), (rows, cols)), shape=(3, mesh.n_dof))
                pts.append((mesh.node_xyz[ids].mean(axis=0), g))
            else:
                if a.shape != (3,):
                    raise ValueError("Tendon: a fixed point is 3 floats; a guide is an int array of node ids")
                pts.append((a.astype(float), None))
        if len(pts) < 2:
            raise ValueError("Tendon: the path needs at least two points")
        segs = []
        for (xa, ga), (xb, gb) in zip(pts[:-1], pts[1:]):
            gd = (gb if gb is not None else 0) - (ga if ga is not None else 0)
            if isinstance(gd, int):
                continue                       # between two fixed points: no load on the part
            segs.append((xb - xa, sp.csr_matrix(gd)))
        self._segs = segs
        self._len0 = sum(np.linalg.norm(x0) for x0, _ in segs)
        # all segments at once: d = d0 + G u, (S, 3)
        self._d0 = np.array([x0 for x0, _ in segs]).reshape(-1, 3)
        self._G = sp.vstack([gd for _, gd in segs]).tocsr() if segs else sp.csr_matrix((0, mesh.n_dof))
        S = len(segs)
        self._bi = (3 * np.arange(S)[:, None, None] + np.arange(3)[None, :, None] + 0 * np.arange(3)[None, None, :]).ravel()
        self._bj = (3 * np.arange(S)[:, None, None] + 0 * np.arange(3)[None, :, None] + np.arange(3)[None, None, :]).ravel()

    def _load(self, u, scale):
        """Force on the part (per dof), load stiffness, and cable length
        (over the segments that touch the part)."""
        t = self.tension * scale
        n = u.shape[0]
        S = len(self._d0)
        if S == 0:
            return np.zeros(n), sp.csr_matrix((n, n)), 0.0
        d = self._d0 + (self._G @ u).reshape(S, 3)
        ell = np.linalg.norm(d, axis=1)
        e = d / ell[:, None]
        f = -t * (self._G.T @ e.ravel())
        blocks = t * (np.eye(3)[None] - np.einsum("si,sj->sij", e, e)) / ell[:, None, None]
        mb = sp.csr_matrix((blocks.ravel(), (self._bi, self._bj)), shape=(3 * S, 3 * S))
        k = (self._G.T @ mb @ self._G).tocsr()
        return f, k, float(ell.sum())


def nodes_near(mesh: HexMesh, point, radius: float) -> np.ndarray:
    """Node ids within `radius` of `point`: a tendon guide or knot."""
    d = np.linalg.norm(mesh.node_xyz - np.asarray(point, float), axis=1)
    ids = np.nonzero(d <= radius)[0]
    if len(ids) == 0:
        raise ValueError(f"no nodes within {radius} of {point}")
    return ids


def solve_nonlinear(mesh: HexMesh, nu: float, modulus, fixed: np.ndarray, force: np.ndarray | None = None,
                    prescribed: tuple | None = None, *, material: str = "neo-hookean", steps: int = 10,
                    max_step: float = 0.25, min_step: float = 1e-4, rtol: float = 1e-7, max_newton: int = 25,
                    springs: np.ndarray | None = None, tendons: list | None = None, contact: list | None = None,
                    stability: bool = True, probes: dict | None = None,
                    on_step=None, element: str | None = None, start: NonlinearResult | None = None) -> NonlinearResult:
    """Geometrically nonlinear static solve.

    modulus: E, scalar or per element (MPa). fixed: bool per dof, held at 0.
    force: force per dof (N) at full load. prescribed: (dofs, values) moved to
    `values` (mm) at full load, e.g. an actuator's stroke. probes: name ->
    weight per dof; each step records weight . u (with unit-sum weights over
    a face along a direction, the face's mean travel along it). tendons:
    Tendon loads (cables through guides) that follow the deformed part, at
    constant tension, or mechanism_nl.ServoTendon (a servo winding in a
    stroke of cable through a compliant cable: displacement driven).
    contact: contact.RigidObstacle (a rigid plane, sphere, cylinder or box,
    fixed or moving with the load) and contact.SelfContact (the part's
    surface on itself), penalty, frictionless or with Coulomb friction
    (`friction=mu`: sticks until the tangential force reaches mu times the
    normal force, then slides; history dependent, updated at each converged
    step). Each step records each contact's force, nodes touching and
    deepest penetration, with friction the friction force and the nodes
    sliding.
    springs:
    grounded linear springs, N/mm per dof (an actuator's compliance, a
    workpiece pushing back), or a sparse spring matrix (N/mm).

    stability: after each step, check the tangent's lowest eigenvalue. Newton
    happily converges to an equilibrium that is unstable (a column kept
    straight past its buckling load, a snap-through that hasn't snapped);
    when the tangent has a negative eigenvalue the solve kicks the part
    along that mode and finds the stable state nearby, as a real part would
    (a print is never perfectly straight).

    start: a converged result on the same mesh, material and supports to
    continue from: the load goes from start's force to `force` (an elastic
    solution does not depend on the path, so a nearby load takes a step or
    two instead of the whole ramp from rest). Not with prescribed dofs,
    tendons or contact (their state is not carried over).

    element: "im" (fem.hex8_element's default) or "plain". The incompatible
    modes take bending without shear locking, so one or two cells across a
    flexure no longer read it too stiff.

    Each history entry has the load factor, Newton iterations, the probes,
    with prescribed dofs the reaction there (the force the actuator pushes
    with, N, as a 3-vector summed over the prescribed nodes), and with
    stability the tangent's lowest eigenvalue and whether the step had to
    leave an unstable branch ("branchSwitch").
    """
    n = mesh.n_dof
    mod = np.broadcast_to(np.asarray(modulus, float), (mesh.n_elem,)).copy()
    f = np.zeros(n) if force is None else np.asarray(force, float)
    f0 = np.zeros(n)
    if start is not None:
        if prescribed is not None or tendons or contact:
            raise ValueError("start: not with prescribed dofs, tendons or contact")
        if not start.converged or start.force is None:
            raise ValueError("start: needs a converged result")
        f0 = np.asarray(start.force, float)
    cons = np.asarray(fixed, bool).copy()
    pd, pv = (np.zeros(0, np.int64), np.zeros(0)) if prescribed is None else \
        (np.asarray(prescribed[0], np.int64), np.asarray(prescribed[1], float))
    cons[pd] = True
    element = element or hex8_element()
    stiff = Stiffness(mesh, nu, cons, element=element)
    lin = _Linear(mesh)
    # incompatible-mode amplitudes per element at the last converged state
    alpha = np.zeros((mesh.n_elem, 3, 3)) if element == "im" else None
    probes = probes or {}
    pnodes = np.unique(pd // 3)
    size = float(np.linalg.norm(np.ptp(mesh.node_xyz, axis=0)))
    # Don't let one Newton update move any node more than a fraction of the
    # part's size (a wild first iterate after a big step).
    cap = 0.25 * size
    kick_step = min(0.02, 0.25 / steps)
    seeded = False

    spr = None
    if springs is not None and sp.issparse(springs):
        # a spring matrix (a preloaded seat held shut: pushseat.bilateral)
        spr = (keep_free_ := sp.diags((~cons).astype(float))) @ springs @ keep_free_
        spr = spr.tocsr()
    elif springs is not None:
        sd = np.where(cons, 0.0, np.asarray(springs, float))
        spr = sp.diags(sd).tocsr()

    tendons = tendons or []
    keep_free = sp.diags((~cons).astype(float))
    for t in tendons:
        t._setup(mesh)
    from .contact import SelfContact
    contact = contact or []
    for c in contact:
        if isinstance(c, SelfContact):
            c._setup(mesh, mod, fixed=cons)
        else:
            c._setup(mesh, mod)
    loads = tendons + contact
    if contact:
        # active sets settle over a few iterations, and a node sliding from
        # one face to the next leaves a residual of about 1e-7 of the
        # contact force: converge to 1e-5 of the load (the penalty itself
        # is a far bigger approximation)
        max_newton = max(max_newton, 40)
        rtol = max(rtol, 1e-5)
    # Coulomb friction's sliding tangent is not symmetric: the direct LU
    # takes it as it is; CG and the stability check take its symmetric part
    # (and so is self contact's, with the faces' turning in it)
    def _unsym(c):
        return getattr(c, "friction", 0.0) > 0 or getattr(c, "rotation", False)
    asym = any(_unsym(c) for c in contact)

    def sym(k):
        return (0.5 * (k + k.T)).tocsr() if asym else k

    def stab(k, v, target):
        """The tangent for the stability check: with friction, without the
        sliding force's growth with the normal force, and self contact's
        without the faces' turning (both unsymmetric, and their symmetric
        parts are indefinite: not a buckle)."""
        if not asym:
            return k
        for c in contact:
            if _unsym(c):
                kf = c._load(v, target)[1]
                c._symmetric = True
                try:
                    ks = c._load(v, target)[1]
                finally:
                    c._symmetric = False
                k = k + keep_free @ (ks - kf) @ keep_free
        return sym(k)

    # the smallest force worth resolving: a strain of 1e-6 on one cell face
    # (a part only carried along rigidly, e.g. towards a contact it has not
    # reached yet, has no load to measure its residual against)
    fscale = 1e-6 * float(mod.max()) * mesh.pitch ** 2

    def newton(v, target, a=None, search=False, hold=None):
        # hold = {"phi": (n, m) modes, "ref": state, "t": (m,) travels}: the
        # bordered system of a displacement-controlled step along modes.
        # Unknown forces phi @ mu hold the travel along each mode, phi^T (v -
        # ref) = phi^T phi t (direct solver only). mu comes back in
        # hold["mu"], and hold["free"] says whether it is below the
        # tolerance (the held state stands on its own).
        rnorm0 = None
        if hold is not None:
            hphi = np.where(cons[:, None], 0.0, hold["phi"])
            gram = hphi.T @ hphi
            want = gram @ hold["t"]
            mu = np.zeros(hphi.shape[1])
        a = alpha if a is None else a
        # K_aa^-1 K_au per element (incompatible modes), two buffers so a
        # backtrack can still use the last good iterate's
        bufs = None if a is None else [np.empty((mesh.n_elem, 9, 24)) for _ in range(2)]
        cur, prev, cuts, best = 0, None, 0, None

        def follow(a_lin, c, d):
            # the bubbles follow the nodes: alpha += -K_aa^-1 K_au du
            if c is None:
                return a_lin
            return a_lin - np.einsum("mij,mj->mi", c, d[mesh.edof]).reshape(-1, 3, 3)

        for its in range(1, max_newton + 1):
            ra = 0.0
            cpl = None if bufs is None else bufs[cur]
            if a is None:
                fint, k, jmin = _assemble(stiff, v, mod, nu, material)
                a_lin = None
            else:
                fint, k, jmin, a_lin, ra = _assemble(stiff, v, mod, nu, material, alpha=a, coupling=cpl)
            if not np.isfinite(jmin) or jmin <= 0:
                # the update turned a cell inside out: halve it (a damped
                # Newton step), rather than give up the whole load step
                if prev is None or cuts >= 8:
                    return None
                v0, a0, d, c0 = prev
                d = 0.5 * d
                prev = v0, a0, d, c0
                v, a = v0 + d, follow(a0, c0, d)
                cuts += 1
                continue
            if spr is not None:
                fint = fint + spr @ v
                k = (k + spr).tocsr()
            fext = f0 + target * (f - f0)
            for t in loads:
                ft, kt, _ = t._load(v, target)
                fext = fext + ft
                # constrained rows and columns stay identity, as Stiffness leaves them
                k = (k + keep_free @ kt @ keep_free).tocsr()
            r = fext - fint
            r[cons] = 0.0
            ref = max(np.linalg.norm(fext), np.linalg.norm(fint[pd]) if len(pd) else 0.0, fscale)
            if hold is not None:
                held = hphi @ mu
                r = r + held
                gap = hphi.T @ (v - hold["ref"]) - want
            rnorm = np.hypot(np.linalg.norm(r), ra)
            if rnorm <= rtol * ref and (hold is None or np.abs(gap).max() <= 1e-6 * np.abs(want).max()):
                if hold is not None:
                    hold["mu"], hold["free"] = mu, np.hypot(np.linalg.norm(held), ra) <= rtol * ref
                return v, its, fint, k, a_lin
            if rnorm0 is None:
                rnorm0 = rnorm
            elif its > 6 and rnorm > rnorm0:
                return None          # diverging
            if best is None or rnorm < 0.5 * best[0]:
                best = rnorm, its
            elif search and its - best[1] >= STALL_NEWTON:
                return None          # stalled (contact chatter): a shorter step is cheaper
            try:
                if hold is None:
                    d = lin.solve(k if lin.direct else sym(k), r, symmetric=not asym)
                else:
                    # K d - phi dmu = r, phi^T d = -gap, on one factorization
                    x = lin.factor(k, symmetric=not asym).solve(np.column_stack([r, hphi]))
                    dmu = np.linalg.solve(hphi.T @ x[:, 1:], -gap - hphi.T @ x[:, 0])
                    d = x[:, 0] + x[:, 1:] @ dmu
                    mu = mu + dmu
            except (RuntimeError, np.linalg.LinAlgError):
                return None
            if not np.all(np.isfinite(d)):
                return None
            d[cons] = 0.0
            big = np.abs(d).max()
            if big > cap and hold is None:
                d *= cap / big
            if search:
                # contact switches on and off between iterations, and its
                # tangent leaves out the faces' rotation, so Newton can
                # cycle: on a retry, backtrack a step that makes the
                # residual worse
                for _ in range(5):
                    rt = trial(v + d, target, follow(a_lin, cpl, d) if a_lin is not None else None)
                    if rt is not None and rt < rnorm:
                        break
                    d *= 0.5
            prev = v, a_lin, d, cpl
            v, a = v + d, (follow(a_lin, cpl, d) if a_lin is not None else None)
            cur = 1 - cur
        return None

    def trial(v, target, a):
        """Residual norm at v without the tangent (None if a cell inverts)."""
        if a is None:
            fint, _, jmin = _assemble(stiff, v, mod, nu, material, tangent=False)
            ra = 0.0
        else:
            fint, _, jmin, _, ra = _assemble(stiff, v, mod, nu, material, tangent=False, alpha=a)
        if not np.isfinite(jmin) or jmin <= 0:
            return None
        if spr is not None:
            fint = fint + spr @ v
        fext = f0 + target * (f - f0)
        for t in loads:
            fext = fext + t._load(v, target)[0]
        r = fext - fint
        r[cons] = 0.0
        return float(np.hypot(np.linalg.norm(r), ra))

    def walk_off(v0, a0, k0, target, tol):
        """Leave the unstable equilibrium v0 at the same load: walk along the
        unstable mode with its travel held (a bordered Newton per amplitude,
        well posed where the tangent is singular) until the force that
        holds it changes sign, then home in on the amplitude where that
        force vanishes: there the part stands on its own on the stable
        branch. Other unstable modes (the second sway direction of a
        symmetric section) are held at zero travel, since a section that can
        turn its plane of bending freely has a singular tangent on the
        buckled branch too, and an unheld Newton wanders around it. This
        replaces guessing a kick and letting a free Newton settle, which fell
        back onto the unstable branch or diverged depending on the round-off
        in the mode. Returns (newton result, lowest eigenvalue, Newton
        iterations) or None."""
        vals, vecs = lin.lowest_mode(k0, n_modes=3)
        modes = vecs[:, (vals < -tol) | (vals - vals[0] <= 1e-3 * abs(vals[0]))]
        if modes.shape[1] > 1:
            # Tied modes (a square or round section sways any way): which
            # mix the eigensolver returns is round-off. Walk along the mix
            # that moves most along one axis, a mirror plane of a symmetric
            # part, where the buckled state is an exact equilibrium (between
            # mirror planes the mesh's slight preference turns the bending
            # plane), and hold the rest at zero.
            from scipy.linalg import eigh
            gram = modes.T @ modes
            best = None
            for c in range(3):
                mc = modes[c::3]
                g, y = eigh(mc.T @ mc, gram)
                if best is None or g[-1] > best[0] + 1e-9:
                    best = g[-1], y[:, ::-1]
            modes = modes @ best[1]
        # largest travel +1 (the eigensolver's sign is round-off too)
        modes = modes / modes[np.abs(modes).argmax(axis=0), np.arange(modes.shape[1])]
        total = 0
        for sgn in (1.0, -1.0):
            hold = {"phi": modes * np.r_[sgn, np.ones(modes.shape[1] - 1)], "ref": v0}
            run = np.r_[1.0, np.zeros(modes.shape[1] - 1)]
            pts = []                                  # [travel, mu along the mode, v, a, mu used]
            w, a, t_prev = v0, a0, 0.0
            for t in size * np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]):
                hold["t"] = t * run
                o = newton(w + (t - t_prev) * hold["phi"][:, 0], target, a=a, hold=hold)
                if o is None:
                    break
                total += o[1]
                pts.append([t, hold["mu"][0], o[0], o[4], hold["mu"][0]])
                w, a, t_prev = o[0], o[4], t
                if pts[0][1] * pts[-1][1] < 0:
                    break
            if len(pts) < 2 or pts[0][1] * pts[-1][1] >= 0:
                continue
            # Illinois regula falsi on mu(t) = 0 between the last two
            # amplitudes, down to the solver's own tolerance
            lo, hi = pts[-2], pts[-1]
            side, o = 0, None
            for _ in range(30):
                t = lo[0] + (hi[0] - lo[0]) * lo[4] / (lo[4] - hi[4])
                q = (t - lo[0]) / (hi[0] - lo[0])
                hold["t"] = t * run
                o = newton(lo[2] + q * (hi[2] - lo[2]), target, a=lo[3] if q < 0.5 else hi[3], hold=hold)
                if o is None:
                    break
                total += o[1]
                if hold["free"]:
                    break
                mid = [t, hold["mu"][0], o[0], o[4], hold["mu"][0]]
                if mid[1] * lo[1] > 0:
                    lo = mid
                    if side == -1:
                        hi[4] *= 0.5
                    side = -1
                else:
                    hi = mid
                    if side == 1:
                        lo[4] *= 0.5
                    side = 1
            if o is not None and not hold["free"]:
                # the other modes still hold it (no mirror plane): let go
                o = newton(o[0], target, a=o[4])
                total += 0 if o is None else o[1]
            if o is None:
                continue
            l2 = lin.lowest_mode(stab(o[3], o[0], target))[0]
            if l2 >= -tol:
                return o, l2, total
        return None

    u = np.zeros(n)
    if start is not None:
        u = np.asarray(start.u, float).copy()
        if alpha is not None and start.alpha is not None:
            alpha = start.alpha.copy()
    lam, dlam = 0.0, min(1.0 / steps, max_step)
    du_prev, dlam_prev = None, None
    history = []
    message = ""
    touch_step = max(4 * min_step, 1.0 / 128)
    while lam < 1.0 - 1e-12:
        dlam = min(dlam, 1.0 - lam)
        target = lam + dlam
        # Predictor: extrapolate the last step's increment (the prescribed
        # dofs move exactly by it).
        v = u.copy()
        if du_prev is not None:
            v += du_prev * (dlam / dlam_prev)
        v[pd] = target * pv
        out = newton(v, target)
        if out is None and contact:
            out = newton(v, target, search=True)
        if out is None:
            if dlam <= min_step:
                message = (f"stopped at {lam:.3f} of the load: no equilibrium past it under load control "
                           "(a limit point, i.e. buckling or snap-through, or the part folded). "
                           "Try a prescribed displacement instead of a force.")
                break
            dlam *= 0.5
            continue
        v, its, fint, k, a_conv = out
        if asym and dlam > touch_step:
            # friction: a contact that touches during a step measures its
            # slip from the touch along a straight path through the step,
            # which the part did not take (it moved rigidly up to the touch
            # and deformed after; the stiff penalty turns the difference
            # into a spurious stick force). When contacts carrying a good
            # share of the load touched during the step, bisect towards the
            # touch so the step that makes it is short.
            for c in contact:
                if getattr(c, "friction", 0.0) > 0:
                    c._load(v, target)
            share = max((c._early[0] for c in contact if getattr(c, "friction", 0.0) > 0), default=0.0)
            if share > 0.25:
                dlam = max(0.5 * dlam, touch_step)
                continue
        rec = {"loadFactor": target, "newton": its}
        if stability:
            lmin, phi = lin.lowest_mode(stab(k, v, target))
            rec["lowestEigenvalue"] = lmin
            tol = 1e-9 * abs(k.diagonal()).max()
            if lmin < -tol:
                # An unstable equilibrium. First creep up on it: with any
                # imperfection the stable path bends away smoothly and small
                # steps follow it. At the bifurcation itself (a perfect
                # part), walk along the unstable mode to a stable state
                # (walk_off). CG can't solve with an indefinite tangent,
                # so on large meshes seed a small imperfection instead (a
                # force along the unstable mode, 0.1% of the load) and
                # redo the step from the last stable state.
                if not lin.direct and not seeded:
                    scale = max(np.linalg.norm(f), np.linalg.norm(fint[pd]) / max(target, 1e-12) if len(pd) else 0.0)
                    f = f + 1e-3 * scale * np.where(cons, 0.0, phi) / np.linalg.norm(phi)
                    seeded = True
                    dlam *= 0.5
                    continue
                if dlam > kick_step:
                    dlam *= 0.5
                    continue
                phi = phi / np.abs(phi).max()
                walked = walk_off(v, a_conv, stab(k, v, target), target, tol) if lin.direct else None
                if walked is not None:
                    (v, _, fint, k, a_conv), l2, its2 = walked
                    rec["newton"] += its2
                    rec["branchSwitch"] = True
                    rec["lowestEigenvalue"] = l2
                # nowhere for the held walk to stand (a limit point rather
                # than a bifurcation, say): kick along the mode and let
                # Newton settle
                for amp in ((0.01, 0.03, 0.1, 0.3) if lin.direct and walked is None else ()):
                    found = None
                    for sgn in (1.0, -1.0):
                        o = newton(v + sgn * amp * size * phi, target)
                        if o is not None:
                            l2 = lin.lowest_mode(stab(o[3], o[0], target))[0]
                            if l2 >= -tol:
                                found = o, l2
                                break
                    if found is not None:
                        (v, its2, fint, k, a_conv), l2 = found
                        rec["newton"] += its2
                        rec["branchSwitch"] = True
                        rec["lowestEigenvalue"] = l2
                        break
                else:
                    if walked is None:
                        rec["unstable"] = True
        du_prev, dlam_prev = (None if rec.get("branchSwitch") else v - u), dlam
        u, lam = v, target
        alpha = a_conv
        for name, wv in probes.items():
            rec[name] = float(wv @ u)
        if len(pd):
            rec["reaction"] = fint.reshape(-1, 3)[pnodes].sum(axis=0).tolist()
        for i, t in enumerate(tendons):
            rec[f"tendon{i}Travel"] = t._len0 - t._load(u, lam)[2]
            if hasattr(t, "pull"):
                rec[f"tendon{i}Tension"] = float(t.pull(u, lam)[0])
        for i, c in enumerate(contact):
            info = c._load(u, lam)[2]
            rec[f"contact{i}"] = {k: v for k, v in info.items()}
            if hasattr(c, "_commit"):
                c._commit(u, lam)       # friction: where each contact sticks from here on
        history.append(rec)
        if on_step is not None:
            on_step(rec, u)
        if rec["newton"] <= GROW_NEWTON:
            dlam = min(dlam * 1.5, max_step)
    vm, strain = _post(mesh, u, mod, nu, material)
    done = lam >= 1.0 - 1e-12
    if done:
        message = ""
    if seeded:
        message = (message + " " if message else "") + \
            "The part went unstable (buckled); a 0.1% imperfection along the buckling mode was added to follow it."
    return NonlinearResult(u=u, load_factor=lam, converged=done, history=history, stress=vm, strain=strain,
                           message=message, alpha=None if alpha is None else alpha.copy(),
                           force=f0 + lam * (f - f0))


@dataclass
class BucklingResult:
    factors: np.ndarray        # load multipliers that buckle the part, smallest first
    modes: np.ndarray          # (n_modes, n_dof), each scaled to a largest nodal travel of 1
    u: np.ndarray              # the linear displacement under the reference load


def _geometric_cut(stiff, data, u, mod, nu, cut):
    """_geometric over a cutcell grid's cut cells, added to `data`: integrated
    over the share of each cell the part fills, the bubbles' gradients less
    their mean over that share as the cell's stiffness takes them."""
    mesh = stiff.mesh
    h = mesh.pitch
    pts = np.asarray(cut.rule.centers)
    grads = np.stack([np.vstack([_dn(*p), np.diag(-4.0 * p)]) for p in pts])      # (n^3, 11, 3)
    from . import cutops

    if cutops.available():
        from .fem import elastic_c

        el = cut.cut_index
        if len(el):
            stiff.add_elements(data, cutops.geometric_cells(u, mesh.edof[el], cut.r_cut, cut.ind[el], mod[el], grads,
                                                            elastic_c(1.0, nu), h), el)
        return
    for s in range(0, len(cut.cut_index), _CHUNK):
        el = cut.cut_index[s:s + _CHUNK]
        m = len(el)
        w = cut.ind[el] / len(pts)                                               # (m, n^3)
        t = np.concatenate([np.broadcast_to(np.eye(24), (m, 24, 24)), cut.r_cut[s:s + m]], axis=1)
        ux = (t @ u[mesh.edof[el]].reshape(m, 24, 1)).reshape(m, 11, 3)
        mean = np.einsum("mq,qaj->maj", w[:, :], grads[:, 8:]) / w.sum(1)[:, None, None]
        kq = np.zeros((m, 11, 11))
        for q in range(len(pts)):
            on = np.flatnonzero(w[:, q] > 0)
            if not len(on):
                continue
            g = np.broadcast_to(grads[q], (len(on), 11, 3)).copy()
            g[:, 8:] -= mean[on]
            grad = np.einsum("mai,maj->mij", ux[on], g) / h
            sig = _linear_stress(0.5 * (grad + grad.transpose(0, 2, 1)), nu) * (mod[el[on]] * w[on, q])[:, None, None]
            kq[on] += h * (g @ sig @ g.transpose(0, 2, 1))
        kg = np.einsum("mab,ij->maibj", kq, _I3).reshape(m, 33, 33)
        stiff.add_elements(data, t.transpose(0, 2, 1) @ kg @ t, el)


def _geometric(stiff, u, mod, nu, cut=None):
    """Geometric stiffness of the linear stresses in displacement u (fixed
    dofs cleared, zero on their diagonal). With the incompatible-mode
    element the bubbles carry their linear amplitudes (R u) both in the
    stresses and in the mode shapes: Kg = T^T Kg_ext T, T = [I; R]."""
    mesh = stiff.mesh
    h, w = mesh.pitch, mesh.pitch ** 3 / 8.0
    im = getattr(stiff, "element", "plain") == "im"
    grads, wmat, n = (_GAUSS_IM, _W_IM, 11) if im else (_GAUSS, _W, 8)
    if im:
        r = _hex8_parts(nu, "im")[1]                       # (9, 24): amplitudes 3*mode + component
        t = np.vstack([np.eye(24), r])                     # (33, 24)
    data = np.zeros(stiff.nnz)
    whole = np.arange(mesh.n_elem) if cut is None else np.flatnonzero(~cut.cut)
    if cut is not None:
        _geometric_cut(stiff, data, u, mod, nu, cut)
    for s in range(0, len(whole), _CHUNK):
        el = whole[s:s + _CHUNK]
        m = len(el)
        ue = u[mesh.edof[el]].reshape(m, 24)
        ux = (ue @ t.T if im else ue).reshape(m, n, 3)
        kq = np.zeros((m, n * n))
        for g, dn0 in enumerate(grads):
            grad = np.einsum("mai,aj->mij", ux, dn0 / h)
            eps = 0.5 * (grad + grad.transpose(0, 2, 1))
            sig = _linear_stress(eps, nu) * mod[el, None, None]
            kq += (w / h ** 2) * (sig.reshape(m, 9) @ wmat[g])
        kg = np.einsum("mab,ij->maibj", kq.reshape(m, n, n), _I3).reshape(m, 3 * n, 3 * n)
        if im:
            kg = t.T @ kg @ t
        stiff.add_elements(data, kg, el)
    return stiff.finish(data, diag=0.0)


def linear_buckling(mesh: HexMesh, nu: float, modulus, fixed: np.ndarray, force,
                    n_modes: int = 3, springs=None, element: str | None = None,
                    direct_max_dof: int | None = None, tol: float = 1e-8, rough_above: float | None = None,
                    cut=None):
    """Smallest positive load factors lambda at which lambda * force buckles
    the part (linear eigenvalue buckling: exact for a perfect column, an
    upper bound for real parts with imperfections; take a margin of 2-3 on
    printed slender members). Below 1, the load as given buckles it.
    `springs` is a per-dof diagonal or a sparse matrix (absolute stiffness).
    `direct_max_dof` (default DIRECT_MAX_DOF) is the size up to which K is
    factored directly: the eigensolver solves with K every iteration, and a
    factorization pays for itself many times over (a 21k-cell bracket: 17 s
    direct, 144 s CG + AMG). A list of forces returns a list of results,
    all on the one factorization. `tol` is the eigensolver's relative
    tolerance; a first factor over `rough_above` (a load case that is
    nowhere near buckling) is returned good to about a percent instead.
    `cut` (a cutcell grid on `mesh`) gives the cells the part's surface
    crosses the stiffness of what the part fills of them."""
    mod = np.broadcast_to(np.asarray(modulus, float), (mesh.n_elem,)).copy()
    # solve_nonlinear's element (incompatible modes by default), so the load
    # factor and the post-buckling path it seeds are one model's; the plain
    # hex8 shear-locks, which put the load of a column one / two cells thick
    # 54% / 14% above Euler's (incompatible modes: within 0.3%)
    stiff = Stiffness(mesh, nu, fixed, element=element if cut is None else "im")
    k = stiff.assemble(mod) if cut is None else cut.assemble(stiff, mod)
    if springs is not None:
        if sp.issparse(springs):
            free = sp.diags((~np.asarray(fixed, bool)).astype(float))
            k = (k + free @ springs @ free).tocsr()
        else:
            k = (k + sp.diags(np.where(fixed, 0.0, springs))).tocsr()
    free_memory = None
    factored = mesh.n_dof <= (DIRECT_MAX_DOF if direct_max_dof is None else direct_max_dof)
    if factored:
        # PARDISO when pypardiso is installed (loadpath[fast]), else
        # SuperLU in nested-dissection order, single precision + CG (_splu)
        from .bucklingopt import _factor

        kinv, free_memory = _factor(k, mesh.node_ijk)
    else:
        sol = Solver(mesh, rtol=1e-10, maxiter=3000)
        kinv = lambda r: sol.solve(k, r)  # noqa: E731
    n = mesh.n_dof
    nm = min(n_modes, n - 2)
    minv = LinearOperator((n, n), matvec=kinv, dtype=float)
    many = isinstance(force, (list, tuple))
    out = []
    for fv in (force if many else [force]):
        f = np.asarray(fv, float).copy()
        f[np.asarray(fixed, bool)] = 0.0
        u = kinv(f)
        kg = _geometric(stiff, u, mod, nu, cut)
        # K phi = lambda (-Kg) phi  <=>  (-Kg) phi = (1 / lambda) K phi: the
        # largest positive 1/lambda are the smallest positive buckling loads.
        mu = vec = None
        if factored:
            # Block iteration on the factorization (bucklingopt.block_modes):
            # a block of right-hand sides costs little more than one, and it
            # stops on the residual the eigenvalue's error follows. ARPACK
            # took about a hundred single solves a case on the wrist yoke's
            # check (12 s of its 15); this takes ten to fifteen block ones.
            # Its tolerance is on the residual, the eigenvalue good to its
            # square: sqrt(tol) keeps the digits tol asked of ARPACK's.
            from .bucklingopt import BLOCK_TOL, block_modes

            x0 = np.random.default_rng(0).standard_normal((n, min(nm + 4, n)))
            x0[np.asarray(fixed, bool)] = 0.0
            try:
                with np.errstate(all="ignore"):
                    th, xb, _, ok = block_modes(-kg, kinv, x0, nm, tol=min(BLOCK_TOL, tol ** 0.5), maxiter=60,
                                                loose_below=1.0 / rough_above if rough_above else 0.0)
                if ok and np.all(np.isfinite(th[:nm])) and np.all(np.isfinite(xb[:, :nm])):
                    mu, vec = th[:nm], xb[:, :nm]
            except Exception:  # noqa: BLE001 - ARPACK below
                pass
        if mu is None:
            # (a fixed start, zero on the held dofs: ARPACK's own is drawn anew every call)
            v0 = np.random.default_rng(0).standard_normal(n)
            v0[np.asarray(fixed, bool)] = 0.0
            mu, vec = eigsh(-kg, k=nm, M=k, Minv=minv, which="LA", tol=tol, v0=v0)
        order = np.argsort(-mu)
        mu, vec = mu[order], vec[:, order]
        pos = mu > 1e-12
        factors = np.full(len(mu), np.inf)
        factors[pos] = 1.0 / mu[pos]
        modes = vec.T.copy()
        for m in modes:
            big = np.abs(m.reshape(-1, 3)).max() or 1.0
            m /= big
        out.append(BucklingResult(factors=factors, modes=modes, u=u))
    if free_memory is not None:
        free_memory()
    return out if many else out[0]


def solid_submesh(mesh: HexMesh, keep: np.ndarray, fixed: np.ndarray, vectors: list):
    """The mesh of elements `keep`, minus any piece not connected to a
    support (it would float). Returns (submesh, element index into the old
    mesh, fixed, vectors) with the per-dof arrays carried over to the new
    nodes; load on nodes that fell away is dropped."""
    from scipy.sparse.csgraph import connected_components
    el = np.nonzero(keep)[0]
    sub = HexMesh(mesh.elem_ijk[el], mesh.pitch, mesh.origin)
    old = mesh.node_id(sub.node_ijk)
    fx = np.asarray(fixed, bool).reshape(-1, 3)[old]
    # elements joined through shared nodes
    ne = sub.n_elem
    inc = sp.csr_matrix((np.ones(ne * 8), (np.repeat(np.arange(ne), 8), sub.enode.ravel())), shape=(ne, sub.n_nodes))
    _, lab = connected_components(inc @ inc.T, directed=False)
    # a piece is held only if its supports restrain all three directions: a
    # plate's symmetry plane (one direction) does not stop it floating
    held = np.zeros((lab.max() + 1, 3), bool)
    np.logical_or.at(held, lab, fx[sub.enode].any(axis=1))
    hold = held[lab].all(axis=1)
    if not hold.all():
        el = el[hold]
        sub = HexMesh(mesh.elem_ijk[el], mesh.pitch, mesh.origin)
        old = mesh.node_id(sub.node_ijk)
        fx = np.asarray(fixed, bool).reshape(-1, 3)[old]
    out = [np.asarray(v, float).reshape(-1, 3)[old].ravel() for v in vectors]
    return sub, el, fx.ravel(), out


def _seated_sub(domain, keep, vectors):
    """solid_submesh for a mechanism on seats (supports[].push): a seat holds
    its piece (it is not dropped as floating), and the seats come back on the
    submesh: (sub, el, fixed, vectors, seats)."""
    seats = getattr(domain, "seats", None) or []
    hold = np.asarray(domain.fixed, bool).copy()
    for s_ in seats:
        hold[(3 * np.asarray(s_[0])[:, None] + np.arange(3)).ravel()] = True
    tag = []
    for s_ in seats:
        t = np.zeros(domain.mesh.n_dof)
        t[3 * np.asarray(s_[0])] = 1.0 + np.arange(len(s_[0]))
        tag.append(t)
    sub, el, _, out = solid_submesh(domain.mesh, keep, hold, [np.asarray(domain.fixed, float)] + list(vectors) + tag)
    fx = out[0] > 0.5
    vecs = out[1:1 + len(vectors)]
    sseats = []
    for s_, t in zip(seats, out[1 + len(vectors):]):
        tv = t.reshape(-1, 3)[:, 0]
        on = np.flatnonzero(tv > 0.5)
        if len(on):
            w = np.asarray(s_[2], float)[np.round(tv[on]).astype(int) - 1]
            sseats.append((on, s_[1], w / w.sum(), *s_[3:]))
    return sub, el, fx, vecs, sseats


def _seat_terms(sseats, sub, modulus, fx):
    """The seats on a mechanism's submesh: (rigid springs for the linear
    answers, or None; contact planes for the large-deflection solve). A
    preloaded seat stays shut (springs in both)."""
    if not sseats:
        return None, None, []
    from .pushseat import bilateral, obstacles

    e = float(np.mean(modulus))
    lin = bilateral(sseats, sub.node_xyz, sub.pitch, e, fx)
    shut = [s_ for s_ in sseats if len(s_) > 4 and s_[4]]
    held = bilateral(shut, sub.node_xyz, sub.pitch, e, fx) if shut else None
    # a part resting on its seats is free until it presses into them: the
    # first Newton step (at no load, nothing pressed) would meet its rigid
    # motions, and the contact has no stiffness before it is pressed. A
    # spring 1/200000 of the contact's (E x pitch / 10^4) on the seats' nodes
    # takes those: the first iterate presses the seat, and the spring holds
    # a part that lifts off by under 1% of what its stiffness carries
    soft = np.zeros(sub.n_dof)
    for s_ in sseats:
        soft[(3 * np.asarray(s_[0])[:, None] + np.arange(3)).ravel()] = 1e-4 * e * sub.pitch
    soft = sp.diags(np.where(fx, 0.0, soft)).tocsr()
    held = soft if held is None else (held + soft).tocsr()
    return lin, held, obstacles(sseats, sub.node_xyz)


def _with(sd, held):
    """Diagonal springs (per dof) plus a sparse block, as solve_nonlinear takes them."""
    return sd if held is None else (sp.diags(sd) + held).tocsr()


def verify_mechanism(domain, xphys: np.ndarray, modulus: float, nu: float, input_case: int = 0,
                     output_case: int = 1, threshold: float = 0.5, input_scale: float = 1.0,
                     steps: int = 10, buckling: bool = True, material: str = "neo-hookean",
                     k_in: float = 0.0, k_out: float = 0.0) -> dict:
    """Check a compliant mechanism design (mechanism.optimize_mechanism) with
    large deflections: the solid cells (xphys > threshold) under the input
    case's force, output travel along the output case's direction, compared
    with the linear answer on the same solid mesh. With buckling, also the
    load factor at which the input force buckles the design.

    k_in, k_out: the optimization's springs (N/mm) at the input and output.
    Leave them at 0 for the free stroke under the actuator's force (a finger
    before it touches anything); give the optimization's values to check
    the case it was designed for.
    """
    from .mechanism import _spring_diag
    mesh = domain.mesh
    fin = domain.loads[input_case] * input_scale
    lout = domain.loads[output_case]
    keep = np.asarray(xphys) > threshold
    sub, el, fx, (f, lo), sseats = _seated_sub(domain, keep, [fin, lout])
    s_lin, s_held, s_contact = _seat_terms(sseats, sub, modulus, fx)
    dirn = lo.reshape(-1, 3).sum(axis=0)
    nrm = np.linalg.norm(dirn)
    if nrm == 0:
        raise ValueError("the output region has no solid cells under it")
    wts = np.abs(lo.reshape(-1, 3)).sum(axis=1) > 0
    lw = (wts[:, None] * (dirn / nrm)[None, :]).ravel() / max(wts.sum(), 1)

    report = {"elements": int(sub.n_elem), "inputForceKept": float(np.linalg.norm(f.reshape(-1, 3).sum(axis=0))
                                                                    / max(np.linalg.norm(fin.reshape(-1, 3).sum(axis=0)), 1e-30))}
    sd = _spring_diag(f, k_in, sub.n_dof) + _spring_diag(lo, k_out, sub.n_dof)
    sd[fx] = 0.0
    # the linear answer on the nonlinear element's own small-strain limit
    stiff = Stiffness(sub, nu, fx)
    k = (stiff.assemble(np.full(sub.n_elem, modulus)) + sp.diags(sd)).tocsr()
    if s_lin is not None:
        k = (k + s_lin).tocsr()
    ul = _Linear(sub).solve(k, np.where(fx, 0.0, f))
    report["linearOutput"] = float(lw @ ul)
    r = solve_nonlinear(sub, nu, modulus, fx, f, material=material, steps=steps, springs=_with(sd, s_held),
                        probes={"output": lw}, contact=s_contact or None)
    if s_contact:
        report["seats"] = [{"force": [round(float(v), 4) for v in c.info.get("force", np.zeros(3))]}
                           for c in s_contact]
    report["nonlinearOutput"] = float(lw @ r.u)
    report["loadFactorReached"] = r.load_factor
    report["converged"] = r.converged
    report["maxStress"] = float(r.stress.max())
    report["maxStrain"] = float(r.strain.max())
    report["history"] = r.history
    if r.message:
        report["message"] = r.message
    if report["linearOutput"]:
        report["nonlinearOverLinear"] = report["nonlinearOutput"] / report["linearOutput"]
    if buckling:
        b = linear_buckling(sub, nu, modulus, fx, f, n_modes=1,
                            springs=sd if s_lin is None else (sp.diags(sd) + s_lin).tocsr())
        report["bucklingFactor"] = float(b.factors[0])
    report["u"] = r.u
    report["elementIndex"] = el
    return report


def stroke_mechanism(domain, xphys: np.ndarray, modulus: float, nu: float, stroke: float, input_case: int = 0,
                     output_case: int = 1, k_out: float = 0.0, threshold: float = 0.5, steps: int = 10,
                     material: str = "neo-hookean") -> dict:
    """Drive a compliant mechanism the way a servo or a lead screw does: move
    the input region `stroke` mm along the input force's direction
    (prescribed, so a snap-through cannot run away) and follow the output
    with large deflections. k_out (N/mm): the workpiece, a grounded spring
    on the output; 0 for the free stroke.

    Returns the output's travel along its direction (nonlinear and linear),
    the actuator force it took (N, along the stroke), the grip force on the
    workpiece (k_out x travel), the geometric advantage (output travel /
    stroke) and mechanical advantage (grip force / actuator force), the
    peak stress and strain, and the per-step history."""
    from .mechanism import _spring_diag
    mesh = domain.mesh
    keep = np.asarray(xphys) > threshold
    sub, el, fx, (f, lo), sseats = _seated_sub(domain, keep, [domain.loads[input_case], domain.loads[output_case]])
    s_lin, s_held, s_contact = _seat_terms(sseats, sub, modulus, fx)
    fv = f.reshape(-1, 3)
    loaded = np.flatnonzero(np.abs(fv).sum(axis=1) > 0)
    if len(loaded) == 0:
        raise ValueError("the input region has no solid cells under it")
    din = fv.sum(axis=0)
    din /= np.linalg.norm(din)
    pd, pv = [], []
    for c in range(3):
        if abs(din[c]) > 1e-9:
            dofs = 3 * loaded + c
            dofs = dofs[~fx[dofs]]
            pd.append(dofs)
            pv.append(np.full(len(dofs), stroke * din[c]))
    pd, pv = np.concatenate(pd), np.concatenate(pv)
    dirn = lo.reshape(-1, 3).sum(axis=0)
    nrm = np.linalg.norm(dirn)
    if nrm == 0:
        raise ValueError("the output region has no solid cells under it")
    wts = np.abs(lo.reshape(-1, 3)).sum(axis=1) > 0
    lw = (wts[:, None] * (dirn / nrm)[None, :]).ravel() / max(wts.sum(), 1)
    sd = _spring_diag(lo, k_out, sub.n_dof)
    sd[fx] = 0.0
    # linear answer on the same mesh: K u = 0 with the input moved
    cons = fx.copy()
    cons[pd] = True
    stiff = Stiffness(sub, nu, cons)
    k_free = Stiffness(sub, nu, np.zeros(sub.n_dof, bool)).assemble(np.full(sub.n_elem, modulus))
    kc = (stiff.assemble(np.full(sub.n_elem, modulus)) + sp.diags(np.where(cons, 0.0, sd))).tocsr()
    if s_lin is not None:
        free = sp.diags((~cons).astype(float))
        kc = (kc + free @ s_lin @ free).tocsr()
        k_free = (k_free + s_lin).tocsr()
    up = np.zeros(sub.n_dof)
    up[pd] = pv
    rhs = np.where(cons, up, -(k_free @ up))
    ul = _Linear(sub).solve(kc, rhs)
    lin_force = float(((k_free @ ul).reshape(-1, 3)[np.unique(pd // 3)].sum(axis=0)) @ din)
    r = solve_nonlinear(sub, nu, modulus, fx, None, prescribed=(pd, pv), material=material, steps=steps,
                        springs=_with(sd, s_held), probes={"output": lw}, contact=s_contact or None)
    out_nl = float(lw @ r.u)
    force = float(np.asarray(r.history[-1]["reaction"]) @ din) if r.history else float("nan")
    rep = {"elements": int(sub.n_elem), "stroke": stroke, "kOut": k_out, "converged": r.converged,
           "strokeReached": r.load_factor * stroke,
           "linearOutput": float(lw @ ul), "output": out_nl, "linearActuatorForce": lin_force,
           "actuatorForce": force, "geometricAdvantage": out_nl / (r.load_factor * stroke) if r.load_factor else 0.0,
           "maxStress": float(r.stress.max()), "maxStrain": float(r.strain.max()),
           "history": [{"stroke": h["loadFactor"] * stroke, "output": h.get("output"),
                        "actuatorForce": float(np.asarray(h["reaction"]) @ din) if "reaction" in h else None,
                        **({"branchSwitch": True} if h.get("branchSwitch") else {})} for h in r.history]}
    if k_out > 0:
        rep["gripForce"] = k_out * out_nl
        rep["mechanicalAdvantage"] = rep["gripForce"] / force if force else None
    if r.message:
        rep["message"] = r.message
    return rep


def large_deflection_report(graph, spec: dict, material) -> dict:
    """The field graph's `largeDeflection` block: the `part` (a solid node,
    default the graph's output) voxelized at `pitch`, clamped inside
    `fixed`, under dead `loads`, prescribed `displacements` (an actuator's
    stroke), `tendons` (cables through guides at a tension, or wound in by
    a servo: stroke and stiffness) and `contact` (rigid obstacles, fixed or
    moving, and the part on itself), solved with large deflections.

    Reports how far the load got, peak strain and stress, each probe's
    travel, each tendon's travel and tension, each contact's force, nodes
    touching and penetration, and the step history."""
    from .contact import SelfContact, obstacle_from_spec
    from .impact import sample_core
    from .mechanism_nl import ServoTendon

    part = spec.get("part") or graph.output
    pitch = float(spec.get("pitch", 1.0))
    max_cells = int(spec.get("maxCells", 20000))
    b = graph.bounds(part)
    if b is None:
        raise ValueError(f"largeDeflection: node {part!r} has no bounds")
    for _ in range(8):
        inside, _, lo, h = sample_core(graph, part, None, pitch, bounds=b)
        if inside.sum() <= max_cells:
            break
        pitch *= 1.05 * (inside.sum() / max_cells) ** (1 / 3)
    ijk = np.argwhere(inside)
    if len(ijk) == 0:
        raise ValueError(f"largeDeflection: no cells inside {part!r} at pitch {pitch:g}")
    mesh = HexMesh(ijk, h, lo)

    def nodes_in(node, what):
        ids = np.flatnonzero(graph.evaluate(mesh.node_xyz, node) <= 0.5 * h)
        if len(ids) == 0:
            raise ValueError(f"largeDeflection: no nodes inside {what} {node!r}")
        return ids

    def where(item, what):
        if "region" in item:
            return nodes_in(item["region"], what)
        if "at" in item:
            return nodes_near(mesh, item["at"], float(item.get("radius", 1.5 * h)))
        raise ValueError(f"largeDeflection: {what} needs a region (node) or at (point)")

    fixed = np.zeros(mesh.n_dof, bool)
    fn = nodes_in(spec["fixed"], "fixed")
    for a in range(3):
        fixed[3 * fn + a] = True
    force = np.zeros(mesh.n_dof)
    for ld in spec.get("loads", []):
        ids = where(ld, "load")
        force[(3 * ids[:, None] + np.arange(3)).ravel()] += np.tile(np.asarray(ld["force"], float) / len(ids), len(ids))
    pd, pv = [], []
    for dsp in spec.get("displacements", []):
        ids = where(dsp, "displacement")
        mv = np.asarray(dsp["move"], float)
        for c in range(3):
            if dsp.get("free") and abs(mv[c]) < 1e-12:
                continue
            dofs = 3 * ids + c
            dofs = dofs[~fixed[dofs]]
            pd.append(dofs)
            pv.append(np.full(len(dofs), mv[c]))
    prescribed = (np.concatenate(pd), np.concatenate(pv)) if pd else None
    tendons = []
    for t in spec.get("tendons", []):
        path = []
        for pt in t["path"]:
            path.append(where(pt, "tendon guide") if isinstance(pt, dict) else np.asarray(pt, float))
        if "stroke" in t:
            tendons.append(ServoTendon(path, float(t["stroke"]), float(t["stiffness"])))
        else:
            tendons.append(Tendon(float(t["tension"]), path))
    contact = []
    cs = spec.get("contact") or {}
    stiff = {k: cs[k] for k in ("stiffness", "friction") if k in cs}
    for ob in cs.get("obstacles", []):
        contact.append(obstacle_from_spec({**stiff, **ob}))
    if cs.get("self"):
        contact.append(SelfContact(**stiff))
    probes = {}
    for p in spec.get("probes", []):
        ids = where(p, "probe")
        d = np.asarray(p["direction"], float)
        d = d / np.linalg.norm(d)
        w = np.zeros(mesh.n_dof)
        for c in range(3):
            w[3 * ids + c] = d[c] / len(ids)
        probes[p.get("name") or f"probe{len(probes)}"] = w
    E, nu = float(material.E), float(spec.get("nu", material.nu))
    r = solve_nonlinear(mesh, nu, E, fixed, force if force.any() else None, prescribed,
                        material=spec.get("model", "neo-hookean"), steps=int(spec.get("steps", 10)),
                        tendons=tendons, contact=contact, probes=probes)
    last = r.history[-1] if r.history else {}
    out = {"cells": int(mesh.n_elem), "pitch": h, "converged": r.converged, "loadReached": r.load_factor,
           "maxStrain": float(r.strain.max()), "maxStress": float(r.stress.max()),
           "maxDisplacement": float(np.linalg.norm(r.u.reshape(-1, 3), axis=1).max())}
    if probes:
        out["probes"] = {k: last.get(k) for k in probes}
    if tendons:
        out["tendons"] = [{"travel": last.get(f"tendon{i}Travel"),
                           "tension": last.get(f"tendon{i}Tension", r.load_factor * getattr(t, "tension", 0.0))}
                          for i, t in enumerate(tendons)]
    if contact:
        names = [getattr(c, "name", None) or (c.shape if hasattr(c, "shape") else "self") for c in contact]
        out["contact"] = [{"name": nm, **(last.get(f"contact{i}") or {})} for i, nm in enumerate(names)]
    if prescribed is not None and "reaction" in last:
        out["actuatorForce"] = last["reaction"]
    if spec.get("maxStrain") is not None:
        out["ok"] = bool(r.converged and out["maxStrain"] <= float(spec["maxStrain"]))
    if r.message:
        out["message"] = r.message
    keep = ("loadFactor", "newton", "branchSwitch", *probes)
    out["history"] = [{**{k: h_[k] for k in keep if k in h_},
                       **{k: v for k, v in h_.items() if k.startswith(("tendon", "contact"))}} for h_ in r.history]
    return out
