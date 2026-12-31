"""Compiled kernels for the tet confirm's quadratic elasticity solve
(crosscheck._solve) and its assembly.

The solve is CG with a two-level preconditioner: symmetric Gauss-Seidel on
the quadratic (P2) system and an exact solve of the linear (vertex, P1)
system. It used to run one CG per load case on threads, each case's
Gauss-Seidel on one core and its coarse level one smoothed-aggregation
V-cycle. On the robot-arm upper arm (2.25M dofs, three cases) that took
65-71 iterations and 250 s; the V-cycle was the weak part: with the P1
level factored (PARDISO, 1.3 GB) the same cases take 19-21 iterations.
Here the cases run in step (one CG per case, each with its own step
lengths and stopping test, so the same answers as one at a time), so one
factor solve serves all of them, and the Gauss-Seidel runs on every core:

- Nodes are numbered by colour (`color_order`): a greedy colouring in
  reverse Cuthill-McKee order of the node graph, no two nodes of one
  element alike (about 20 colours). Nodes of one colour share no matrix
  entry, so a colour is relaxed all at once, every load case together
  (`sgs`). Colours ascending then descending is a symmetric sweep, so the
  preconditioner is symmetric and CG applies.
- `spmm` is the matrix times all cases at once (the matrix is read once
  for all of them).

- `Blocked` keeps the matrix's numbers and its node graph, not its CSR
  column indices: the graph says them (crosscheck._assemble lays rows out
  node by node), a ninth of the memory (upper arm 0.95 GB -> 0.1 GB),
  which leaves room for the coarse factor.

Every kernel's arithmetic is independent of the number of threads, so a
solve repeats to the bit. Indices go through uint64, as in amgfast.
"""
from __future__ import annotations

import numpy as np

try:
    import numba as nb

    from . import meshops  # noqa: F401 - caps numba's threads at LOADPATH_THREADS
except ImportError:  # pragma: no cover - numba is a dependency
    nb = None

U = np.uint64


def _u(a):
    """An index array viewed unsigned (they are never negative)."""
    a = np.ascontiguousarray(a)
    return a.view(np.uint32 if a.dtype.itemsize == 4 else np.uint64)


if nb is not None:

    @nb.njit(cache=True, nogil=True)
    def _greedy_colors(nptr, nind, order, width):
        n = nptr.size - 1
        color = np.full(n, -1, np.int64)
        stamp = np.full(width, -1, np.int64)
        ncol = 0
        for t in range(n):
            i = order[t]
            for jj in range(nptr[i], nptr[i + 1]):
                c = color[nind[jj]]
                if c >= 0:
                    stamp[c] = t
            c = 0
            while stamp[c] == t:
                c += 1
            color[i] = c
            ncol = max(ncol, c + 1)
        return color, ncol

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _sgs(Ap, Aj, Ax, X, B, bounds):
        ncol = bounds.size - 1
        k = X.shape[1]
        for s in range(2 * ncol):
            back = s >= ncol
            c = 2 * ncol - 1 - s if back else s
            lo = bounds[c]
            hi = bounds[c + 1]
            nch = 64
            step = (hi - lo + nch - 1) // nch
            for t in nb.prange(nch):
                acc = np.empty(k)
                for v in range(lo + t * step, min(hi, lo + (t + 1) * step)):
                    for d in range(3):
                        dd = 2 - d if back else d
                        ui = U(3 * v + dd)
                        for r in range(k):
                            acc[r] = B[ui, r]
                        diag = 0.0
                        jj = U(Ap[ui])
                        end = U(Ap[ui + U(1)])
                        while jj < end:
                            j = U(Aj[jj])
                            a = Ax[jj]
                            if j == ui:
                                diag = a
                            else:
                                for r in range(k):
                                    acc[r] -= a * X[j, r]
                            jj += U(1)
                        if diag != 0.0:
                            for r in range(k):
                                X[ui, r] = acc[r] / diag

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _nsgs(nptr, nind, Ax, X, B, bounds, zero):
        # _sgs on the node layout (Blocked): node i's row d is 3 deg(i)
        # numbers from 9 nptr[i] + 3 deg(i) d, columns 3 w + 0..2 for its
        # neighbours w = nind[nptr[i]:nptr[i+1]] in order, as the CSR has
        # them: the same numbers in the same order, the same bits. A
        # neighbour's three numbers go in one pass over the cases, so the
        # row's sums are loaded and stored once for them, not three times.
        # `zero`: X is all zero on entry, so the first sweep's neighbours
        # not yet relaxed (every later node: colours ascend) add nothing
        ncol = bounds.size - 1
        k = X.shape[1]
        for s in range(2 * ncol):
            back = s >= ncol
            c = 2 * ncol - 1 - s if back else s
            lo = bounds[c]
            hi = bounds[c + 1]
            nch = 64
            step = (hi - lo + nch - 1) // nch
            for t in nb.prange(nch):
                acc = np.empty(k, X.dtype)
                for v in range(lo + t * step, min(hi, lo + (t + 1) * step)):
                    n0 = U(nptr[v])
                    deg = U(nptr[v + 1]) - n0
                    for d in range(3):
                        dd = 2 - d if back else d
                        ui = U(3 * v + dd)
                        for r in range(k):
                            acc[r] = B[ui, r]
                        diag = Ax.dtype.type(0)
                        base = U(9) * n0 + U(3) * deg * U(dd)
                        for q in range(deg):
                            w = U(nind[n0 + U(q)])
                            if zero and not back and w > U(v):
                                break
                            p = base + U(3 * q)
                            j = U(3) * w
                            if w == U(v):
                                for cj in range(3):
                                    a = Ax[p + U(cj)]
                                    if cj == dd:
                                        diag = a
                                    else:
                                        for r in range(k):
                                            acc[r] -= a * X[j + U(cj), r]
                            else:
                                a0 = Ax[p]
                                a1 = Ax[p + U(1)]
                                a2 = Ax[p + U(2)]
                                for r in range(k):
                                    acc[r] = ((acc[r] - a0 * X[j, r]) - a1 * X[j + U(1), r]) - a2 * X[j + U(2), r]
                        if diag != 0.0:
                            for r in range(k):
                                X[ui, r] = acc[r] / diag

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _nspmm(nptr, nind, Ax, X, Y):
        # _spmm on the node layout (see _nsgs): node by node, its 3 rows
        n = nptr.size - 1
        k = Y.shape[1]
        nch = 256
        step = (n + nch - 1) // nch
        for c in nb.prange(nch):
            acc = np.empty(k, X.dtype)
            for v in range(c * step, min(n, (c + 1) * step)):
                n0 = U(nptr[v])
                deg = U(nptr[v + 1]) - n0
                for d in range(3):
                    ui = U(3 * v + d)
                    for r in range(k):
                        acc[r] = 0.0
                    base = U(9) * n0 + U(3) * deg * U(d)
                    for q in range(deg):
                        j = U(3) * U(nind[n0 + U(q)])
                        p = base + U(3 * q)
                        a0 = Ax[p]
                        a1 = Ax[p + U(1)]
                        a2 = Ax[p + U(2)]
                        for r in range(k):
                            acc[r] = ((acc[r] + a0 * X[j, r]) + a1 * X[j + U(1), r]) + a2 * X[j + U(2), r]
                    for r in range(k):
                        Y[ui, r] = acc[r]

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _spmm(Ap, Aj, Ax, X, Y):
        n = Y.shape[0]
        k = Y.shape[1]
        nch = 256
        step = (n + nch - 1) // nch
        for c in nb.prange(nch):
            acc = np.empty(k)
            for i in range(c * step, min(n, (c + 1) * step)):
                ui = U(i)
                for r in range(k):
                    acc[r] = 0.0
                jj = U(Ap[ui])
                end = U(Ap[ui + U(1)])
                while jj < end:
                    a = Ax[jj]
                    j = U(Aj[jj])
                    for r in range(k):
                        acc[r] += a * X[j, r]
                    jj += U(1)
                for r in range(k):
                    Y[ui, r] = acc[r]

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _scatter(cc, ke, nptr, nind, data, nparts):
        ne, m = cc.shape
        n = nptr.size - 1
        for t in nb.prange(nparts):
            r0 = t * n // nparts
            r1 = (t + 1) * n // nparts
            for e in range(ne):
                for a in range(m):
                    i = cc[e, a]
                    if i < r0 or i >= r1:
                        continue
                    lo, hi = nptr[i], nptr[i + 1]
                    deg = hi - lo
                    for b in range(m):
                        j = cc[e, b]
                        l, h = lo, hi
                        while l < h:            # nind[lo:hi] is sorted
                            mid = (l + h) >> 1
                            if nind[mid] < j:
                                l = mid + 1
                            else:
                                h = mid
                        off = 3 * (l - lo)
                        for ci in range(3):
                            base = 9 * lo + 3 * deg * ci + off
                            for cj in range(3):
                                data[base + cj] += ke[e, 3 * a + ci, 3 * b + cj]


    @nb.njit(cache=True, parallel=True, nogil=True)
    def _stress_samples(nodes, conn, us, c, lams, edges, w, sig):
        ne = conn.shape[0]
        ns = lams.shape[0]
        nf = us.shape[0]
        for e in nb.prange(ne):
            x0 = nodes[conn[e, 0]]
            j = np.empty((3, 3))
            for k in range(3):
                xk = nodes[conn[e, k + 1]]
                for d in range(3):
                    j[d, k] = xk[d] - x0[d]
            det = (j[0, 0] * (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1])
                   - j[0, 1] * (j[1, 0] * j[2, 2] - j[1, 2] * j[2, 0])
                   + j[0, 2] * (j[1, 0] * j[2, 1] - j[1, 1] * j[2, 0]))
            inv = np.empty((3, 3))
            inv[0, 0] = (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1]) / det
            inv[0, 1] = (j[0, 2] * j[2, 1] - j[0, 1] * j[2, 2]) / det
            inv[0, 2] = (j[0, 1] * j[1, 2] - j[0, 2] * j[1, 1]) / det
            inv[1, 0] = (j[1, 2] * j[2, 0] - j[1, 0] * j[2, 2]) / det
            inv[1, 1] = (j[0, 0] * j[2, 2] - j[0, 2] * j[2, 0]) / det
            inv[1, 2] = (j[0, 2] * j[1, 0] - j[0, 0] * j[1, 2]) / det
            inv[2, 0] = (j[1, 0] * j[2, 1] - j[1, 1] * j[2, 0]) / det
            inv[2, 1] = (j[0, 1] * j[2, 0] - j[0, 0] * j[2, 1]) / det
            inv[2, 2] = (j[0, 0] * j[1, 1] - j[0, 1] * j[1, 0]) / det
            g = np.empty((4, 3))          # gradients of the barycentrics
            for d in range(3):
                g[1, d] = inv[0, d]
                g[2, d] = inv[1, d]
                g[3, d] = inv[2, d]
                g[0, d] = -(inv[0, d] + inv[1, d] + inv[2, d])
            vol = abs(det) / 6.0
            dn = np.empty((10, 3))
            eps = np.empty(6)
            for k in range(ns):
                row = e * ns + k
                w[row] = vol / ns
                for i in range(4):
                    for d in range(3):
                        dn[i, d] = (4.0 * lams[k, i] - 1.0) * g[i, d]
                for m in range(6):
                    a = edges[m, 0]
                    b = edges[m, 1]
                    for d in range(3):
                        dn[4 + m, d] = 4.0 * (lams[k, b] * g[a, d] + lams[k, a] * g[b, d])
                for f in range(nf):
                    for q in range(6):
                        eps[q] = 0.0
                    for nn in range(10):
                        node = conn[e, nn]
                        ux = us[f, node, 0]
                        uy = us[f, node, 1]
                        uz = us[f, node, 2]
                        dx = dn[nn, 0]
                        dy = dn[nn, 1]
                        dz = dn[nn, 2]
                        eps[0] += dx * ux
                        eps[1] += dy * uy
                        eps[2] += dz * uz
                        eps[3] += dy * ux + dx * uy
                        eps[4] += dz * uy + dy * uz
                        eps[5] += dz * ux + dx * uz
                    for q in range(6):
                        acc = 0.0
                        for r in range(6):
                            acc += c[q, r] * eps[r]
                        sig[f, row, q] = acc


    # the CG's vector work, a pass over the rows on every core. Sums go by
    # blocks of rows, added in order: the same bits on any thread count

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _dots(A, B):
        n, k = A.shape
        step = 16384
        nch = (n + step - 1) // step
        part = np.zeros((nch, k))
        for c in nb.prange(nch):
            acc = np.zeros(k)
            for i in range(c * step, min(n, (c + 1) * step)):
                for r in range(k):
                    acc[r] += A[i, r] * B[i, r]
            part[c] = acc
        out = np.zeros(k)
        for c in range(nch):
            for r in range(k):
                out[r] += part[c, r]
        return out

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _axpy(a, X, Y):
        for i in nb.prange(X.shape[0]):
            for r in range(X.shape[1]):
                Y[i, r] += a[r] * X[i, r]

    @nb.njit(cache=True, parallel=True, nogil=True)
    def _direction(Z, beta, active, P):
        for i in nb.prange(P.shape[0]):
            for r in range(P.shape[1]):
                if active[r]:
                    P[i, r] = Z[i, r] + beta[r] * P[i, r]


def available() -> bool:
    return nb is not None


def color_order(nptr, nind):
    """(q, bounds): new node i is old node q[i]; colour c is new nodes
    bounds[c]:bounds[c + 1]. Greedy in reverse Cuthill-McKee order of the
    node graph (nptr, nind), so each colour's nodes keep some locality."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    n = len(nptr) - 1
    nptr = np.asarray(nptr, np.int64)
    nind = np.asarray(nind, np.int64)
    g = sp.csr_matrix((np.ones(len(nind), np.int8), nind, nptr), shape=(n, n))
    rcm = reverse_cuthill_mckee(g, symmetric_mode=True).astype(np.int64)
    del g
    width = int(np.diff(nptr).max(initial=0)) + 2
    color, ncol = _greedy_colors(nptr, nind, rcm, width)
    rank = np.empty(n, np.int64)
    rank[rcm] = np.arange(n)
    q = np.lexsort((rank, color))
    bounds = np.searchsorted(color[q], np.arange(ncol + 1)).astype(np.int64)
    return q, bounds


def scatter(cc, ke, nptr, nind, data):
    """Add element matrices `ke` (ne, 3m, 3m) on nodes `cc` (ne, m) into the
    node-blocked CSR `data` (crosscheck._scatter's layout), rows split among
    threads: each part adds the rows it owns, elements in order, so every
    entry is summed in the serial order (the same bits on any thread
    count)."""
    _scatter(np.ascontiguousarray(cc, np.int64), np.ascontiguousarray(ke), nptr, nind, data, 64)


def stress_samples(nodes, conn, us, c, lams, edges):
    """Stress (6, Voigt, engineering shear) at barycentric points `lams` of
    each P2 element, for each displacement field in `us`, and each point's
    weight (its element's volume over the points): (w (ne ns,), [sig
    (ne ns, 6)]), rows element-major. crosscheck._averaged_stress's numpy
    loop as one pass on every core (the turret: 1 s against 10)."""
    ne, ns = len(conn), len(lams)
    w = np.empty(ne * ns)
    stack = np.ascontiguousarray(np.stack([np.asarray(u, np.float64).reshape(-1, 3) for u in us]))
    sig = np.empty((len(us), ne * ns, 6))
    _stress_samples(np.ascontiguousarray(nodes, np.float64), np.ascontiguousarray(conn, np.int64), stack,
                    np.ascontiguousarray(c, np.float64), np.ascontiguousarray(lams, np.float64),
                    np.ascontiguousarray(edges, np.int64), w, sig)
    return w, list(sig)


class Blocked:
    """A node-blocked matrix (3 rows per node, colours `bounds`) as the
    solve's operators: `mv(X)` = K X and `sgs(X, B)` one symmetric
    multicolour Gauss-Seidel sweep on K X = B, for X, B (dofs, cases).

    `k` is a CSR matrix, or (data, nptr, nind): the numbers of a CSR laid
    out from the node graph (crosscheck._assemble), whose column indices
    the graph says, so they are not kept. The upper arm's stiffness, 238M
    numbers: its CSR indices are 0.95 GB, its node graph 0.1 GB; the same
    products and sweeps to the bit."""

    def __init__(self, k, bounds):
        self.bounds = np.asarray(bounds, np.int64)
        if isinstance(k, tuple):
            self.data, nptr, nind = k
            self._p, self._j, self._graph = _u(np.asarray(nptr, np.int64)), _u(nind), True
        else:
            self.data = k.data
            self._p, self._j, self._graph = _u(k.indptr), _u(k.indices), False

    def single(self):
        """The same operators in single precision, for the preconditioner: half the bytes to read (the matrix and the
        vectors are far past the caches, so the sweeps go at the memory's pace)."""
        out = object.__new__(Blocked)
        out.__dict__.update(self.__dict__, data=self.data.astype(np.float32))
        return out

    def mv(self, X):
        Y = np.empty_like(X)
        (_nspmm if self._graph else _spmm)(self._p, self._j, self.data, X, Y)
        return Y

    def sgs(self, X, B, zero=False):
        """`zero`: X is all zero on entry (the same answer, sooner)."""
        if self._graph:
            _nsgs(self._p, self._j, self.data, X, B, self.bounds, zero)
        else:
            _sgs(self._p, self._j, self.data, X, B, self.bounds)


def cg(B, precond, mv, rtol=1e-7, maxiter=2000):
    """One preconditioned CG per column of B, in step: each its own step
    lengths, stopping at ||r|| <= rtol ||b|| as scipy's cg does, so each
    column's answer is what a CG of its own would give. Returns (X, the
    iterations each took)."""
    _n, k = B.shape
    X = np.zeros_like(B)
    R = B.copy()
    tol = rtol * np.sqrt(_dots(B, B))
    active = np.sqrt(_dots(R, R)) > tol
    its = np.zeros(k, np.int64)
    if not active.any():
        return X, its
    Z = precond(R)
    P = Z.copy()
    rz = _dots(R, Z)
    for _ in range(maxiter):
        AP = mv(P)
        pap = _dots(P, AP)
        alpha = np.where(active, rz / np.where(pap != 0.0, pap, 1.0), 0.0)
        _axpy(alpha, P, X)
        _axpy(-alpha, AP, R)
        its += active
        active = active & (np.sqrt(_dots(R, R)) > tol)
        if not active.any():
            break
        Z = precond(R)
        rz2 = _dots(R, Z)
        beta = np.where(active, rz2 / np.where(rz != 0.0, rz, 1.0), 0.0)
        _direction(Z, beta, active, P)
        rz = np.where(active, rz2, rz)
    return X, its
