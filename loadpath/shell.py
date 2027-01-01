"""Thin flat-facet shell finite elements: stiffness, stress and linear buckling of folded sheet.

Three nodes, six unknowns each (three moves, three turns). Bending is the discrete Kirchhoff triangle (Batoz, Bathe
and Ho 1980), so a sheet is taken as thin: no shear flexibility. Stretching is Felippa's optimal triangle with drilling
turns (Felippa, "A study of optimal membrane triangles with drilling freedoms", CMAME 192, 2003), which bends in its
own plane without the locking of the plain constant-strain triangle; that matters where a flange works as a deep beam.
Buckling uses the consistent geometric stiffness of straight-sided shape functions.

Nodes of a clamped patch (under a bolt head and its washer) ride one rigid body: `Rigid`. A flat that rests on a hard
face pushes on it but does not pull: `lean`.

Checked against closed forms in tests/test_shell.py: constant strain and constant curvature exactly, a clamped round
plate, a cantilever loaded in its plane, a channel section's bending stiffness, a simply supported plate's buckling."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["Shell", "Rigid", "von_mises"]

_BETA = (1.0, 2.0, 1.0, 0.0, 1.0, -1.0, -1.0, -1.0, -2.0)         # Felippa 2003, table 1, the optimal member


def _elasticity(E, nu):
    return E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, 0.5 * (1 - nu)]])


def _membrane(x, y, nu):
    """Per element (corner coordinates x, y, shape (m, 3)): basic strain (m,3,9) and the higher-order strain at the three
    corners (m,3,3,9), over the unknowns u1 v1 turn1 u2 ..."""
    d = lambda a, i, j: a[:, i] - a[:, j]                          # noqa: E731
    A = 0.5 * (d(x, 1, 0) * d(y, 2, 0) - d(x, 2, 0) * d(y, 1, 0))
    m, z = len(A), np.zeros(len(A))
    ab = 1.5 / 6.0
    L = np.empty((m, 3, 9))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        yjk, xkj = d(y, j, k), d(x, k, j)
        yik, yij_, xji, xki = d(y, i, k), d(y, j, i), d(x, i, j), d(x, k, i)
        L[:, :, 3 * i] = np.stack([yjk, z, xkj], 1)
        L[:, :, 3 * i + 1] = np.stack([z, xkj, yjk], 1)
        L[:, :, 3 * i + 2] = ab * np.stack([yjk * (yik - yij_), xkj * (xki - xji), 2 * (xki * yik - xji * yij_)], 1)
    basic = 0.5 * L / A[:, None, None]
    # hierarchical turns: the corner turn less the rigid turn of the straight-sided triangle
    T = np.empty((m, 3, 9))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        T[:, :, 3 * i] = (d(x, k, j) / (4 * A))[:, None]
        T[:, :, 3 * i + 1] = (d(y, k, j) / (4 * A))[:, None]
        T[:, :, 3 * i + 2] = np.eye(3)[i]
    x12, x23, x31, y12, y23, y31 = d(x, 0, 1), d(x, 1, 2), d(x, 2, 0), d(y, 0, 1), d(y, 1, 2), d(y, 2, 0)
    x21, x32, x13, y21, y32, y13 = -x12, -x23, -x31, -y12, -y23, -y31
    l21, l32, l13 = x21 ** 2 + y21 ** 2, x32 ** 2 + y32 ** 2, x13 ** 2 + y13 ** 2
    Te = np.stack([np.stack([y23 * y13 * l21, y31 * y21 * l32, y12 * y32 * l13], 1),
                   np.stack([x23 * x13 * l21, x31 * x21 * l32, x12 * x32 * l13], 1),
                   np.stack([(y23 * x31 + x32 * y13) * l21, (y31 * x12 + x13 * y21) * l32,
                             (y12 * x23 + x21 * y32) * l13], 1)], 1) / (4 * A * A)[:, None, None]
    b = dict(enumerate(_BETA, 1))
    sides = np.stack([1 / l21, 1 / l32, 1 / l13], 1)[:, :, None] * (2 * A / 3)[:, None, None]
    Q = [sides * np.array(q)[None] for q in (
        [[b[1], b[2], b[3]], [b[4], b[5], b[6]], [b[7], b[8], b[9]]],
        [[b[9], b[7], b[8]], [b[3], b[1], b[2]], [b[6], b[4], b[5]]],
        [[b[5], b[6], b[4]], [b[8], b[9], b[7]], [b[2], b[3], b[1]]])]
    scale = 1.5 * np.sqrt(max(0.5 * (1 - 4 * nu * nu), 0.01))
    higher = np.stack([scale * Te @ q @ T for q in Q], 1)
    return A, basic, higher


def _curvature(x, y, A, xi, eta):
    """Discrete Kirchhoff curvature matrix (m,3,9) at area coordinates (xi, eta), over w, w_y, -w_x at each corner."""
    d = lambda a, i, j: a[:, i] - a[:, j]                          # noqa: E731
    P, q, t, r = {}, {}, {}, {}
    for k, (i, j) in {4: (1, 2), 5: (2, 0), 6: (0, 1)}.items():
        a, b = d(x, i, j), d(y, i, j)
        l2 = a * a + b * b
        P[k], q[k], t[k], r[k] = -6 * a / l2, 3 * a * b / l2, -6 * b / l2, 3 * b * b / l2
    a, b = 1 - 2 * xi, 1 - 2 * eta
    P4, P5, P6, q4, q5, q6 = P[4], P[5], P[6], q[4], q[5], q[6]
    t4, t5, t6, r4, r5, r6 = t[4], t[5], t[6], r[4], r[5], r[6]
    e, s = eta, xi
    Hxx = np.stack([P6 * a + (P5 - P6) * e, q6 * a - (q5 + q6) * e, -4 + 6 * (s + e) + r6 * a - e * (r5 + r6),
                    -P6 * a + e * (P4 + P6), q6 * a - e * (q6 - q4), -2 + 6 * s + r6 * a + e * (r4 - r6),
                    -e * (P5 + P4), e * (q4 - q5), -e * (r5 - r4)], 1)
    Hyx = np.stack([t6 * a + e * (t5 - t6), 1 + r6 * a - e * (r5 + r6), -q6 * a + e * (q5 + q6),
                    -t6 * a + e * (t4 + t6), -1 + r6 * a + e * (r4 - r6), -q6 * a - e * (q4 - q6),
                    -e * (t4 + t5), e * (r4 - r5), -e * (q4 - q5)], 1)
    Hxe = np.stack([-P5 * b - s * (P6 - P5), q5 * b - s * (q5 + q6), -4 + 6 * (s + e) + r5 * b - s * (r5 + r6),
                    s * (P4 + P6), s * (q4 - q6), -s * (r6 - r4),
                    P5 * b - s * (P4 + P5), q5 * b + s * (q4 - q5), -2 + 6 * e + r5 * b + s * (r4 - r5)], 1)
    Hye = np.stack([-t5 * b - s * (t6 - t5), 1 + r5 * b - s * (r5 + r6), -q5 * b + s * (q5 + q6),
                    s * (t4 + t6), s * (r4 - r6), -s * (q4 - q6),
                    t5 * b - s * (t4 + t5), -1 + r5 * b + s * (r4 - r5), -q5 * b - s * (q4 - q5)], 1)
    x31, x12, y31, y12 = (v[:, None] for v in (d(x, 2, 0), d(x, 0, 1), d(y, 2, 0), d(y, 0, 1)))
    return np.stack([y31 * Hxx + y12 * Hxe, -x31 * Hyx - x12 * Hye,
                     -x31 * Hxx - x12 * Hxe + y31 * Hyx + y12 * Hye], 1) / (2 * A)[:, None, None]


def von_mises(s):
    return np.sqrt(np.maximum(s[..., 0] ** 2 - s[..., 0] * s[..., 1] + s[..., 1] ** 2 + 3 * s[..., 2] ** 2, 0.0))


class Rigid:
    """Nodes that move as one body about `at`. `fixed`: the body does not move."""

    def __init__(self, nodes, at, fixed=False):
        self.nodes, self.at, self.fixed = np.asarray(nodes, int), np.asarray(at, float), fixed


_CORNERS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
_MID = ((0.5, 0.0), (0.5, 0.5), (0.0, 0.5))


class Shell:
    """X (n,3) nodes, F (m,3) facets, t thickness (one or per facet), E and nu. Bodies ride together (`Rigid`)."""

    def __init__(self, X, F, t, E, nu, bodies=(), pinned=()):
        """`close()` when done with it. `pinned`: further unknowns held at zero, as 6*node + 0..5."""
        self.X, self.F = np.asarray(X, float), np.asarray(F, int)
        self.t = np.broadcast_to(np.asarray(t, float), len(self.F)).copy()
        self.D, self.nu, self.bodies = _elasticity(E, nu), nu, list(bodies)
        P = self.X[self.F]
        e1 = P[:, 1] - P[:, 0]
        n = np.cross(e1, P[:, 2] - P[:, 0])
        e1 = e1 / np.linalg.norm(e1, axis=1)[:, None]
        n = n / np.linalg.norm(n, axis=1)[:, None]
        self.R = np.stack([e1, np.cross(n, e1), n], 1)             # rows: the facet's own axes
        local = np.einsum("mij,mkj->mki", self.R, P - P[:, :1])
        self.x, self.y = local[..., 0], local[..., 1]
        self.A, self.Bm, self.Bh = _membrane(self.x, self.y, nu)
        self.Bc = np.stack([_curvature(self.x, self.y, self.A, *p) for p in _CORNERS], 1)
        self._faces = {}
        self._reduce(pinned)
        self.K = self._assemble(self._stiffness())
        self._solve, self.close = _factor(self.K)

    # -- assembly

    def _to_local(self, K, idx):
        """Element matrices over the local unknowns `idx` (positions among 6 per node), turned to the global axes."""
        m = len(self.F)
        full = np.zeros((m, 18, 18))
        full[np.ix_(range(m), idx, idx)] = K
        G = np.zeros((m, 18, 18))
        for i in range(6):
            G[:, 3 * i:3 * i + 3, 3 * i:3 * i + 3] = self.R
        return np.einsum("mji,mjk,mkl->mil", G, full, G, optimize=True)

    _M = [0, 1, 5, 6, 7, 11, 12, 13, 17]                            # u v turn-about-normal
    _B = [2, 3, 4, 8, 9, 10, 14, 15, 16]                            # w and the turns about local x, y

    def _stiffness(self):
        A, t, D = self.A, self.t, self.D
        w = (A * t)[:, None, None]
        Km = w * np.einsum("mji,jk,mkl->mil", self.Bm, D, self.Bm, optimize=True)
        for a, b in ((0, 1), (1, 2), (2, 0)):                      # midside points, as Felippa integrates it
            h = 0.5 * (self.Bh[:, a] + self.Bh[:, b])
            Km += w / 3 * np.einsum("mji,jk,mkl->mil", h, D, h, optimize=True)
        Kb = 0
        for p in _MID:
            B = _curvature(self.x, self.y, A, *p)
            Kb = Kb + (A * t ** 3 / 36)[:, None, None] * np.einsum("mji,jk,mkl->mil", B, D, B, optimize=True)
        return self._to_local(Km, self._M) + self._to_local(Kb, self._B)

    def _reduce(self, pinned):
        """T: every node's unknowns from the free ones and the bodies' six."""
        n = len(self.X)
        owner = np.full(n, -1)
        for b, body in enumerate(self.bodies):
            owner[body.nodes] = b
        free = np.ones(6 * n, bool)
        free[(6 * np.flatnonzero(owner >= 0)[:, None] + np.arange(6)).ravel()] = False
        free[np.asarray(list(pinned), int)] = False
        at = np.flatnonzero(free)
        rows, cols, vals = [at], [np.arange(len(at))], [np.ones(len(at))]
        c = len(at)
        self.body_at = []
        for body in self.bodies:
            if body.fixed:
                self.body_at.append(None)
                continue
            self.body_at.append(c)
            r, k = self.X[body.nodes] - body.at, body.nodes
            one = np.ones(len(k))
            for i in range(6):
                rows.append(6 * k + i), cols.append(np.full(len(k), c + i)), vals.append(one)
            # move = turn x r
            for i, j, s in ((0, 4, 2), (1, 5, 0), (2, 3, 1)):
                rows.append(6 * k + i), cols.append(np.full(len(k), c + j)), vals.append(r[:, s])
            for i, j, s in ((0, 5, 1), (1, 3, 2), (2, 4, 0)):
                rows.append(6 * k + i), cols.append(np.full(len(k), c + j)), vals.append(-r[:, s])
            c += 6
        self.T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (6 * n, c))
        self.dof = (6 * self.F[:, :, None] + np.arange(6)).reshape(-1, 18)

    def _assemble(self, Ke, full=False):
        n = 6 * len(self.X)
        K = sp.csr_matrix((Ke.ravel(), (np.repeat(self.dof, 18, 1).ravel(), np.tile(self.dof, 18).ravel())), (n, n))
        return K if full else (self.T.T @ K @ self.T).tocsr()

    # -- loads and answers

    def load(self, body_loads=(), acceleration=None, density=0.0, node_loads=None):
        """Right-hand side. body_loads: (body index, force, moment about its `at`). acceleration: mm/s^2 felt by the
        sheet's own mass, density t/mm^3."""
        f = np.zeros(6 * len(self.X))
        if acceleration is not None:
            w = np.repeat(self.A * self.t * density / 3, 3)
            for i in range(3):
                np.add.at(f, 6 * self.F.ravel() + i, w * acceleration[i])
        if node_loads is not None:
            f += np.asarray(node_loads, float).ravel()
        b = self.T.T @ f
        for i, force, moment in body_loads:
            c = self.body_at[i]
            if c is not None:
                b[c:c + 6] += np.concatenate([force, moment])
        return b, f

    def solve(self, b):
        """Displacements (n,6) under the reduced right-hand side `b`."""
        return (self.T @ self._solve(b)).reshape(-1, 6)

    def lean(self, b, f, nodes, n):
        """Solve with `nodes` (none of them clamped) resting on a hard flat face they can lift off but not pass, `n` pointing into it.

        The face pushes with p >= 0 where the sheet touches: least of p C p / 2 - p d with d the reach past the face
        without it and C how far the sheet gives there. Returns displacements and the loads with the pushes added."""
        from scipy.optimize import nnls
        u = self.solve(b)
        if not len(nodes) or (u[nodes, :3] @ n).max() <= 0:
            return u, f
        key = nodes.tobytes() + np.asarray(n, float).tobytes()
        if key not in self._faces:                                 # the same for every load case
            k = len(nodes)
            P = sp.csr_matrix((np.tile(-np.asarray(n, float), k), ((6 * nodes[:, None] + np.arange(3)).ravel(),
                                                                 np.repeat(np.arange(k), 3))), (6 * len(self.X), k))
            G = (self.T.T @ P).toarray()
            C = G.T @ self._solve(np.asfortranarray(G))
            L = np.linalg.cholesky(0.5 * (C + C.T) + 1e-10 * np.trace(C) / k * np.eye(k))
            self._faces[key] = P, G, L
        P, G, L = self._faces[key]
        d = u[nodes, :3] @ n
        p, _ = nnls(L.T, np.linalg.solve(L, d), maxiter=30 * len(d))
        f = f + P @ p
        return self.solve(b + G @ p), f

    def reactions(self, u, f):
        """Force and moment each body takes from the sheet: what its screw (or the part bolted there) must carry."""
        ue = np.einsum("mij,mj->mi", self._Ke_full(), u.reshape(-1)[self.dof])
        r = np.bincount(self.dof.ravel(), ue.ravel(), 6 * len(self.X)).reshape(-1, 6) - f.reshape(-1, 6)
        out = []
        for body in self.bodies:
            q = r[body.nodes]
            out.append((q[:, :3].sum(0), (q[:, 3:] + np.cross(self.X[body.nodes] - body.at, q[:, :3])).sum(0)))
        return out

    def _Ke_full(self):
        if not hasattr(self, "_ke"):
            self._ke = self._stiffness()
        return self._ke

    def _local(self, u):
        ue = u[self.F]
        turn = lambda v: np.einsum("mij,mkj->mki", self.R, v)      # noqa: E731
        return np.concatenate([turn(ue[..., :3]), turn(ue[..., 3:])], -1).reshape(-1, 18)

    def resultants(self, u):
        """Membrane stress and outer-fibre bending stress at each facet's corners (m,3,3), in the facet's axes."""
        q = self._local(u)
        em = np.einsum("mij,mj->mi", self.Bm, q[:, self._M])[:, None] + np.einsum("mcij,mj->mci", self.Bh, q[:, self._M])
        k = np.einsum("mcij,mj->mci", self.Bc, q[:, self._B])
        return em @ self.D, 0.5 * self.t[:, None, None] * k @ self.D

    def buckling(self, u, k=1):
        """Least positive factor on this load at which the sheet buckles, and its shape; (inf, None) if it cannot."""
        sm, _ = self.resultants(u)
        s = sm.mean(1) * self.t[:, None]
        x, y = self.x, self.y
        g = np.stack([np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1),
                      np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)], 1) / (2 * self.A)[:, None, None]
        N = np.stack([np.stack([s[:, 0], s[:, 2]], 1), np.stack([s[:, 2], s[:, 1]], 1)], 1)
        k3 = np.einsum("mia,mij,mjb->mab", g, N, g, optimize=True) * self.A[:, None, None]
        Kg = np.zeros((len(self.F), 18, 18))
        for i in range(3):                                         # every move: a flange tips sideways as a body
            j = [i, i + 6, i + 12]
            Kg[np.ix_(range(len(self.F)), j, j)] = k3
        KG = self._assemble(Kg)
        from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh
        n = self.K.shape[0]
        # K v = -f KG v, largest 1/f; K is the inner product
        try:
            w, V = eigsh(-KG, k=k, M=self.K, Minv=LinearOperator((n, n), self._solve), which="LA", tol=1e-3,
                         v0=np.random.default_rng(0).standard_normal(n))
        except ArpackNoConvergence as e:
            w, V = e.eigenvalues, e.eigenvectors
            if not len(w):
                raise RuntimeError("the buckling solve did not converge") from None
        i = int(np.argmax(w))
        if w[i] <= 1e-9:
            return np.inf, None
        return 1.0 / float(w[i]), (self.T @ V[:, i]).reshape(-1, 6)


def _factor(K):
    """(solve, release) for K. PARDISO keeps its factor outside Python's memory until told to let go, which a search
    over hundreds of layouts has to do."""
    try:
        import pypardiso
    except ImportError:
        from scipy.sparse.linalg import splu
        # (K is symmetric and positive: pivoting off the diagonal undoes the ordering, 10 million entries against 1.5 and 11.5 s
        # against 0.5 for a cup of 1700 nodes)
        return splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve, lambda: None
    from .nonlinear import mkl_threads, on_mkl_thread
    A = sp.csr_matrix(K)
    solver = pypardiso.PyPardisoSolver()

    def factor():
        mkl_threads(solver)
        solver.factorize(A)
    on_mkl_thread(factor)
    return (lambda b: on_mkl_thread(solver.solve, A, np.asarray(b, float)),
            lambda: on_mkl_thread(solver.free_memory, True))
