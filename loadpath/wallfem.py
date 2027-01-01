"""
A thin wall with ribs, solved in seconds: quadratic cut cells.

The optimizer's grid needs cells smaller than the wall to bend it, so a
1.2 mm skin round an 84 mm product is hundreds of thousands of cells and a
design run takes hours. Bending is quadratic in displacement, though: a
quadratic element carries it exactly with one element across the wall,
whether or not the wall fills the element. So here the cells are larger than
the wall (about 2 mm) with 20 nodes each, and the wall, ribs and mounts are
put into them through the part's signed distance on a 5 x 5 x 5 split of
every cell (the finite cell method, Duester, Parvizian, Yang & Rank, CMAME
2008). What the part leaves empty keeps a millionth of the stiffness, which
keeps the factorization sound.

Stresses are read at the sub-cell centres, averaged over the material's own
length (failure.material_length) as verify.py and crosscheck.py read them,
with the same band left out round loads and supports.

This is the model the structure step searches with. It never delivers a
verdict: the finished part is read by crosscheck.py on tetrahedra.

Assumes: linear, isotropic, small displacement; loads spread evenly over the
material of their region (same force and moment as written).
Checked against (tests/test_wallfem.py): a cantilever plate one cell thick or
less, and a clamped square plate under a central load, both in closed form.
"""
from __future__ import annotations

import threading

import numba as nb
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["SUB", "WallModel"]

SUB = 5
VOID = 1e-6         # stiffness of an empty sub-cell over a solid one
_CORNER = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
_EDGE = np.array([[0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1], [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
                  [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
_NODES = np.vstack([_CORNER, _EDGE])


def _shape(x):
    """Serendipity shape functions (n, 20) and gradients (n, 20, 3) at natural points x."""
    x = np.asarray(x, float)
    n = len(x)
    N, G = np.empty((n, 20)), np.empty((n, 20, 3))
    for a, s in enumerate(_NODES):
        f = 1.0 + x * s
        if a < 8:
            t = x @ s - 2.0
            N[:, a] = 0.125 * f[:, 0] * f[:, 1] * f[:, 2] * t
            for m in range(3):
                j, k = [(1, 2), (0, 2), (0, 1)][m]
                G[:, a, m] = 0.125 * s[m] * f[:, j] * f[:, k] * (t + f[:, m])
        else:
            m0 = int(np.nonzero(s == 0)[0][0])
            j, k = [(1, 2), (0, 2), (0, 1)][m0]
            q = 1.0 - x[:, m0] ** 2
            N[:, a] = 0.25 * q * f[:, j] * f[:, k]
            G[:, a, m0] = -0.5 * x[:, m0] * f[:, j] * f[:, k]
            G[:, a, j] = 0.25 * q * s[j] * f[:, k]
            G[:, a, k] = 0.25 * q * f[:, j] * s[k]
    return N, G


@nb.njit(cache=True, parallel=True)
def _add_points(ke, start, x, w, scale, lam, mu):
    """Adds to each element's upper triangle the stiffness of its own points start[e]:start[e + 1]."""
    for e in nb.prange(len(start) - 1):
        g = np.empty((20, 3))
        for p in range(start[e], start[e + 1]):
            for a in range(20):
                s0, s1, s2 = _NODES[a, 0], _NODES[a, 1], _NODES[a, 2]
                f0, f1, f2 = 1.0 + x[p, 0] * s0, 1.0 + x[p, 1] * s1, 1.0 + x[p, 2] * s2
                if a < 8:
                    t = f0 + f1 + f2 - 5.0
                    g[a, 0] = 0.125 * s0 * f1 * f2 * (t + f0)
                    g[a, 1] = 0.125 * s1 * f0 * f2 * (t + f1)
                    g[a, 2] = 0.125 * s2 * f0 * f1 * (t + f2)
                elif s0 == 0:
                    q = 1.0 - x[p, 0] ** 2
                    g[a, 0], g[a, 1], g[a, 2] = -0.5 * x[p, 0] * f1 * f2, 0.25 * q * s1 * f2, 0.25 * q * f1 * s2
                elif s1 == 0:
                    q = 1.0 - x[p, 1] ** 2
                    g[a, 0], g[a, 1], g[a, 2] = 0.25 * q * s0 * f2, -0.5 * x[p, 1] * f0 * f2, 0.25 * q * f0 * s2
                else:
                    q = 1.0 - x[p, 2] ** 2
                    g[a, 0], g[a, 1], g[a, 2] = 0.25 * q * s0 * f1, 0.25 * q * f0 * s1, -0.5 * x[p, 2] * f0 * f1
            k = 0
            c = w[p] * scale * scale
            for i in range(60):
                a, m = i // 3, i % 3
                for j in range(i, 60):
                    b, n = j // 3, j % 3
                    v = lam * g[a, m] * g[b, n] + mu * g[a, n] * g[b, m]
                    if m == n:
                        v += mu * (g[a, 0] * g[b, 0] + g[a, 1] * g[b, 1] + g[a, 2] * g[b, 2])
                    ke[e, k] += c * v
                    k += 1


def _strain(G):
    n, k, _ = G.shape
    b = np.zeros((n, 6, 3 * k))
    b[:, 0, 0::3], b[:, 1, 1::3], b[:, 2, 2::3] = G[..., 0], G[..., 1], G[..., 2]
    b[:, 3, 0::3], b[:, 3, 1::3] = G[..., 1], G[..., 0]
    b[:, 4, 1::3], b[:, 4, 2::3] = G[..., 2], G[..., 1]
    b[:, 5, 0::3], b[:, 5, 2::3] = G[..., 2], G[..., 0]
    return b


def _elastic(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[np.arange(3), np.arange(3)] += 2 * mu
    c[np.arange(3, 6), np.arange(3, 6)] = mu
    return c


class WallModel:
    """The cells `active` (m, 3 integer indices) of a grid of cubes of side
    `h` from `lo`, each split into sub^3 points; `points()` are where the
    caller gives the share of material (0 to 1)."""

    def __init__(self, lo, h, active, E, nu, sub: int = SUB):
        self.lo, self.h, self.sub = np.asarray(lo, float), float(h), int(sub)
        self.cells = np.asarray(active, np.int64)
        self.C = _elastic(E, nu)
        t = (2 * np.arange(sub) + 1) / sub - 1.0
        self.xi = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
        self.N, G = _shape(self.xi)
        self.B = _strain(G * (2.0 / h))                       # (s, 6, 60)
        self.dv = (h / sub) ** 3
        iu = np.triu_indices(60)
        self._iu = iu
        # each sub-cell's own stiffness, integrated over it (2 x 2 x 2 Gauss), and how it changes as the
        # material in it sits off its centre
        g = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) / (np.sqrt(3.0) * sub)

        def ks(x):
            b = _strain(_shape(x)[1] * (2.0 / h))
            return self.dv * np.einsum("sia,ij,sjb->sab", b, self.C, b, optimize=True)[:, iu[0], iu[1]]
        self.Ks = sum(ks(self.xi + q) for q in g) / 8.0                                # (s, 1830)
        # nodes on the half-step lattice
        half = 2 * self.cells[:, None, :] + (_NODES[None] + 1).astype(np.int64)
        top = half.reshape(-1, 3).max(0) + 1
        key = (half[..., 0] * top[1] + half[..., 1]) * top[2] + half[..., 2]
        uniq, inv = np.unique(key, return_inverse=True)
        self.conn = inv.reshape(key.shape)
        ijk = np.stack([uniq // (top[1] * top[2]), (uniq // top[2]) % top[1], uniq % top[2]], 1)
        self.nodes = self.lo + 0.5 * h * ijk
        self.n = 3 * len(uniq)
        self.edof = (3 * self.conn[:, :, None] + np.arange(3)).reshape(len(self.cells), 60)
        self._pattern()
        self._fac = self._K = None
        self._lock = threading.Lock()

    def _pattern(self):
        """Where each element entry lands in the upper triangle's CSR."""
        i, j = self.edof[:, self._iu[0]], self.edof[:, self._iu[1]]
        a, b = np.minimum(i, j).ravel(), np.maximum(i, j).ravel()
        key = a * self.n + b
        order = np.argsort(key, kind="stable")
        ks = key[order]
        first = np.concatenate([[True], ks[1:] != ks[:-1]])
        slot = np.empty(len(key), np.int64)
        slot[order] = np.cumsum(first) - 1
        self._slot = slot
        u = ks[first]
        self._ind = (u % self.n).astype(np.int32)
        self._ptr = np.searchsorted(u // self.n, np.arange(self.n + 1)).astype(np.int32)

    def points(self):
        """Sub-cell centres (m, s, 3)."""
        c = self.lo + self.h * (self.cells + 0.5)
        return c[:, None, :] + 0.5 * self.h * self.xi[None]

    def matrix(self, phi, offset=None):
        """The stiffness for material shares `phi` (m, s). `offset` (m, s, 3), mm: how far the centroid of
        the material in each sub-cell is from its centre. A face crossing a sub-cell leaves its material
        on one side; read as spread over the whole sub-cell a 1.2 mm wall on 0.4 mm sub-cells bent 1.3
        times too stiff."""
        if offset is None:
            ke = (VOID + (1.0 - VOID) * phi) @ self.Ks
        else:
            cut = (phi > 0) & (np.abs(offset).max(-1) > 1e-6 * self.h)
            ke = (VOID + (1.0 - VOID) * np.where(cut, 0.0, phi)) @ self.Ks
            e, q = np.nonzero(cut)
            order = np.r_[np.searchsorted(e, np.arange(len(phi) + 1))]
            _add_points(ke, order, self.xi[q] + offset[e, q] * (2.0 / self.h), phi[e, q] * self.dv, 2.0 / self.h,
                        self.C[0, 1], self.C[3, 3])
        ke = ke.ravel()
        data = np.bincount(self._slot, weights=ke, minlength=len(self._ind))
        return sp.csr_matrix((data, self._ind, self._ptr), shape=(self.n, self.n))

    def load(self, weight, force, moment=None):
        """Nodal forces for `force` spread as `weight` (m, s) over the sub-cells, and a couple
        `moment` about their centroid as a rigid rotation's tractions."""
        f = np.zeros((self.n // 3, 3))
        on = np.nonzero(weight.any(1))[0]
        w = weight[on] / weight.sum()
        p = self.points_of(on)
        t = w[..., None] * np.asarray(force, float)
        if moment is not None and np.any(moment):
            r = p - np.einsum("es,esk->k", w, p)
            rr = np.einsum("es,esi,esj->ij", w, r, r)
            j = np.trace(rr) * np.eye(3) - rr
            t = t + w[..., None] * np.cross(np.linalg.solve(j + 1e-9 * np.trace(j) * np.eye(3),
                                                            np.asarray(moment, float)), r)
        np.add.at(f, self.conn[on], np.einsum("esk,sa->eak", t, self.N))
        return f.ravel()

    def points_of(self, on):
        c = self.lo + self.h * (self.cells[on] + 0.5)
        return c[:, None, :] + 0.5 * self.h * self.xi[None]

    def hold(self, weight, stiffness):
        """Diagonal of springs that hold the material `weight` covers."""
        d = np.zeros(self.n // 3)
        on = np.nonzero(weight.any(1))[0]
        # (lumped: the shape functions' squares, all positive)
        np.add.at(d, self.conn[on], weight[on] @ (self.N ** 2))
        return np.repeat(stiffness * d * self.dv, 3)

    def solve(self, phi, F, springs, offset=None):
        """Displacements (n, k) for the right-hand sides F, and a function solving again with the same factor."""
        k = self.matrix(phi, offset)
        k = k + sp.diags(springs, format="csr")
        if self._fac is None or not self._fac.refactor(k):
            self._fac = _factor(k)
        return self._fac.solve(F), self._fac.solve

    def strain(self, u):
        """Strain (m, s, 6) of one displacement."""
        return (u[self.edof] @ self.B.reshape(-1, 60).T).reshape(len(self.cells), -1, 6)

    def energy(self, u, v):
        """v_k' K_s u for every sub-cell s of every cell: (k, m, s), for one u and each column of v."""
        with self._lock:
            self._full()
        out = np.empty((v.shape[1], len(self.cells), len(self.Ks)))
        for i in range(0, len(self.cells), 1000):
            e = self.edof[i:i + 1000]
            a = (u[e] @ self._K).reshape(len(e), -1, 60)
            for k in range(v.shape[1]):
                out[k, i:i + 1000] = (a @ v[e, k][:, :, None])[..., 0]
        return out

    def _full(self):
        if self._K is None:
            K = np.zeros((len(self.Ks), 60, 60))
            K[:, self._iu[0], self._iu[1]] = self.Ks
            K += K.transpose(0, 2, 1)
            K[:, np.arange(60), np.arange(60)] *= 0.5
            self._K = K.transpose(1, 0, 2).reshape(60, -1)

    def stress(self, eps):
        return eps @ self.C


def _factor(k):
    from .direct import backend

    if backend() == "pardiso":
        from .nonlinear import _Pardiso

        return _Pardiso(k, refine=False)
    return _LU(k)


class _LU:
    """SuperLU where PARDISO is not installed. It keeps to the diagonal: the matrix is positive definite, and the rows that SuperLU swaps
    by default undo the ordering. A sensor puck's half, 74k unknowns, was still in its first factor after 10 minutes and at 4.9 GB; now 15 s."""

    def __init__(self, k):
        self._lu = spla.splu((k + sp.triu(k, 1).T).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                             options={"SymmetricMode": True})
        self.solve = self._lu.solve

    def refactor(self, k):
        return False
