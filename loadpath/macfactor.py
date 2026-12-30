"""A sparse direct factorization for Apple Silicon, where pypardiso (x86-64 MKL) does not
exist: macldlt, Apple Accelerate's sparse LDL^T (macOS 13+ arm64 wheels only), a drop-in
for nonlinear._Pardiso where direct.DirectSolver needs one: `Accelerate.available()`,
`Accelerate(k)` factors, `.solve(b)` takes (n,) or (n, m) and gives the same shape.

Without it direct.py stays on SuperLU up to its size and the iterative solvers above it.
Why this exists: docs/development-notes/SPEED-LOG.md (the iMac's first 124k-cell outcome took 40 min on
AMG-CG where the cloud's PARDISO path took 93 s). cholespy (CHOLMOD) was tried as a
portable choice and is 2-30x slower than SuperLU/PARDISO here: not used.
"""
from __future__ import annotations

import threading

import numpy as np
import scipy.sparse as sp

# macldlt is not thread-safe per solver, and nothing says Accelerate's sparse solvers are
# safe to run in two Python threads at once: one call at a time
_LOCK = threading.RLock()


class Accelerate:
    name = "accelerate"

    @staticmethod
    def available() -> bool:
        try:
            import macldlt  # noqa: F401
            return True
        except ImportError:
            return False

    def __init__(self, k, **_):
        from macldlt import LDLTSolver

        self.n = k.shape[0]
        upper = sp.triu(sp.csc_matrix(k), format="csc")
        # Accelerate reads sorted row indices without duplicates and does not check
        upper.sum_duplicates()
        upper.sort_indices()
        upper.indices = np.ascontiguousarray(upper.indices, np.int32)
        upper.indptr = np.ascontiguousarray(upper.indptr, np.int32)
        last = None
        with _LOCK:
            for fact in ("ldlt_unpivoted", "ldlt_tpp"):
                try:
                    self._s = LDLTSolver(upper, triangle="upper", ordering="metis", factorization=fact)
                    return
                except Exception as exc:  # noqa: BLE001 - an unpivoted factor can break down; pivoting follows
                    last = exc
        raise RuntimeError(f"Accelerate LDL^T failed: {last}")

    def close(self):
        """(Nothing to hand back: the factor goes with the object.)"""
        self._s = None

    def solve(self, b):
        b = np.asarray(b, float)
        # macldlt 0.0.1 traps the whole process on a 2-D right-hand side of one column
        # (XB.columnStride must be at least XB.rowCount): one column goes as a vector
        with _LOCK:
            if b.ndim == 2 and b.shape[1] == 1:
                return np.asarray(self._s.solve(np.ascontiguousarray(b[:, 0]))).reshape(b.shape)
            if b.ndim == 2:
                return np.asarray(self._s.solve(np.asfortranarray(b))).reshape(b.shape)
            return np.asarray(self._s.solve(np.ascontiguousarray(b))).reshape(b.shape)


BYTES_PER_DOF = 10_000     # what a factor of a solid block's dofs may take (13 kB a dof there)


def usable() -> bool:
    import os

    return not os.environ.get("LOADPATH_NO_ACCELERATE") and Accelerate.available()


def factor(k, budget=None, **_):
    """An Accelerate factor of k: PARDISO's stand-in at the sites that take
    `_Pardiso(k, budget=...)` (the tet cross-check's seated and coarse factors, the
    buckling block solves). MemoryError where the guess of its bytes passes `budget`
    (macldlt has no analysis-first size query to ask)."""
    if budget is not None and BYTES_PER_DOF * k.shape[0] > budget:
        raise MemoryError(f"an Accelerate factor of {k.shape[0]} dofs may pass {budget / 1e9:.1f} GB")
    return Accelerate(k)


CLASSES = {"accelerate": Accelerate}
