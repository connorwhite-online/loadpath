"""direct.py's Apple Silicon backend (macfactor.Accelerate over macldlt), with a stand-in
macldlt built on SuperLU so it runs anywhere: the backend is chosen only where PARDISO is
absent, the solve matches PARDISO/SuperLU's, and LOADPATH_NO_ACCELERATE turns it off."""
import os
import sys
import types

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from test_direct import _bar, _env  # noqa: E402

from loadpath import direct  # noqa: E402


class _FakeLDLT:
    """macldlt.LDLTSolver's interface on SuperLU: the upper triangle in, solves out."""

    def __init__(self, a, triangle="upper", ordering="amd", factorization="ldlt"):
        assert triangle == "upper" and sp.issparse(a)
        full = (a + sp.triu(a, 1).T).tocsc()
        self._lu = sla.splu(full)

    def solve(self, rhs, inplace=False):
        rhs = np.asarray(rhs, float)
        if rhs.ndim == 2 and rhs.shape[1] == 1:
            raise AssertionError("macldlt 0.0.1 traps on a one-column 2-D right-hand side")
        return self._lu.solve(rhs)


def _install_fake():
    mod = types.ModuleType("macldlt")
    mod.LDLTSolver = _FakeLDLT
    sys.modules["macldlt"] = mod


def test_accelerate_backend_solves_like_the_default():
    mesh, fixed, fs, e = _bar()
    from loadpath.fem import Stiffness
    k = Stiffness(mesh, 0.3, fixed).assemble(e)
    ref = direct.DirectSolver().solve_many(k, fs)
    _install_fake()
    try:
        with _env(LOADPATH_NO_PARDISO="1", LOADPATH_NO_ACCELERATE=None):
            assert direct.backend() == "accelerate"
            got = direct.DirectSolver().solve_many(k, fs)
            one = direct.DirectSolver().solve_many(k, fs[:1])    # one right-hand side: a block of one column
            assert direct.small_dofs() == direct._SIZES["accelerate"][0]
        assert np.linalg.norm(one[0] - ref[0]) <= 1e-6 * np.linalg.norm(ref[0])
        for a, b in zip(ref, got):
            assert np.linalg.norm(a - b) <= 1e-6 * np.linalg.norm(a)
        with _env(LOADPATH_NO_PARDISO="1", LOADPATH_NO_ACCELERATE="1"):
            assert direct.backend() == "superlu"
    finally:
        sys.modules.pop("macldlt", None)


if __name__ == "__main__":
    test_accelerate_backend_solves_like_the_default()
    print("all 1 passed")
