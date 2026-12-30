"""Factor + solve of a hex8 stiffness matrix on each direct backend this machine has,
against AMG-preconditioned CG (the path a machine without PARDISO runs above SuperLU's
size). Prints seconds per backend and size. `python bench/direct_backends.py [nx ny nz ...]`
(sizes as nx,ny,nz triples; default 3 sizes). Speed push, docs/development-notes/SPEED-LOG.md."""
import sys
import time

import numpy as np
from scipy import ndimage, sparse as sp

from loadpath.fem import HexMesh, Stiffness


def bar(nx, ny, nz, pitch=0.7, seed=0):
    ijk = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)
    mesh = HexMesh(ijk, pitch, np.zeros(3))
    fixed = np.zeros(mesh.n_dof, bool)
    root = np.nonzero(mesh.node_ijk[:, 0] == 0)[0]
    for i in range(3):
        fixed[3 * root + i] = True
    tip = np.nonzero(mesh.node_ijk[:, 0] == nx)[0]
    fs = []
    for axis in range(3):
        f = np.zeros(mesh.n_dof)
        f[3 * tip + axis] = -1.0 / len(tip)
        fs.append(f)
    rng = np.random.default_rng(seed)
    g = ndimage.gaussian_filter(rng.random((nx, ny, nz)), 1.5)[tuple(ijk.T)]
    x = np.where(g > np.quantile(g, 0.5), 1.0, 1e-3)
    st = Stiffness(mesh, 0.3, fixed)
    return st.assemble(1e-6 + x ** 3), np.column_stack(fs)


def timed(f):
    t = time.time()
    r = f()
    return r, time.time() - t


def main():
    sizes = [tuple(int(v) for v in a.split(",")) for a in sys.argv[1:]] or [(24, 12, 12), (40, 20, 20), (60, 30, 30)]
    from loadpath import direct
    from loadpath.nonlinear import _splu
    print("backend()", direct.backend())
    for nx, ny, nz in sizes:
        k, b = bar(nx, ny, nz)
        n = k.shape[0]
        print(f"\n{nx}x{ny}x{nz} cells, {n} dofs, nnz {k.nnz}")
        res = {}
        for name in ("superlu", "pardiso", "accelerate"):
            try:
                if name == "superlu":
                    if n > 200_000:
                        continue
                    fac, t1 = timed(lambda: _splu(k, None))
                    x, t2 = timed(lambda: np.column_stack([fac.solve(np.ascontiguousarray(b[:, j])) for j in range(3)]))
                else:
                    from loadpath import macfactor
                    if name == "pardiso":
                        from loadpath.nonlinear import _have_pardiso, _Pardiso
                        if not _have_pardiso():
                            continue
                        fac, t1 = timed(lambda: _Pardiso(k))
                        x, t2 = timed(lambda: np.asarray(fac.solve(b)).reshape(b.shape))
                    else:
                        cls = macfactor.CLASSES.get(name)
                        if cls is None or not cls.available():
                            continue
                        fac, t1 = timed(lambda: cls(k))
                        x, t2 = timed(lambda: fac.solve(b))
                rel = np.linalg.norm(k @ x - b, axis=0).max() / np.linalg.norm(b, axis=0).max()
                res[name] = (t1, t2, rel)
                print(f"  {name:10s} factor {t1:7.2f} s  3 solves {t2:6.2f} s  rel residual {rel:.1e}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {name:10s} failed: {type(exc).__name__}: {exc}")
        try:
            from loadpath.fem import amg_solver
            import scipy.sparse.linalg as sla
            ml, ta = timed(lambda: amg_solver(k))
            M = ml.aspreconditioner(cycle="V")
            def cg():
                out = []
                for j in range(3):
                    xj, info = sla.cg(k, b[:, j], rtol=1e-7, M=M, maxiter=200)
                    out.append(xj)
                return np.column_stack(out)
            x, tc = timed(cg)
            rel = np.linalg.norm(k @ x - b, axis=0).max() / np.linalg.norm(b, axis=0).max()
            print(f"  {'amg-cg':10s} setup  {ta:7.2f} s  3 solves {tc:6.2f} s  rel residual {rel:.1e}")
        except Exception as exc:  # noqa: BLE001
            print(f"  amg-cg failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
