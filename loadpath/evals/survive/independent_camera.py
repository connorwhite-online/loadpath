"""Independent strength check of a delivered part: pytetwild tets + scikit-fem P2 linear elasticity.
Not loadpath's solver. Loads, supports and material come from the spec dict (set per change from the gold study).
Supports: part-surface nodes within r+0.5 mm of each bolt axis (parallel to x, x in [-0.5, bore_len]) fixed in all
components; wall-face nodes (x<=0.3) fixed in x. Load: total force split equally over dofs inside the load box.
Stress read: von Mises at quadrature points; SF = strength / max over elements farther than 2.5 mm from any fixed
node (support singularities excluded), and SF_p995 = strength / 99.5th percentile over all elements."""
import json, sys
import numpy as np, trimesh, pytetwild, skfem as fem
from skfem.helpers import sym_grad, trace, ddot
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

def run(stl, spec):
    m = trimesh.load(stl, force="mesh")
    V, T = pytetwild.tetrahedralize(m.vertices, m.faces, edge_length_fac=spec.get("fac", 0.05), optimize=True)
    mesh = fem.MeshTet(np.ascontiguousarray(V.T), np.ascontiguousarray(T.T))
    el = fem.ElementVector(fem.ElementTetP2())
    basis = fem.Basis(mesh, el)
    E, nu = spec["E"], spec["nu"]
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
    @fem.BilinearForm
    def a(u, v, w):
        return 2*mu*ddot(sym_grad(u), sym_grad(v)) + lam*trace(sym_grad(u))*trace(sym_grad(v))
    K = a.assemble(basis)
    X = basis.doflocs
    comp = np.zeros(basis.N, int)
    for c in range(3):
        comp[basis.nodal_dofs[c]] = c
        comp[basis.edge_dofs[c]] = c
    bd = basis.get_dofs().all()
    pts = X[:, bd]
    fixed = np.zeros(basis.N, bool)
    for (x, y, r) in spec["bolts"]:
        d = np.hypot(pts[0]-x, pts[1]-y)
        fixed[bd[(d <= r+0.5) & (pts[2] >= -0.5) & (pts[2] <= spec["bore_len"])]] = True
    fixed[(X[2] <= 0.3) & (comp == 2)] = True
    zt = spec["platform_top"]
    top = (X[2] >= zt-0.3) & (np.abs(X[0]) <= spec["half"]) & (np.abs(X[1]) <= spec["half"])
    S = spec["strength"]
    idx = np.where(top)[0]
    free = np.where(~fixed)[0]
    from scipy.sparse.linalg import splu
    lu = splu(K[free][:, free].tocsc())
    cen = mesh.p[:, mesh.t].mean(1).T
    fx = X[:, fixed].T
    far = cKDTree(fx).query(cen)[0] > 2.5
    P = mesh.p[:, mesh.t]
    a_, b_, c_ = P[:, 1]-P[:, 0], P[:, 2]-P[:, 0], P[:, 3]-P[:, 0]
    ev = np.abs(np.einsum("ij,ij->j", a_, np.cross(b_.T, c_.T).T))/6
    tree = cKDTree(cen)
    nbs = {R_: tree.query_ball_point(cen, R_) for R_ in (2.3, 4.6)}
    worst = None
    for name, Fv in spec["forces"].items():
        f = np.zeros(basis.N)
        for c in range(3):
            sel = idx[comp[idx] == c]
            f[sel] = Fv[c]/max(len(sel), 1)
        u = np.zeros(basis.N); u[free] = lu.solve(f[free])
        g = basis.interpolate(u).grad
        eps = 0.5*(g + g.transpose(1, 0, 2, 3)); tr = eps[0,0]+eps[1,1]+eps[2,2]
        sig = 2*mu*eps + lam*tr*np.eye(3)[:, :, None, None]
        vm = np.sqrt(0.5*((sig[0,0]-sig[1,1])**2+(sig[1,1]-sig[2,2])**2+(sig[2,2]-sig[0,0])**2)+3*(sig[0,1]**2+sig[1,2]**2+sig[0,2]**2))
        vme = vm.max(1)
        szz = np.maximum(sig[2,2],0).max(1)
        r = {"SF_layer": spec["strengthZ"]/float(szz[far].max()), "dir": name, "SF_far": S/float(vme[far].max()), "SF_p995": S/float(np.percentile(vme, 99.5)), "tets": int(mesh.t.shape[1])}
        for R_, nb in nbs.items():
            va = np.array([(vme[i]*ev[i]).sum()/ev[i].sum() for i in nb])
            r[f"SF_ball{R_}"] = S/float(va[far].max())
        if worst is None or min(r["SF_far"], r["SF_layer"]) < min(worst["SF_far"], worst["SF_layer"]): worst = r
    return worst

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], json.loads(sys.argv[2]))))
