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
    for (y, z, r) in spec["screws"]:
        d = np.hypot(pts[1]-y, pts[2]-z)
        fixed[bd[(d <= r+0.5) & (pts[0] >= -0.5) & (pts[0] <= spec["bore_len"])]] = True
    fixed[(X[0] <= 0.3) & (comp == 0)] = True
    lb = np.array(spec["load_box"])
    inbox = (X.T >= lb[0]-1e-6).all(1) & (X.T <= lb[1]+1e-6).all(1)
    f = np.zeros(basis.N)
    F = np.array(spec["force"], float)
    idx = np.where(inbox)[0]
    for c in range(3):
        sel = idx[comp[idx] == c]
        f[sel] = F[c]/max(len(sel), 1)
    free = np.where(~fixed)[0]
    u = np.zeros(basis.N)
    u[free] = spsolve(K[free][:, free].tocsc(), f[free])
    g = basis.interpolate(u).grad              # (3,3,nel,nqp)
    eps = 0.5*(g + g.transpose(1, 0, 2, 3))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = 2*mu*eps + lam*tr*np.eye(3)[:, :, None, None]
    vm = np.sqrt(0.5*((sig[0,0]-sig[1,1])**2 + (sig[1,1]-sig[2,2])**2 + (sig[2,2]-sig[0,0])**2) + 3*(sig[0,1]**2+sig[1,2]**2+sig[0,2]**2))
    vme = vm.max(1)
    cen = mesh.p[:, mesh.t].mean(1).T
    fx = X[:, fixed].T
    far = cKDTree(fx).query(cen)[0] > 2.5 if len(fx) else np.ones(len(cen), bool)
    vol = mesh.p[:, mesh.t]
    S = spec["strength"]
    P = mesh.p[:, mesh.t]                      # (3,4,nt)
    a_, b_, c_ = P[:, 1]-P[:, 0], P[:, 2]-P[:, 0], P[:, 3]-P[:, 0]
    ev = np.abs(np.einsum("ij,ij->j", a_, np.cross(b_.T, c_.T).T))/6
    tree = cKDTree(cen)
    avg = {}
    for R_ in spec.get("balls", [1.0, 2.3, 4.6]):
        nb = tree.query_ball_point(cen, R_)
        va = np.array([(vme[i]*ev[i]).sum()/ev[i].sum() for i in nb])
        avg[str(R_)] = {"peak": float(va.max()), "peakFar": float(va[far].max()), "SF": S/float(va.max()), "SF_far": S/float(va[far].max())}
    return {"tets": int(mesh.t.shape[1]), "peakFar": float(vme[far].max()), "p995": float(np.percentile(vme, 99.5)),
            "peakAll": float(vme.max()), "SF_far": S/float(vme[far].max()), "SF_p995": S/float(np.percentile(vme, 99.5)),
            "reaction_check": float(np.abs(K[fixed] @ u + 0).sum()) if False else None,
            "maxDisp": float(np.abs(u).max()), "balls": avg, "peakAt": cen[int(np.argmax(np.where(far, vme, 0)))].tolist()}

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], json.loads(sys.argv[2]))))
