# Needs scikit-fem, trimesh, pytetwild, scipy (not loadpath extras). Usage: python fecheck.py PART.stl EDGE_FRACTION
"""Independent linear-elastic check of a wall-bracket STL: gmsh P2 tets + scikit-fem (not loadpath code).
Wall face x<=0.3 fixed in x, screw bores (r 2.75 about x axis at z -20, -85) fixed, 150 N down over the top face.
Reports element von Mises: max, p99.9 and the peak averaged over a 4.6 mm ball (PLA control volume)."""
import sys, numpy as np, gmsh, skfem as fem
from skfem.helpers import sym_grad, trace
from scipy.spatial import cKDTree
stl, h = sys.argv[1], float(sys.argv[2])
E, nu, Y = 2300., 0.36, 51.
import trimesh, pytetwild
msh = trimesh.load(stl)
V0, T4 = pytetwild.tetrahedralize(msh.vertices, msh.faces, edge_length_fac=h, optimize=True)
m1 = fem.MeshTet(V0.T.copy(), T4.T.copy())
m = m1.refined(0).to_meshtet2() if hasattr(m1, "to_meshtet2") else fem.MeshTet2.init_tensor if False else None
if m is None:
    m = fem.MeshTet2.from_mesh(m1)
b = fem.Basis(m, fem.ElementVector(fem.ElementTetP2()))
lam = E*nu/((1+nu)*(1-2*nu)); mu = E/(2*(1+nu))
@fem.BilinearForm
def K(u, v, w):
    return 2*mu*sum(sym_grad(u)[i, j]*sym_grad(v)[i, j] for i in range(3) for j in range(3)) + lam*trace(sym_grad(u))*trace(sym_grad(v))
A = K.assemble(b)
tf = m.facets_satisfying(lambda x: (x[2] > -1.2) & (x[0] > 10) & (x[0] < 121))
fb = fem.FacetBasis(m, b.elem, facets=tf)
@fem.LinearForm
def load(v, w): return -v.value[2]
f = load.assemble(fb)
dz = b.get_dofs(facets=tf).all()  # all dofs on load facets
zmask = np.zeros(b.N, bool); zmask[dz] = True
# resultant z: scale so that sum of z-component entries = -150
zc = np.array([i for i in range(b.N) if i in set(b.nodal_dofs[2]) | set(b.edge_dofs[2])]) if False else np.concatenate([b.nodal_dofs[2], b.edge_dofs[2]])
f = f * (-150. / f[zc].sum())
wall = b.get_dofs(lambda x: x[0] < 0.3).nodal['u^1'] if False else np.concatenate([b.get_dofs(lambda x: x[0] < 0.3).nodal['u^1'], b.get_dofs(lambda x: x[0] < 0.3).edge['u^1']])
def bore(cz):
    d = b.get_dofs(lambda x: (np.abs(np.hypot(x[1], x[2]-cz)-2.75) < 0.4) & (x[0] > 0) & (x[0] < 22)).all()
    return d
fixed = np.unique(np.concatenate([wall, bore(-20.), bore(-85.)]))
u = fem.solve(*fem.condense(A, f, D=fixed))
S = 2*mu*sym_grad(b.interpolate(u)) + lam*trace(sym_grad(b.interpolate(u)))*np.eye(3)[:, :, None, None]
vm = np.sqrt(0.5*((S[0,0]-S[1,1])**2 + (S[1,1]-S[2,2])**2 + (S[2,2]-S[0,0])**2) + 3*(S[0,1]**2 + S[1,2]**2 + S[0,2]**2))
vme = vm.mean(axis=1)
cent = m.p[:, m.t[:4]].mean(axis=1).T
V = np.array([abs(np.linalg.det(np.c_[m.p[:, m.t[1, i]]-m.p[:, m.t[0, i]], m.p[:, m.t[2, i]]-m.p[:, m.t[0, i]], m.p[:, m.t[3, i]]-m.p[:, m.t[0, i]]]))/6 for i in range(m.t.shape[1])])
tree = cKDTree(cent); best = 0
for i in np.argsort(vme)[-80:]:
    nb = tree.query_ball_point(cent[i], 4.6); w = V[nb]; best = max(best, (vme[nb]*w).sum()/w.sum())
print(f"{stl.split('/')[-2]} h={h}: tets {m.t.shape[1]}, mass {V.sum()*1.24e-3:.1f} g, max elem vM {vme.max():.1f}, p99.9 {np.percentile(vme,99.9):.1f}, 4.6mm-avg peak {best:.1f} MPa, SF {Y/best:.2f}, max |uz| {np.abs(u[zc]).max():.3f} mm")
