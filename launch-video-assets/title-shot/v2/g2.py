"""Curvature continuity of the generated surface of a part (away from drawn faces and keep-outs):
g2.py study.json part.stl member. Mean curvature is read over a small fixed patch (0.25 of the member) and compared with the same
patch nearby; a step in curvature (G1 only, e.g. an arc meeting a flat) stays large as the patch shrinks, a continuous one falls."""
import sys; sys.path.insert(0,'/tmp/main3')
import numpy as np, trimesh, json
from loadpath.fairform import cotan, normals, _averaging
from loadpath.meshfair import free_distance
from loadpath.spec import study_from_dict
s=study_from_dict(json.load(open(sys.argv[1]))); m=trimesh.load(sys.argv[2]); m.merge_vertices(); t=float(sys.argv[3])
V,F=np.asarray(m.vertices,float),np.asarray(m.faces)
K,M=cotan(V,F); n=normals(V,F); H=np.einsum('ij,ij->i',K@V,n)/M/2
drawn=[r.shape for r in list(s.preserve)+list(s.keep_out)]+list(s.design_space)
d=free_distance(V,drawn); E=m.edges_unique; print('verts',len(V),'edge',m.edges_unique_length.mean().round(3))
for off in (.5,1.0,1.5):
    free=d>off*t; e=E[free[E].all(1)]; out=[]
    for L in (.12,.25,.5):
        h=_averaging(K,M[:,None],L*t)(H[:,None])[:,0]; g=np.abs(h[e[:,0]]-h[e[:,1]])/np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1)*t*t  # change of curvature*t per t travelled
        out.append(tuple(np.percentile(g,[50,99,99.9]).round(2)))
    print('off',off,'free area share',round(M[free].sum()/M.sum(),2),'grad(curv)*t^2 p50/p99/p99.9 at read .12/.25/.5 t:',out)
