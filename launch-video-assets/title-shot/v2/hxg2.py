import sys; sys.path.insert(0,'/tmp/main3')
import numpy as np, trimesh
from scipy.spatial import cKDTree
from loadpath.fairform import cotan, normals, _averaging
m=trimesh.load('src/hx3c.stl'); m.merge_vertices(); V=np.asarray(m.vertices,float);F=np.asarray(m.faces)
K,M=cotan(V,F); n=normals(V,F); H=np.einsum('ij,ij->i',K@V,n)/M/2
print(len(V),m.edges_unique_length.mean(),m.bounds)
# outside skin: nothing within a march of 60 mm along the normal (sampled every .5 mm against the vertex cloud)
E=m.edges_unique; rng=np.random.default_rng(0); c=np.array([20,14,32.])
x,y,z=V.T; r=np.hypot(x-20,y-14)
lim=(x>-17)&(x<57)&(z>-17)&(z<81)
cand=rng.choice(np.where(lim[E].all(1))[0],150000,replace=False); T=cKDTree(V); a=E[cand,0]; ok=(n[a]*(V[a]-c)).sum(1)>0
for s in np.arange(1.2,40,.6):
    i=np.where(ok)[0]; d,_=T.query(V[a[i]]+n[a[i]]*s); ok[i[d<.45]]=False
e=E[cand[ok]]; print('outer edges',len(e)); t=2.0
for L in (.25,.5,1.0,2.0):
    h=_averaging(K,M[:,None],L)(H[:,None])[:,0]; g=np.abs(h[e[:,0]]-h[e[:,1]])/np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1)
    print(L,np.percentile(g,[50,99,99.9]).round(4))
    if L==.25:
        w=e[np.argsort(-g)[:400],0]; print(np.round(V[w[::25]],1).tolist())
adj=m.face_adjacency_angles; A=m.face_adjacency_edges; s=set(np.unique(e)); k=[i for i in range(0,len(A)) if A[i,0] in s and A[i,1] in s]; print('dihedral p99 max deg',np.degrees(np.percentile(adj[k],[50,99,99.9,100])))
