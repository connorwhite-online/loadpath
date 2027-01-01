"""Calibration for g2.py: a true G1 joint (capsule: cylinder meets sphere, tangent, curvature jumps) at the parts' edge length."""
import sys; sys.path.insert(0,'/tmp/main3')
import numpy as np, trimesh
from loadpath.fairform import cotan, normals, _averaging
t=1.0
for edge in (.05,.1,.18):
    r=.5; c=int(round(2*np.pi*r/edge)); rows=[]; 
    zs=np.arange(0,2+1e-9,2/round(2/edge)); th=np.linspace(0,np.pi/2,int(round(np.pi/2*r/edge))+1)[1:-1]
    prof=[(r*np.cos(a),-r*np.sin(a)) for a in th[::-1]]+[(r,z) for z in zs]+[(r*np.cos(a),2+r*np.sin(a)) for a in th]
    V=np.concatenate([[(q*np.cos(2*np.pi*(k+.5*(i%2))/c),q*np.sin(2*np.pi*(k+.5*(i%2))/c),z) for k in range(c)] for i,(q,z) in enumerate(prof)]); F=[]
    for i in range(len(prof)-1):
        for k in range(c):
            a,b,d,e=i*c+k,i*c+(k+1)%c,(i+1)*c+k,(i+1)*c+(k+1)%c
            F+= [(a,b,d),(b,e,d)] if i%2==0 else [(a,b,e),(a,e,d)]
    m=trimesh.Trimesh(V,F,process=False); z=V[:,2]; ok=(z>-.3)&(z<1.0)
    K,M=cotan(V,np.array(F)); n=normals(V,np.array(F)); H=np.einsum('ij,ij->i',K@V,n)/M/2
    E=m.edges_unique; E=E[ok[E].all(1)]
    print('edge/t',edge,[round(float(np.percentile(np.abs(np.diff(_averaging(K,M[:,None],L)(H[:,None])[:,0][E],axis=1)[:,0])/np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1),99.9)),2) for L in (.12,.25,.5)])
