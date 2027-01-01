"""Exact drawn faces for the field arm link, then the cutaway: bores (r 11), end faces (z +-11.94: a 0.06 mm facing cut past the slow start of the edge blend) and cable channel (r 5) of the
study are cut as exact cylinders and planes into the meshed field, instead of marching-cube staircases at their rims.
armfinish.py raw.stl out.stl xcut"""
import sys,time,trimesh,manifold3d as m3,numpy as np
t0=time.time(); Mf=m3.Manifold; m=trimesh.load(sys.argv[1]); M=Mf(m3.Mesh64(np.asarray(m.vertices,float),np.asarray(m.faces,np.uint64))); print(M.status(),M.volume())
N=720; v0=M.volume(); parts=[M]
cyl=lambda r,h,x,n=N: Mf.cylinder(h,r,r,n,True).translate([x,0,0])
for x in (0,140): parts.append(cyl(12.6,23.999,x)-cyl(10.6,40,x))
M=Mf.batch_boolean(parts,m3.OpType.Add)
M=M^Mf.cube([400,400,2*11.94],True)
for x in (0,140): M=M-cyl(11,60,x)
ch=lambda r,a,b: Mf.cylinder(b-a,r,r,360).rotate([0,90,0]).translate([a,0,0])
M=(M+(ch(5.7,30,110)-ch(4.8,20,120)))-ch(5,30,110)
print('volume change %',100*(M.volume()/v0-1))
zc=float(next((a[2:] for a in sys.argv if a.startswith('z=')),0))   # height of the section plane
xc=float(sys.argv[3]); M=M.rotate([180,0,0]) if 'flip' in sys.argv else M                       # which side is cut open
M=M-Mf.cube([200,100,50]).translate([xc,-50,zc])
c=max(M.decompose(),key=lambda x:x.volume()); r=c.to_mesh64(); t=trimesh.Trimesh(r.vert_properties[:,:3],r.tri_verts,process=False); t.export(sys.argv[2]); print(len(t.faces),t.is_watertight,t.extents,time.time()-t0)
