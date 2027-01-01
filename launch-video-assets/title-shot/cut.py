import trimesh,manifold3d as m3,numpy as np
m=trimesh.load('hx/heat-exchanger.stl'); print(m.bounds,m.is_watertight)
M=m3.Manifold(m3.Mesh64(np.asarray(m.vertices,float),np.asarray(m.faces,np.uint64))); print(M.status())
c=M.trim_by_plane([0,1,0],14.0).simplify(0.004); r=c.to_mesh64(); print(c.num_tri())
trimesh.Trimesh(r.vert_properties[:,:3],r.tri_verts,process=False).export('src/hx-cut.stl')
