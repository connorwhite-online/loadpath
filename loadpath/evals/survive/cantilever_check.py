"""A plain 5 mm cantilever shelf through loadpath's own check: the control that
showed bending inside a load's contact band went unread (sectionread.py).
Hand: 82 MPa at the root, 6 M / b t^2, so it must fail at about SF 0.6."""
import sys, numpy as np, trimesh
sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__file__),"..","..",".."))
def box(lo,hi): return trimesh.creation.box(extents=np.array(hi,float)-np.array(lo),transform=trimesh.transformations.translation_matrix((np.array(hi,float)+np.array(lo))/2))
def cylx(y,r): 
    c=trimesh.creation.cylinder(radius=r,height=20,sections=48); c.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0])); c.apply_translation([2.5,y,0]); return c
m=trimesh.boolean.union([box([0,0,-8],[5,120,8]),box([0,115,-8],[150,120,8])],engine="manifold")
for y in (20,100): m=trimesh.boolean.difference([m,cylx(y,2.25)],engine="manifold")
m.export("cantilever.stl"); print(m.volume, m.is_watertight)
from loadpath.evals import briefs as B
from loadpath.verify import verify_part
rep=verify_part(B.gold_study(B.load("shelf-bracket-pla")),m,max_cells=int(__import__("os").environ.get("MC",40000)),refine=3)
c=rep["cases"][0]; print("loadpath SF",round(c["safetyFactor"],2),"peak",round(c["peakStress"],1),"p99",round(c["p99Stress"],1),"contact",round(c["contactPeakStress"],1),"defl",round(c["maxDisplacement"],2),"limitedBy",c["limitedBy"])
print("hand: sigma = 6*M/(b h^2) =", 6*78.48*75/(16*5**2))
