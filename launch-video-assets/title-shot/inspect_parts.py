"""Contact sheet of clay/zebra close-ups, one process: inspect_parts.py out.png WxH 'mesh.stl rx,ry,rz mode zoom cx,cz' ..."""
import bpy,sys,math,numpy as np
from mathutils import Euler
from PIL import Image,ImageDraw
out,res=sys.argv[1:3]; w,h=map(int,res.split('x')); ims=[]
for spec in sys.argv[3:]:
    p=spec.split(); f,rot,mode=p[:3]; zoom=float(p[3]) if len(p)>3 else 1; c=[float(t) for t in p[4].split(',')] if len(p)>4 else [0,0]
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
    bpy.ops.wm.stl_import(filepath=f); ob=bpy.context.selected_objects[0]; me=ob.data; n=len(me.vertices)
    V=np.empty(n*3); me.vertices.foreach_get('co',V); V=V.reshape(-1,3); V-=(V.min(0)+V.max(0))/2
    V=V@np.array(Euler([math.radians(float(t)) for t in rot.split(',')]).to_matrix()).T; V-=(V.min(0)+V.max(0))/2
    V*=2/max(np.ptp(V[:,0]),np.ptp(V[:,2])*w/h); me.vertices.foreach_set('co',V.ravel()); me.update()
    bpy.context.view_layer.objects.active=ob; bpy.ops.object.shade_auto_smooth(angle=math.radians(35)); me.polygons.foreach_set('use_smooth', ~__import__('flats').flat_mask(f))   # a flat face shades with its own plane's normal, not a sliver neighbour's
    m=bpy.data.materials.new('m'); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; z=mode=='zebra'
    b.inputs['Base Color'].default_value=(.8,.8,.8,1); b.inputs['Metallic'].default_value=1.0 if z else 0; b.inputs['Roughness'].default_value=.0 if z else .6
    me.materials.append(m); wd=bpy.data.worlds.new('w'); sc.world=wd; wd.use_nodes=True; nt=wd.node_tree; bg=nt.nodes['Background']
    if z:
        tc=nt.nodes.new('ShaderNodeTexCoord'); wv=nt.nodes.new('ShaderNodeTexWave'); wv.inputs['Scale'].default_value=1.5; r=nt.nodes.new('ShaderNodeValToRGB')
        r.color_ramp.elements[0].position=.48; r.color_ramp.elements[1].position=.52
        nt.links.new(tc.outputs['Generated'],wv.inputs['Vector']); nt.links.new(wv.outputs[1],r.inputs[0]); nt.links.new(r.outputs[0],bg.inputs[0])
    else:
        bg.inputs[0].default_value=(.12,.12,.14,1); L=bpy.data.lights.new('k','SUN'); L.energy=3; L.angle=.05; o=bpy.data.objects.new('k',L); sc.collection.objects.link(o); o.rotation_euler=(math.radians(55),0,math.radians(-55))
    cam=bpy.data.cameras.new('c'); cam.type='ORTHO'; cam.ortho_scale=2.1/zoom; co=bpy.data.objects.new('c',cam); sc.collection.objects.link(co); sc.camera=co; co.location=(c[0],-10,c[1]); co.rotation_euler=(math.pi/2,0,0)
    sc.render.engine='CYCLES'; sc.cycles.samples=8; sc.cycles.use_denoising=not z; sc.cycles.max_bounces=2; sc.render.resolution_x,sc.render.resolution_y=w,h; sc.view_settings.view_transform='Standard'
    sc.render.filepath='/tmp/w/_i.png'.replace('_i','_i%d'%abs(hash(out))); bpy.ops.render.render(write_still=True)
    im=Image.open(sc.render.filepath).convert('RGB'); ImageDraw.Draw(im).text((8,8),spec.split('/')[-1],fill=(255,60,0)); ims.append(im)
k=3; W=Image.new('RGB',(w*k,h*math.ceil(len(ims)/k)))
for i,im in enumerate(ims): W.paste(im,(i%k*w,i//k*h))
W.save(out)
