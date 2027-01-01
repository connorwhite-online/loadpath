"""Title still: verified loadpath parts floating in black round a clear centre (Blender Cycles, headless bpy).

    python title_render.py scene.json out.png --res 960x540 --samples 48 [--strip y0,y1] [--only name] [--crop x0,y0,x1,y1]

scene.json: {"parts": [{"stl", "u", "v" (0..1 of the frame, v up), "depth", "size" (longest side, scene units),
"rot": [x,y,z] degrees, "mat"}], "lights": [...], "cam": {...}, "exposure"}. Meshes are used as delivered: only
moved, turned and scaled; normals are the mesh's own, split at 35 degrees.
"""
import argparse, json, math, os, sys
import numpy as np, bpy
from mathutils import Euler, Vector
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('out'); ap.add_argument('--res', default='960x540')
ap.add_argument('--samples', type=int, default=48); ap.add_argument('--strip', default=''); ap.add_argument('--crop', default='')
ap.add_argument('--only', default=''); ap.add_argument('--threads', type=int, default=0); ap.add_argument('--save', default='')
a = ap.parse_args(); S = json.load(open(a.scene)); base = os.path.dirname(os.path.abspath(a.scene))
W, H = map(int, a.res.split('x')); asp = W / H
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
C = S['cam']; cd = bpy.data.cameras.new('cam'); cd.lens = C.get('lens', 70); cd.sensor_width = 36; cam = bpy.data.objects.new('cam', cd)
sc.collection.objects.link(cam); sc.camera = cam; cam.rotation_euler = (math.pi / 2, 0, 0); cd.clip_end = 500
tanh = 18 / cd.lens                                   # half width per unit depth
if C.get('fstop'):
    cd.dof.use_dof = True; cd.dof.focus_distance = C['focus']; cd.dof.aperture_fstop = C['fstop']; cd.dof.aperture_blades = 0
def at(u, v, depth): return Vector(((2 * u - 1) * tanh * depth, depth, (2 * v - 1) * tanh / asp * depth))

def metal(name, d):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']; N = nt.nodes.new; L = nt.links.new
    b.inputs['Base Color'].default_value = (*d['color'], 1); b.inputs['Metallic'].default_value = 1; b.inputs['Roughness'].default_value = d['rough']
    tc = N('ShaderNodeTexCoord'); n = N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = d.get('gscale', 520); n.inputs['Detail'].default_value = 2
    L(tc.outputs['Object'], n.inputs['Vector']); bp = N('ShaderNodeBump'); bp.inputs['Strength'].default_value = d.get('grain', .035); bp.inputs['Distance'].default_value = .002
    L(n.outputs['Fac'], bp.inputs['Height']); L(bp.outputs['Normal'], b.inputs['Normal'])
    n2 = N('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value = 5; n2.inputs['Detail'].default_value = 6; L(tc.outputs['Object'], n2.inputs['Vector'])   # handling-level roughness variation
    r = N('ShaderNodeMapRange'); r.inputs['To Min'].default_value = d['rough'] * .85; r.inputs['To Max'].default_value = d['rough'] * 1.2; L(n2.outputs['Fac'], r.inputs['Value']); L(r.outputs['Result'], b.inputs['Roughness'])
    return m
mats = {k: metal(k, v) for k, v in S['mats'].items()}
CARDS = []
for p in S['parts']:
    if a.only and p['name'] not in a.only.split(','): continue
    bpy.ops.wm.stl_import(filepath=os.path.join(base, p['stl'])); ob = bpy.context.selected_objects[0]; me = ob.data; n = len(me.vertices)
    V = np.empty(n * 3); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3); lo, hi = V.min(0), V.max(0); V = (V - (lo + hi) / 2) * (p['size'] / (hi - lo).max())
    me.vertices.foreach_set('co', V.ravel()); me.update(); bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    bpy.ops.object.shade_auto_smooth(angle=math.radians(35)); me.polygons.foreach_set('use_smooth', ~__import__('flats').flat_mask(os.path.join(base, p['stl'])))   # a flat face shades with its own plane's normal, not a sliver neighbour's
    ob.rotation_euler = Euler([math.radians(t) for t in p['rot']], 'XYZ'); ob.location = at(p['u'], p['v'], p['depth']); me.materials.clear(); me.materials.append(mats[p.get('mat', 'alu')])
    Q = V @ np.array(ob.rotation_euler.to_matrix()).T + np.array(ob.location); u = Q[:, 0] / Q[:, 1] / tanh / 2 + .5; v = Q[:, 2] / Q[:, 1] / tanh * asp / 2 + .5
    print('BOX %-10s u %.3f..%.3f v %.3f..%.3f y %.2f..%.2f' % (p['name'], u.min(), u.max(), v.min(), v.max(), Q[:, 1].min(), Q[:, 1].max()), flush=True)
    for k, c in enumerate(p.get('cards', [])):         # a studio card mirrored in one flat face: placed on the reflected sight line, seen by this part only
        nrm = (ob.rotation_euler.to_matrix() @ Vector(c['n'])).normalized(); P0 = ob.location + ob.rotation_euler.to_matrix() @ (Vector(c.get('at', [0, 0, 0])) * p['size'])
        vd = P0.normalized(); rd = vd - 2 * vd.dot(nrm) * nrm; q = rd.to_track_quat('-Z', 'Y'); dist = c.get('dist', 5); s_ = p['size'] * (1 + dist / P0.length)
        if vd.dot(nrm) > 0: print('CARD faces away', p['name'], k)
        pos = P0 + rd * dist + q @ Vector((c['shift'][0] * s_, c['shift'][1] * s_, 0)); aim = pos - rd
        CARDS.append(dict(name=f"card-{p['name']}-{k}", pos=list(pos), aim=list(aim), size=[c['size'][0] * s_, c['size'][1] * s_], power=c['power'] * c['size'][0] * c['size'][1] * s_ * s_ * math.pi,
                          color=c.get('color', [.95, .97, 1]), fade=c.get('fade', [.5, .5]), link=ob.name))
for l in S['lights'] + CARDS:
    if l.get('off'): continue
    d = bpy.data.lights.new(l['name'], 'AREA'); d.shape = 'RECTANGLE'; d.size, d.size_y = l['size']; d.energy = l['power']; d.color = l['color']; d.use_nodes = True
    if 'spread' in l: d.spread = math.radians(l['spread'])
    nt = d.node_tree; em = nt.nodes['Emission']; g = nt.nodes.new('ShaderNodeNewGeometry'); s = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(g.outputs['Parametric'], s.inputs[0])
    prev = None                                        # softbox: bright middle, fading to its edges, so a reflection has a soft end
    for ax in (0, 1):
        r = nt.nodes.new('ShaderNodeMath'); r.operation = 'PINGPONG'; r.inputs[1].default_value = .5; nt.links.new(s.outputs[ax], r.inputs[0])
        q = nt.nodes.new('ShaderNodeMapRange'); q.interpolation_type = 'SMOOTHSTEP'; q.inputs['From Max'].default_value = l.get('fade', [.3, .3])[ax]; nt.links.new(r.outputs[0], q.inputs['Value'])
        if prev: x = nt.nodes.new('ShaderNodeMath'); x.operation = 'MULTIPLY'; nt.links.new(prev.outputs[0], x.inputs[0]); nt.links.new(q.outputs[0], x.inputs[1]); prev = x
        else: prev = q
    nt.links.new(prev.outputs[0], em.inputs['Strength'])
    o = bpy.data.objects.new(l['name'], d); sc.collection.objects.link(o); o.location = l['pos']; o.rotation_euler = (Vector(l['aim']) - o.location).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False
    if l.get('link'):
        col = bpy.data.collections.new('ll-' + l['name']); col.objects.link(bpy.data.objects[l['link']]); o.light_linking.receiver_collection = col
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; 
nt = w.node_tree; N = nt.nodes.new; L = nt.links.new                      # studio surround seen only in reflections: dim below, a wide soft ceiling, warm from low right
E = S['env']; g = N('ShaderNodeTexCoord'); tot = None
for e in E:                                            # each lobe: colour * strength * smoothstep(cos(angle to dir))
    d = N('ShaderNodeVectorMath'); d.operation = 'DOT_PRODUCT'; d.inputs[1].default_value = Vector(e['dir']).normalized(); L(g.outputs['Generated'], d.inputs[0])
    q = N('ShaderNodeMapRange'); q.interpolation_type = 'SMOOTHERSTEP'; q.inputs['From Min'].default_value = math.cos(math.radians(e['outer'])); q.inputs['From Max'].default_value = math.cos(math.radians(e.get('inner', 0))); L(d.outputs['Value'], q.inputs['Value'])
    k = N('ShaderNodeVectorMath'); k.operation = 'SCALE'; k.inputs[0].default_value = [c * e['strength'] for c in e['color']]; L(q.outputs[0], k.inputs['Scale'])
    if tot: x = N('ShaderNodeVectorMath'); x.operation = 'ADD'; L(tot.outputs[0], x.inputs[0]); L(k.outputs[0], x.inputs[1]); tot = x
    else: tot = k
L(tot.outputs[0], bg.inputs[0]); lp = N('ShaderNodeLightPath'); mm = N('ShaderNodeMath'); mm.operation = 'SUBTRACT'; mm.inputs[0].default_value = 1
L(lp.outputs['Is Camera Ray'], mm.inputs[1]); L(mm.outputs[0], bg.inputs[1])     # backdrop stays pure black
r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y = W, H; cy = sc.cycles; cy.samples = a.samples; cy.use_adaptive_sampling = True; cy.adaptive_threshold = .01
cy.use_denoising = True; cy.denoiser = 'OPENIMAGEDENOISE'; cy.max_bounces = 8; cy.glossy_bounces = 6; cy.sample_clamp_indirect = 8; cy.seed = 7
if a.threads: r.threads_mode = 'FIXED'; r.threads = a.threads
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = S.get('look', 'AgX - Punchy'); sc.view_settings.exposure = S.get('exposure', 0)
box = None
if a.strip: y0, y1 = map(float, a.strip.split(',')); box = (0, y0, 1, y1)
if a.crop: box = tuple(map(float, a.crop.split(',')))
if box: r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = box
r.image_settings.file_format = 'PNG'; r.image_settings.color_depth = '16'; r.filepath = os.path.abspath(a.out)
if a.save: bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save))
bpy.ops.render.render(write_still=True)
