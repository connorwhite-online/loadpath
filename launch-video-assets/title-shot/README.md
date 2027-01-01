Title still: metal parts floating round the grown wordmark. All paths relative to this folder.

    python title_render.py title-scene.json raw.png --res 3840x2160 --samples 192 [--strip y0,y1] [--save scene.blend]
    python title_overlay.py raw.png out.png        # wordmark and type, needs headless Chromium

Python needs bpy 5.x, pillow, trimesh, scipy, manifold3d. Camera, lights, metal and placement are all in title-scene.json (written by mk2.py);
the renderer's docstring explains the fields. Metal: alu [.62,.63,.65], roughness .24, metallic 1, fine grain.

Parts (src/): 
- arm-link-whole.stl: studies/arm-link.json through `loadpath field` (0.25 mm); derived from examples/fields/arm-link-graded.json with bosses
  longer than the trimming slab, rounded web edges, thicker inner walls, powder drains. Report beside it: printability ok, drains ok, 52.5 g.
  arm-ex.stl: the same, bores/end faces/channel recut as exact cylinders and planes, half cut away (armfinish.py whole.stl out.stl 52).
- hx-cut.stl: studies/hx.json through `loadpath heatx`, cut at y=14 (cut.py).
- abs.stl: examples/impact/end-stop.json regraded (studies/absrun.py). duct2.stl: studies/duct2.json through `loadpath duct`.
- canopy-finished.stl: exteriors/canopy-finished.step. bell-crank.stl: moulded/bell-crank.step.
flats.py shades coplanar regions flat (no vertex moves). Nothing is retouched.
