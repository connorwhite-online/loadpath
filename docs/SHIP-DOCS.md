# Shipping a build with its documentation

`loadpath docpack` turns an assembly into what a builder needs: a bill of materials, an illustrated
step-by-step guide, a wiring diagram, close-ups of every mount and opening, and a Blender hero-render
script. Everything comes from one manifest of the real parts. The agent workflow and the rules (nothing
guessed, look at every image) are in `loadpath/skills/ship-documentation/SKILL.md`; `loadpath guide docs`
prints it. The manifest fields are documented in `loadpath/docpack.py`.

```
loadpath docpack arm.docs.json --check          # errors and warnings only
loadpath docpack arm.docs.json --out docs-out   # BOM, steps/, guide.html(+pdf), wiring.svg, closeups/, hero.py
blender -b -P docs-out/hero.py                  # Cycles 16:9 (optional; needs Blender)
# with `pip install loadpath[raytrace]` docpack also writes hero.png itself: in-process ray tracer, ~3 s at 4K (docpack.hero_render)
loadpath docpack arm.docs.json --out docs-out --stats "9.0 g,SF 2.95,PET-CF"   # stats lower right -> hero.png
```

What `check` stops: a step that fastens into a part not yet built, a BOM fastener count that the steps do
not use, a printed part with no mass source, an unclassified part, a power link between different
voltages. Printed mass is the study report's, else mesh volume times density (labelled an upper bound).
Step pictures are black-and-white line art (hidden lines removed, new parts lightly filled with heavier lines), drawn by the built-in matplotlib renderer; `overview.png`, `finished.png` and the `"render": true` step insets are shaded renders (three.js in headless Chromium when this is a repo checkout with Node and Playwright, else the plain shaded renderer).
From a STEP assembly dump (`[{file, name, R, T}]`), build the
parts list with `docpack.parts_from_index`; from KiCad, the wiring with `docpack.from_kicad_netlist`.


## Do the parts touch, seat and clear? (`loadpath contacts`)

```
loadpath contacts arm.docs.json            # the contact graph, then every error and warning
loadpath docpack arm.docs.json --check     # the same lint, when the manifest has a `mates` list
```

Every pair of parts with meshes gets its least gap, the volume they share
and the area they touch over. The lint reports parts that interfere (unless a
`press` mate allows it), `mates` that are not met (`contact`, `seat` over at
least `minArea` mm2, `clear` by `min` mm or by a `fit` from the same table
the hole was drawn from, `press`), parts nothing joins to the first step,
parts no load path holds (`unsupported`: the contacts, as push-only forces
plus fasteners and press fits as ties, cannot balance the part's weight along
`gravity`, default -z; a part held only in some directions is a `loose`
warning; `friction` sets mu, default 0), steps that add a part to nothing built so far, and a part whose travel along
its step `axis` is blocked by what is already built. The tolerance is the
mesh's own stand-off (0.05 mm, `contactTolerance` to change). Details and
rules: `loadpath/contacts.py`.

The idea of an assembly lint with a contact graph comes from
[forma](https://github.com/wrong-nebula/forma); this one is written from the
meshes and fit tables, no code taken.
