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
