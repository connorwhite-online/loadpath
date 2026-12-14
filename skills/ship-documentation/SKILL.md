---
name: ship-documentation
description: Ship a hardware build with first-class documentation: renders (quick looks, Blender hero, close-ups of every mount and opening), an IKEA-style step-by-step assembly guide, wiring diagram and a full BOM, all generated from the real assembly. Use when a printed-part project (an arm, an enclosure, a mount, a kit) or an electronics kit (a PCB to hand-solder, a harness to crimp) is ready to hand to a builder, publish, or sell.
---

# Ship a build with its documentation

A builder needs more than STLs. Four deliverables, all drawn from the same
assembly data so they cannot disagree with each other or with the parts:

1. **Renders**: quick looks while working, a hero render, a close-up of every mount and opening.
2. **Assembly guide**: one illustrated step per action, wordless-leaning, parts and fastener counts on every step.
3. **Wiring diagram**: every connection, wire, voltage rail and cable length.
4. **BOM**: printed parts (material, mass), purchased parts, fasteners, electronics, with totals.

`loadpath docpack` (module `loadpath.docpack`) builds all four from one manifest. `loadpath guide docs` prints this file.

## The rule: nothing guessed

Every number and every picture comes from data that exists:

- Geometry is the assembly's meshes in one frame (a STEP assembly dumped with its placements, or the parts you placed). Never redraw, never eyeball a position.
- A printed part's mass is its study report's (`report`), else mesh volume x material density, which `docpack` labels an upper bound. Never type a mass you did not compute.
- A fastener count is what the steps use. `check` fails when the BOM and the steps disagree, so count fasteners once, in the steps.
- An exploded step moves a part along `axis`, the way it travels into place. When you give none it is derived from where the part sits and the report says `derived`; look at those steps yourself.
- Wiring comes from a spec or a KiCad netlist (`from_kicad_netlist`). `check` fails a power link between ports of different voltage (a 5 V leader on a 12 V supply).
- Say what a part is: `parts_from_index` marks anything you did not classify `unclassified` and `check` refuses to build until you decide.

## Workflow

1. **Collect the assembly.** Printed parts from the runs (STL + `report.json`), purchased and electronic parts from the source assembly or datasheets (mesh if you have it, else none: it is still in the BOM and wiring, just not drawn), fasteners by spec (`diameter`, `length`). Put each part's `sourceUrl` and `unitCostCents` in as you find them.
2. **Write the manifest** (field reference in `loadpath/docpack.py`'s docstring). Order `steps` as a person would build it: base first, sub-assemblies before what they join, wiring after the structure it runs through. Give every step `parts` (new this step), `axis` (travel direction), `fasteners` (`id`, `qty`, `into`), `tools`.
3. **`loadpath docpack arm.docs.json --check`** until clean. Fix the manifest, not the checker.
4. **`loadpath docpack arm.docs.json --out docs-out`**: `bom.md/.csv/.json`, `steps/NN.png`, `guide.html` (+ `guide.pdf` when Node and Chromium are there), `wiring.svg/.json`, `closeups/`, `hero.py`.
5. **Hero render** (Blender Cycles, 16:9): `blender -b -P docs-out/hero.py`, then `loadpath docpack arm.docs.json --out docs-out --stats "9.0 g,SF 2.95,PET-CF"` writes `hero.png` with the stats lower right. Blender is not a loadpath dependency: if it is not on this machine, hand `hero.py` to one that has it.
6. **Look at every image.** Open each step, each close-up, the wiring and the hero. Wrong explode direction, a part hidden behind another, an unreadable label: fix the manifest (`axis`, `distance`, `explode` per part, `closeups.span`) and rebuild. A guide nobody looked at is not shipped.

## Renders

- **Guide steps** are line art (see below); `style="render"` in `docpack.render_steps` draws them shaded instead.
- **Quick looks** (three.js in headless Chromium, `docs/render3d.py`; the built-in plain renderer when that is not available): any time during design, clay parts, new or interesting parts in colour. Cheap, so use them freely.
- **Hero**: Blender Cycles, 16:9, soft three-point light on a shadow-catcher floor, stats lower right (mass, safety factor, material: the numbers from the report). One per part and one for the whole assembly.
- **Close-ups of every mount and opening**: bolt patterns, servo pockets, cable exits, connector cut-outs, vents, snap fits. List them under `closeups` (`part`, `name`, `at`, `normal`, `span`); the camera looks along the feature's normal. Find features with `loadpath import --features-only` (bores, bolt patterns, mounting faces) rather than reading them off a picture. A mount with no close-up is a mount nobody checked.
- Keep the part's exterior as designed. A render must show what prints, not a cleaned-up version.
- Public material presents project-specific parts generically ("robot-arm wrist link").

## The assembly guide (IKEA rules)

- One action per step: place this, turn that. If a step needs a sentence of explanation, split it.
- Picture first, words last. The step number is large; the title is short; notes are for a warning ("do not overtighten into the printed thread"), not for instructions the picture already gives.
- **Black-and-white line art is the default for steps** (IKEA style): hidden lines removed, crease and silhouette edges only, new parts on a light grey fill with heavier lines, parts already built white, purchased parts pale grey. The parts strip draws the same way. Shaded colour is for the other pages (below).
- **Rendered views too**: `overview.png` (cover) and `finished.png` (last page) are shaded renders of the whole build, and a step marked `"render": true` (a finished sub-assembly) gets a shaded inset of the assembly so far. Use them at the start, at every sub-assembly milestone and at the end, so the builder sees what the line drawings are heading toward.
- Every step lists its parts with quantity (`2x`) and its fasteners as a real-proportion icon with count and the part they go into.
- Tools per step (`2.0 mm hex`), so nobody finds out on step 9.
- Page 1: all parts, all fasteners, counts. The last pages: wiring and BOM.
- Sub-assemblies: build them in their own steps, then show them as one in the next (put the finished parts in `before`, which `docpack` does for you in order).
- Original numbering: if you derive a guide from an upstream one (credit it, and respect its licence), follow its step order and say what changed.

## Electronics kits (a PCB to hand-solder, a harness to crimp)

The same rules, for a board or harness someone builds at a bench. Reference build: the rev B ECU guide in
connorwhite-online/junkr-obd (`docs/ecu-revb/manual/`, source in `src/`, renderer in `src/la/`).

- **Geometry from the board file.** Every board picture comes from the KiCad PCB (`kicad-cli pcb export glb`, part models from the KiCad STEP library via cascadio), so positions, pad numbers and keying are the real ones. Hand tools, terminals, plugs and joints are small dimensioned 3D models (trimesh + manifold3d), never sketches.
- **Section views are cut, not drawn.** Model half the part (y >= 0) and put a cap mesh on the cut plane; the renderer hatches caps by material: board 45°, metal -45°, copper solid, solder grey, plastic cross-hatched. Use them for joints (good and each defect), plated-hole fill, ground-plane heat, crimp barrels, cavities and seated headers.
- **Line art that holds up close.** Silhouettes from depth and part-ID buffers, creases from normals. Test a depth jump against the jump the surface's own slope predicts, or boards and tips seen at a grazing angle turn black. Give every panel in a sequence the same fixed frame (centre and width in mm) so step 1 and step 5 line up.
- **Teach a skill before it is used.** Soldering (iron and tips, tinning, the five moves, joint chart, ground pins, trimming, wick) and crimping (strip, crimp, inspect, pull, load, remove) come before the first real step, with practice exercises on spare bare boards and spare terminals, each with a pass condition.
- **Build order:** flat and low parts first, then tall ones; the power supply before anything that draws current; a module that cannot come off (a dev board soldered flat) is tested loose before it is soldered.
- **Checkpoints after every power-related group.** Resistance to ground with power off, then power on from a bench supply with the current limit written in the step, then the expected current and rail voltages as numbers. Never power at any other time.
- **An orientation close-up for every polarised or keyed part** (pin 1, capacitor stripe, tab direction, relay coil end, connector pegs, jumper position), the way a mount gets a close-up.
- **Connector facts settled on paper.** Cavity numbering from the maker's drawing rule (mating face vs wire side), wide versus narrow terminal columns, which plug sits where. The builder's one-wire continuity check confirms their hands, not the drawing. Nothing is left "to confirm on the bench" that a document can settle.
- **Words in an electronics guide:** short lines numbered to match the bubbles in the picture; chips on each step for parts and counts, tip and temperature, and time; tables only for values the builder must read off (meter readings, pin tables); a warning only where a mistake is expensive. Fixed Letter pages, one big step number per page, an overflow check in the build.

## Wiring

- Components as boxes, ports on their sides, wires coloured by kind (power red, ground black, bus blue, data green, signal amber), wire gauge and net on the wire, rail voltage on power ports.
- A daisy chain draws as a chain: set `root` to the controller or supply and the columns follow the hops from it.
- Also emit the table (`wiring.json`: from, to, kind, wire, length). Cable lengths come from the routed harness (`loadpath.wires`) or the assembly, not a guess.
- IDs, addresses, jumper settings, and anything that must be set before assembly (servo IDs) go in the guide's early steps, not at the end.

## BOM

- Four sections, in this order: printed (material, mass each, mass source), purchased, fasteners, electronics. Totals: printed mass, count, purchased cost.
- Quantities are what the build uses, spares noted separately in `notes`.
- Prices are reference prices with a date and a source; say so. `bom.json`'s `lines` are plain `{name, quantity, notes, sourceUrl, unitCostCents}` rows, for any store or listing that takes a BOM.
- Name printed parts by what they are, without the material in the name; the material is a field.

## Done when

`check` is clean, every step and close-up image was opened and looked right, the BOM totals match the report masses and the steps' fastener counts, the wiring has no unconnected port you did not mean, and the hero has the real stats on it. Then hand over `docs-out/` (or upload it where the project is published; never publish on someone else's behalf without their go-ahead).
