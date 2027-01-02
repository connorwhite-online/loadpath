# Vision and gaps (2027-01-02)

Where loadpath is trying to go and what is built. Status lines say what is built; a plan is labelled as one.
Surfacing numbers come from [RESURFACE.md](RESURFACE.md), [CLASS-A.md](CLASS-A.md) and [REBUILD.md](REBUILD.md);
read those for the method and the conditions. What to work on next, area by area, is in [NEXT.md](NEXT.md).

## The aim

An agent-driven design kernel for any manufactured part, printed, milled, cast or moulded: a declarative spec goes
in, an engineered and checked part comes out, and an agent can then change it by small edits. B-rep interfaces stay
exact, fields fill in between, and the checks run on every build.

## What the library covers

Surfacing is one area among these, not the aim of the whole:

- **Loads to shape.** Topology and lattice design from loads, material and process, with exact interfaces, keep-outs
  and bolt seats, checked by a second analysis on the delivered mesh.
- **Strength and movement.** Static, fatigue, creep, buckling, impact and warp checks; mechanisms, contact, snap fits
  and hinges by strain.
- **Enclosures and interiors.** Exteriors kept, interiors designed around real boards and components, with fit and
  assembly checks ([FIT.md](FIT.md)), split shells, feel and foam, cables and wires.
- **Heat and flow.** Cooling, heat exchangers, ducts and external flow.
- **Antennas and electronics.** FDTD antennas in their shells, KiCad boards and routing.
- **Assemblies.** Motion, stock members, joints and fasteners, tolerance stacks, nesting.
- **Manufacturing for any process.** Printing, milling, casting, moulding and sheet metal, with process rules
  checked on the part; drawings and STEP a shop can build from.
- **Editing designs.** A change to a load, material or field returns the part with a diff of what changed, warm
  started from the last design.
- **Surfacing.** Smooth, tangent-continuous generated surfaces and STEP export, and the harder case of resurfacing
  imported or scanned meshes (below).

## Gaps in the kernel

Not more tools. In order of weight:

- **Proof against measurements.** Predicted-against-measured rows come from published tests first
  ([VALIDATION-DATA.md](VALIDATION-DATA.md)); calibration coupons ([CALIBRATION.md](CALIBRATION.md)) are an optional
  extra. Matching a measurement beats any new feature.
- **One evaluation suite.** Real designer parts with ground truth, graded the same way for surfacing, strength, fit
  and printability, run on every commit. Today each area has its own small set, and the surfacing bench is synthetic
  with assumed lump sizes. This is the gap that makes the others measurable.
- **Editability.** An output that survives change: move a hole 3 mm, change a material, stretch 10%, and get the
  same features and faces back, with stable references for assemblies and drawings. Built: `loadpath edit` / MCP `loadpath_edit` (`rebuild` / `loadpath_rebuild` stay as
  deprecated aliases): a change to a load, material or study field returns the part with noop, keep or step, a
  diff of what changed ([REBUILD.md](REBUILD.md)), and STEP faces named from the study's region ids that survive
  an edit; moved features start warm from the previous design. In progress: local surface refit (re-fit the few faces a handle
  touches, not the whole run; `edit` routes `handles` to it). The tool decides how much to recompute, gates run
  every time, and an edit reports what changed so it cannot drift silently from a cold run. Not built: stable
  IDs beyond named faces, for assemblies and drawings.
- **Drawings and tolerances.** Fits, GD&T and dimensions a shop can build from. Not built.
- **Speed.** Most runs take minutes; agents iterate in seconds. See [SPEED-LOG.md](development-notes/SPEED-LOG.md).

## How ground truth is acquired

1. **Free designer CAD** (Flipper One, Framework 16, Voron, SO-ARM, OpenArm STEP): real mechanical and Class-A-ish
   references. Check each licence; the Voron CAD is GPLv3.
2. **Self-made answer keys for surfacing:** take a clean STEP, render concept views, run them through a generator,
   grade `resurface` against the original STEP.
3. **Prints we own:** calibration coupons broken on a cheap rig (luggage scale or hanging weight), photographed and
   logged.
4. **Published test data:** measured strength of printed brackets and lattices ([VALIDATION.md](VALIDATION.md)).
5. **Paid, only if needed:** a university or makerspace tensile tester, or licensed datasets for internal use.

Rules: never tune on the held-out benchmark; record each source's licence and provenance next to its data.

## Surfacing: resurfacing imported and scanned meshes

`loadpath resurface` turns a generated or scanned mesh into a watertight, mirror-exact, tangent-continuous STEP.
Measured: closed bench products (mouse, bottle, remote) come out about 0.12-0.17 mm from their truth on a 0.38 mm
input, in 30-40 s; a sealed concept car body is 6 B-spline faces within about 0.5 mm in roughly 3 minutes, a truck
and a Porsche within about 1.2 mm. Every run carries a Class-A check and a deviation heatmap.

**Not Class-A yet.** Highlight ripple is what separates Class-A from merely smooth, and it still fails: every
car face fails the extrema count, and so do most bench faces. Stronger fairing and more patches made it worse. The
car also has to get from minutes to under one. Soft products are the nearer case; cars (crisp character lines
beside large gentle panels) are the hard one, plan in weeks, and expect marked lines or a light designer pass.

What a perfect result needs:

1. **Layout where a designer puts it.** Face edges on curvature crests and valleys, not only creases, so each face
   is one sweep with at most one peak. Measured so far (`curvenet.py`, `linenet.py`, `bandfit.py`): faces between
   lines have 1-6 extrema where the six-face layout has 18-26, but a fitted face still sits at a median of 10-14.
   Reconstructing ribbon normals alone changed the regenerated car median from 13 to 13 (#150).
   With `extrema_grid=36`, `subdlayout.lay_network` and `lay_on` also try mean value coordinates.
   They keep a face only for fewer extrema without increasing its p99 or peak excess miss or map folds.
   Reproduce with `python -m loadpath.benchmarks.layout_extrema --car CarConcept.glb` using the Khronos
   sample linked in [CLASS-A.md](CLASS-A.md). This rebuilds a different network from the December 14 run.
   Of 507 regions, the same 138 laid, 30 improved and none worsened. Mean extrema 13.86 to 13.46,
   median 13 both ways. Both had 11 folded triangles and a p99 excess miss of 0.194 mm. The fit stage
   took 8.49 and 15.06 s on four shared EPYC cores. The default still fits once. Across six faces each,
   mouse, bottle and remote totals went from 98, 122, 152 to 98, 114, 151. All three sewed closed,
   but the worst tangent jumps remain near 90 degrees. The comb alone cannot certify the joins.
2. **The right face type.** Degree-5 single-span faces removed the knot ripple. They need G2 joins to their
   neighbours.
3. **A target that is not noise.** A lumpy mesh cannot say whether a bump is intended. Concept images, marked
   lines and mirror symmetry have to break the tie.

## Mesh or images as input

Both, with different jobs. The mesh gives the form: volume, proportions, hidden sides. Images alone leave depth and
the unseen sections underdetermined, and something has to invent them (that is what the generator already did, plus
noise). What the mesh gets wrong is the fine signal: soft creases, lumpy panels, wandering highlight lines. Concept
images and sketches are strongest exactly there, because they show where character lines run, which edges are crisp,
and where a panel is one clean sweep. So: mesh for form, images (and marked lines) for line and crease intent.
`imagelines.py` reads lines from pictures; on a truck, about half its 176 lines are reflections, wheels and rack,
and 94 lie near a line the mesh confirms, so picture lines need the mesh's confirmation before they are held.

## Approaches tried beyond fitting positions

| Approach | Where | Outcome so far |
|---|---|---|
| Fit the highlights, not the points | `highlightfit`, CLASS-A.md | Six Porsche windows: direction and spacing variation fell 2-46% per face, pooled distance RMS about equal, peak error up slightly; ten of twelve faces read back A+ (both windshields carry a 1.5 degree bump). A fit of panels, not yet the whole-car ripple fix. |
| Curves first (fair 1D sections, skin between) | `curvenet.py`, `linenet.py`, `bandfit.py` | Character lines found (car 180 in 33 s) and closed into 79-107 regions. Small regions pass; whole faces do not (above). Hard-band fair face: negative for the wiggle count on the car. |
| Snap to primitives | `primitivefit.snap_panel` | Remote top plane: false crown removed, moved 0.083 mm, RMS to truth 0.057 to 0.046, A+. Porsche roof, sides and hood stayed freeform (least peak movement 2-8 mm against a 0.5 mm limit). Works on genuinely flat or ruled panels, not on car panels. |
| Sketch strokes as truth | `imagelines.py` | Lines read from four renders with camera fit of 5-7 mm; useful only with mesh confirmation. A marked crease did not yet improve the remote's edge (0.204 vs 0.206 mm). |
| Learned prior | `benchmarks/tiny_prior` | Linear model on synthetic windows beat least squares (0.26 vs 0.34 mm on the mouse) but 0.49 mm on an unseen bottle. Not worth scaling; real CAD data and its licences are the open cost. |
| Multi-sample averaging | `benchmarks/averaging` | Synthetic noise only: ripple RMS 0.27 to 0.125 mm on five registered samples. Not measured on real Tripo exports; shared errors survive averaging. |

## Faces from drawn sections (2026-12-31, #142)

`python -m loadpath.evals.surfaces.run curves` builds the upper half of the
freeform pod from six half ellipses and cubic rails, with a join at 48 of
118 mm. No mesh or picture lines enter the fit. The ordinary Gordon fit
and `curvenet.quintic_strip` both went through STEP and the same Class-A
check without a reference (3.05 s together on four Xeon 8573C cores,
one BLAS thread).

| Fit | Extrema per face | G1 deg | G2 /mm | Class |
| --- | --- | --- | --- | --- |
| Cubic | 3, 3 | 3.23e-10 | 3.95e-12 | none |
| Single-span quintics | 1, 1 | 2.72e-11 | 7.10e-14 | A |

Separately, the largest distance to the drawn network at matching parameters
on a 101 by 101 grid per face fell from 0.476 to 0.0171 mm. Solving for
independent Bezier nets with equal position, slope and second derivative
gave the same 0.0171 mm on the same Chebyshev samples. A common spline with
triple knots needs no constraint matrix. This covers an open strip with
regular joins. It does not establish a grade for a closed skin or infer
depth from a single image.
