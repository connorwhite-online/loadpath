# Resurface: generated mesh in, a few faired patches out

`loadpath resurface mesh.glb --size 110 --out part.step` (Python: `loadpath.resurface.resurface(mesh)`).

An image-to-3D mesh (Tripo, Meshy) is a good reference and a bad surface: lumps of 0.3-1% of its size, melted
edges, no exact symmetry. `loadpath surface` fits a mesh to its own local scatter, and on such a mesh the local
scatter (0.03 mm) says nothing about the lumps (0.4 mm), so it fits them. `resurface` reads the intent first and
then builds a sparse surface that follows the mesh loosely:

| step | module | what decides |
|---|---|---|
| symmetry | `symmetry.py` | mirror planes / axis accepted by a test against random planes, then held to one lump level: a mesh has one lump field, so every accepted symmetry, mirror or axis, competes in one test (the worst ln scale against the mean of the others, spread from a block bootstrap, not an F test on a 1/e N_eff); a lone axis must keep its scale at every rotation angle; mesh-vs-image mismatch / sqrt 2 is the lump size |
| lines | `featurelines.py` | crest lines above what lumps of that size produce; a found line is an edge (a crease) only where no smooth span the cage may lay carries its profile to the tolerance (`edge_kind`: none on a melted mesh, the edges of a crisp one); marked lines (`--lines`) are held sharp |
| families | `families.py` | plane / cylinder / revolution / freeform by BIC with the lumps' correlation length setting the sample count |
| cage | `sparsecage.py` | eight star points (the fewest on a closed form), symmetric loops, density from the symmetric part of the misfit |
| fit | `fairfit.py` | least curvature variation, weight from the measured lumps (correlated-noise risk estimate), exactly symmetric |
| patches | `subdlines.py`, `subdg2.py` | rectangles along the cage's lines, curvature-continuous caps at star points |
| gates | `classa.py`, `resurface.deviation`, `resurface.shape_gate` | Class-A check of the STEP faces; deviation to the input mesh; the shape gate (the source, before any seal, against the result: fails past (20/3) tau, see below); wall time against 60 s |

## One visible panel of an assembly

For a roof or hood with a second skin behind it, select a rectangle **inside**
the panel. `panel-step` samples the first triangle on each ray and fits an
open B-spline skin. It keeps the source origin and axes, scaled to mm.
The view is the axis you look **from**. Give the two remaining axis ranges
in XYZ order, in mm. Use `--view=-z` for a view from below.

```sh
python -m pip install -e '.[render,surface]'
curl -fL https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb -o carrera.glb
python -m loadpath panel-step carrera.glb --scale 1000 --view +y --window -440 410 -680 80 --tolerance 0.5 --out roof.step
python bench/porsche_panels.py carrera.glb panel-results
```

For several windows, call `mesh = loadpath.panel.load_panel_mesh(path)`
once, then pass `mesh` to each `panel_step` call with the same scale you
would use for the file. This places all scene instances in their original
units. The benchmark also reports the median throughput of batches
in `porsche-throughput.json`, including decoding once per batch
versus once per window. It checks that reuse preserves the selected pole
counts, validation errors and outcome.

On the rectangular sampling grid the fitter projects each triangle onto
the view plane, tests the grid points in its bounding box, and takes
the nearest hit across both windings. This avoids building a ray index
for each window. In five alternating warm trials over the joined set
(four panels plus the wiper control), median CPU time including one
decode, STEP export and checks fell from 3.25 to 2.19 seconds per batch.
All 47,045 sampled heights agreed with the ray index within 0.000001 mm.
The separate random-ray audit still uses the full scene's ray index.

To inspect a specific layer, pass its exact name with `--material` or
`load_panel_mesh(path, material="paint")`. This selects triangles before
placing instances. The selected material must cover the entire rectangle.
The union of its projected triangles catches gaps even between rays.
Other parts of the same material can still be visible through an opening.

The default `--grid 49` sets 49 × 49 fitting rays. The first fit uses the
fewest tested poles that meet the p99 tolerance, penalizing third derivatives
to reduce curvature variation. Coordinates in the viewing plane stay linear.
If that fit misses the tolerance or ripples, a second solver smooths quintic
splines inside a height band (`fit.method = band`). It penalizes excursions
outside the band and estimates how much tolerance to reserve for interpolation
from the fitting grid's second differences. Both paths check the reopened STEP on 7,008 withheld rays.
The 48 × 48 cell centres and the two sets of 49 × 48 edge midpoints
are tested separately. Each group must meet the p99 limit, so a problem
along a row cannot disappear among the other samples. `validation.p99`
is the largest group p99. `validation.groups` reports the individual
results. RMS and maximum error cover all withheld rays.
A missed ray is an input error. A ray through a gap can hit another part.
Inspect `validation.max`, `validation.maxAt` (source XYZ in mm) and the
corresponding `validation.stepPoint`. Features narrower than half the
fitting spacing can still fall between rays.

The default output is one face. To make four joined faces, place two seams
at fixed coordinates in the scaled source frame. Each seam runs the full
width of the window. Use `--seam` again for additional cuts.

```sh
python -m loadpath panel-step carrera.glb --scale 1000 --view +y --window -565 535 295 730 --seam x -15 --seam z 512.5 --tolerance 0.5 --out windshield.step
python bench/porsche_panels.py carrera.glb joined-results --joined
```

One simultaneous fit shares derivatives through order three at the specified
knots. The solver checks the uncut surface (`wholePanel`) before separating
and sewing the faces. This catches a ripple that spans several faces.
After STEP import, every internal edge must be present and graded, even
if it bends enough to look like a deliberate crease. The outside rim stays
open. Use `resurface` for a closed body.

Exit 0 requires the fit and all three validation p99 checks and Class A at grids 12 and 36, including
the whole-panel check for joined faces. Exit 1 keeps a failed candidate for
inspection. Exit 2 reports an input or export error.

### PlayCanvas Carrera 4S

The benchmark reads all 652,660 triangles including the ground plane.
It writes STEP files, JSON timings and paired zebra views (flat triangle
normals on the left, analytic STEP normals on the right). Each timing is
the median of three warm runs on a four-CPU Linux container, from loading
the GLB through STEP readback and grading, excluding renders. These original timings and errors used only the 2,304 cell centres
with a 0.5 mm p99 limit, before the midpoint checks were added.

| +Y window in mm (X, Z) | poles | RMS mm | p99 mm | max mm | worst comb extrema | seconds | result |
|---|---:|---:|---:|---:|---:|---:|---|
| roof (−440…410, −680…80) | 5 × 5 | 0.155 | 0.394 | 0.480 | 1 | 0.61 | pass |
| hood (−365…335, 1020…1850) | 6 × 5 | 0.065 | 0.163 | 0.240 | 1 | 0.58 | pass |
| hood into wipers (−365…335, 920…1850) | 21 × 21 | 1.801 | 8.682 | 24.368 | 7 | 0.72 | fail |

The `--joined` benchmark puts two seams through each window's centre.
It repeats the fit three times, then checks the STEP against 50,000
seeded random rays per window cast on the full GLB. This extra check
(`audit.json`) requires A+ at a 72 × 72 grid with 72 samples on each of
four internal joins. The windows are separate open skins. There is no
continuity claim across body gaps, glass edges or trim.

Each `*.deviation.png` plots the same random hits in the zebra view's
X/Z orientation. The largest misses are drawn last and the peak is circled.
Orange starts at 0.5 mm and dark red at 1 mm. The `overTolerance` count
reports strictly larger distances than the requested tolerance. A passing
p99 can still leave isolated misses. The maps are outside the timed runs.

| +Y window in mm (X, Z) | poles before splitting | p99 at cell centres (mm) | random p99 (mm) | random max (mm) | result |
|---|---:|---:|---:|---:|---|
| roof (−470…440, −700…95) | 6 × 6 | 0.406 | 0.424 | 1.244 | pass |
| hood (−470…440, 980…1850) | 6 × 7 | 0.346 | 0.357 | 2.973 | pass |
| windshield (−565…535, 295…730) | 13 × 21 | 0.474 | 0.457 | 0.697 | pass |
| rear glass (−460…430, −1490…−940) | 7 × 7 | 0.453 | 0.455 | 0.585 | pass |
| hood into wipers (−365…335, 920…1850) | 7 × 8 | 14.977 | 14.906 | 22.034 | fail |

Run `python bench/porsche_panels.py carrera.glb joined-results --joined --paint`
to include a separate hood paint audit. Two of the 50,000 full-scene rays
reach paint through the clearcoat. The largest error is at X −285.564,
Z 1761.010 mm. Isolating `coat` on this window rejects 19.25 mm² of
uncovered area. Isolating `paint` fits a different surface about 3 mm deeper.
It grades A+ on all four joins with 0.331 mm p99 and 0.534 mm maximum
on the same 50,000 rays. The original hood result stays in the report.

### Optional peak reduction

Add `--polish` to `panel-step` or to the joined benchmark. When the first
fit fails or its peak exceeds the p99 tolerance, this mode tries up to six
steps per quintic layout from the least-squares net toward the smooth
band fit. The first trial is halfway. Each step halves the remaining
least-squares contribution, reported as `fit.leastSquaresFraction`.
A blend must lower both training p99 and maximum relative to the band
fit and any passing initial fit. It must pass whole-face A+ comb checks
at 12, 36 and 72 samples per axis. The original fitting path remains
available if the extra trials fail. Withheld rays stay out of this search.

These are the same 50,000 random rays per window after STEP export.
The extra checks cost time and can raise RMS or p99 on unseen rays.
The roof uses 7 × 7 poles instead of 6 × 6 and its random RMS rises from
0.163 to 0.223 mm. The hood retains the original fit. The wiper control
still fails the distance check.

| Window | Default → polished p99 (mm) | Default → polished peak (mm) | Rays above 0.5 mm |
|---|---:|---:|---:|
| Roof | 0.424 → 0.440 | 1.244 → 0.499 | 90 → 0 |
| Hood | 0.357 → 0.357 | 2.973 → 2.973 | 5 → 5 |
| Windshield | 0.457 → 0.450 | 0.697 → 0.687 | 206 → 179 |
| Rear glass | 0.455 → 0.394 | 0.585 → 0.534 | 74 → 8 |

## From a concept silhouette

```sh
loadpath outline-step concept.png --length 120 --depth 18 --out study.step
loadpath outline-step photo.avif --outline trace.json --length 120 --depth 18 --out study.step
```

Use a single complete silhouette on a plain or transparent background. With a busy background,
supply the outer contour as an ordered JSON array of pixel coordinates `[[u, v], ...]`, with the
origin at the top left. The trace replaces segmentation. Use the `surface` and `render` extras.

This reconstructs one envelope with elliptical cross sections. The long axis is Z. Supply
the length in the picture plane and maximum thickness normal to that plane in mm. If a symmetric
fit misses the outline, the section centres can move sideways along Z (`shiftedCenterline`).
The shifted fit must improve both RMS and p99 without increasing maximum error, close into
one solid and pass both surface checks after STEP import.
Depth, back details, seams, holes and openings cannot be measured from this silhouette. For a
perspective view the result is a design study. Two views can give different proportions.

The JSON contains a projection from STEP coordinates `[X, Z, 1]` to pixels, the Class A checks of
the reopened solid and a separate two-way outline measurement. Exit 3 means the solid missed the
outline tolerance. Exit 0 means a valid closed solid matched the outline. Always read
`quality.pass` separately. If a mesh is available, use `resurface --image` for a camera fit instead.

## Inspection and exact circles

For a confirmed axis and a smooth pole-to-pole form, `axisfit.py` first registers 16 half sections
of the mesh. A direct fit skips the cage when it preserves the mean section to the fit tolerance,
agrees with independently sampled triangles within the noise and passes the shape and surface checks.
On short flat or cylindrical spans, the fit can tie adjacent poles using the measured coordinates
at their Greville abscissae, keeping the neighbouring blends free. When no direct fit qualifies,
the cage is fitted as usual and `turned.py` can still turn its limit surface. Read `cage.route` and
`stages.axisFit` to distinguish a direct fit (`axis`, zero quads) from a fallback.

A cubic meridian meets the axis normally at both ends. Four exact rational
quadrants per band replace the polynomial rings. Marked edges, multiple profiles, a crossing meridian
or a failed shape or surface check leave the existing patch route available. A revolution must pass
the regular Class A grid and a 36 by 36 grid. The product surfacing workflow compares two
generated bottles and three public hardware parts against a pinned baseline on the same runner.
It times the complete `resurface_file` call separately from the independent measurements of
the output against the input and any reference CAD.

With `--out`, the Class A and shape checks inspect the imported STEP. `inspection` records the basis
and the chord deflection of the surface used for distances (one tenth of fit tolerance, in mm).
`deviation` samples the result against the fitted mesh. When the input was sealed, wrapped or
decimated, `toSource` measures against the original triangles. `shapeGate` checks the other direction.
A grade needs `valid`, zero `freeEdges` and `quality.pass`. For a preview, `source_distances(path, vertices)`
returns one distance in mm per STEP-space vertex. Pass the same scale, size, up and seal options.
With no output file the measurement basis is `limit` for the cage or `brep` for direct fits.

Use `--image concept.png` alone for a silhouette comparison, or add `--marks` to guide the fit.
The `view` report compares the mesh and the STEP in the same fitted camera. Overlap and outline
errors in a single view cannot verify depth or upgrade the surface grade.

## Measured (2026-12-12, `python -m loadpath.benchmarks.resurface_bench`, pitch 0.5, seeds 0 and 1, 4 shared cores)

Distance to the CLEAN form, mm RMS both ways (`benchmarks/generated.py`; the input's lumps are 0.4 mm at
"typical", 0.9 mm at "rough"), STEP faces, seconds end to end:

| form, level | input mesh | resurface | faces | seconds |
|---|---|---|---|---|
| mouse, typical | 0.376 | 0.144 | 30 | 46 |
| bottle, typical | 0.397 | 0.151 | 30-96 | 79 |
| remote, typical | 0.381 | 0.175 | 30 | 47 |
| mouse, rough | 0.865 | 0.408 | 37-61 | 60 |
| bottle, rough | 0.830 | 0.381 | 30-52 | 110 |
| remote, rough | 0.856 | 0.466 | 41-76 | 80 |

Every result is a valid closed solid with no free edges; patch edges pass the Class-A G0/G1/kink limits. The
baselines on the same bench at pitch 1.0 (`/benchmarks/resurface_bench.py`): no denoiser (Taubin, bilateral,
HC-Laplacian), Instant Meshes quad surface, or today's `loadpath surface` gets under 0.32 mm at "typical"
(they follow the lumps: a low-pass cannot separate lumps from form, the two share a band), and today's fit
takes 70-180 s for about 100 faces.

Later the same day (line read at the resolution the lumps allow; cage tolerance set to the lump left after the
symmetric average, sigma / sqrt(images); flats held exactly in their plane; patches ended on blend edges), typical
lumps, seeds 0 and 1, three runs side by side on the 4 cores:

| form | to truth, mm (seed 0, 1) | STEP faces | seconds | Class-A check |
|---|---|---|---|---|
| mouse | 0.129, 0.159 | 38 | 36-48 | edges pass; 3 faces fail the ripple count |
| bottle | 0.140, 0.148 | 46-86 | 59-67 | edges pass; 12-23 faces fail |
| remote | 0.159, 0.218 | 46-58 | 40-58 | edges pass; 4-16 faces fail |

Marks on a concept image (`--image concept.png --marks marks.json`, viewlines.py): the camera is fitted from the
silhouette (remote, orthographic: 3.5 degrees, 1.7 px) and a marked top edge lands 0.9 mm RMS from the true
loop, which is the melted mesh's own floor.

## Closed product meshes

Before sealing, the automatic route can fit closed, consistently oriented CAD exports
directly from their original triangles. This requires the default symmetry and feature
settings. Explicit seal settings, body extraction or marked edges use the cage workflow.
The report records the layout in `patches.layout`.

| Layout | Evidence in the input | Limits |
|---|---|---|
| `rolled-cover` | Axis-aligned parting plane, a flat centre and a measurable roll around it | Supports straight-draw pockets and raised obround tabs. Oblique decks fall back. |
| `axial_sections` | Separate closed components with parallel seats | Prismatic between sections. Draft, bevels and small fillets are approximate. Both parts need room to move within tolerance. |
| `housing` | Flat support around an opening and a second, opposed support | Uses common trims for straight extrusions. A complex web layout shares edge positions and can fail tangent or curvature checks. |

The candidate must retain the number of solids and openings, tessellate every face,
have no detected wall crossings and meet both RMS and p99 limits in both directions.
Check `quality.pass` separately. A housing can preserve the bores and still have
visible breaks. A saved STEP alone does not certify a grade.

In the **Compare product surfacing** workflow, select `qualify` to fail a job on
a rejected or unqualified part. The two comparison modes run paired timings
and report a speedup only when both outputs qualify. The independent audit checks
the knob against the CAD translated into its STL frame. For Adept the STL is the
largest part of a four-solid assembly. Its CAD has an incompletely tessellated
trim, so the audit counts openings directly on the B-rep and reports distances
to the original STL only. The fit never sees reference CAD.

## Real meshes: sealing the outer skin

A car, a product from a mesh library or a generated figure is not one closed skin: panels and glass with gaps
between them, an open underside, a cabin behind the glass; or a body, arms and petals as separate closed shells
that overlap. `loadpath resurface` seals such an input first (`resurface(seal="auto")`, CLI `--seal` /
`--no-seal`; `envelope.seal`), changing it as little as closing it needs:

- Closed parts are solids already. A part (faces joined through welded vertices) is closed when every edge has
  two triangles wound opposite ways. Their union is taken as it is, whatever its genus: a grid node is inside
  when its generalized winding number is over a half, the distance is to the triangles themselves. No ball: arms
  stay clear of the body, a handle stays a handle (a figure's union against an exact boolean of the same shells:
  0.03 mm RMS at a 0.75 mm pitch).
- Open sheets have no inside until a ball rolled round the outside cannot get behind them
  (`envelope.outer_envelope`: exact on the panels the ball touches from one side, the ball's own surface across a
  gap). Its skin is united with the closed parts.
- The probe is not the smallest that gives genus 0 any more. A ball of radius r fills every hollow narrower than
  2 r and webs parts nearer than 2 r; too small a ball gets behind the sheets, which then enclose nothing. Both
  show as source the skin does not carry, so a probe is judged by the shape gate's own measure: the p99 of the
  source's samples to the skin against (20/3) x the tolerance floor (0.1 mm unless the mesh is coarser). Among
  the candidates that keep the source (the union alone, then the ladder of 1.5 to 32 pitches, pitch 1/300 of the
  longest extent) the one with the fewest handles is taken, then the smallest ball. So a tunnel between three
  shells that touch is closed by a ball of a pitch or two, and a handle is not, because filling it loses it.
- The honest stop. When the chosen skin fails the shape gate by itself (read as soon as the symmetry gives the
  noise, before any line, cage or fit), the run stops: `resurface.SealLost`, CLI exit 2, the reason in the
  JSON beside where the STEP would be, with the probes tried, the ball that loses least and how far it leaves
  the skin from the source. `--seal` (`seal=True`) fits that skin regardless, and the result then fails the
  shape gate at the end as before (with nothing kept, the skin is the old rule's, node for node).

`auto` seals when the mesh is not watertight, has more than one shell or an Euler number other than 2; `--seal`
always; `--no-seal` never (the CLI then wraps an open mesh as before). The result's `seal` is `{probe (0: no
ball), kept, genus, parts, closedParts, seconds, pitch, faces, buried, reach, limit, tried, gate, toSource}`;
`gate` is the shape gate on the skin alone, `toSource` the output's distance to the input's own triangles, and
the report's `deviation` is to the sealed skin. A source sample counts against a skin when it lies outside it
(however far) or under it within `reach` (the ball's radius, or the pitch for a union).

Measured 2026-12-13 with `python -I -m loadpath resurface <file> [--size S] --out x.step`, before = 1b7b011,
4 cores shared with another agent's runs (seconds read high). Skin = the seal alone against the source (p99 of
the source's samples, mm); result = the STEP's surface:

| case | | seal (ball, genus, s) | skin p99 | faces | to source RMS / p99 | shape gate | Class A | s | exit |
|---|---|---|---|---|---|---|---|---|---|
| figure GLB, `--size 100` (closed shells that overlap: body, head, arms on hips, legs, 8 petals; 14 parts once welded) | before | 8 mm, 0, 7.7 | 5.86 | - | - | - | - | 33 | 2 (cage not manifold) |
| | after | none, 2, 4.0 | 0.21 | 892 | 0.025 / 0.097 | pass, 3.2 x | no (228 ripple) | 110 | 0 |
| spray bottle `all_purpose_cleaner.stl`, `--size 300` (bottle with a handle, trigger: 2 closed shells) | before | 24 mm, 0, 6.2 | 13.5 | 250 | 1.66 / 10.1 | FAIL, 136 x | no (63) | 121 | 3 |
| | after | none, 1, 4.5 | 0.08 | 499 | 0.077 / 0.27 | pass, 3.2 x | no (146) | 124 | 0 |
| Flipper One exterior, 155 mm (one open part, 71 open edges) | before | 6.2 mm, 0, 8.0 | 5.42 | 52 | 1.28 / 4.12 | pass, 6.2 x | A | 37 | 0 |
| | after | 0.77 mm, 4, 22 | 0.72 | 148 | 0.94 / 3.04 | pass, 2.8 x | no (41) | 74 | 0 |
| kettle `vintage_electric_kettle.stl`, `--size 250` (22 parts, 20 open) | before | none closes (26.7 mm: Euler -2) | - | - | - | - | - | 22 | 2 |
| | after | refused: 26.7 mm leaves p99 9.1 | 9.06 | - | - | - | - | 47 | 2 |
| car body panels (CarConcept `Body*`, 435 mm, 54 parts, 42 open) | before | 5.8 mm, 0, 8.4 | 5.09 | 585 | 0.22 / 0.99 | FAIL, 49 x | no (189) | 193 | 3 |
| | after | refused: 5.8 mm leaves p99 5.1 | 5.09 | - | - | - | - | 26 | 2 |
| | after, `--seal` | 5.8 mm, 0, 10.9 (the same skin, node for node) | 5.09 | 585 | 0.22 / 0.99 | FAIL, 52 x | no (189) | 193 | 3 |

What the table says. Closed shells (the figure, the bottle) now keep their arms, petals and handle and pass the
shape gate: the bottle's result is 0.077 mm RMS from its source for 1.66, the figure had no result before. They
take the quad_cage route (any genus), so more faces, ripple and about two minutes. The Flipper is the trade in
one row: its halves differ by 0.9 mm, so the gate's bound there is 7.1 mm and the old 6.2 mm ball passed it, with
52 Class-A faces in 37 s; sealed to the tolerance floor it keeps four handles, is 0.94 mm from its source
instead of 1.28, and loses Class A and the minute. (Sealing again at the skin's own noise gives the old result
back at twice the seal time: measured, not taken.) The kettle and the car's panels are refused: no ball both
closes their sheets and keeps their shape by the gate. On the car that verdict is mostly the gate's `reach`
rule: of its samples past the bound (15.4% of all), 13.0% are under the skin with their nearest skin point on a
panel (the panels' inner faces), 2.2% are outside the skin (parts thinner than the ball's grid can hold) and
0.2% under a bridge; without the first group the p99 is 2.6 mm for 5.1, still over the 0.67 bound. The same
count failed the fitted result before (49 x) and sent it down the quad_cage route.

Speed: the concept car (145k source triangles, 372 x 244 x 145 grid at 1.45 mm) took 38 s; it takes 8-11 s on
the shared 4 cores (probe found on a grid three times coarser, then confirmed on the fine grid cropped to the
ball's reach; a compiled distance transform, edtjit.py, equal to scipy's). A rung closed on the fine grid is taken
as the probe without rerunning the one below it. Side changes at a one-sided sheet are reverted patch by patch,
only where a patch breaks the skin's topology on its own box: the share of the car's skin within 0.15 mm of its
panels went from 58% to 71% (`/tmp/seal-products/chk.py CarConcept`). `seal` runs its ladder on the coarse grid
first as well and the fine grid only on rungs the scan does not rule out; past a probe that kept the source the
first rung that loses it ends the search.

## Body and parts: `--body` (2026-12-13)

A generated vehicle is ONE fused skin: the owner's Tripo SUV is 1.48M triangles in one body with 2 open and 2
tripled edges (Euler -77), wheels, a spare wheel, a roof rack and mirrors melted on. `envelope.parts` does not
call that closed, so the seal rolled a ball round it: the ball webs the rack to the roof and fills the arches
(forced with `--seal`: 1.75 mm RMS, the shape gate fails at 7.7 mm p99), and the default refuses it.
`loadpath resurface --body` (`resurface(body=True)`, `bodyparts.py`) resurfaces the body alone:

- The solid, with no ball. The mesh's generalized winding number is 0 or 1 at every node beside its surface
  (0 ambiguous of 991k), so the solid is read off it directly (`bodyparts.solid`: the source's p99 0.29 mm off
  it at a 1.67 mm pitch; 10 s for the seal's 47). A mesh that does not bound a solid this way (the concept
  car's open panels: 21% of the nodes ambiguous, p99 1.05 mm for a 0.67 limit) falls back to `envelope.seal`.
- Parts. A ball rolled INSIDE the solid (an opening) does not fit a rail, a mirror or a wheel's hub. What it
  misses is a part when (1) it stands further off the opening than the ball's radius, (2) the same thing is
  removed by a ball twice as large (volume growth under 2 x per octave: an edge's rounding grows 4 x), and (3)
  it leaves the body at a re-entrant root (the field's Laplacian on the rim under -1 / r at the median).
  Radii run from 1.5 pitches by sqrt 2; no size is given by hand. The plain volume removed against radius (the
  granulometry) has no usable plateau on the truck: it creeps 3% a rung from edge rounding, which is why the
  test is per piece and not one radius.
- The body is closed across each root by the ball that found the part, and its remaining handles are filled by
  the smallest outside ball that makes it genus 0, only where filling changes the topology.
- The shape gate, the seal's gate and the deviation are to the body's share of the source; the parts are in the
  JSON's `parts` (kind, bounding box, centre, axis, the ball, share of the volume and of the surface) and
  `body`.

Measured on the truck, `python -I -m loadpath resurface truck.glb --size 500 --body --out x.step`, 4 cores
shared with another agent's runs (seconds read high); the baseline is the same commit with `--seal`:

| | intake | parts | skin to source p99 | faces | result to skin RMS / p99 | shape gate | Class-A fails | s |
|---|---|---|---|---|---|---|---|---|
| `--seal` (one ball-sealed skin of all of it) | 47 s | - | not kept (auto refuses: best ball 3.3 mm, genus 31, 2.9) | 214 | 1.75 / 7.9 | FAIL 7.7 mm, 49 x | wiggle 61, kink 4 | 165 |
| `--body` | 23 s | 8 | 0.53 (4.4 x noise): kept | 220 | 1.11 / 3.72 | FAIL 5.76 mm, 48 x | wiggle 43, kink 357, G1 93 | 137 |

Parts found: four wheels (1.83-1.88% of the volume and 5.7-6.1% of the surface each, kind "revolution", found
by a 5.0 and a 7.1 mm ball), the roof rack (0.51%, 5.6% of the surface, 2.5 mm), two mirrors (3.5 mm) and one
speck: 8.0% of the volume, 30.1% of the surface. The body is genus 0 after a 3.3 mm ball fills three handles
(740 nodes changed). Stages of the 137 s (the two cage routes together): body 23, symmetry 4, lines 16, families 8, cage 20, fit 7,
patches 33, gates 6.

What that says. The separation works and the body's skin keeps its shape by the gate (0.155 mm RMS). The fit
does not yet: the box cage stops at 112 quads 3.3 mm from the form (14.6 mm p99), the quad_cage route gives
512 quads at 5.76 mm p99 with kinks at 357 edges, so the run still exits 3 and takes over two minutes. The
zebra (`tripo/truck/out/truck-body-zebra.png` beside `truck-baseline-zebra.png`) shows a roof, a bonnet and a
screen with broad stripes where the baseline has none, and the lower body still wobbles. The arches are open
concavities with the suspension lugs left in them (rejected as parts: no crease at their roots).

Not there:
- The spare wheel is flat on the tailgate with a root as broad as itself: it stays on the body.
- Closing the arches. Filling each wheel's pocket with a ball the wheel's own diameter (a local closing, taken
  where it touches the part) was tried: the four pockets and the whole underside come out as ONE piece (7.6% of
  the solid), the fill hangs on the suspension lugs below the sill, and the rack's ball leaves blotches on the
  roof. Not shipped.
- "revolution" is read from ring fill about the part's own axis against the share of its nodes under the
  surface: the wheels score 0.90-0.91 and the rack 0.04, but a compact blob passes too (the mirrors, 0.65).
- On a mesh with no parts the option only costs its time (concept car panels: the seal's own skin, 0 parts,
  6 s more; the default path there is unchanged, still refused at the 5.8 mm ball, p99 5.09).

## Edges on a crisp mesh (2026-12-13)

Every found line used to be forced smooth: on the bench's melted meshes a line taken sharp hurt (mouse 0.33
against 0.13 mm). A crisp generated mesh (the Tripo truck: mirror mismatch 0.07 mm at 500 mm) has real edges,
and a smooth spline rings at each. The rule is now per line, `featurelines.edge_kind(radius, angle, tolerance,
span)`, and it is the only hand-off: a found line's `kind` is "crease" or "ridge" in `resurface`'s `lines`.

- `span_miss`: the worst miss of a cubic spline with a knot on the line and knots every `span` across the
  line's own profile (two flats turning `angle` through a fillet of the measured `radius`), by least squares
  from the B-spline basis, smooth or with the knot a crease. A smooth spline misses a sharp 90 degree edge by
  0.080 span; a crease by nothing; from a radius of a quarter span up the two miss alike.
- A line is an edge when the smooth miss at the SHORTEST span the cage search lays (`sparsecage.shortest_span`:
  four mesh edges or 2 x tolerance) is over the tolerance and the creased miss is less. Else it is a blend the
  layout can carry as the mesh shows it. No threshold is set: a melted edge reads a radius of 2.16 x the melt
  (1.7 mm at the bench's 0.8), most of the 2.1 mm span a 0.5 mm mesh allows, and is carried to 0.03 mm.
- Measured: the twelve bench meshes (pitch 0.5, seeds 0 and 1) 0 edges of 205 lines (nearest: the rough
  remote's true sharp top edge at 0.64 of the tolerance); the truck body 92 edges of 141 lines read on its
  skin alone, 102 of 166 in the run. Six bench cases end to end (seed 0), main against this: identical in
  to-truth, quads, knots, faces and Class-A counts (mouse 0.136 / 0.467, bottle 0.140 / 0.278, remote 0.166 /
  0.402 mm, typical / rough).
- Noted, not changed: the search as coded can leave a span of half `shortest_span` (a span of exactly that
  length is split in two), against the module's "never under four mesh edges". With the half span the truck
  would read about 60 edges.

What the box lattice carries (`sparsecage`, when a line is a crease the faces' maps are laid at the start):
- a closed line round the loop axis as a creased loop, a line along a cube edge as a crease on that edge
  (both as before; the cube edge is now a crease only where the line lies on it);
- a piece of a line inside a face that holds one parameter of the face's map (`_line_runs`: the longest
  stretch within one shortest span of an iso-line, at least half the line's run on that face): the search's
  next loop in that span is laid on it (`snap`), its vertices on the line, and the cage edges inside the piece
  are creases that END at the last lattice vertex inside it (a dart; `subd` and `subdlines` already hold
  darts), mirrored with the group. Loops asked for across a crease are laid at its end where one is in reach.
- Measured on a form made for it (tests/test_sparsecage.py: a 100 mm box rounded by 8 mm, each long top edge
  cut by a flat, four sharp 45 degree edges that end on the rounded corners; analytic lines): 144 quads, 0.100
  mm RMS / 0.345 p99 to the mesh with the edges carried against 0.136 / 0.434 smooth; at a 0.6 mm pitch and
  400 quads 0.051 / 0.194 (288 quads) against 0.108 / 0.433 (272 quads).
- Not carried: a line diagonal on a face's map; a closed line inside ONE face (an arch's lip: a box lattice
  has no loop there; it wants a disc face cut out per arch with the lip as its creased boundary and star
  points on it, not built); the part of a piece beyond the last lattice vertex inside it (the search does not
  force a cross loop at each end of each crease: with 92 pieces that is the whole budget of quads); concave
  edges (featurelines reads convex crests only: the truck's sills and arch roots are not among its lines).

The truck body (`--size 500 --body`), honestly: the box route does not get to use any of it. Its cube's
corner sits in the rear wheel arch and the edge paths cannot cut the skin into six discs ("two star points
are not joined on the mesh"), so no face map is laid and only cube-edge creases (14 to 20 cage edges) are
made, which do not help (box alone, to the body skin, RMS / p99: lines smooth 3.61 / 13.6 mm, edges creased
3.66 / 13.4, both 160 quads at the out-of-reach stop; with that stop off the search ends by itself, its loops
folding or not helping, at 144 quads 3.56 / 14.1 smooth and 128 quads 4.19 / 15.4 creased). One root cause was fixed on the way: the eight corners are support points found one by one, on a form
with pockets their mirror images disagree, and the group average stood 15 mm off the skin (cube edges 4-17 mm
off). Where the average is further off than the shape gate lets a result be ((20/3) tau) the corners are set
back on the form before the edges are cut (`cornersSeated`): the box cage went from 64 quads 4.3 mm form error
to 160 quads 2.4 mm. The bench never trips it (3.8 tau at most; tried at a looser bound it moved the rough
mouse 0.467 -> 0.343 and the rough bottle 0.278 -> 0.323, so it stays at the gate's).

End to end, same machine, 4 shared cores (seconds read high), main f5a52ad against this branch:

| truck `--size 500 --body` | lines (edges) | box cage | result | to body RMS / p99 | shape gate | Class-A fails | STEP faces | s |
|---|---|---|---|---|---|---|---|---|
| main | 166 (0) | 112 quads, 14.4 mm p99 | quad_cage 1910 | 0.60 / 2.02 | FAIL 2.54 mm, 21.3 x | wiggle 158 | 749 | 167: body 23, symmetry 4, lines 15, families 8, cage 29, fit 17, patches 38, gates 20 |
| this | 166 (102) | 160 quads, 16.7 mm p99 | quad_cage 1910 | 0.57 / 2.06 | FAIL 2.57 mm, 21.6 x | wiggle 156 | 749 | 175: body 25, symmetry 5, lines 16, families 8, cage 26, fit 24, patches 38, gates 19 |

No change that is not noise: the kept result is the quad_cage route's, which does not read the lines' kind
yet (the Class-A thread's `_quad_route`). Zebra: `tripo/truck/out/truck-crisp-zebra.png` (roof and bonnet
broad, sides and lower body wobble as before). Where that result misses the body skin (40k samples, 12% over
0.80 mm): 34% of the over-limit samples lie within 6.7 mm of a crease line (17% of the skin), 59% within 13.5
mm (35% of the skin); the skin further than 13.5 mm from ANY found line still reads 2.4 mm p99. So creases on
the found lines are worth about a third to a half of the miss and do not by themselves reach 0.80 mm: the
rest is the arches, the underside and edges the line read does not find (concave ones). The Flipper One
exterior has no found line and is identical on both (37 faces, 1.60 / 6.38 mm, gate pass 3.6 x, G1 15, kink
56, wiggle 16, 191-211 s; main has moved since the 74 s / 148 faces row above).

## Generated GLBs and the shape gate (2026-12-12)

Vizcom ran `resurface` on the bench forms (seed 0, typical and rough), on a 1:25 car form (177 mm: a rounded
box with a raked greenhouse and two cut wheel arches, typical lumps), and on one image-to-3D character GLB
(19.8k faces, `--size 100`). Two results came back as valid solids that were no longer the input's shape: the car
as a 52-face pebble (greenhouse and arches gone, 1.96 mm from its form against the input's 0.39) and the
character as a spindle. The report said nothing about either. Four changes followed:

- Intake welds by position (`exterior._weld`). glTF and OBJ split a vertex at every texture seam and normal
  crease, and trimesh's `merge_vertices` kept those splits, so the character read as 1,281 bodies (Euler 1230)
  instead of 10 (Euler 10). Positions are one when equal in float32, the precision glTF and STL store.
- Every accepted symmetry is held to one lump level (`symmetry.py`). The character is mirror-exact (mismatch
  0.056 mm), and an axis 22 times worse (1.24 mm) was accepted beside it because only mirrors through the axis
  were ever compared with it. The exactly-symmetric fit then made a solid of revolution.
- A shape gate (`resurface.shape_gate`, `shapeGate` in the result) measures 30k samples of the source, before
  any seal, against the result's limit surface. It fails when their p99 is past (20/3) tau, tau^2 = sigma^2 +
  tolerance^2: by Gauss's inequality an error with one mode at zero lies past k tau on at most 4/(9 k^2) of the
  surface, 1% at k = 20/3, whatever its tail. Good fits measure 2.3-3.8 tau, the boxed car 14 tau. Source
  samples buried deeper under a sealed skin than the probe radius (a cabin) are left out and reported as
  `buried`. A failed gate makes `quality.pass` false, with a `shape` failure first.
- The quad_cage route is tried when the box cage did not converge, its form error is over tolerance, and the
  gate fails (`cage.fallback`, `cage.routes`). The result that passes the gate is kept, or else the one closer to
  the source.

Measured with `resurface` from the CLI, the bench meshes byte-identical to `generate(name, level, seed=0)`, on 4
cores shared with other runs. Before is a517d84, after is the four changes together:

| case | to intended form, mm (input) before -> after | faces | seconds | Class-A ripple faces | shape gate |
|---|---|---|---|---|---|
| car, typical | 1.955 -> 0.237 (0.391) | 52 -> 285 | 22 -> 44 | 4 -> 68 | fail -> pass |
| car, clean form | 0.032 -> 0.032 | 394 | 66 | 116 | pass |
| character GLB | 2.55 -> 0.60 to its sealed skin | 30 -> 391 | 29 -> 51 | 5 -> 88 | fail -> fail |
| mouse, bottle, remote (typical and rough) | unchanged: 0.134, 0.192, 0.169; 0.318, 0.469, 0.315 | unchanged | unchanged | unchanged | pass |

The character still fails, correctly: the seal (see below) swallows the petals and webs the arms to the
body, and its outline overlaps the source's by 0.79 at worst (it was 0.53 as a spindle).

## Panels: `--panels` (2026-12-13)

A modeller's car comes as panels: open sheets with a shut-line gap between them, plus glass, wheels and
mirrors. Sealing that into one skin loses the layout Class A is judged on. `loadpath resurface car.glb --panels`
(`loadpath/panels.py`; its docstring has the rules) keeps it:

- Pieces are a node's parts joined through shared edges, so two sheets touching at a point are two pieces. They are classified by measurement, as listed below. Parts go to `car.parts.glb` and the JSON's `parts`, never into the body.
  - Closed: a wheel or a mirror.
  - Transparent material: glass.
  - Open, seen from outside over most of its area (rays cast over the upper hemisphere, every piece occluding), one sheet, and laid flat by its chart: a panel.
  - Seen but not one sheet (an edge on three faces, sheets meeting at a point, faces turned against each other): `nonmanifold`.
  - A sheet LSCM cannot chart, or whose chart turns triangles over and charting it again around them does not lay them flat: `unchartable`. A fold in the tessellation (a vertex pushed past its neighbour) turns a few triangles over, and their pull bends the whole LSCM chart: on the eval car's hood, two such vertices take its scale from 1.00 to 0.04-2.2 of the surface's. The sheet is charted again without the folded triangles and the ring sharing a vertex with them. Those vertices are placed at the mean of their neighbours, and any fold left is relaxed the same way, a ring further out at a time (the panel's row reports `relaxed`). The fits leave the placed vertices out, because a placed vertex's chart point is not where its 3D point lies. Where that leaves a fold, the sheet gets a chart that cannot fold (`_embed`, `chart: "embedded"`): holes filled with a fan each, the longest loop on a circle, every other vertex at the mean of its neighbours (Tutte's embedding of a disk on a convex boundary cannot fold), then libigl's SLIM lowers the distortion without letting a triangle turn over. On the eval car's panels it ends at a symmetric Dirichlet energy of 4.00-4.03 (4 is an isometry; LSCM 4.00-4.05), in under 1.3 s each. The folded triangles' vertices are left out of the fits there too. Triangles with no area in 3D (slivers) are not counted as folds.
  - A panel no surface fits: `unfitted`.
  - Seen in part: recessed.
  - Never seen: hidden.
  - A sheet that passes as a panel is then measured against the rest, because a seen sheet is not always skin. The wheel rules (`turned`, `wheel`) also read the seen parts that are not one sheet or have no chart: a real car's rim was `nonmanifold`.
    - `turned`: turned by 1/n of a turn (n ≥ 3) about one of its principal axes, it lies on itself within the shape gate. This catches a rim (its spokes), a disc or a nut. Only an axis about which its second moment is round is tried. The orders tried are the divisors of its strongest angular harmonic.
    - `wheel`: it goes round a turned piece's axis (its centroid within the turned piece's radius of the axis, its vertices at every one of 64 turns of angle about it), as a tyre round its rim does whatever its tread or lettering. Or most of it lies inside the cylinder a turned piece, or such a tyre, sweeps about that axis, for example a caliper behind the spokes. A closed tyre counts as a turned piece.
    - `attached`: most of it lies over a larger seen sheet. That is, the nearest point on that sheet is inside it rather than on its edge, the way there is nearer the sheet's normal than its tangent plane, and it lies no further off than the car's shut-line gap (`gap_width`: the median of the gap widths at the panels' matched edges, below; 4.0 mm on the eval car). The median moves only while pairings that are not gaps are under half of them; the top of the widths' narrow class read 324 mm on a real car. This catches a badge, a trim bit or a cover plate, but not a body panel or a windscreen standing over another. A neighbour across a gap or a seam lies beside a panel, not over it.

  All these kinds carry a `why` in the JSON. No one piece stops the run. Size and holes do not decide: a fuel door is a panel, and holes are trimmed.
- The body must come out as panels (`skin`). Over the seen sheets (open, not glass, seen over half their area, not a wheel's part: `turned` or `wheel`), panels must hold most of the seen area (area × exposure), and the largest must be a panel. Otherwise the run stops and names the five largest seen sheets that are not panels, with why. A rule that takes the body for parts fails the run instead of delivering lamp lenses. It is checked again after the fits', trims' and meshes' demotions: a real car whose faces held 6% of its skin passed with it checked at classify only.
- Shut lines are found between facing panel edges: the way across square to both edges and in both tangent planes, the edges running alongside each other (within 45°), and the match mutual (the edge across has this panel across it too). An edge's normal is the plane through the panel's vertices within two mean edges, and its direction the chord between the points one edge either side. On the panel car with 0.5 mm noise, single triangles' normals failed 43 of the hood's 324 gap vertices, and hood | front bumper matched 68 of 102 vertices in 19 runs; now each line is one run. Each gap's width is measured and nothing is bridged further than that. Widths a decade wider than the rest (a window opening without its glass) are cut off at the widest jump in sorted log width above the median, when it exceeds the narrow class's spread.
- Seams: edges that lie within the tolerance of each other have no gap. They are pieces of one sheet that an export cut apart, each tessellated on its own, or a crease. A seam is stitched rather than bridged: each side's edges are split at the other side's vertices. The fit then decides whether one surface carries both pieces; a crease does not, and its pieces keep their own surfaces. Seams are reported as lines with `seam: true` and counted apart from gaps.
- One theme surface across the gaps:
  - Panels joined by shut lines are merged with a strip across each gap, charted as one with LSCM, and fitted with one cubic B-spline.
  - Groups are judged before anything is solved. Each line is judged where it is (`_carries`): at each centreline point, a quadric through both panels' vertices within half the gap plus two mean edges, and the median RMS along the line. A line one smooth surface carries within the tolerance joins its panels; a crease, a step or a lens set into trim does not. The panels' own fits read the noisy car's lines as 10-30° creases (G0 near the tolerance over a 4 mm gap); the quadric reads them at the noise (0.43-0.49 mm at σ 0.5). Each surface's `judged` gives its lines' values.
  - The knot span is the finest of the group's panels' own spans, refined at most one step (÷1.5). A panel leaves its set while the set's surface would need more than 1.5² times the poles its panels need alone (area over span², summed), finest first. A trim bit much finer than the body leaves; a body panel a little finer than the rest stays. Those that left are grouped among themselves the same way.
  - With a deadline, the theme surfaces get 1/(1 + 1.6) of the time left (the later stages took 1.6× the fit's time on the panel car), each group its share by area. Each fit is priced before it is solved from the run's own timed solves (the largest so far, scaled by the pole ratio squared). A group that does not fit its share loses its finest panels until it does. Inside a fit, a finer span or fairness step that would end past its share is not started.
  - Each group is fitted once. If its chart turns a panel's triangles over, those panels leave. If the fit misses, the panels it misses by more than the tolerance leave and the rest are fitted again, within the first share.
  - A panel left alone keeps its own fit, and with neighbours is fitted again with a band of theirs (two of its spans) when its share affords it. Its `alone` says why: `finer`, `span`, `crease`, `chart`, `missed`, `time`, or `none` (no shut line).
  - The fairness is the largest that keeps the RMS within the target (discrepancy principle): the tolerance when given, and the noise itself when the tolerance was set from it (twice the noise), so the surface runs through the middle of the scatter. On the panel car with 0.5 mm noise, aiming at twice the noise left the surfaces 0.74-0.82 mm RMS off the true theme; at the noise, 0.11-0.19 (`fitRms` in the report).
  - Poles no vertex reaches (69% of a wrapped 4 m piece's, its chart a ring in its box) are set to the control net's membrane over the rest once the fit is done. The thin plate carried the slope on, and they ran 384-491 mm outside the vertices' box (100-169 after). Put into the energy instead, the membrane cost the body's fit its fairness (-0.38 to -1.3) and its doors their gates.
  - Panels on one surface are trimmed from it, so across their shut lines the highlight is the same surface, not a matched one.
- Output: one STEP with a named open shell per panel, the JSON report beside it, and a zebra sheet of the twelve worst lines with an overview.
- Trimming: each loop is drawn every gap width along its shut line (the median gap; the tolerance where there is none) and projected onto the surface, from each centreline point's own place in the chart (the edge's place carried half a gap on by the chart's local linear map, `_chart_map`, no further than the chart stretches there) and from the edge's own place, the nearer kept. From a wrong place on a wrapped piece the projection settles on the far side: a wrapped skin with its loop's starts across the car read 1794.6 mm off; from both starts it trims clean. Where the projected loop crosses itself (two parts nearer than the gap pulled across each other), it is drawn at those chart places instead, which do not cross on a chart that neither turns nor overlaps a triangle. A mesh's own boundary can step 200 mm. On a wrapped piece meshed that coarsely, a trim curve through the boundary's vertices alone cut across the surface 116 mm off its loop, and OpenCascade's 3D curve over spans that long left its own surface by 32 mm. Each face is checked before meshing (`trim_problem`): pcurves in the domain, 3D curves within the loop's step (+ tolerance) of the surface at the loop's parameters, and the surface reaching its loops (off them by no more than half the gap plus the shape gate's limit, on all but the gate's 1%). A face that fails is tried once more on a surface of the panel's own, fitted to its vertices and its loops' points with the loops weighted to count as much as the vertices (`held` in the panel's row). Before any face is built, a loop whose points' closest points run to the surface's domain edge (the surface does not reach it; clamping would hide it), or that crosses itself in the surface's parameters, sends the panel to that refit, whose domain takes the loop in. Projection halves any Gauss-Newton step that would leave a point farther from the surface. OpenCascade failing to build or fix a face is caught and is a `why` like the rest. ShapeFix runs only on a face that is not valid as built. The refit holds each loop point within the reach check's allowance (half the gap plus the gate's limit), not just the vertices' RMS: `_fit`'s `cap`, main's `surfacing.fit_panel` `max_deviation` on scattered rows (fairing backs off, then the span refines). A sheet whose rim row steps 0.5 mm is faired 0.45 mm off at RMS 0.07; capped at 0.1 it holds. The refit puts each loop point at its own place too: at the edge vertex's, the vertex and the centreline asked for two places at one parameter, and where the half gap was over the knot span the centreline lay past the domain (a 6 mm half gap on a 3 mm span: the trim ran 23 mm off; now it holds at 3 mm, RMS 0.06).
- The face's own surface is checked too (`_extra_surface`), since the shape gate only measures the source to the result. The face's area (BRepGProp to 1e-3 relative; its default is up to 20% off) must be the panel's plus the gap's band (each loop's length × half the gap) within the loops' length × the gate's limit. Its points, gridded over its loops' parameter box and over the whole domain, must lie on the panel's source within half the gap plus the gate's limit, on all but the gate's 1%. Failing it is a `why` like the trim checks; the `why` gives the face's area against the panel's, its wires against its loops and its share of the domain. On the eval car every face is within 0.54 of its area allowance; the trim stage takes 3.3 s against 1.5 before. Only then is the panel `unmeshable`, its `why` naming where the edge ran off and which part (the 3D curve off its surface, or the pcurve off the loop's parameters).
- Grades per shut line: width, G0, G1, stripe offset (degrees and stripes) and stripe kink (`classa.stripe_kink`). A line is continuous when the offset is under 2 × 0.1° and the kink under 1°. A line whose surfaces turn more than a design crease (`classa.CREASE_DEG`, 10°; median G1) is a join (`join: true`): trim against a lamp lens, a bumper's lip. It is reported, with its turn, and not graded for continuity; the eval's pass needs every line continuous or a join.
- Grades per panel: a valid face, Class A wiggle, and the shape gate on the panel's own area. The source panel's samples are measured to its surface, or to the triangulated face where the foot falls off the trim (`offFace`).
- Exit codes:
  - 0: pass;
  - 1: a face is not valid;
  - 2: no open panel seen from outside (a fused body: refused), the body came out as parts at classify or after its faces were given up (`skin`), or the `--deadline` passed;
  - 3: the shape gate failed, or panels dropped after classify (`unmeshable`, `unfitted`) left the body as parts.

  Continuity and Class A are reported, not exit codes.

Measured on the synthetic car with `python -m loadpath.benchmarks.panelcar` (`loadpath/benchmarks/panelcar.py`), on 4 cores. The car:
- generated in code: a 4.4 m superquadric theme with a cabin ramp and tumblehome, marched at 20 mm;
- 13 panels at 4 mm shut lines, measured along the surface;
- 4 glass, 4 tyres, 2 mirrors;
- the pieces a real car's export read as panels: per wheel a 5-spoke rim (one open sheet: a face and a lip) and a caliper plate behind its spokes; a badge on the trunk lid, 2 mm off it; and 30 trim bits of 5-20 mm lying 1.5 mm off the skin, across the trunk lid and along the doors. Each is an open sheet seen from outside;
- a roof that is one node of two pieces meeting at a seam with no gap and sharing no edge: the rear piece is subdivided, so its seam vertices sit part way along the front piece's edges;
- a hood vent: one node that is three sheets joined at edges only. One is a slotted plate with louvres standing on its interior edges, the shape that crashed a real car (below). The others are a fin touching the plate at a corner and a cover plate;
- a rear wing: a 160 mm chord blade, cambered 10 mm, standing 100 mm over the trunk lid. It is skin, not a part fixed on the lid;
- two folds in the hood's tessellation: at each, a vertex is pushed past its farthest neighbour and put back on the theme. LSCM turns 5 triangles over, as the two largest body panels of a real car's export (below) were turned over;
- the front left tyre modelled as a real car's export had it: one open sheet (outboard wall and tread, no inboard wall), with 8 mm transverse grooves at a random sequence of three pitches and 2 mm lettering in six words round the wall, so no turn lays it on itself.

The same eval runs in CI as surfacing.yml's `panelcar` case.

| | |
|---|---|
| classified | 16 panels: the 13 theme panels, the roof node's two pieces (clipped at x = -200, one side subdivided, so they share an edge with no gap), the wing and the vent's fin. 4 glass, 5 closed parts. No body panel lost (`lost` empty); the fin is the one `extra` (below). Panels hold 99.7% of the seen sheets' seen area (`skin`, the wheels' parts left out). The hood's 5 turned triangles are relaxed flat (11 vertices placed). The vent: the plate with its louvres is `nonmanifold` (28 edges on three faces); the cover is `attached` (3.0 mm over the hood). The fin stands 3-15 mm over the hood, past the gap (4.0 mm), so it is a panel. The rims are `turned` (a fifth of a turn, p99 0.00 mm); the open tyre is `wheel` (round its rim's axis); the calipers are `wheel` (inside the tyres' cylinders, the open one's too); the badge and all 30 bits are `attached` |
| shut lines | 17: 16 gaps, widths 3.99-4.05 mm (generated 4.0), and 1 seam (the roof's, width 0) |
| theme | 4 surfaces. The 12 panels below the roof: one 140 × 87 B-spline, RMS 0.098 mm. The roof's two pieces across their seam (its gaps run only to glass): 48 × 36, RMS 0.098 mm. The wing 13 × 7 and the fin 9 × 7, each alone on its own fit (no shut line). Every line joins its panels (judged 0.005-0.061 mm, under the 0.1 mm tolerance); no panel is finer than its set allows. Tolerance 0.1 mm. |
| faces | 16 valid open shells |
| shape gate | pass on every panel, p99 0-0.63 mm against 0.67; whole car 0.43 mm (4.3 tau against 6.7). A panel's p99 is read from a few hundred samples seeded by its place in the list, so a piece added in front moves it: quarter_right reads 0.47, 0.60 and 0.66 over three seeds (0.58 before the wing), and the whole car 0.42-0.44 |
| continuity | 17 of 17 lines, the seam included: G0, G1, stripe offset and kink all 0 (same surface) |
| to the theme | RMS 0.080, p99 0.37, max 0.90 mm (the theme panels' delivered surface sampled, to the implicit theme; unchanged by the vent, the wheels, the bits and the hood's folds) |
| Class A | 12 of 16. The quarters (4 curvature extrema along one iso-curve) and bumpers (3) fail wiggle; the wing and the fin pass. |
| time | 38 s: classify 4, alone fits 4, fit 11, trim 4, mesh 5, gates 4, write 3. With the placed vertices fitted, the hood's alone span falls from 243 to 32 mm and the shared surface's to 14 mm (387 × 237 poles): fit 317 s, 6 panels off Class A |

Readings checked:
- The wiggle is the theme's own. The true theme, sampled along the same iso-curve directions, has the same counts (quarters 4, bumpers 3). The rule reads a doubly curved panel in chart directions that do not follow its form; it is not ripple from the fit.
- On the zebra sheet the stripes cross every line unbroken. The ragged outlines and wavy stripe edges come from the 0.1 mm tessellation: they look the same when those triangles are drawn with the theme's exact normals. So does the bright patch at the left A-pillar base, which is the theme's form.

What it changes for the other cases (CI on `vizcom/panel-mode`, 2026-12-13): nothing.
- Only `--panels` imports `panels.py`. The default resurface path and the printed-part pipeline are untouched.
- tests.yml and surfacing.yml are green in every group and case, `panelcar` included. The product-surfaces comparison passes.
- The evals summary passes. Every case matches the run on the loader-weld branch, which contains the same main (5f16ed5), except for two cases that move between any two runs. Both runs differ from main's last eval run (395269a) only through main's own five commits since: printed-hook 29.4 → 31.5 g, mbb-beam 11.2 → 11.5 g, robot-upper-arm SF 7.58 → 9.53.
- robot-turret's crease length is run-to-run noise around its 60 mm limit: 87.7 (main), 104 (loader-weld), 41.3 here. It passes here by that noise, not by this change. robot-wrist-yoke's crease moves the same way: 0.8, 5.8, 0.8.

A real car (2026-12-13; a Porsche GLB that stays on the owner's machine, numbers relayed):
- The run exited 2 with `igl::lscm failed` after 74 s.
- The cause was one node classified as a panel: 4479 vertices, 126 × 178 × 173 mm, a vent on a 4.5 m car. It had 4 edge-connected components, 4 non-manifold edges and 57 boundary loops. The split joined faces through shared vertices, so it reached LSCM as one piece, and LSCM's two pins left three components free.
- The fix:
  - split through edges;
  - make the sheet and chart tests part of what a panel is;
  - pass any piece that fails them through with its reason.

  The hood vent reproduces the failure: on the old split the same LSCM error is raised (`tests/test_panels.py`).
- Classify took 66 of the 74 s. The depth of each part (its distance to the panels) was one nearest-point query per part, each building its search tree over the whole body. With 412 parts on a 385k-face car (the 10 mm eval car plus 400 clips) those queries took 81 s; as one query, classify takes 4.1 s.
- Re-run on the Porsche with the change above. It then sat in meshing for 2 h 20 min: 402 trimmed faces were meshed as one compound, and two of OpenCascade's mesher threads subdivided one edge curve without end (GCPnts_TangentialDeflection), out of reach of Python. Now:
  - Each trimmed face's edges are checked before meshing (`trim_problem`). Each pcurve must stay in its surface's domain. Each 3D curve must stay within the loop's longest step (+ tolerance) of the loop it was built from.
  - Each face is meshed on its own in child processes. A watcher gives up a face after `FACE_SECONDS` (60 s; the eval car's faces take well under one), kills the child and starts it again on the rest.
  - A face that fails either test makes its panel a part (`unmeshable`, with `why`), and its shut lines are dropped.
  - `--deadline SECONDS` stops the whole run (exit 2), checked between steps and while meshing.

  On the eval car meshing takes 5.5 s against 2.9 s as one compound, with the same 232,339 triangles.
- On that run 402 pieces read as panels and came out as 402 surfaces. Among them were the rims (28_T_EXT_RIM_GREY_0), the brake calipers, the badge and about 100 small black trim bits. A seen, charted sheet is not always skin. What tells them apart is now measured against the rest (`turned`, `wheel` and `attached`, above). The eval car carries one of each.
  - Classify on the 10 mm car with 430 bits (466 pieces, 482k faces) takes 8.3 s. The new pass takes 4.5 s of that, half of it the noise that sets the tolerance.
- The body node 3_T_EXT_BODY_0 came split into pieces that share edges with no gap. Those are now seams, joined onto one surface where one fits (the roof above).
- Re-run with those (d9ecd78): valid in 8.9 s, but the body came out as parts, and the STEP held 14 faces (lamp lenses, labels).
  - `attached`, bounded only by the piece's own width, took body pieces lying 58-350 mm over other body pieces (two of 0.79 m², a metre wide) and the windscreen, 253 mm over the body. It is now bounded by the widest shut-line gap.
  - `unchartable` dropped the two largest body pieces, 3.41 and 3.55 m², for 4 of 4036 and 7 of 4692 triangles turned over. Those are now charted again around the fold and relaxed (above).
  - Nothing failed the run. The `skin` check now does.
- Re-run with those (a51d984): refused, exit 2, panels holding 27% of the seen sheets' area. Measured on the owner's machine:
  - 125_T_EXT_BODY_0 (3.55 m², 4692 faces) was still `unchartable`. It is one disk with two holes that wraps round the car: 29% of its area faces against its mean normal. Its 7 folded triangles are not slivers (466-2325 mm², smallest angles 11.7-37.4°) and come in mirrored pairs, 3 on its edge. Relaxing does not lay them flat; a chart that cannot fold now does (above). The eval sheet for it is a grid whose edge folds back over it at four vertices, with a hole.
  - The attach bound read 323.6 mm: the top of the gap widths' narrow class ran on through pairings that are not shut lines (a tyre lay "attached" 50.8 mm on its rim). It is now the median over matched, parallel edges.
  - Tyres (A_Tyre_*) and a non-manifold rim (0_T1_RIM_0) counted in the skin's share. The wheel rules now read every seen sheet, a tyre round a rim's axis is a wheel's part, and the wheels' parts are out of the share.

- Re-run with those (0fb90ef): the body came out as 178 panels and the skin check passed, but the run hit its 1500 s deadline in the theme surfaces. The shut lines joined 51 panels into one set spanning 1929 × 4431 × 1037 mm. The set took the finest panel's span, 9.9 mm, from a 0.011 m² black trim bit (alone spans ran 9.9-262.8 mm): about 87k poles a solve. When that failed, the merge solved again per line. Three changes followed (above): lines judged from the alone fits before solving, a set split by what its span costs, and each fit priced against the deadline before it is solved.
  - A solve's time grows with poles to about the 1.7 power (6,400 to 78,400 poles: 0.32 to 23.5 s single-threaded). 87k poles is about 30 s a solve and 10 solves a fit.
  - The test `_cowl` car (hood and fenders, with a cowl trim cut off the hood, rippled to a 12.6 mm span) took 17.25 s and 23k poles in the theme stage before; it now takes 0.5 s, with the hood and fenders on one 880-pole surface at 78 mm.
- Re-run with those (1cecbe0): done in 95.8 s (mesh 62.7 s), 91 faces, but not valid. The shape gate failed (p99 44.9 mm, 55.6 τ against 6.67; 20.7% lost), because the main body was `unmeshable`: a trim edge ran 13,109.7 mm off its loop (longest step 200.1 mm), and others on wrapped pieces 318-1644 mm. 24 shut lines, none continuous; 91 surfaces for 91 panels; every surface's RMS at 0.807 against a 0.8085 tolerance, and the zebras marbled. Changes (above):
  - Trim loops drawn at the gap width and projected, not through the boundary's own vertices. A wrapped piece meshed with 94-116 mm boundary steps reproduces the mechanism at 116 mm off and an invalid face (`tests/test_panels.py`); the 13 m case is not reproduced here.
  - The trim check is tight to the loop and names the part that left. A face that fails is held to its loops on a surface of its own before its panel is given up, and poles no vertex reaches are held to a membrane.
  - Lines are judged where they are, not from the alone fits. Fits aim at the noise when the tolerance is the noise's. Lines that turn past a crease (a lens in trim) are joins, not failures.
- Re-run with those (7c04b5d): the run ended in the trim stage. ShapeFix_Face raised `Standard_Failure: Geom_TrimmedCurve::parameters out of range` on 19_T_EXT_OTHER_CARBON_0.9 (0.428 m², 1000 faces, one loop; the carbon piece under the body), uncaught. Not reproduced here: loops run to the domain's edge, repeated, self-crossing or jumping all built a face. Now every loop is checked before a face is built, and any OpenCascade failure is caught; either way the panel is held to its loops or becomes a part with its `why` (`tests/test_panels.py`).
- Re-run with that (58acfd0, with the fused-skin cut merged): done in 238.9 s, 150 faces, valid, but the STEP's faces held 97.0 m² for 12.12 m² of panels. 69 faces were over twice their panel's area and 54 spanned over 5 m, mostly small trim and black pieces (7_T_EXT_BLACK_0.15: 0.056 → 11.96 m², 18.7 m across). The two largest body panels were dropped: 125_T_EXT_BODY_0 for a self-crossing loop, 3_T_EXT_BODY_0.3 held 6.8 mm off its loop (5 of 3061 points at the domain's edge). Not reproduced here: every eval face is its panel's area to 0.1%, and ShapeFix changes none. Changes (above): a face's own surface is checked against its panel, so `valid` holds both ways; ShapeFix only on a face not valid as built (it can add a surface's natural bounds, which is a whole domain); a merged chart that lays parts on each other is not carried, and a panel's own falls back to a chart that cannot fold; loop points at their own chart places, and at those when the projection crosses itself. The `why` on a failing face says which it is: its wires against its loops and the share of its surface's domain it covers.
- Re-run with those (2d18118): the faces are their panels' (0.85 m² of faces for 0.75 m² of panels, none over 2×, the worst 20_T_EXT_GLASS_0.4 at 1.82×), but only 48 faces were kept, 0.75 of about 12 m² of skin, and the run reported valid with the gate passing (lostShare 0.2%): 126 panels were `unmeshable`, their surfaces 10-6186 mm off their loops at the loops' parameters (3_T_EXT_BODY_0.3: 1150 mm, from 6.8 at 58acfd0). Changes (above):
  - The loop's projection starts from the edge's own place too, the nearer kept. The own place, from the chart's local map, can sit across a wrap; a projection from there settles on the far side (reproduced at 1794.6 mm on a wrapped skin, `tests/test_panels.py`). The map's step is bounded by the stretch the chart shows round the vertex.
  - The refit caps each loop point (above): its RMS was over the vertices alone, so nothing held the loop.
  - The skin is checked again after the demotions, and the whole car's gate is over the skin as classified, so a dropped panel is lost area, not left out.
  - A failing reach check's `why` also says how far the panel's own edge lies off the surface at the edge's parameters: a surface that misses its rim, or a loop off the panel.
  - Main's panel fitting (`surfacing.fit_panel`, `fit_scattered_panel`, `trim_panel`; tools/porsche_panels.py) fits a height over a panel's principal plane, on a grid or a rectangle inside a panel. Panel mode fits over each sheet's chart (wrapped pieces, theme sets across gaps) and trims at shut lines, so it keeps its fit and takes `max_deviation` as its cap.
- Re-run with those (faee330): the run refused honestly (panels held 3% of the seen sheets' seen area), and surfaces missed their panels' own edges at the edges' parameters: 3_T_EXT_BODY_0.6 and 0.7 by 455.5 mm (max 759.7), 0.3 by 1149.8, 20_T_EXT_GLASS_0.0 by 27.3. Reproduced on the public Carrera (208-2762 mm at the 99th percentile, with the loop vertices within 0.03-4 mm) and on an oval like 0.6 (148 mm, its vertices within 0.33; `tests/test_panels.py`): where the vertices' RMS was out of reach, the span went finer than their spacing and the fairness to its floor, and nothing lay between them. Changes:
  - The mesh between the vertices is part of each fit: inside, every half span where no vertex is within half a span; along the boundary, every quarter span. Each point is lifted off its facet by its corners' normals (Phong tessellation, normals weighted by angle) and carries its own error estimate.
  - The boundary vertices and those boundary points are capped at the gate's per-point limit (the point's own error added), judged on the gate's share. A fit still over its caps at its finest span keeps a `why`: how many, how far, at which span. It is on the panel's trim `why` and on the delivered surface's row (`fitWhy`).
  - Where the RMS is out of reach at the finest span, the fairness aims at that RMS plus the share of the noise such a fit takes up, not the floor.
  - On the Carrera: 7 panels kept (5 at faee330; one was its ground plane, below), each passing its own gate (the car's did not: most of it was parts); every first fit's edge within 0.09-7.7 mm at the 99th percentile but a 28-triangle underbody whose boundary edges cross 66° folds (31 mm), which says so. On the oval, alone and with a ring round it on one surface: within 1.0 mm at the 99th percentile, half the gap 2.
  - The cap is the gate's per-point limit (6.67 × the tolerance), not half the gap: the gate judges each point at that, and an edge point has no gap to spend. An edge miss is against the mesh's own edge, its chords, so on a coarse boundary it includes the chord's sag (16 mm on a 300 mm edge at a 700 mm radius).
- Re-run with those (408f449): skin kept 3% → 42%, still refused honestly; edge misses 455-1150 → 7-105 mm, each at a coarse finest span (43-104 mm) where an edge bends over 10-30 mm. On the public 911 (another car), a ground plane was its largest seen sheet, a panel, with a skin share of 0.90. Changes:
  - Where a fit at its finest uniform span still misses its caps, it halves the knot intervals holding the misses, on the axis the panel bends along there (its vertex normals' turn per chart mm), while the halves are no finer than half the panel's own vertex spacing along that axis there. Across the edge is not the axis: on a 25 mm lip turned under along an 800 mm edge (`tests/test_panels.py`), the misses lay where its ends cross the lip. A fit still over its caps says which limit stopped it: the floor its vertices set, its knots at that floor where it misses, or the deadline.
  - The scene is dropped before classify (`scenery`): an open sheet with all the rest on one side of its plane and off it (all but the gate's share of their vertices) that reaches past their bounds on two sides or more. Read again without what it found, so a backdrop is found once the ground is gone. Read from where it lies, not its name.
  - Refined knots keep the fairness weight the uniform fit read. The thin plate is the sheet's energy, which no knot changes, but its trace grows with each halving (20 times on four halvings of one interval), and the weight read from it fell with it everywhere. Where the knots stopped at their floor with caps still missed, the fairness also stayed at its floor, and a real car's 3_T_EXT_BODY_0.3 ran 1228 mm off its loop (its edge up to 20 m) at 780a0c2. Reproduced on the lip with 1 mm of noise against 0.01 mm: 450-520 mm off a sheet 56 mm deep (`tests/test_panels.py`).
  - Re-run (4537b93): 3_T_EXT_BODY_0.3 still 440 mm off its loop (its edge up to 1939 mm) with 20 of 1287 capped points past. A knot line runs across the whole surface, so the cells made for one place's miss are thin everywhere along it, and the rows were placed for the uniform span: on a 2.4 m sheet whose 12 mm turn-under refined its knots to 7-15 mm, the side edge, 40 mm between vertices there, held no row and lay 13.9 mm off, every capped row held (`tests/test_panels.py`). Each refined cell now has rows of its own: inside, two a cell each way where no vertex is; on the boundary, two on each piece of an edge between the knot lines it crosses. Halving stops where it brings the misses in no further, and says so. On that sheet the edge is within 1.0 mm.
  - A refined fit's knots run straight across the chart. Where a feature curves across it (the turn-under swung 114 mm in v along that sheet), knots refined at one end do not follow it, and its vertices between the caps lay up to 1.9 mm off. Refining only where a panel needs it, along its own shape, is not done.
  - Re-run (3d452c7, cbb84c8): 3_T_EXT_BODY_0.3's 440 mm miss is gone, but the mesher gave it up at its 60 s. The mesher's time follows the surface's knots and the chord (the gate's tolerance), not its rows: a 2 × 1.5 m sheet with 0.3 mm of noise, at a 0.01 mm chord, meshed in 47 s on uniform knots (its edge 1.6 mm off), 67 s with 16 and 48 knots added and rows at the uniform span (3.8 mm off), and 103 s with 16 and 93 added and rows in each refined cell (0.7 mm off). Rows in a cell only where the fit misses past the gate's limit added the same knots (16 and 91, 104 s) and were not kept. A face the mesher gives up now says its poles, the knots added, the finest interval and the chord. On the car that read 40 by 34 poles, 4 and 5 knots added, the finest interval 47 mm: not the surface. On the sheet its loops' points did not set the time either (3509 on the outline, one cubic, 68 s; drawn through every 16th, 59 s). The reason now also says each loop's points, the narrowest a loop folds back on itself (a neck the mesher fills) and the nearest two loops come. 125_T_EXT_BODY_0 still crosses its loop (291 of 2298 capped points past, 64.3 mm at the share) and the three carbon panels lie 6.8-9.6 mm off their loops.
  - Boundary loops are walked through the triangles round each vertex. Where a hole's edge touches itself at a triangle's corner, igl's walk closed its loop across the hole (361 mm on a 250 × 300 mm opening), and the edge measured 6 mm off a surface that held it to 0.2; on the Carrera's rims it merged and dropped bolt holes. Elsewhere the loops are igl's, in its order.
  - On the Carrera: its ground plane (11 m², 0.1% of the rest in or past it) is the scene, and the run refuses at 42% as the Porsche does. With the scene left in, against 408f449: one more panel kept (boot.009_0.1, its edge 5.8 → 0.85 mm, but its own gate fails: 4.2 mm at the 99th percentile against 1.56); boot.010_0.6 2.2 → 1.6 mm. The underbody (28 triangles, 177-287 mm edges) misses by 20 mm with its knots at the floor, 88 mm, and says so. The eval car and the noisy car are unchanged (no fit misses its caps there).

A public car in CI (2026-12-13, 408f449): `.github/workflows/panels-car.yml` runs `--panels` on the PlayCanvas Carrera 4S, the GLB main's tools/porsche_panels.py pins (sha256 checked), whole, at `--scale 1000` (metres; 4.38 m long). `loadpath/benchmarks/panels_car.py` prints the table and fails on a face over 2× its panel or a skin share under 0.85. The run exits 3 in 34 s with 7 faces, shape gate p99 823.9 mm. The body never reaches the fit:
- Its paint (seven "paint" primitives) lies under a clear coat, boot.011 (BLEND, alpha 0.46, 212 pieces). The coat is glass, and as an occluder it leaves the paint `recessed` or `hidden`. The skin check counts neither, so the lost body does not lower its share.
- The largest panel is Plane_0, a four-vertex shadow quad under the car: 4.6 × 6.8 m, 13.96 m², longer than the car. Its material is BLEND with its alpha in a texture, and `_transparent` reads only the factor's alpha (1.0). The quad makes the share 0.902 and the check pass.
- With the coat and the quad taken out (a scratch run at faee330, not the eval; classify is the same at 408f449) the paint is seen: 0.857 of the seen sheets' seen area, which sets the 0.85 bound. The run is refused at a share of 0.33: boot.008_0.6 (3.62 m²) and four other body pieces are `nonmanifold` for 2 edges on three faces and 4-5 turned edges each. The coat in the paint's place gives 0.41 the same way.

The Mission X's failures on the 911:
- A face far over its panel's area (215× before 2d18118): no. The worst kept face is 1.004× (boot.009_0.6); faces held to their loops at 2.6-4.1× (boot.010_0.1, 0.2) are dropped by the check.
- A fit far off a plain disk panel's own edge (455 mm): yes at faee330, 234.1 mm on bumper_front.009_0.1 (8204 mm², one loop), now kept; at 408f449 the worst is underbody_0.0's 35.0 mm (above).
- A self-crossing loop on a wrapped body piece: not reached; no body piece is fitted.
- Little skin kept (3%): yes, none of the body, but the check reads 0.902 (above). Until the quad and the coat are read for what they are, the share is the quad's and clears the bound; the job fails on the run's exit (the shape gate), not on the share.
Not there:
- Fused meshes with no groove that closes off a sheet (a box; a skin whose shut lines are only drawn) are refused (exit 2). One with grooves is cut first: below.
- Coarse facets count against the gate. The gate samples the source's triangle interiors, so chords lying off the theme count as lost. The test car (40 mm pitch) fails at full size (p99 about 1.5 mm against 0.99) and is run at `--size 1100`. The eval car (20 mm) passes at full size.
- Glass and the other parts are passed through, not surfaced. A panel modelled closed (both skins of a sheet) is a part.
- Wiggle on doubly curved panels (above) is reported. Whether Class A should read it along the form's own flow is open.
- `turned` reads a flap that turns onto itself as a part: a round or square fuel door on a flat stretch of the body would be one. A coarse or irregular tessellation of a rim can miss the gate and leave it a panel.
- `wheel` needs a turned piece on the wheel's axis: a rim, a disc, a closed tyre. A wheel with none (a rim that turns onto itself at no order, nothing else round) leaves its tyre and caliper panels, and they count in the skin's share.
- `attached` needs most of a piece over a larger seen sheet within the car's shut-line gap (the median). A piece fixed further off than that stays a panel: the vent's fin (3-15 mm), a lip on spacers. So does a trim bit in an opening (a grille's mesh) with nothing under it. A bit straddling an opening's edge sits on the 50% line. A car with no gaps between its panels (seams only) has no bound, and nothing is attached.
- A line's judgement is a quadric over half the gap plus two edges each side: a crease shallow enough that the quadric meets it there within the tolerance is joined, and left to the fit, which then misses and splits.
- The noisy car (0.5 mm along the normals, tolerance 0.98 mm): 5 surfaces, 11 panels on one; 14 of 17 lines continuous; to the theme RMS 0.30, p99 0.84 mm (0.55 and 2.0 before the changes above); every panel passes its gate, none held. Class A grades `none` on 10 of 16 panels: the zebra on a surface through noise is not yet Class A.
- A held panel leaves its theme surface for its own, so its lines are graded across two surfaces.
- The knot vector is uniform but where a fit misses its caps (above), and refined knot lines run across the whole surface. A body with a fine feature inside one panel, away from its edges and loops, takes that span over the whole surface.
- The solve-time model is the run's largest timed solve scaled by the square of the pole ratio. It errs long (3× on the eval car's body: 2.7 s predicted for 0.8 s), so a tight deadline splits more than it must.
- Relaxing and the embedding move chart points, not the sheet. One B-spline over a sheet that wraps round the car (the real car's 125_T_EXT_BODY_0) is stretched where its chart is: the fit takes a finer span there, over the whole surface. Cutting such a piece into charts by normal cone, joined G1 across the cut on one theme, is not done. Its loop crossing itself in the surface's parameters (2d18118) is drawn at its chart places now; whether that holds on the car is not yet read.
- With no jump in the gap widths above their median, every matched pairing is bridged as a shut line: on a car whose pairings run on to 300 mm, a pairing that is not a shut line would be.
- Welding by position (the GLB read) can join a near-duplicate vertex into an edge on three faces: the 10 mm panel car's trunk comes out `nonmanifold` that way (on the branch before this change too). The 20 mm car does not.
- A seam is read from width alone: boundaries within the tolerance of each other. Two pieces of one node whose tessellations part by more than that read as a narrow gap, and enough of them would pull the natural break between gaps and steps down.

### Fused bodies: cut at the grooves (2026-12-13)

A generator hands a car over as one closed skin with its shut lines moulded in as shallow V or U channels.
`read_pieces` now cuts a source that is one closed piece before classifying it (`loadpath/cut.py`; its docstring has
the rules; the hook is one line at the end of `read_pieces`). What it cuts:

- Grooves, read with a rolling ball. A ball dropped onto a vertex along the envelope's normal rests on the channel's
  lips; the vertex's depth below it is the channel's. Balls double from twice the 5th-percentile edge to half the
  body's smallest extent. A groove is a channel whose depth settles as the ball doubles and whose stretch below the
  threshold keeps its width; a one-sided concave crease or a concave form tighter than the ball fails one or the other.
  The depth must clear z × `subd.noise`, z = sqrt(2 ln N) for N vertices. No constant sets a depth or a width.
- Only grooves that close off a sheet. A groove vertex is cut where sheets lie on both sides of it within the channel's
  crossing (its width and walls, at the graph's 2/sqrt 3 excess over the geodesic). A groove that fades out, a pit or a
  channel inside one panel is put back uncut.
- Gap or split, per shut line, from its measured width w (lip to lip) against how well the mesh places its lips (h, the
  run across the surface of the edges from a sheet's rim into the channel). w ≥ 3h: the floor and walls are removed
  where the depth crosses the threshold, and the panels keep a gap of about w. Narrower: the channel is filled with a
  thin plate from lip to lip (each vertex moved along its way up to its resting ball, the ring beside the channel
  floating with it) and split down its centre line; the panels meet at a seam on the envelope. Filled to the ball
  itself, every split line kept a crease: a ball centred over a vertex rests on the nearer lip, so the fill dipped into
  a V. On the car the dihedral across the seams ran 0-34° (median per seam; 17-49° at the 90th percentile); with the
  plate it is 0-0.3° (0.4-1.4°), and the two sheets share the seam's points.
- Clean edges: each cut follows the zero set of a field interpolated along the crossing edges, and a crossing within a
  quarter edge of a vertex moves onto it. Without that the car's cut edges ran down to 0.03 mm between points (median
  0.38 against 1.5 mm edges): slivers made three sheets `unchartable`, and points that close hid the far side of every
  gap over 4 mm from the panel path's gap search (203 candidates, none over 4 mm; with it 5175, 3-7 mm).
- Drawn lines (`cut(V, F, lines=...)`, polylines on the surface, for the 3D Studio): split like a narrow groove, and
  only where they close off a sheet with the grooves and the other lines.
- Report per cut, on each piece's `extra["cut"]`: its panels, kind (groove or line), mode, width, depth, edges across.

Measured on the fused car, `python -m loadpath.benchmarks.fusedcar` (`loadpath/benchmarks/fusedcar.py`): the panel car's
theme at 1100 mm, closed underneath, 14 panels designed between 2-6 mm grooves (V2 belt, V3 cowl and front door, V4
front bumper, U4 sill, U5 deck and middle door, V6 rear door, U6 rear bumper), a convex fender line (1 mm crease), and
a V3 groove down the hood that fades out halfway. 138,827 vertices (1.5 mm across a channel, 10 mm elsewhere), 0.01 mm
noise:
- Cut: 14 of 14 panels. Each sheet is one designed panel to 99.94% of its area or better and covers 93-99% of it
  (the rest is channel). All 34 designed adjacencies are cut. One more: hood | right front door, where the cowl, belt
  and door lines meet at a point (kind `line`, width 0, a seam). 93% of the fading groove's vertices are left where
  they are (it is put back uncut; the rest are lip vertices beside the cowl's channel, floated with its fill); no
  vertex of the fender line is on a sheet's edge (0 of 1472).
- Widths, read against designed: V2 2.00-2.07 (split), V3 2.50-2.67 (split), V4 3.80-3.99, U4 4.47-4.88, U5 6.25,
  V6 6.25, U6 6.32-6.63 (all gaps). Depth (90th percentile) reads 0.6-0.9 of designed, the ball resting on the lips'
  rounding; the belt between quarter and trunk reads 1.3-1.6, where it runs into the deck's concave turn.
- Time: the cut 50 s on one core; the whole eval 5.7 min (body 20 s, cut 50 s, panel path 273 s).
- The panel path on the cut sheets, with 7c04b5d: valid, the shape gate passes (p99 0.34 mm against 6.67), 13 panels.
  The floor does not mesh and is a part. 8 surfaces: one carries seven panels (floor, cabin, both fenders, trunk, both
  rear doors), the rest stay alone (their set's chart failed, or they need a finer span, or the front bumper's line to
  the fenders reads as a crease). 3 of 18 shut lines are continuous: the deck's gap and the cabin's seams to the rear
  doors. The other seams read G0 0.06-0.48 mm, G1 4.5-11.6°; the middle doors' gaps G0 0.15-0.37 mm, G1 3.5-8.8°;
  front bumper | fender G0 0.70-0.98 mm, G1 37-47°, the bumper alone against fenders on the shared surface. The
  seams meet exactly on the mesh (above), so what they read is two surfaces fitted apart at their edges: the panel
  path's grouping, for its owner. Its numbers move with each panels.py commit (with 1cecbe0: not valid, 2 of 18
  continuous; with 0fb90ef the theme fit did not finish in an hour, all 14 panels one set at the hood's 8 mm span).
- The panel path reads 13 of the 20 designed gaps and the 14 seams. It misses the rear bumper's (6.3-6.6 mm), the
  rear doors' (6.25) and bumper | hood: `_gap_candidates` looks among the 16 nearest boundary segments, and at the
  cut's 0.9 mm boundary spacing the far side of a gap over about 6 mm is not among them. Looking among 64, it reads
  all 20 and 34 lines. A count of neighbours stands where the gap's width should set the reach: also for its owner.

Not there:
- A fused body open underneath (a generator that leaves the floor off) is one open piece, not one closed one: the hook
  does not run. The ball also needs the body closed to have an outside.
- The CLI reads no drawn lines yet: `read_pieces` cuts at grooves only. Drawn lines go through `cut` directly.
- The cut report is on each piece but not in `resurface --panels`' JSON, which `panels.py` writes. Its docstring's
  "Not built: a fused mesh ..." note predates this, and is its owner's to drop.
- Widths are read at vertices, lip to lip from the rim vertices: within an edge of the groove's (above). The panel path
  measures its own width across the gap that is cut.
- A groove is read only where the mesh carries it: edges finer than the groove across, and deeper than z × noise. A
  groove under that is no groove; a drawn line can stand in.
- Grooves a few edges across are split, not gapped: the panels meet at a seam, and the panel path's seam rules apply.
- The ladder runs to half the body's smallest extent: a wide, shallow concave form whose depth settles and which keeps
  its width at a large ball reads as a groove.
- Where channels meet, crumbs smaller than the widest crossing go to the nearest panel; three panels meeting at a point
  can leave a seam a few edges long between two that were not designed to touch (hood | front door, above).

## Coarse layout on the fine surface: `--layout` (2026-12-13)

Where the quad route's dense cage is kept over the box cage, `resurface` lays the box cage's rectangles
(8 star points) on the dense cage's limit surface S (`subdlayout.lay_on`, wired as `_layout_brep`;
`--no-layout` turns it off). Each rectangle is one B-spline fitted to the SOURCE mesh's own points, carried
into the rectangle's parameters through S's closest triangle, with knots halved where it misses most until
it reads the points as well as S does (p99): the fewest poles that keep S's accuracy. It is kept when the
faces sew into a valid solid whose source p99 is no worse than S's plus the tolerance; else today's export
runs and `patches.coarseLayout` says why. Its Class-A check grades each iso-curve's comb less S's comb
(`classa.check(form=MeshForm(...))`).

| model (4 cores, `resurface(mesh)` on the sealed skin) | faces | poles | source p99 (S) | shape gate | Class-A fails | s |
|---|---|---|---|---|---|---|
| CarConcept body | 6, valid | 29k | 0.525 (1.328) | pass | wiggle 6/6, 12 creases, G1 0 | 192 |
| Tripo truck body | 6, valid | 82k | 1.159 (2.934) | fail | wiggle 6/6, 12 creases, G1 0 | 335 |
| Porsche Mission X skin | 588 (fell back: the box layout's paths cannot be laid apart) | | 1.155 | fail | wiggle 135 | 303 |

Poles against accuracy on the car (6 faces, same cages; input p99 / shape gate p99, mm): fitted to S, 57k
poles 0.99 / 1.39 (138k with every sample held to the tolerance); fitted to the source, uniform 4.3k
1.66 / 2.12, 11.7k 0.83 / 0.95, the rule above 27k 0.49 / 0.57, refined on 128k 0.28 / 0.25.

What does not help (car): splitting each rectangle at its own layout lines (`piece=`: 28 faces, same poles);
a 10-100x stronger smoothing term; holding crease lines on iso-lines of the map (`align=`: 2 of the car's 40
found lines run along a face; the rest, the wheel-arch loops among them, cross it). On the side faces 50-74%
of the squared miss lies within 6 mm of a found crease line (the arches); on the others 2-6%.

## Exit codes of `loadpath resurface`

0: a valid closed solid that kept the source's shape. 1: the solid is not valid or has free edges. 2: no result
(the error is in the JSON; a seal that lost the shape stops here, before fitting, and its numbers are in the
`.json` beside the STEP's path under `seal`). 3: the shape gate failed, the result lost part of the source; the JSON carries
`"ok": false` and `"failed"`, and one line goes to stderr. The Class-A grade (`quality`) is not an exit code.
`--panels` has its own (see Panels above).

Every mesh file the package reads (study mesh shapes, MCP, the CLI's part loads, interface sources) is welded by
position (`exterior.load_mesh`), so a glTF's or an OBJ's UV and normal splits are not read as shells.

## Not there yet

- REAL MESHES (2026-12-12, /mnt/project-files/resurface/real/, seven free artist meshes wrapped to one skin): the
  one genus-0 mesh, a water bottle, gives a valid 30-face solid but 2.4 mm RMS (8.9 max) off its mesh in 99 s: the
  box cage search stops at 52 quads when the next loop's fit folds on the waist and cap steps, with the form
  error still 1.9 mm against a 0.1 mm tolerance. The other six are not genus 0 after the wrap (open cabins,
  triggers, handles: Euler 0 to -2328) and take the Instant Meshes fallback. The bench's three forms are too
  simple a picture of a product.

- Time: typical lumps 36-67 s with three runs sharing the machine (alone: about 30-45 s); rough 45-61 s
  before the tighter cage tolerance, not re-measured. Symmetry and families still read the full mesh in turn.
- Class A: one bench case passes the whole check (the rough bottle, seed 0: 112 faces, 0.469 mm from its form);
  no other passes the ripple count (three or more curvature extrema along one iso-curve of a face) at the cage
  density the form needs. Found so far: the fairing energy does not fair a sparse cage
  (the risk rule drives its weight to zero, and raising it by hand raises curvature variation), and 8 control
  points round a circle ripple by 4%. What fails is mostly genuine ripple of the sparse bicubic layout: M- or
  W-shaped combs centred on the mirror plane (all six of the mouse's faces, the remote's 4-6 and 8-10) and the
  bottle's round sections, whose curvature varies about 20% either way where it should be constant. A few are
  the open-curve rule reading the form's own curvature (CLASS-A.md, Limits). No resurface face is a closed
  section (they are clamped rectangles), so the closed-curve rule in classa.py does not change these counts.
- Fairing ripple, tested 2026-12-13 (mouse typical seed 0 pitch 0.5, 40 quads; wiggle 2 faces). The suspicion that
  `fairfit._Exact` leaves too much of the surface without energy points is not borne out: the area with points is
  97.6% (mouse), 99.9% (bottle, 320 quads), 99.5% (remote, 128 quads), none of these cages has a crease, and after
  fairing the energy density in the cage faces at a star point is 1.2 x the rest's, not a pile-up. At a crease the energy skips spans touching the crease.
  A crease vertex in the outer ring of a regular span still contributes to that span. When a coarse cage
  has no eligible spans, the energy uses two subdivisions while the data fit keeps its own sampling. What the mouse's top does: the default fit picks weight 1e-14 (cv rule), so the W in
  curvature across the mirror plane (k 0.030, 0.026, 0.032 at 0, 8, 22 mm at x = 0; the truth falls 0.037, 0.036,
  0.029) is the cage's own and fairing does not touch it; weights 1e0 and 1e1 with the L1 reweighting leave it
  (0.032, 0.026, 0.031 at 1e1) and raise to-truth 0.126 -> 0.146 -> 0.219 mm; without the reweighting (L2)
  weight 1e1 removes it (0.037, 0.029, 0.025) at 0.56 mm to truth. Variation falls with weight in every case
  (0.082, 0.058, 0.031, 0.017, 0.0096): the energy works, the sparse cage cannot carry the form fair.
- Box search stops when out of reach (2026-12-13, `sparsecage._out_of_reach`): after each accepted round a line
  through ln form error against ln quads (three rounds or more) is read at `max_quads`; the search stops when the
  one-sided 97.5% prediction bound there is still over the tolerance. The sealed car body (BodyCarConcept, 0.10 mm
  laid to): the fourth round (112 quads, 2.30 mm) gives quads^-0.66, 14000 quads to reach it, 0.37 mm or more at
  400: stop, and the pruning pass (loops taken out again) is skipped. Box route 19.3 s -> 3.9 s, whole run 103 -> 75 s
  (the 19 s was alone, the 3.9 s with one other job on the machine; times read high). The six bench cages (mouse,
  bottle, remote, typical and rough, seed 0, pitch 0.5) have the same quads, knots and stop reason as before. The
  bottles converge steeply (1.5 mm at 40 quads, 0.2 at 128) and no prefix of any bench search trips the rule
  (tests/test_sparsecage.py). Assumed: a form that needs the next loop to resolve a feature the early rounds cannot
  see (error flat, then a step down) would be stopped; none of the bench is such a case.
- A marked crease does not yet improve the result (remote top edge: 0.204 mm with marks, 0.206 without, the edge
  still rounded; the whole true loop held as one crease made it worse, 0.57 mm).
- The remote's sharp top edge comes out as a tight blend unless its line is marked: a melted edge cannot be
  told from a blend on the mesh alone. A concept silhouette alone cannot resolve that ambiguity.
- Forms that one box does not map onto (a through-hole, a car body's arches) take the quad_cage route: when the
  box cage stopped short and lost the shape (the typical car), or when its first fit folds (the clean car). It
  keeps the form (car 0.237 mm) but is not symmetric, has more star points (62 on the clean car), ripples (68 of
  the car's 285 faces and 116 of the clean car's 394 fail the ripple count) and takes 44-66 s.
- Sealing (2026-12-13, see the table above). A generated character of closed shells is now united with no
  ball; the Vizcom character itself (10 bodies, an 8 to 10.7 mm ball before) was not at hand and is not
  re-run. Still open: (a) sheets that only a large ball closes (the kettle: its body is open at 20 mm and more)
  are refused, not fixed; closing each open part on its own was not built. (b) The seal's bound is the
  tolerance floor, since the lumps are not known before a skin exists: a lumpy mesh keeps handles its own
  noise would let a larger ball close (the Flipper row). (c) The gate counts source under the skin within the
  ball's radius as lost, so the inner faces of thick or double-walled parts count against a seal (13% of the
  car's samples; on the Flipper the p99 tracks the probe: 0.71, 0.96, 1.46 mm at 0.77, 1.03, 1.55);
  leaving out samples whose nearest skin point lies on the source reads 0.65 for 0.72 there, but
  tests/test_resurface.py holds a part under a source skin within reach to count as lost. (d) Parts thinner
  than the seal's pitch (1/300 of the size) are not in the skin; they count as lost, and nothing refines
  the grid for them. (e) Any genus above 0 takes the quad_cage route: about two minutes, no Class A.
- Fixed 2026-12-13: a mesh is put in a canonical vertex and face order at intake (`resurface.canonical`), so two
  files of one mesh that differ only in order give the same seal and the same result (the character took a 10.7
  and an 8 mm seal and came out 0.60 and 0.32 mm from its skin before). Not yet re-run on that character.
- Fixed 2026-12-13 (symmetry.py, Vizcom item 7): the one-lump-level test no longer uses an F test on a 1/e N_eff
  against the minimum (it dropped the axis of a true revolution at pitch 1.5, seed 1; now 20 of 20 keep it at
  pitch 1.0 and 1.5), and a lone axis must match its own scale at every turn (a twisted elliptic section, a 2-fold
  turn matching at pi, was accepted at a third of its true mismatch). Open: planes of such a twisted form still
  beat the random-plane null and are reported with their (large) noise; a mirror reads about 0.09 low in ln scale
  against an axis, so the test cannot tell a 10% worse symmetry from a true one.
- The bench's lump sizes are assumed, not measured on real generated meshes (none with a free licence and a
  known truth was at hand).

## Independent generations and a small learned prior

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.averaging
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.tiny_prior --out tiny
```

The averaging test uses `generated.degrade` with typical noise at 1 mm
pitch. It registers rigidly with point-to-plane ICP, then averages depths
on matched rays through visible interior windows. Every member serves
as the anchor in turn. Each group contains five seeds, with three
disjoint groups per form. Mean ripple-band RMS in mm decreased in
all nine groups. The three columns average the subsets of each size.

| Form | One mesh | Three | Five |
|---|---:|---:|---:|
| Mouse | 0.269 | 0.159 | 0.125 |
| Bottle | 0.363 | 0.211 | 0.164 |
| Remote | 0.322 | 0.186 | 0.144 |

Runtime was 56 seconds including generation. Shared errors, changed
proportions or inconsistent features can survive averaging. The next
check needs 3–5 independent Tripo exports of one design at common scale
using the same views and settings. These numbers do not measure Tripo.

The local prior is ridge regression from 11 × 11 detrended mesh heights
to 4 × 4 bicubic control nets on known 16 mm windows. It preserves affine
trends. Seeds 0–5 gave 444 overlapping training patches from 18 meshes.
Seeds 6–8 gave 222 test patches. Measure RMS height error in mm against
clean surfaces between stations. The last column excludes the entire
test form from training.

| Form | Least squares | Quadratic | Learned | Form excluded |
|---|---:|---:|---:|---:|
| Mouse | 0.343 | 0.274 | 0.258 | 0.268 |
| Bottle | 0.308 | 0.250 | 0.233 | 0.489 |
| Remote | 0.300 | 0.236 | 0.210 | 0.214 |

The unseen bottle error argues against scaling this model yet. The 1,936
coefficients took 4.7 ms to fit after 7.55 seconds of synthetic preparation.
A possible pilot with 100 distinct forms, six noise draws and 25 windows
each gives 15,000 pairs. Float64 inputs and height labels take 16.4 MB.
At this synthetic rate allow about three CPU minutes, plus CAD intake,
surface selection and meshing. No GPU or paid data is needed for that
linear baseline. Split by parent design before extracting patches.

Only synthetic data was used. Two free STEP sources for a later review:

* [KiCad 3D packages](https://gitlab.com/kicad/libraries/kicad-packages3D/-/tree/master/Button_Switch_SMD.3dshapes)
  contain switches and other components. Keep file credits and
  [CC BY-SA 4.0](https://gitlab.com/kicad/libraries/kicad-packages3D/-/blob/master/LICENSE.md)
  terms. The electronic-design exception should not be assumed to cover training.
* [Voron 2.4](https://github.com/VoronDesign/Voron-2/tree/7b32e405f0719881cca782500c822e01e3b16bf2/CAD)
  includes an assembly STEP archive and the repository includes build-plate
  STEP files. Track the [GPLv3 license](https://github.com/VoronDesign/Voron-2/blob/7b32e405f0719881cca782500c822e01e3b16bf2/LICENSE)
  and separate third-party parts. These are mostly mechanical geometry.

Keep sources separate, record provenance and review each model's terms
before training or distributing derivatives. Neither collection alone
supplies diverse consumer skins. [ABC](https://deep-geometry.github.io/abc-dataset/#license)
leaves model copyright with individual creators, so exclude unverified files.

## Whole-object experiments

These checks extend the visible-window studies to closed meshes. The two
sets of numbers measure different regions and should be compared separately.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOADPATH_THREADS=1
for seed in 0 5 10
do
    python -m loadpath.benchmarks.multisample --seed "$seed"
done
python -m loadpath.benchmarks.netprior
```

### Register and average

Each group contains five independent typical degradations of one clean
mesh at 1 mm pitch. Introduce rigid pose changes, register to the first
mesh with point-to-plane ICP and average signed distances before extracting
the zero set. The single control uses the same grid and extraction. Use
clean truth only for scoring. Pool squared errors equally across three
seed groups each for mouse, bottle and remote (45 meshes).

| RMS in mm | Raw | Taubin | Single | Mean of 3 | Mean of 5 |
|---|---:|---:|---:|---:|---:|
| Ripple band | 0.285 | 0.286 | 0.282 | 0.173 | 0.140 |
| Two-way surface distance | 0.391 | 0.390 | 0.385 | 0.240 | 0.201 |

Five-run ripple reduction ranged from 45% to 54% relative to single.
The method assumes comparable poses and closed oriented meshes. Check
design drift and shared bias on real generations before relying on it.

### Predict a sparse control cage

A CPU ridge model corrects an initial projection from 1,538 radial mesh
samples to 98 control points on 96 quads. Targets are fitted clean cages.
This assumes consistent axes and one radial sheet. Use typical and rough
noise on all three designs. Train on seeds 0–3 (24 meshes), evaluate on
4–5 (12 meshes) and repeat excluding each test design entirely.

| Mean two-way RMS against clean mesh | mm | Folded cases |
|---|---:|---:|
| Direct projection | 0.627 | 0 |
| Iterative fitting | 0.490 | 0 |
| Predicted, familiar shape | 0.514 | 0 |
| Predicted, excluded shape | 1.549 | 1 |

Preparation took 8.31 s, ridge fitting 0.52 ms and median mesh-to-cage
prediction 66 ms. The model used 112,896 bytes plus the shared projection.
Stop here. A folded cage on an unseen design makes scaling premature.

If revisited, a feasibility study with 200 independent designs × four
degradations would take about five CPU minutes at this preparation rate
plus STEP intake, selection, meshing and label generation. Reserve 20%
by design family. Float32 inputs and targets take 1.9 MB for 800 pairs.
At 10,000 designs × four the same arithmetic gives 3.85 CPU hours and
94 MB. The dense float64 dual Gram matrix would take 12.8 GB, so switch
to streamed 294 × 294 normal equations. These estimates cover a linear
baseline only. No GPU, external training data or purchases were used.

### STEP sources for screening

The following deposits declare [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
in their published metadata. Keep author credits, DOI, licence and changes
with each example. Verify archive-level exceptions before ingest. No files
from these collections entered the experiment.

| Deposit | Scope |
|---|---|
| [MFCAD++](https://doi.org/10.17034/d1fec5a0-8c10-4630-b02e-b92dc81df823), Colligan et al. | 59,665 synthetic machining parts with labelled faces |
| [CADSynth](https://doi.org/10.57760/sciencedb.17011), Zhang et al. | 100,000 synthetic labelled solids |
| [A Synthetic CAD Models Dataset for Deep Learning](https://doi.org/10.57760/sciencedb.13446), Zhang et al. | One million STEP models with modelling history. Check overlap with CADSynth. |
| [Aerospace sheet metal](https://doi.org/10.5281/zenodo.6970030), Ghaffarishahri et al. | 26 models for testing bends and ruled patches |

These are stronger sources of analytic patches than sculpted consumer
skins. Screen for usable topology, smooth spans and duplicate families
before assigning a training budget. Exclude [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/LICENSE.md)
from commercial use under its research-only terms.
