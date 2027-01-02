# Resurface: generated mesh in, a few faired patches out

`loadpath resurface mesh.glb --size 110 --out part.step` (Python: `loadpath.resurface.resurface(mesh)`).

An image-to-3D mesh (Tripo, Meshy) is a good reference and a bad surface: lumps of 0.3-1% of its size, melted
edges, no exact symmetry. `loadpath surface` fits a mesh to its own local scatter, and on such a mesh the local
scatter (0.03 mm) says nothing about the lumps (0.4 mm), so it fits them. `resurface` reads the intent first and
then builds a sparse surface that follows the mesh loosely:

| step | module | what decides |
|---|---|---|
| symmetry | `symmetry.py` | mirror planes / axis accepted by a test against random planes, then held to one lump level: a mesh has one lump field, so every accepted symmetry, mirror or axis, competes in one test (the worst ln scale against the mean of the others, spread from a block bootstrap, not an F test on a 1/e N_eff); a lone axis must keep its scale at every rotation angle; mesh-vs-image mismatch / sqrt 2 is the lump size |
| holes | `bores.py` | round, stepped, square and slotted holes read by rays across them, sections and steps by BIC at the lumps' size; filled for the cage and cut back exactly from the solid (`holes=False` leaves them to the cage) |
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

For plain triangle files without a material filter, the panel loader now
transforms the vertex arrays directly in scene order and reverses the
winding of reflected instances. Mixed scenes, visuals and custom attributes
still use trimesh's full concatenation. On the pinned Carrera GLB, all
372,145 vertices and 652,660 triangles matched `c8860635` byte for byte.
Across 48 alternating warm pairs on one logical CPU with one BLAS thread,
median file load time fell from 270 to 183 ms. Median time for the five
`--joined --polish` windows including one load, STEP export and routine
checks fell from 743 to 648 ms (12.8% less, 95% bootstrap interval
8.4–17.3% resampling adjacent pairs of opposite order together). All five
STEP data sections and four zebra images were identical. Reusing an
already loaded mesh skips this work.

The loader now counts vertices and triangles per instance before
allocating the final arrays. It transforms one instance at a time and
offsets the face indices directly into their destination. The offset
includes unused vertices and repeated references to the same mesh.

Against `a538d3ec` on the same GLB, the 45 instances matched both
the previous loader and `scene.to_mesh()` in coordinates, indices and
metadata. The five joined STEP data sections and four zebra views were
byte-identical. Positions and normals matched at 640 × 640 independent
cell centres per reopened window. The wiper control still failed.

Across 48 alternating warm pairs on one logical CPU with one BLAS
thread, median placement time after decoding fell from 17.83 to
12.54 ms (29.6% less, 95% bootstrap interval 25.5–33.3% less as above).
In eight separate alternating pairs, median peak allocations traced by
`tracemalloc` fell from 49.8 to 27.5 MiB for placement and from 82.0
to 59.7 MiB for the entire file load. These include the output arrays
and exclude allocations invisible to Python's tracer.

Including decoding, median load time was 183 → 179 ms. The five-window
`--joined --polish` batch with one load took 684 → 682 ms (interval
−2.9% to +3.9%). The separate three-trial benchmark gave 7.47 → 6.96
panels/s with reuse. Only the placement stage showed a clear time gain.

For a local GLB of plain triangles, placement uses only coordinates and
indices. The loader still decodes the GLB, including Draco compression,
but skips constructing and caching vertex normals that placement would
discard. A material filter, a non-triangle primitive, vertex colours or
custom attributes keep normal handling for the entire scene.

Against `3a3ecd62` on the pinned Carrera, median wall time for one load
fell from 179.6 to 151.7 ms (15.5% less, 95% bootstrap interval
11.0–20.4% less). The five-window `--joined --polish` batch with one
load fell from 680 to 638 ms (6.1% less, interval 1.3–8.2% less).
These are 48 alternating warm pairs on one logical CPU with one BLAS
thread, resampling adjacent pairs of opposite order together. In eight
separate pairs, median peak allocations traced during loading fell
from 59.7 to 51.2 MiB. An uncompressed export without normals showed
no clear speed change. Reusing a loaded mesh avoids the load entirely.

All 45 instances matched the previous loader and `scene.to_mesh()` in
coordinates, indices and metadata. The five STEP data sections and
four zebra renders were byte-identical. Reopened positions and normals
matched at 640 × 640 independent cell centres per window. The wiper
control still failed the distance check.

On the rectangular sampling grid the fitter projects each triangle onto
the view plane, tests the grid points in its bounding box, and takes
the nearest hit across both windings. This avoids building a ray index
for each window. In five alternating warm trials over the joined set
(four panels plus the wiper control), median CPU time including one
decode, STEP export and checks fell from 3.25 to 2.19 seconds per batch.
All 47,045 sampled heights agreed with the ray index within 0.000001 mm.
The separate random-ray audit still uses the full scene's ray index.

The compiled path now culls triangles in the two visible axes before
transforming the retained vertices. It visits each triangle's projected
rows directly, keeping the closest hit without expanding the triangle
and ray pairs into arrays. With JIT disabled it uses the batched NumPy
path. Scattered queries still use the ray index.

On the five `--joined --polish` windows, all 47,045 heights, the five
STEP data sections and four zebra images matched `c09324f1` byte for
byte. The largest difference against the full-scene ray index was
2.16 × 10⁻¹² mm. Across 32 alternating warm pairs on one logical
CPU with one BLAS thread, median time selecting and sampling the five
windows fell from 105.4 to 33.3 ms. Including one decode, fits, STEP
export and checks, median wall time fell from 1.147 to 1.072 s (6.5%
less, 95% bootstrap interval 1.2–13.6% resampling adjacent pairs with
opposite run orders together). The largest per-window peak traced by
`tracemalloc` during selection and sampling fell from 25.6 to 3.5 MiB.

With a fresh decode per window, 16 more pairs gave 2.245 to 2.307 s
per batch (2.7% longer, interval −4.3% to +4.1%). The improvement is
clearest when reusing the mesh. Compilation also costs time. With
Numba initialized and the mesh decoded, the first roof selection and
projection took a median 665 ms with an empty cache and 13 ms with
cached code across three fresh processes each.

The compiled window selector now records surviving triangle indices
in source order during the corner test. This avoids scanning the full
face mask again to find a few rows. When every face survives it skips
the face copy. It still transforms only referenced vertices, in source
order. A triangle touching the window rim remains eligible.

Against `3da4e649` the five `--joined --polish` windows kept 178 to
5,433 triangles each out of 652,660. The cropped vertices and faces
matched byte for byte here and in 30 more windows covering all six
view directions (centred at 1%, 12.5%, 50%, 90% and 100% of the two
projected extents). So did all 47,045 interleaved heights, five STEP
data sections and nine images. Reopened positions and normals matched
on 768 × 768 independent cell centres per window and 200,000 fresh
random rays per window (PCG64 seed 24201). The wiper control still
failed distance.

With the assembly already decoded, selecting the five windows took
41.01 → 28.81 ms across 80 alternating warm pairs on one logical CPU
with one BLAS thread (median paired change −24.9%, 95% interval
−28.1% to −20.3%, resampling opposite orders as above). Selecting
the entire assembly from +Y took 57.42 → 35.60 ms over 32 pairs.
The temporary index buffer reserves four bytes per face on this mesh,
up from one for the mask. It uses native indices above the signed
32-bit count. Peak traced allocations over eight separate pairs
stayed at 3.91 MiB for the five selections and fell from 44.43 to
29.49 MiB for the full view.

In 32 more pairs with one decode per batch, the five window preparation
stages together took 34.06 → 25.38 ms (paired change −25.3%, interval
−33.8% to −5.6%). The full batch including fitting, export and routine
checks took 1.367 → 1.369 s (+1.8%, interval −5.5% to +9.0%). This
does not establish an end-to-end speedup.

The projector now reads one triangle at a time from the vertex and
face arrays. It keeps both ends of each projected interval, including
hits exactly on the rim. Stable sorting takes advantage of the ordered
rows in the fitting and midpoint grids. For scattered rays, even a
prefix can prove that the product of the two axis counts already
exceeds the number of rays. In that case the ray index takes over
without sorting the full query.

Compared with `a93fae5b` on the pinned `--joined --polish` run, all
47,045 heights matched byte for byte. The largest difference from
full-scene ray hits was 2.16 × 10⁻¹² mm. All five STEP data sections
and all four benchmark zebras were identical. Across 48 alternating
warm pairs on one logical CPU with one BLAS thread, the five sampling
stages together fell from 12.32 to 6.74 ms (45.3% less, 95% bootstrap
interval 42.2–47.1% less, pairing opposite orders as above). The full
batch with one decode took 608 → 599 ms, an inconclusive change
(interval −4.7% to +2.6%).

With the meshes already cropped, the largest per-window peak traced
by `tracemalloc` in `_heights` fell from 868 to 455 KiB (median of
eight pairs). Compiling the projector costs more. With only that kernel
uncached, the first roof projection took 227 → 316 ms across eight
alternating pairs.

When the axes are already known, project directly on their product.
Interleave each fitting axis with its rounded pairwise midpoints.
Generating a new half-pitch linspace can put a hit on the other side
of an edge. Only the even rows at even columns feed the initial fit.
On STEP readback, use the same axes and gather the other three groups
in their original order. The extra quarter and eighth grids also pass
their sorted axes directly to the projector.

Against `bfb8a3c4` on the pinned `--joined --polish` run, all 66,397
ray coordinates and heights matched byte for byte, including 19,352
extra glass samples. The largest difference from the full-scene ray
index was 2.16 × 10⁻¹² mm. All five STEP data sections, four zebra
renders and five deviation maps matched exactly. Positions and normals
also matched on each reopened window at 768² independent cell centres
and 200,000 fresh uniform X,Z sites (PCG64 seed 128, in benchmark order).
The four passing windows retained all 16 A+ joins through 389 stations.
The wiper control still failed.

Replaying the nine grids on cropped meshes took 8.84 → 4.89 ms in
96 alternating warm pairs on one logical CPU with one BLAS thread.
The largest per-grid peak traced by `tracemalloc` fell from 861 to
96 KiB in eight separate pairs. Across 48 warm pairs of complete runs
the five initial sampling stages took 7.58 → 3.95 ms (47.9% less,
95% bootstrap interval 46.5–50.2% less). Including one decode, fitting,
STEP export and checks, the median batch took 685 → 652 ms. The batch
change was inconclusive (−9.7% to +1.9%, resampling adjacent pairs of
opposite order).

To inspect a specific layer, pass its exact name with `--material` or
`load_panel_mesh(path, material="paint")`. This selects triangles before
placing instances. The selected material must cover the entire rectangle.
The union of its projected triangles catches gaps even between rays.
Other parts of the same material can still be visible through an opening.

The default `--grid 49` sets 49 × 49 fitting rays. With `--polish`,
corrections can also sample four quarter points per cell and subdivide
selected rows and columns once. A final band refit can also sample the
quarter stations along the original grid lines.
The first fit uses the fewest tested poles that meet the p99 tolerance,
penalizing third derivatives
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

On a separate 640 × 640 grid of cell centres, eight first hits reached
paint. These include the 3.011 mm peak of the polished hood at X −285.867,
Z 1785.430 mm. The nearest clearcoat edge in projection is 0.025 mm
away and sits 3.143 mm above the same paint triangle. A continuous
height field cannot stay within 0.5 mm on both sides of that gap.
All eight rays count toward the full-scene p99 of 0.358 mm.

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

The original blend at `31f4dc65` gave these results on the same 50,000
random rays per window after STEP export.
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

### Polishing a passing fit with isolated misses

A gap between sheets can make the uniform band unreachable. If the initial
fit passes but exceeds tolerance at its peak, and no band trial replaces
it, `--polish` can try one more projection. Raise any lower degree to
five, increasing the knot multiplicities to preserve the graph and its
continuity at the requested seams. This gives the solver extra freedom
without adding spans. Reject unsupported or ill-conditioned bases.

Use the same training rays. Each error above the old p99 must stay at
or below its old value, and the rest must stay within that p99. Require
lower jerk, RMS, p99 and peak and the same whole-face A+ checks as for
the blend. On success `fit.degreeElevated` is true. Otherwise keep the
initial fit. Validation still runs on the reopened STEP.

Compared with `e2b7b21d` under `--joined --polish`, only the Carrera
hood changed. It uses 8 × 7 poles instead of 6 × 7. On the 50,000 random
rays, p99 fell from 0.3571 to 0.3361 mm and misses above 0.5 mm fell
from five to three. On the 7,008 withheld rays, the peak fell from
0.5103 to 0.4894 mm but the worst group p99 rose from 0.3607 to 0.3620 mm.

On a separate 768 × 768 grid of cell centres, 94 misses fell to 31.
Clearcoat misses fell from 78 to 15. All 16 hits on exposed paint still
missed, including the 3.03 mm peak. The four joins retained A+ at 389
stations. Across 48 light directions, RMS stripe variation fell 1.9%
while its sampled peak rose 1.5%.

Over 24 alternating warm pairs on one logical CPU, the median hood fit
stage rose from 21.6 to 30.6 ms. The full five-window batch with one GLB
decode took 1.109 → 1.080 s. Its paired 95% bootstrap interval spanned
−14% to +10%, so the batch timing was inconclusive.

### Refitting a rejected band at quarter cells

If the initial fit failed and every accurate band failed the whole-face
checks, `--polish` retries the fit on the finest accurate knot
layout. The original interpolation reserve can make the band so narrow
that a spline follows small ripples in the measurements. Keep the same
jerk penalty and insert the quarter and three-quarter stations in both
axes. The widest remaining interval is half as long, so the quadratic
interpolation reserve falls to one quarter. The 145 × 145 fitting grid
includes the original 49 × 49 heights and excludes all 7,008 validation
rays. Missing subcell hits rule out the retry.

The four interior rays per cell also measure bending missed by the coarse
second differences. Compare their heights with bilinear interpolation of
the original corners. On a quadratic the interpolation error at fraction
`t` scales with `t (1 − t)`. Either quarter gives a factor of 3/16, while
the midpoint of a half-width interval gives 1/16. The mixed term is
bilinear. Use one third of the RMS discrepancy as a second estimate of
the reserve. On a saddle the two curvatures can cancel at all four
interior sites. The two quarter stations on each cell edge isolate one
direction at a time. For a third estimate, take the largest mean square
per cell across its interior and each of its four edges, average those
values across cells, then take the square root and divide by three.
All 9,408 edge rays already belong to the fitting grid.

Try each larger reserve below tolerance in descending order, keeping
the coarse solve last. If a tighter fit or its whole-face grade fails,
continue to the next band. These estimates assume locally quadratic
heights. Keep the independent midpoint checks even on a successful fit.

Require every expanded-grid error to be within tolerance. Screen open
curvature walks in both directions at 12 through 36 stations and require
the adaptive and 72-station A+ checks before splitting. On success
`fit.subcellRefit` is true and `fit.subcellMax` covers the expanded grid.
The other fit errors still refer to the original samples.

On the pinned `--joined --polish` command against `79411363`, only the
windshield changed. The previous 7 × 8 fit missed the distance limit.
The 13 × 21 refit passed before splitting and the four reopened faces
kept A+ at 72, 129, 257 and 389 stations. The command exited 0 with
all four intended windows passing and the wiper control still failing.

| Reopened windshield | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 7,008 staggered rays | 0.2440 → 0.2252 | 0.6553 → 0.4756 | 0.8270 → 0.5673 | 243 → 10 |
| 50,000 benchmark rays | 0.2460 → 0.2249 | 0.6200 → 0.4685 | 0.8231 → 0.5753 | 1,877 → 40 |
| 768 × 768 cell centres | 0.2446 → 0.2247 | 0.6146 → 0.4675 | 0.8439 → 0.5993 | 21,445 → 498 |

On the last grid 21,061 rays came inside tolerance and 114 moved outside.
The 270,336 full-width curvature walks described below had five excesses
before and zero after. The cost is a larger STEP (13,417 → 34,750 bytes)
and a slower fit. In 20 alternating warm pairs against `fccbcf2d` on one
logical CPU with one BLAS thread, median windshield fit time rose from
481 to 1,218 ms. Including one decode, five exports and checks, median
batch time rose from 1.282 to 2.016 s. The median within-pair increase
was 67% (95% bootstrap interval 53–81%, resampling adjacent pairs of
opposite order). All five reports matched their respective benchmark
runs apart from timing.

The subsequent [bump scoring change](CLASS-A.md#scoring-candidate-bump-windows)
cut the cost of checking the dense windshield. Against `74f35e81`, in
40 alternating warm pairs on one logical CPU with one BLAS thread,
median windshield fit time fell from 1,142 to 740 ms and median batch
time from 1.936 to 1.571 s. The median within-pair time saving was 22.3%
(95% bootstrap interval 11.7–27.7% with the same resampling). All five
STEP data sections, four zebra comparisons and five deviation maps were
byte-identical. The four intended windows retained A+ on readback.

With the [bound for shorter windows](CLASS-A.md#bounding-shorter-windows),
the same benchmark against `f954af59` took 2.027 → 1.565 s per batch
and 781 → 571 ms for the windshield fit (medians). Across 40 alternating
warm pairs on one logical CPU with one BLAS thread, the median paired
batch saving was 18.5% (95% interval 10.3–23.0%, resampling adjacent
opposite-order pairs). The other four fits together showed no clear
change. All five STEP data sections and nine images matched byte for
byte. The independent 768 × 768 grid and 200,000 fresh random rays per
window showed no change in positions or normals.

#### Measuring the reserve on the fitting rays

Against `3fe40ce9` on the same joined polish command, only the
windshield changed. Its reserve grew from 0.01698 to 0.02253 mm on
the same 13 × 21 net. The tighter band passed on the first try.
Moving the withheld cell centres by 1 mm failed validation without
changing the fit or STEP geometry.

| Reopened windshield | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|
| 7,008 staggered rays | 0.4756 → 0.4688 | 0.5673 → 0.5616 | 10 → 9 |
| 50,000 benchmark rays | 0.4685 → 0.4629 | 0.5753 → 0.5697 | 40 → 31 |
| 768 × 768 cell centres | 0.4675 → 0.4622 | 0.5993 → 0.5937 | 498 → 416 |
| 200,000 random rays (PCG64 seed 22701, third window) | 0.4675 → 0.4623 | 0.5970 → 0.5914 | 184 → 153 |

On the 768² grid, 83 rays came inside tolerance and one moved outside.
The worst bump across adaptive, 72, 129, 257 and 389 stations grew
from 0.381° to 0.406°. The four faces stayed A+ and all 270,336
cross-seam walks passed. With the 48 lights below, RMS stripe variation
rose from 5.24 to 5.42 µrad/mm² and the boundary peak from 36.23 to
37.04 µrad/mm². Integrated squared third derivatives rose 7.9%.

Replaying the windshield refit alone took 91 → 103 ms median CPU
time in 40 alternating warm pairs on one CPU. The five-window batch
with one decode took 1.142 → 1.397 s with other local checks running
and 1.081 → 1.150 s in isolation. In 20 pairs each, median paired
changes were +18.0% and +0.7% (95% intervals +12.0% to +39.7% and
−6.8% to +20.0%, resampling as above). A rejected tighter fit can
cost a second solve.

#### Allowing for bends along cell edges

Against `a8ef24d4`, the edge measurements increased the windshield
reserve from 0.02253 to 0.02376 mm on the same 13 × 21 net. The first
band passed. The other four STEP data sections matched byte for byte.
Shifting the withheld centres or either set of withheld edge midpoints
by 1 mm in separate runs failed validation each time without changing
the fit or STEP geometry.

| Reopened windshield | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|
| 7,008 staggered rays | 0.4688 → 0.4672 | 0.5616 → 0.5603 | 9 → 9 |
| 50,000 benchmark rays | 0.4629 → 0.4618 | 0.5697 → 0.5685 | 31 → 31 |
| 768 × 768 cell centres | 0.4622 → 0.4611 | 0.5937 → 0.5924 | 416 → 401 |
| 200,000 random rays (PCG64 seed 23101, third window) | 0.4624 → 0.4612 | 0.6023 → 0.6011 | 152 → 147 |

On the 768² grid, 15 rays came inside tolerance and none moved outside.
The largest bump across the same five inspections grew from 0.406° to
0.410°. All four faces stayed A+ and all 270,336 walks passed. The
tighter fit cost some fairness. RMS stripe variation under 48 lights
rose from 5.42 to 5.46 µrad/mm², the boundary peak from 37.04 to
37.14 µrad/mm² and integrated squared third derivatives by 1.7%.

Median CPU time for the refit alone was 85.7 → 89.6 ms in 40 warm
pairs. The five-window batch took 1.093 → 1.165 s with separate
packages and 1.065 → 1.066 s sharing compiled kernels. In 20 alternating
pairs each on one logical CPU, median paired changes were −2.7% and
−0.4% (95% intervals −7.3% to +19.6% and −9.7% to +11.1%, resampling
as above). Neither run resolved a speed change. A rejected edge band
can cost one extra solve.

#### Checking bends inside a quarter-cell refit

The four outer edges can miss a bend between them. Apply the same
quarter-point chord test along the two interior rows and columns of
each cell. Also estimate the error of bilinear interpolation across
the central half-width square. All 16 heights are fitting samples.

On a cubic at stations 0, ¼, ¾ and 1 the midpoint weights are
(−1, 4, 4, −1) / 6. Apply these along both axes and subtract the
bilinear prediction at the centre. With C the mean of the corners,
E the mean of the eight edge quarters and I the mean of the four
inner quarters, the difference is (C − 8E + 7I) / 9. Include its
square in the per-cell maximum after accounting for the factor of
three in the chord test. This estimates interpolation error on a
local cubic. A mesh can have a crease between samples. Keep the
independent validation and the earlier bands as fallbacks.

Against `ed0404ca` on the joined polish command, only the windshield
changed. The reserve rose from 0.023755 to 0.023859 mm on the same
13 × 21 net. Rejecting the first candidate recovered the previous
fit. Shifting any withheld midpoint group by 1 mm failed validation
without changing the exported geometry.

| Reopened windshield | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|
| 7,008 staggered rays | 0.46666 → 0.46651 | 0.56065 → 0.56049 | 9 → 9 |
| 50,000 benchmark rays | 0.46159 → 0.46149 | 0.56897 → 0.56882 | 30 → 30 |
| 768 × 768 cell centres | 0.46069 → 0.46058 | 0.59288 → 0.59273 | 412 → 410 |
| 200,000 random rays (PCG64 seed 23801, third window) | 0.46084 → 0.46072 | 0.58574 → 0.58558 | 146 → 143 |

Two grid rays moved inside tolerance and none moved out. The largest
local error increase was 0.00063 mm. The worst bump across adaptive,
72, 129, 257 and 389 stations rose from 0.434° to 0.441°. Integrated
squared third derivatives rose 0.14% and RMS stripe variation under
48 lights rose from 5.443 to 5.446 µrad/mm². All 270,336 cross-seam
walks passed. The four intended windows retained A+ and the wiper
control still failed distance.

The five-window batch with one decode, STEP export and checks took
1.231 → 1.265 s over 24 alternating warm pairs on one logical CPU with
shared compiled dependencies (median paired change +4.7%, 95% interval
−9.7% to +16.6%). Separate packages with other checks on other cores
took 1.305 → 1.412 s over 20 pairs (+7.8%, interval −13.5% to +34.2%).
Neither comparison resolved a speed change. A rejected interior band
can cost an extra solve.

#### Bounding bends away from the centre

The largest departure from the bilinear patch can lie between the
centre and an inner quarter. For example, raise just the (¾, ¾)
height by 1 mm on a flat cell. At (⅝, ⅝) the cubic and bilinear
weights differ by (15/16)² − (3/4)² = 0.3164, enough to exceed the
previous 0.2357 mm reserve.

Subtract the inner bilinear patch from the local cubic and bisect
the central square along both axes. The largest absolute Bernstein
control height bounds the error on all four pieces by the convex
hull property. Include it in the per-cell maximum before taking the
RMS. This bounds only the local interpolant on the central square.
The aggregate reserve remains an estimate. On 4,096 random bicubics
the previous estimate fell below the sampled peak in 387 cases. The
split bound covered every peak and its median ratio to the peak was
1.167 (129 × 129 sites per square, standard normal Legendre
coefficients on [−1, 1]², NumPy PCG64 seed 24102).

Against `e6d5545f` with `--joined --polish`, only the windshield
changed. Its reserve rose from 0.023859 to 0.024794 mm with the same
145 × 145 fitting samples and 13 × 21 poles. Rejecting the tighter
band recovered the previous fit. Shifting any withheld midpoint
group by 1 mm failed validation without changing the fit.

| Reopened windshield | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|
| 7,008 staggered rays | 0.46651 → 0.46453 | 0.56049 → 0.55977 | 9 → 9 |
| 50,000 benchmark rays | 0.46149 → 0.46050 | 0.56882 → 0.56810 | 30 → 30 |
| 768 × 768 cell centres | 0.46058 → 0.45956 | 0.59273 → 0.59201 | 410 → 395 |
| 200,000 random rays (PCG64 seed 24101, third window) | 0.45969 → 0.45866 | 0.59351 → 0.59280 | 160 → 157 |

Fifteen grid rays moved inside tolerance and none moved out. Local
error rose by up to 0.00787 mm. The worst bump across the same five
checks rose from 0.4413° to 0.4434°. Integrated squared third
derivatives rose 1.30% and RMS stripe variation under 48 lights rose
from 5.446 to 5.478 µrad/mm². All 270,336 cross-seam walks passed.
The four intended windows retained A+ and the wiper control still
failed distance.

With shared compiled dependencies, the five-window batch took
1.218 → 1.172 s over 24 alternating warm pairs on one logical CPU
(median paired change −5.5%, 95% interval −9.2% to +8.8%). Separate
packages with other checks on other cores took 1.523 → 1.486 s over
20 pairs (+0.1%, interval −20.5% to +24.6%). Neither comparison
resolved a speed change. A rejected tighter band can cost one extra
solve.

#### Polishing a quarter-cell refit

A passing refit still has room to reduce typical error. The band solver
balances jerk against squared excesses, so freezing every excess at its
current value can block any smoother solution. After grading the refit,
project the same net on the expanded grid. On each training grid, keep
rays at or below p99 within that p99. Allow only rays already above it
to trade error up to that grid's peak. Use the tighter bound at shared
stations. This step takes no new samples.

Start with the equal-cost projection below. If its direction cannot
reduce jerk, bisect the five remaining powers of two for the first
weight giving a smoother target. The same ray bounds apply at every
weight, so optimal jerk cannot rise as the weight increases. Include
the possibility that no weight works. These six outcomes take at most
three more solves. A refit has no follow-up turn correction to save
solves for, so it skips the speculative first doubling used by turn
repair. When that doubling would have worked, this costs one extra
solve. Stop at minimum jerk along the segment and back off on
failure. Require lower integrated squared third derivatives and lower
RMS, p99 and peak on **both** grids. Repeat the 12–36 and 143 station
walks in both directions and the whole-face A+ checks. On success
`fit.projectedFraction` records the step. Otherwise retain the graded
refit.

Against `8262fa4f`, only the joined windshield changed. It took the
full step on the same 13 × 21 net. The two training peaks decreased
by less than 0.00000001 mm. Shifting each withheld midpoint group by
1 mm separately failed validation without changing the fitted surface.

| Reopened windshield | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 7,008 staggered rays | 0.2217 → 0.2178 | 0.4672 → 0.4667 | 0.5603 → 0.5607 | 9 → 9 |
| 50,000 benchmark rays | 0.2214 → 0.2175 | 0.4618 → 0.4616 | 0.5685 → 0.5690 | 31 → 30 |
| 768 × 768 cell centres | 0.2212 → 0.2173 | 0.4611 → 0.4607 | 0.5924 → 0.5929 | 401 → 412 |
| 200,000 random rays (PCG64 seed 23301, third window) | 0.2207 → 0.2168 | 0.4617 → 0.4613 | 0.5881 → 0.5886 | 152 → 153 |

On the 768² grid, one ray came inside tolerance and 12 moved outside.
Across the same five inspections the worst bump grew from 0.410° to
0.434°. All four faces stayed A+ and all 270,336 walks passed. With
48 lights, RMS stripe variation fell from 5.459 to 5.443 µrad/mm² and
the boundary peak from 37.143 to 37.004 µrad/mm². Integrated squared
third derivatives fell 0.60%.

The extra solves and checks cost time. With shared compiled kernels,
median windshield fit time rose from 363 to 606 ms and the five-window
batch from 1.093 to 1.336 s. With separate packages and other local
checks running, the batch took 1.199 → 1.495 s. In 20 alternating warm
pairs each on one logical CPU, median paired batch increases were 21.8%
and 28.3% (95% intervals 10.0–33.4% and 18.9–45.4%, resampling as above).

Compared with `d8741782`, bisection from the start projected the joined
windshield at 1×, 8× and 16× the initial weight instead of 1×, 2×, 16×
and 8×. Both chose 16×. Skipping 2× saved 73 scans of the 145² grid
and seven full QR factorizations. In 64 alternating warm pairs on one
logical CPU with one BLAS thread, replaying the initial projection and
search took 116.9 → 101.3 ms (median paired reduction 19.5%, 95%
interval 13.9–23.4%, resampling as above). Reordering the weights can
change which solve encounters a numerical failure. The graded refit
remains the fallback.

The change in total time was inconclusive. With shared compiled code
in 40 warm pairs, median windshield fit time was 607 → 560 ms and
the five-window batch took 1.378 → 1.340 s. The paired batch change
was −2.0% (95% interval −6.4% to +4.1%). In 20 pairs with separate
packages and concurrent checks on other cores, the batch took
1.425 → 1.470 s (+3.9%, interval −11.9% to +16.4%).

All five STEP data sections and nine renders matched byte for byte.
Across 200,000 fresh rays per window (PCG64 seed 23501 in benchmark
order), positions and normals matched exactly. Windshield p99 was
0.4610 mm with 155 rays over 0.5 mm. The adaptive and four fixed
inspections stayed A+ and all 270,336 walks passed.

#### Predicting binding rays across jerk weights

The quarter-cell refit keeps the same ray bounds while changing the
jerk weight. Carry only the binding sample indices and their sides to
the next weight. Rebuild the signed rows in the new fit metric, then
use a triangular solve to predict which multipliers turn negative.
Drop those contacts together as a prediction. Factor the survivors
afresh, require nonnegative multipliers and check every training ray.
Released rays can return on either side. If the prediction or a later
pivot fails, retry the same weight from the free net.

Against `490ab508` on the joined polish command, the three windshield
projections at 1×, 8× and 16× the initial weight scanned the 145² grid
61, 28 and 20 times, down from 61, 94 and 110. All three ended on the
same signed contacts as fresh QR at every pivot. The largest control
height difference was below 6 × 10⁻¹⁴ tolerance units. All five STEP
data sections and nine PNGs matched byte for byte. Reopened positions
and normals matched on the 768² grid and on 200,000 fresh sites per
window (PCG64 seed 23901 in benchmark order). All 270,336 windshield
walks passed. The four intended windows kept A+ and the wiper control
still failed distance.

Replaying the three projections took 134.68 → 64.16 ms median CPU
time over 80 alternating warm pairs on one logical CPU with one BLAS
thread (54.3% less within pairs, 95% interval 48.8–58.0% less,
resampling adjacent pairs of opposite order). A poor prediction can
cost an extra factorization and a restart. In 900 small generated
solves, 63 of 727 predictions needed a restart. All solutions agreed
with bounded least squares within 1.1 × 10⁻¹⁴ in those tests.

With shared compiled dependencies and no concurrent benchmark, the
windshield fit took 564 → 441 ms in 24 warm pairs (median paired
change −18.5%, 95% interval −31.8% to −8.8%). The five windows with
one decode, STEP export and routine checks took 1.351 → 1.203 s
(−6.0%, interval −13.3% to −0.5%). With separate packages and other
checks on other cores, 20 pairs gave 1.975 → 2.051 s per batch
(+0.4%, interval −20.3% to +35.5%). That run resolved no batch gain.

### Constraining the polish on individual rays

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_panels.py carrera.glb joined-polish --joined --polish
```

One blend fraction moves every height pole together. Once a blend
passes, try adjusting the poles individually on the same quintic net.
Give the sum of squared errors and integrated squared third derivatives
equal weight at the blend. Project the solution in this quadratic metric
so each training error stays within the larger of its previous magnitude
and the blend's p99. Skip dense solves above the basis budget (512 poles).

For an ordinary projection stop at minimum jerk on the segment toward
that solution. Try up to six fractions, halving after a failed check.
Require lower jerk, RMS, p99 and maximum on the training grid. Check
the unsplit curvature combs in both directions at 143 stations,
including the midpoints of
the 72-station grid. Check both ends of a reversal interval as in
[the reflection fitter](CLASS-A.md#checking-curvature-reversals-between-fitting-stations).
Repeat the whole-face A+ grades at 12, 36 and 72 before accepting.
`fit.projectedFraction` records the extra step when accepted. Otherwise
keep the original graded blend. Only the extra step has the 143-station
screen.

On the 50,000-ray audit, both glass panels kept A+ and all four joins
each. The roof, hood and wiper control retained their geometry. The
control still fails at 14.91 mm p99. Without `--polish` all five retained
the original poles.

| Original blend → constrained | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| Windshield | 0.21082 → 0.20809 | 0.45002 → 0.44844 | 0.68746 → 0.68752 | 179 → 170 |
| Rear glass | 0.18674 → 0.17915 | 0.39426 → 0.39325 | 0.53386 → 0.53221 | 8 → 8 |

An independent 640 × 640 grid of cell centres gave 1,284 → 1,228
windshield misses and 72 → 65 rear glass misses. The windshield peak
again rose slightly. On the reopened faces the largest sampled edge
reflection variation fell from 170.76 to 163.09 µrad/mm² on the
windshield and 5.32 to 4.46 on the rear glass. Use `stripefield.Field`
with view +Y, right +Z and 48 angles starting at 1.125° in 3.75° steps.
Call `metrics` per face with `n=256, boundary=True, boundary_peak_factor=16`.
These are sampled peaks. The panel windows and 0.5 mm p99 gate are unchanged.

Across 16 alternating warm pairs on one logical CPU, median time in
the fit stage for the five windows rose from 488 to 545 ms. Including
one decode, STEP export and checks, median wall time rose from 1.090 to
1.143 s. The 95% bootstrap interval for the batch change was −3.2% to
+9.5%, resampling adjacent pairs with opposite run order together.

### Repairing an extra curvature turn on a graded blend

The projected direction can increase jerk at the blend. Since jerk
is quadratic with a positive semidefinite matrix, shortening that step
cannot help. In this case `--polish` checks the blend itself for extra
turns on the 143-station grid. Use the reflection fitter's linearized
turn angles, scaled so their squared sum costs as much as the training
residual at the blend. Double the jerk weight until a projected target
has lower jerk, allowing up to five more solves. Apply the same
per-ray bounds and grade checks as above. An accepted repair sets
`fit.turnRepair`. Otherwise keep the graded blend.

Compare the joined polish command above with `ec3e11b6`. Only the roof
changed. The original uncut roof passed ordinary A+ but the bracketed
walk found a third turn. Run `highlight._regular_span_combs` in both
directions on uniform square grids of sizes 12–36, 49, 72, 97, 101,
107, 143, 179, 211, 215, 256, 285, 307, 389 and 569 before splitting.
Failures fell from 27 to 8 of 39 grids. The repair passes at 143 but
still fails at 12, 21, 22, 26, 27, 31, 32 and 101. This diagnostic is
stricter than the public grade. All four reopened joins remained A+.

| Reopened roof | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 50,000 random | 0.22271 → 0.20936 | 0.44036 → 0.43198 | 0.49863 → 0.49717 | 0 → 0 |
| 7,008 staggered | 0.22230 → 0.20909 | 0.43772 → 0.43323 | 0.49771 → 0.50042 | 0 → 1 |
| 640 × 640 cell centres | 0.22262 → 0.20924 | 0.43812 → 0.43061 | 0.50962 → 0.51014 | 7 → 9 |

The 48-light edge peak fell from 7.710 to 7.472 µrad/mm². Spacing
RMS rose slightly from 1.4412 to 1.4416 µrad/mm². The distance gate
remains 0.5 mm at p99. The wiper control still fails and all five
unpolished windows retain their original geometry.

In 16 alternating warm pairs on one logical CPU the median roof fit
took 45.6 → 82.1 ms. With one decode, STEP export and routine checks
for all five windows, median wall time rose from 894 to 964 ms
(+7.9%, 95% bootstrap interval +1.0% to +11.8% using the same
opposite-order pairs as above).

### Following a repair past minimum jerk

The repair target already has lower jerk than the graded blend.
Squared jerk is convex along the segment, so every positive step
up to that target also reduces it relative to the blend. At the
jerk minimum, check whether both the squared height error and the
squared linearized turn angles are still decreasing. For each vector
`r + t d` the minimum is at `−(r · d) / (d · d)`. Extend only as
far as the first minimum or the target. If either vector is constant,
keep the original step. If the extension fails the training or
143-station checks, retry the jerk minimum before halving, still
within six trials. The whole-face grades remain mandatory.

Compare the joined polish command with `d3574249`. Only the roof changed.
The fraction rose from 0.5162 to 1. The bracketed walk failed on 1 of
39 square grids (12 stations) instead of 8. On the 50 crossed grids
from `highlight._crossed_grids` with 143 stations on one axis, failures
fell from 11 to 3 (143 × 12, 143 × 18 and 143 × 27). Across the reopened STEP
at Z = 7.55 mm, walking right to left at 101 stations, the bracketed
count fell from three to one. All four joins still graded A+.

| Reopened roof | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 50,000 random | 0.20936 → 0.19941 | 0.43198 → 0.43046 | 0.49717 → 0.49723 | 0 → 0 |
| 7,008 staggered | 0.20909 → 0.19927 | 0.43323 → 0.43431 | 0.50042 → 0.50297 | 1 → 1 |
| 640 × 640 cell centres | 0.20924 → 0.19927 | 0.43061 → 0.42917 | 0.51014 → 0.51228 | 9 → 10 |

The 48-light edge peak fell from 7.472 to 7.318 µrad/mm². Field RMS
rose from 1.641 to 1.643 µrad/mm² and integrated squared jerk rose
0.16% relative to the previous repair. The wiper control still failed.
All five unpolished windows kept identical STEP geometry.

In 24 alternating warm pairs on one logical CPU, median roof fit time
rose from 78.9 to 86.5 ms. With one decode, five STEP exports and
routine checks, batch time went from 870 to 882 ms (+1.4%, 95% bootstrap
interval −5.1% to +10.8% using the opposite-order pairs above).

### Correcting a step blocked by a curvature turn

An ordinary projection can reduce jerk and improve every training metric
but introduce a third turn on the return walk. Halving gives up some
of that improvement across the entire panel. When the shorter step
passes and a trial remains, spend one of the six trials correcting the
last rejected step. Use the training rays and surface derivatives.
When the source mesh is available, include the quarter points described
[below](#constraining-errors-between-fitting-rays-during-turn-correction).

Linearize the angles of the offending legs at the rejected net on the
143-station grid and include any exposed at 72. Bound each magnitude
by the smaller of the turn threshold and the linearized magnitude at
the starting blend. Project the smallest displacement in the original
fit and jerk metric subject to those bounds and the same individual
ray limits. Require lower jerk, RMS, p99 and maximum than the shorter
step. Check the actual combs in both directions at 143 and 72 and
repeat the whole-face A+ grades. On failure, try the shorter step
before falling back to the graded blend. With `fit.turnCorrection`,
`fit.projectedFraction` describes the step before this correction.

Compare the joined polish command with `87d2ef03`. Only the windshield
changed. Its fraction rose from 0.04502 to 0.09005. The uncut panel
failed 3 of 39 square grids and 3 of 50 crossed grids, down from 7 on
each set. The remaining failures were at 26, 32 and 34 stations on
both axes or with 143 on the first axis. Across the reopened faces at
Z = 592.63 mm, walking right to left at 20 stations, the bracketed
count fell from three to one. All four joins retained A+.

| Reopened windshield | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 50,000 random | 0.20809 → 0.20608 | 0.44844 → 0.44732 | 0.68752 → 0.68761 | 170 → 166 |
| 7,008 staggered | 0.20814 → 0.20612 | 0.46387 → 0.46322 | 0.61580 → 0.61165 | 25 → 24 |
| 640 × 640 cell centres | 0.20772 → 0.20570 | 0.44619 → 0.44550 | 0.68940 → 0.68948 | 1,228 → 1,186 |

Integrated squared jerk fell 1.07%. Across the same 48 lights, edge
peak variation fell from 163.09 to 155.42 µrad/mm² and field RMS from
5.615 to 5.588 µrad/mm². The wiper control still failed. All five
unpolished windows retained identical STEP geometry.

On one logical CPU, the windshield projection and comb checks alone
rose from 32.2 to 45.0 ms (48 alternating warm pairs). Including mesh
decode, all five panels, STEP export and routine checks, median wall
time rose from 816 to 830 ms (24 pairs, +1.8%, 95% bootstrap interval
−3.3% to +8.8% with opposite-order pairs resampled together).

### Screening polish steps on the polynomial net

For one projected blend the rectangular chart and its clamped knots
are fixed. Reuse the spline basis rows within the existing cache limit,
recentring every trial on its own first pole. Build an OpenCascade face
only for steps that reach whole-panel grading. Reuse its geometry at
12, 36 and 72 stations. On a pass/fail walk, stop revisiting rows as
soon as one exceeds the turn limit after splitting at straight rests.
Full reports still find the largest count.

Compare the joined polish command above against `cfb37841`. For the
windshield projection the number of trial faces built fell from six to
one and detailed rest checks fell from 356 to four. All decisions,
derivatives and curvature combs matched on the 12 projection and
penalty grids across the windshield, rear glass and roof, including
rejected trials. The five STEP data sections, zebra renders and
deviation images remained byte-identical. The unpolished windows
also retained their original geometry. The wiper control still failed.

At 640 × 640 independent cell centres per window, the positions and
normals on the reopened faces matched exactly. Windshield RMS remained
0.20570 mm, p99 0.44550 mm and peak 0.68948 mm. All four joins kept A+
at 101, 211, 256, 307 and 389 stations. The uncut windshield still had
extra turns on three of the 39 square and three of the 50 crossed grids.

In 48 alternating warm pairs on one logical CPU, median time for the
windshield projection including combs fell from 45.3 to 34.0 ms
(24.8% reduction, 95% bootstrap interval 21.3–27.0%
less time). The full windshield fit fell from 165.9 to 150.0 ms.
With one decode, all five exports and routine checks, batch wall time
fell from 854 to 784 ms in two 24-pair runs starting in opposite
orders (36 of 48 faster, 95% interval 2.2–13.8% less time, resampling
opposite-order pairs together within each run). Batch timing was
variable. The separate three-run benchmark with one decode went from
6.89 to 6.31 panels/s.

### Checking shorter curvature walks during turn correction

A dense walk can miss a turn counted at coarser spacing. For a blocked
polish step, check the projected net in both directions on every square
grid from 12 to 36 stations. At each failing density, keep the walk's
spacing and add transverse sections from the 143-station grid. Linearize
the newly exposed legs at the projection and solve once more with the
original constraints, objective and pole-count limit on angle rows.
Recheck the actual walks. If the extra solve cannot clear them, reject
the first projection if it spoils a square that passed on the shorter
step. The six-trial budget, individual ray bounds and A+ checks still
apply. This additional fitting check leaves the public grade unchanged.

Compare the joined polish command above with `b734bcd3`. Only the
windshield changed. Failures fell from three to zero on the 39 square
grids and from three to zero on the 50 crossed grids before splitting.
For a separate check across the four reopened faces, place 512 sections
per axis at the centres of equal intervals. Evaluate normal curvature
and speed at every uniform walk size from 12 through 143, including
the endpoints. Walk each section both ways with the bracketed turn
check. Of 270,336 walks, 162 exceeded two turns before and none after.
Of these, 67 were at 40, 42, 48 or 56 stations, outside the added sweep.
This is a sampled result. All four joins retained A+ at 101, 211, 256,
307 and 389 stations.

For example, walk left to right at Z = 631.02 mm with 48 stations.
Between stations 18 and 25 the curvature change times arc length fell
from 1.014° to 0.978°, below the existing 1° threshold. The walk now
counts one significant turn instead of three. Both curves still have
small local extrema and the zebra images look very similar.

On the independent 640 × 640 grid, windshield RMS error rose from
0.20570 to 0.20583 mm. The p99 stayed at 0.4455 mm and 1,186 rays
exceeded 0.5 mm in each version. The largest point displacement was
0.00794 mm. The 48-light edge peak stayed at 155.42 µrad/mm² and
integrated squared jerk rose 0.011%. The wiper control still failed.
All five unpolished windows kept their geometry.

In 48 alternating warm pairs on one logical CPU, median windshield
projection time rose from 47.3 to 86.2 ms and the full windshield fit
from 196 to 243 ms. Including one decode, five exports and routine
checks, batch wall time rose from 901 to 937 ms (4.0% more, 95% bootstrap
interval 0.4–7.1% resampling adjacent pairs of opposite order together
within each of two runs).

### Checking short walks after a full repair

A repair that clears 143 stations can still have a third turn on a
shorter walk. To leave room for a correction, try doubling the jerk
weight once, then bisect the remaining powers of two to find the first
that lowers jerk. For fixed ray bounds, increasing the weight cannot
increase the optimal jerk. Adding the optimality inequalities for two
weights cancels the common fit and turn costs.

If two solves and a trial remain, screen the full repair on the 12–36
squares. At failing sizes, add transverse sections as above. Constrain
the last interior leg on each offending walk, keeping the dense angle
penalty and tightening the individual ray bounds to the repair. If the
new projection costs too much jerk, double its weight once. When the
two solutions bracket the repair's jerk, interpolate on the chord of
their energies. The chord bounds the quadratic from above and the
linear constraints hold throughout the segment.

Require strictly lower jerk, training p99 and peak than the repair.
RMS must still improve on the graded blend. Recheck the short squares,
the added sections, both 72 and 143 stations and the whole-face grades.
On failure keep the repair available. An accepted correction sets both
`turnRepair` and `turnCorrection`. The six projection solves and six
trials are separate budgets.

Compare the joined polish command with `c501d6e7`. Only the roof changed.
Before splitting, failures fell from 1 to 0 on the 39 square grids and
from 3 to 0 on the 50 crossed grids. Repeating the independent 512-section
check above across the reopened faces gave **34 → 2** walks over the
two-turn limit out of 270,336. Both remaining failures run right to left
at 12 stations. At Z = 13.48 mm on a 44-station return, the curvature
change times arc length between indices 21 and 36 fell from 1.0036° to
0.9861°. The count fell from three to one. The zebras look nearly
identical. All four joins retained A+ through 389 stations.

| Reopened roof | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 50,000 random | 0.19941 → 0.20582 | 0.43046 → 0.43150 | 0.49723 → 0.49640 | 0 → 0 |
| 7,008 staggered | 0.19927 → 0.20570 | 0.43431 → 0.43462 | 0.50297 → 0.50514 | 1 → 1 |
| 640 × 640 cell centres | 0.19927 → 0.20573 | 0.42917 → 0.42982 | 0.51228 → 0.51407 | 10 → 10 |

Peak edge variation under 48 lights fell from 7.318 to 7.281 µrad/mm².
Integrated squared jerk fell 0.009%. The wiper control still failed
on distance. All unpolished windows kept their geometry.

In 48 alternating warm pairs on one logical CPU, median roof projection
time rose from 25.7 to 38.8 ms and the roof fit from 60.8 to 75.7 ms.
The five windows with one decode, STEP export and checks took 642 → 662 ms
(3.2% longer, 95% bootstrap interval 1.4–6.4% resampling adjacent pairs
of opposite order together within each run). The separate three-run
benchmark with one decode gave 7.62 → 7.84 panels/s.

### Catching reversals between repair sections

A full repair can move the last interior reversal between the sections
used to constrain it. When the repair fails a short square walk, bisect
the intervals between its 143 transverse stations once. Retain the
square's own sections too. The spacing along the walk stays fixed so
the arc lengths still describe the failing walk. Recheck the enlarged
grids on the corrected net. The limit on angle rows, the six projection
solves and the public grade stay unchanged.

Compare the joined polish command with `d6907e69`. Only the roof changed.
At 12 stations the number of transverse sections rose from 153 to 295
and the number of constrained legs rose from four to eight.
At Z = 21.245 mm on the reopened STEP, walking right to left, curvature
change times arc length between indices 5 and 9 fell from 1.0012° to
0.9980°. The count fell from three significant turns to one. The zebra
stripes look nearly identical and all four joins retained A+ through
389 stations.

On the 512 independent sections per axis described above, **2 → 0**
of 270,336 walks exceeded the two-turn limit. A separate stratified
sweep gave **4 → 0** of 405,504. To repeat it, set
`rng = np.random.default_rng(116)` and use
`(np.arange(n) + rng.random(n)) / n` for both axes with `n = 768`.
Draw again with `n = 16384` for the 12-station return across X alone.
That check gave 65 → 0 excess walks. These are sampled results.

| Reopened roof | RMS mm | p99 mm | Peak mm | Rays above 0.5 mm |
|---|---:|---:|---:|---:|
| 50,000 random | 0.20582 → 0.20740 | 0.43150 → 0.43186 | 0.49640 → 0.49632 | 0 → 0 |
| 7,008 staggered | 0.20570 → 0.20728 | 0.43462 → 0.43418 | 0.50514 → 0.50559 | 1 → 1 |
| 640 × 640 cell centres | 0.20573 → 0.20732 | 0.42982 → 0.43017 | 0.51407 → 0.51444 | 10 → 10 |

Peak edge variation under 48 lights rose from 7.281 to 7.289 µrad/mm².
Integrated squared jerk rose 0.0012%. The wiper control still failed
on distance. All unpolished nets kept their geometry.

In 48 alternating warm pairs on one logical CPU the median roof polish
took 30.28 → 30.27 ms and the roof fit 66.22 → 67.39 ms. The five
windows with one decode, STEP exports and routine checks took 640 → 647 ms.
The batch change was inconclusive (95% bootstrap interval −2.9% to +3.5%,
resampling adjacent pairs of opposite order within each run). The separate
three-trial benchmark gave 7.39 → 8.35 panels/s with one decode.

### Constraining errors between fitting rays during turn correction

A curvature correction can move a peak between rows even if every
original training ray meets its bound. When correcting an ordinary
blocked step, also sample the first hit at ¼ and ¾ of each cell along
both axes. These 9,216 extra training sites on the default grid share
neither coordinate with the withheld centres or edge midpoints.
Evaluate the basis on the original chart. The outer quarter points
are interior stations.

For a projected fraction *f*, constrain each extra absolute error to
at most `tol + (1 − f) max(0, |blend error| − tol)`. This interpolates
between the starting allowance and the full step's tolerance. Include
the bounds in both turn projections and recheck them on the resulting
net. Keep the shorter step available if the correction fails. The
original per-ray bounds, jerk check, six-trial budget and whole-panel
grades still apply. The reported fit statistics still cover the
original grid. The extra bounds apply only to this correction.

Compare the joined polish command above with `00309ed3`. Only the
windshield changed. At the same 0.09005 fraction, its quarter-point
peak fell from 0.65435 to 0.64036 mm. Independent checks on the
reopened windshield gave the following results.

| Rays | RMS mm | p99 mm | Peak mm | Above 0.5 mm |
|---|---:|---:|---:|---:|
| 7,008 staggered | 0.20626 → 0.20622 | 0.46321 → 0.46168 | 0.61159 → 0.61149 | 24 → 24 |
| 50,000 benchmark | 0.20622 → 0.20614 | 0.44738 → 0.44641 | 0.68761 → 0.67474 | 166 → 154 |
| 640 × 640 cell centres | 0.20583 → 0.20577 | 0.44551 → 0.44461 | 0.68949 → 0.67656 | 1,186 → 1,130 |
| 200,000 fresh | 0.20577 → 0.20571 | 0.44590 → 0.44476 | 0.68031 → 0.66756 | 553 → 523 |

For the last row draw uniform X,Z pairs with NumPy PCG64 seed 123,
200,000 per window in joined benchmark order. Compare the first hit on
the complete assembly with the reopened STEP at each site. On the 640²
grid, 58 rays moved inside tolerance and two moved out. The largest
surface shift was 0.0196 mm. All four joins kept A+ through 389 stations
and both versions passed the 270,336 curvature walks above. The wiper
control still failed. All five unpolished nets retained their geometry.

The original training RMS rose from 0.21129 to 0.21131 mm. Integrated
squared jerk rose 0.80% and field RMS over 48 lights rose from 5.588
to 5.609 µrad/mm². The zebra bands look very similar. In 48 alternating
warm pairs on one logical CPU, the median windshield fit took 156 → 159 ms.
Five windows with one decode, STEP exports and routine checks took
627 → 634 ms (+1.2%, 95% bootstrap interval −2.6% to +5.3% resampling
adjacent pairs of opposite order).

### Refining the rows and columns of a missed subcell

During an ordinary turn correction, a quarter-cell hit outside tolerance
on the starting blend now triggers one subdivision. Take the rows and
columns of those hits and bisect each selected interval. Sample their
Cartesian product at the new centres, including crossings where the
original hit was in tolerance. These odd eighths of the original cells
avoid all prior stations. Keep the original constraints and apply the
same fractional excess rule to each new ray in both projections and
the final check. A failed correction retains the shorter step.

Against `9f6628c8` on the pinned `--joined --polish` run, 35 windshield
misses on the blend added 42 × 20 training rays. If every row and column
has a miss, the extra grid can reach 192 × 192 on the default scan.
On the 840 new sites the reopened peak fell from 0.62493 to 0.61874 mm
at the same 0.09005 fraction. Only the polished windshield changed.

For independent first-hit measurements, use 768² cell centres per
window. The previous 640² grid can coincide with eighths. Draw another
200,000 uniform X,Z pairs per window in benchmark order with PCG64 seed
125. Compare each full-scene hit with the corresponding reopened STEP
point in mm.

| Windshield rays | RMS mm | p99 mm | Peak mm | Above 0.5 mm |
|---|---:|---:|---:|---:|
| 7,008 staggered | 0.20622 → 0.20611 | 0.46168 → 0.46165 | 0.61149 → 0.61034 | 24 → 23 |
| 50,000 benchmark | 0.20614 → 0.20603 | 0.44641 → 0.44614 | 0.67474 → 0.67476 | 154 → 152 |
| 768 × 768 cell centres | 0.20577 → 0.20566 | 0.44477 → 0.44434 | 0.67135 → 0.67137 | 1,612 → 1,580 |
| 200,000 random | 0.20604 → 0.20592 | 0.44795 → 0.44748 | 0.66697 → 0.66699 | 615 → 598 |

On the dense grid 32 rays moved into tolerance and none moved out.
The original training p99 rose from 0.42369 to 0.42403 mm. Integrated
squared jerk rose 0.11% and field RMS over 48 lights rose from 5.609 to
5.612 µrad/mm². All four joins kept A+ through 389 stations. Both
windshields passed the 270,336 curvature walks above. The wiper
control still failed.

In 48 alternating warm pairs on one logical CPU, median windshield fit
time was 166.4 → 166.8 ms. Including one decode, five STEP exports and
routine checks, median batch wall time was 684 → 661 ms. Timing was
inconclusive (95% bootstrap interval −7.0% to +3.7% for the batch,
resampling adjacent pairs of opposite order).

### Catching interior peaks after a successful projection

Even a step that passes the curvature combs can miss a peak between
fitting rays. On an ordinary step with no blocked turn, check the
quarter points against the accepted net. At half the grid pitch,
reserve a quarter of the original quadratic interpolation estimate
inside tolerance. Subdivide rows and columns where the error exceeds
either this tighter band or the accepted training maximum.

If any interior ray exceeds the band, refit the same net once with the
original fit and jerk objective. Enforce the band on all interior rays
and retain the individual tail bounds of both the blend and accepted
step. Require lower training RMS, p99 and maximum than the accepted step,
lower jerk than the blend and the same comb and export checks. This uses
one spare trial. On failure keep the accepted step. On success
`fit.subcellCorrection` is true and `projectedFraction` describes the
step before refitting.

Against `7f4bf927` on the pinned `--joined --polish` run, only the rear
glass changed. All 9,216 quarter points passed 0.5 mm. Subdivision
found five misses in 10 × 8 more training rays. Their peak fell from
0.51289 to 0.49273 mm. On the reopened STEP, repeat the independent
checks above with PCG64 seed 127 for the last row.

| Rear glass rays | RMS mm | p99 mm | Peak mm | Above 0.5 mm |
|---|---:|---:|---:|---:|
| 7,008 staggered | 0.18031 → 0.17938 | 0.39812 → 0.39766 | 0.53270 → 0.51937 | 3 → 2 |
| 50,000 benchmark | 0.17915 → 0.17822 | 0.39325 → 0.39101 | 0.53221 → 0.51622 | 8 → 3 |
| 768 × 768 cell centres | 0.17885 → 0.17785 | 0.39080 → 0.38900 | 0.53647 → 0.52316 | 96 → 32 |
| 200,000 random | 0.17890 → 0.17787 | 0.39157 → 0.38983 | 0.53840 → 0.52503 | 35 → 9 |

On the dense grid 64 rays moved inside tolerance and none moved out.
Local error rose by up to 0.031 mm elsewhere. Integrated squared jerk
rose 3.13% and field RMS over 48 lights rose from 1.172 to 1.190 µrad/mm².
Both versions passed all 270,336 curvature walks and kept four A+ joins
through 389 stations. The wiper control still failed.

In 48 alternating warm pairs on one logical CPU the median rear fit
took 30.8 → 39.5 ms (+28%, 95% bootstrap interval +18% to +39%).
With one decode, five STEP exports and routine checks the median batch
took 661 → 676 ms. The batch change was inconclusive (−1.2% to +5.9%,
resampling adjacent pairs of opposite order).

### Resolving a peak between eighths

After accepting a subcell correction, revisit the eighths where the
ordinary step exceeded the interior band. Bisect just those rows and
columns again. Their new centres lie at odd sixteenths, disjoint from
the training grid, previous subdivisions and withheld rays. Skip this
pass if the two subdivisions together would cost more samples than one
full subdivision to eighths.

Keep all earlier bounds. The new rays are four times as close together
as quarter points, so reserve 1/16 of the quarter-point interpolation
allowance on them. Only refit if the first correction violates a new
bound and two solves remain in the six-trial budget. If necessary,
double the jerk weight and interpolate the two feasible nets as in
turn repair. Require lower jerk than the blend, lower training RMS,
p99 and peak than the ordinary step, and the same comb and export
grades. Keep the first correction on failure.

Against `9c43d4e2` on the pinned `--joined --polish` run, only the
rear glass changed. Ten of the 8 × 4 additional training rays exceeded
0.5 mm before the extra step and none after. Their peak fell from
0.51361 to 0.49955 mm. Independent first hits against the reopened
STEP gave the following results. Use PCG64 seed 131 for the last row,
drawing uniform X,Z pairs in benchmark order.

| Rear glass rays | RMS mm | p99 mm | Peak mm | Above 0.5 mm |
|---|---:|---:|---:|---:|
| 7,008 staggered | 0.17938 → 0.18018 | 0.39766 → 0.39746 | 0.51937 → 0.50609 | 2 → 1 |
| 50,000 benchmark | 0.17822 → 0.17908 | 0.39101 → 0.38952 | 0.51622 → 0.50314 | 3 → 1 |
| 768 × 768 cell centres | 0.17785 → 0.17867 | 0.38900 → 0.38698 | 0.52316 → 0.50986 | 32 → 6 |
| 200,000 random | 0.17775 → 0.17855 | 0.38834 → 0.38607 | 0.52528 → 0.51199 | 9 → 3 |

On the dense grid 26 rays moved inside tolerance and none moved out.
Local error rose by up to 0.02154 mm elsewhere. Integrated squared jerk
rose 2.00% and field RMS across 48 lights rose from 1.190 to 1.202
µrad/mm². Both rear windows kept four A+ joins through 389 stations
and passed 270,336 additional curvature walks. The wiper control still
failed. Unpolished nets were unchanged.

Across 48 alternating warm pairs on one logical CPU with one BLAS
thread, median rear fit time rose from 41.4 to 59.6 ms (+43.9%, 95%
interval +30.9% to +65.0%). Median wall time for one decode, five
exports and checks rose from 739 to 791 ms. The batch change was
inconclusive (−2.7% to +13.9% resampling adjacent pairs together).

### Reusing contacts between repair endpoints

The roof turn correction and the rear glass subcell correction both
try a second projection at twice the jerk weight. Within one repair
the origin and bounds stay fixed. As in the quarter-cell refit, use
only the first endpoint's binding indices and signs to predict the
second set. Rebuild the rows in the new metric, refactor and check
all bounds. If the prediction fails, retry from the free net. Discard
the contacts before the next correction.

Against `6eb27c7f` on the joined polish command, the second projection
scanned the 2,409 roof constraints 46 → 7 times and the 11,729 rear
glass constraints 31 → 11 times. Both endpoints of each repair found
the same signed contacts as fresh QR at every pivot. Rounding changed
the interpolated control heights by less than 10⁻¹² mm. In 600 small
synthetic repairs, 7 of 591 contact predictions needed a restart.
The results agreed with bounded least squares within 4 × 10⁻¹⁴ in
normalized height units.

All five STEP data sections and nine PNGs matched byte for byte.
Reopened positions and normals matched on 768² cell centres and
200,000 independent rays per window (PCG64 seed 24501 in benchmark
order). Roof and rear glass each retained A+ through 389 stations
and passed 270,336 additional curvature walks.

On one logical CPU with one BLAS thread, replaying both repairs took
19.60 → 12.92 ms median CPU time across 120 alternating warm pairs
(median paired reduction 35.6%, 95% interval 30.6–37.7%, resampling
adjacent pairs of opposite order). Including one decode, five fits,
STEP exports and routine checks, the batch took 1.150 → 1.114 s
median wall time over 24 warm pairs. The full batch result was
inconclusive (−1.2%, interval −14.0% to +5.6%).

### Reusing binding rays while refining inside cells

The first subcell correction can tighten the original ray limits and
append quarter and eighth points. A second subdivision appends just
the affected sixteenths. The original samples stay in order, so carry
their binding indices and signs forward. As for a changed jerk weight,
rebuild the rows at the new scale, check the multipliers and scan every
constraint. A ray can leave or change sides. Retry from the free net
if the prediction fails. Discard the contacts when introducing a turn
penalty or switching to a displacement correction.

Against `4ceeb178` on the joined polish command, the rear glass needed
27 → 6 full scans of the 11,697 constraints through eighths and 26 → 6
of the 11,729 through sixteenths. All four projections ended on the
same signed contacts as fresh QR at every pivot. Forcing both retries
recovered the baseline solutions exactly. On 600 synthetic problems
with tightened limits and appended rows the 1,800 projections agreed
with bounded least squares within 5 × 10⁻¹⁴ normalized height units.

Training errors changed by less than 5 × 10⁻¹⁵ mm. All five STEP data
sections and nine PNGs matched byte for byte. Positions and normals
matched on 768² cell centres and 200,000 independent rays per window
(PCG64 seed 24701 in benchmark order). The rear glass retained A+ through
389 stations and passed 270,336 cross-seam curvature walks.

Replaying the complete rear glass polish from the graded blend took
36.59 → 29.35 ms median CPU time over 100 alternating warm pairs on
one logical CPU with one BLAS thread. The median paired reduction was
16.8% (95% interval 12.8–21.8%, resampling adjacent pairs together).
In 24 warm pairs the rear fit took 60.29 → 53.33 ms and the five-window
batch with one decode, STEP exports and routine checks took 1.075 →
1.087 s. The paired wall-time changes were inconclusive for both the
fit (−9.8%, interval −16.9% to +6.0%) and the batch (−5.7%, interval
−11.6% to +4.5%).

### Reusing the Cholesky factor for the polish modes

Each weighted projection needs both the free heights and the inverse
of the upper Cholesky factor R. Solve for the heights first, then let
LAPACK invert R in place. This avoids a dense identity and its separate
solution. The projection multiplies by the full array, so the lower
triangle must stay zero. A failed or nonfinite inverse takes the
existing fallback. The 512-pole cap is unchanged.

Compared with `8552432f` on the joined polish command, all 11 free
solutions matched exactly. The largest mode difference was 4.44 × 10⁻¹⁶.
For inverse X, the largest absolute entry of RX − I rose from
1.55 × 10⁻¹⁴ to 2.48 × 10⁻¹⁴. For XR − I it fell from 2.14 × 10⁻¹⁴ to
2.91 × 10⁻¹⁵. All 13 projections kept the same signed contacts in order.

Eleven roof and five rear glass STEP point heights changed by 10⁻¹¹ mm.
The other three STEP data sections and all nine images matched exactly.
On 768² cell centres and 200,000 fresh rays per window (PCG64 seed
24601 in benchmark order), the largest position change was below
1.02 × 10⁻¹¹ mm. Roof, rear glass and windshield kept A+ through 389
stations and each passed 270,336 extra cross-seam curvature walks.

On one logical CPU with one BLAS thread, replaying the 11 systems from
the recorded weights, normal matrices, right-hand sides and sparse jerk
matrices took 9.22 → 7.10 ms median CPU time over 200 alternating warm
pairs. The median paired reduction was 27.8% (95% interval 23.7–34.2%,
resampling adjacent pairs of opposite order). Peak traced allocations
during replay fell from 1.80 to 1.20 MB, excluding the inputs.
Including one decode, five fits, STEP exports and routine checks,
median wall time was 1.518 → 1.537 s over 24 warm pairs. The batch
result was inconclusive (+1.0%, interval −8.4% to +16.0%).

### Checking polish blends before computing the bounding box

For an uncut blend, count curvature turns on the placed face with the
same 12 and 36 point combs as the whole-panel grade. A measured excess
on either grid rules out A+ before the bounding box and dimensional
report are needed. Defer incomplete coverage to the full validator.
Survivors still take the full grade and the 72 point check.

Against `7a708071` on the pinned `--joined --polish` command, six of
eleven blends failed at 12 and two more at 36. The five windows needed
17 bounding boxes instead of 25. In 48 alternating warm pairs on one
logical CPU, replaying all eleven grades took 43.5 → 28.4 ms median
CPU time (31–42% less, 95% bootstrap interval resampling adjacent pairs
of opposite order). The three successful blends alone took 15.5 → 17.2 ms
since they repeat the combs. The sum of the five fit stages fell from
365 to 343 ms (0.6–10.0% less). Wall time including one decode, STEP
exports and routine checks was inconclusive at 801 → 766 ms (−10.1% to
+2.9%). Separate three-trial runs with one decode gave 7.73 → 5.89
panels/s.

All five STEP data sections matched. Reopened positions and normals
matched at 640² independent cell centres and 200,000 fresh random sites
per window (PCG64 seed 124 in benchmark order). The four passing windows
kept all 16 A+ joins through 389 stations and identical zebra pixels.
The wiper control still failed the distance check.

### Reusing spline rows during turn correction

The polish trials share a clamped polynomial basis. Keep its bounded
row cache through the turn correction, resetting the local origin and
poles at each step. For the angle gradients, use the cached uniform
quintic basis only when both knot vectors match exactly. The open walks
can skip closure positions and reject singular grids directly. Full
grades still check closure and handle collapsed poles.

Against `52c30404`, the joined polish command gave identical derivatives
for both combs at all 248,223 windshield trial sites across 71 grids.
All 74 penalty rows and angles matched. The five STEP data sections,
zebras and deviation maps matched byte for byte. On reopening, positions
and normals matched at 640 × 640 independent cell centres per window.
No windshield walk exceeded the turn limit in the 270,336 checks above.
The hood with wipers still failed the distance check.

In 48 alternating warm pairs on one logical CPU, median windshield
projection time including combs fell from 74.2 to 63.5 ms (46 pairs
faster, 95% bootstrap interval 11.1–17.8% less time). The full fit
took 183.7 → 180.1 ms. Five windows with one decode, export and routine
checks took 735 → 727 ms. Both wider intervals included zero change
(−7.5% to +2.1% and −4.4% to +2.3%, respectively, resampling adjacent
opposite-order pairs within each run). The separate three-run benchmark
with one decode slowed from 6.20 to 5.26 panels/s.

### Updating the active constraints in a height projection

Each new sample at the height limit adds one column to the transposed
constraint matrix. Update its QR factors to predict the next violation.
If the new column is nearly dependent or the prediction finds no new
violation, factor all active rows afresh. When multipliers turn negative,
try the single release described below before refactoring.
The final net still needs a fresh Householder solve, nonnegative
multipliers and a check of every sample. A free net still needs no QR.

Compare the joined polish command above with `5ce66011`. On the three
windshield systems the solver made 84 column updates and 18 full
factorizations, down from 95 full factorizations. The sample order,
height vectors and RMS values matched exactly. All five STEP data
sections, zebra renders and deviation maps matched byte for byte.
At 640 × 640 independent cell centres the reopened windshield kept
0.44551 mm p99 and 0.68949 mm peak deviation. No sampled walk exceeded
the turn limit in the 270,336 checks above. The wiper control still
failed the distance check.

In 48 alternating warm pairs on one logical CPU the three solves
together took 19.87 → 13.85 ms (median, 95% bootstrap interval
25.2–36.4% less time). Including projection setup and curvature checks,
time fell from 68.46 to 59.51 ms (8.2–17.0% less). The full windshield
fit took 186.7 → 180.7 ms and the five-window batch with one decode,
export and routine checks took 770 → 733 ms. Those two intervals
included zero change (−7.7% to +1.9% and −8.1% to +0.3%, resampling
adjacent pairs of opposite order within each run).

The disjoint `--reselect --fair` trim search in [CLASS-A.md](CLASS-A.md)
also uses this solver. Replaying all 229 calls with the previous solver
gave identical heights and RMS values, including 219 constrained fits.
On readback the 163 separate faces retained A+ individually and covered
88.68% of the seven selected nodes. This checks no joins between trims.

### Delaying the orthogonal factor until the contacts hold

For active constraint rows `C`, write `Cᵀ = QR`. The two triangular
solves `Rᵀ y = rhs` and `R λ = y` give the multipliers without forming
`Q`. If a multiplier is negative, release the first contact to reach
zero and refactor. Only expand the Householder reflectors for `Q y`
when all multipliers are nonnegative. Keep right hand sides and
multipliers in matching slots as contacts enter and leave. The rank
test, column updates, final fresh solve and sample checks are unchanged.

Compare the joined polish command with `2a942232`. The six roof, three
windshield and one rear glass solves requested the same 286 rows in
order. There were 165 fresh factorizations in both runs. Explicit
orthogonal factors fell from 165 to 82. Heights and RMS matched bit
for bit on this machine. The five STEP data sections, four zebra images
and five deviation maps matched byte for byte. On each reopened window
the positions and normals matched at all 640 × 640 independent cell
centres. Two of the 270,336 roof walks still exceeded the turn limit.
The wiper control still failed on distance.

In 48 alternating warm pairs on one logical CPU, median time for the ten
solves together fell from 39.10 to 32.00 ms (18.2% less, 95% bootstrap
interval 14.7–21.1% less). The full roof fit took 76.4 → 71.7 ms and
the windshield fit 158.4 → 151.7 ms. Including one decode, five exports
and routine checks, the batch took 668 → 663 ms. Its interval included
zero change (−4.4% to +3.5%, resampling adjacent pairs of opposite order
within each run). Separate three-run throughput with one decode fell
from 7.16 to 7.08 panels/s.

In the disjoint trim search with `--reselect --fair`, all 229 calls
matched the original solver, including 219 constrained fits. All 163
reopened faces graded A+ individually, covering 88.68% of the area of
the seven selected nodes. This checks no joins between trims.
The largest triangle error upper bound was 1.99992 mm rounded up.
The limit is 2 mm.

### Predicting which height constraint releases first

Adding a sample can make several active multipliers negative. Removing
one constraint may restore all the others. If a multiplier would move
from `w ≥ 0` to `v < 0`, it reaches zero at fraction `w / (w − v)`.
Try deleting the column with the smallest such fraction, using the
same rule as the full solve. The most negative proposal can reach
zero later because it started farther from zero.

Skip the prediction if the new contact itself has a negative multiplier.
Accept the deletion only for predicting another violation, with all
remaining multipliers nonnegative and the released ray strictly inside
the tightened band. Otherwise solve the original active system afresh.
The final constrained net still needs fresh QR and a full residual scan.

Against `8c1a398f` on the joined polish command, the four windshield
projections on 145 × 145 training rays needed 45 full factorizations,
down from 135. Explicit orthogonal expansions fell from 64 to 19.
Recomputing every pivot from scratch took 455 factorizations. All three
paths requested the same 328 rows in order and produced identical
height vectors and RMS values. Across 64 alternating warm pairs on one
logical CPU, the four solves together took 119.73 → 95.81 ms median
wall time. The median within-pair reduction was 18.8% (95% interval
17.5–21.0%, resampling adjacent opposite-order pairs).

All five STEP data sections, four zebra images and five deviation maps
matched byte for byte. On the reopened windshield, RMS and p99 stayed
at 0.2173 and 0.4607 mm on 768² independent cell centres. The same 412
rays exceeded 0.5 mm. On 200,000 fresh random rays (PCG64 seed 23401,
third window), p99 was 0.4610 mm and the peak was 0.5955 mm. All four
intended panels kept A+ and the wiper control still failed on distance.

Over 20 alternating pairs with shared compiled dependencies, median
windshield fit time was 593 → 535 ms. Five windows with one decode,
exports and routine checks took 1.270 → 1.241 s. The median paired
changes were −7.8% and +0.7% (95% intervals −18.5% to +4.2% and
−10.8% to +8.3%). Neither resolved an overall speed change.

Across two passes of the disjoint `--reselect --fair` trim search in
[CLASS-A.md](CLASS-A.md), both solvers agreed on all 436 projections.
All 163 reopened faces retained A+ individually over 88.68% of the
selected source area. They share no joins.

### Combining the sparse fairness terms

A polynomial surface's jerk matrix adds four weighted tensor products.
For each axis, take the union of the nonzero pole pairs across derivative
orders. Form the products on those pairs, preserving the multiplication
and summation order, then build one sparse matrix and remove exact zeros.
Use this path only when a full double-precision matrix would fit the
2 MiB basis limit. Rational surfaces keep their coupled quadrature.

Against `f2632a2d`, all ten matrices in the joined polish command matched
in values and sparse indices. The five STEP data sections and four zebra
views matched byte for byte. Positions and normals on the reopened faces
matched on an independent 640 × 640 grid of cell centres per window.
The wiper control still failed the distance check.

In 48 alternating warm pairs on one logical CPU with one BLAS thread,
median assembly time fell from 10.61 to 2.37 ms (77.6% less, 95% paired
bootstrap interval 76.7–80.0% less). The full batch with one decode,
export and checks took 677 → 686 ms (interval −2.7% to +6.5%). The
separate three-trial benchmark with one decode gave 7.10 → 5.90 panels/s.
These results do not establish a speedup for the full batch.

The four open patches from the [Class A benchmark](CLASS-A.md#porsche-panel-benchmark)
also exercise this calculation through `surfaceedit.fair`. Reopen each
`*-after.step`, hold G2 edge rows and set `max_move` to that patch's
training `fitRMS` in mm. In 48 warm pairs the four edits together took
65.8 → 61.5 ms (6.5% less, interval 3.8–9.7% less), excluding I/O and
grading. Both revisions gave identical edited poles, A+ at grid 36 after
export and the same errors on 7,008 unseen sites per patch. The edit
itself raised RMS on the hood from 0.223 to 0.243 mm in both versions.

### Reusing the band solver's sparse matrix

During band fitting, the rays outside the band change at each Newton
step. The quintic basis is nonnegative, so the full set of rays already
contains every pair of poles that can interact. Combine that support
with the jerk matrix once. Accumulate one triangle of the active
products in training order and reuse the sparse structure for each
solve. The dense work array uses the existing 2 MiB basis limit
(512 poles). Larger layouts and runs without JIT use SciPy products.

On the five `--joined --polish` windows above, all 206 band solver
matrices, right-hand sides and steps matched `6ff2f423` byte for byte
on this machine. The five STEP data sections and four zebra images
were unchanged. The reopened positions and normals also matched on a
640 × 640 grid of cell centres per window. The wiper control still fails.

Across 16 alternating warm pairs on one logical CPU with one BLAS thread,
median fit time for the five windows fell from 589 to 462 ms. Including
one decode, STEP export and routine checks, median wall time fell from
1.295 to 1.111 s (14.3% less, 95% bootstrap interval 7.5–19.6% using
the same paired resampling as above). Reloading the GLB per window in
16 more pairs gave 2.168 to 2.029 s (6.4% less). An uncached compile
and first call of the new kernel alone took a median 232 ms over five
trials on the 49 × 49 grid. A single run with an empty cache can take
longer.

### Solving the fairing equations in a narrow band

The damped Newton matrix is a sum of Gram matrices. With full-rank
sample axes it is positive definite. Only nearby quintic basis functions
overlap. Order the height poles with the shorter axis contiguous and
pack the lower diagonals for Cholesky. Reuse the index map while the
sparse structure stays fixed. Check each step against the full matrix
at the Newton test's relative precision. Use the sparse solve if the
factorization or residual check fails, JIT is off or the layout exceeds
the same dense workspace limit as above.

Compare the joined polish command with `eadd9347`. All 206 Newton
matrices matched across the seven layouts. The different factorization
changes rounding. On the independent 640 × 640 grids the largest
reopened position difference was 1.76 × 10⁻¹¹ mm on the windshield.
The other four grids matched exactly. All four zebra images were
byte-identical. The 50,000 random rays per window gave the same counts
above 0.5 mm and the wiper control still failed. The roof still failed
8 of 39 bracketed curvature checks.

In 16 alternating warm pairs on one logical CPU, median windshield fit
time fell from 304 to 195 ms, and the five fit stages together fell
from 501 to 384 ms. With one decode, STEP export and routine checks,
median batch time fell from 1.072 to 0.969 s (9.5% less, 95% bootstrap
interval 2.2–17.7% less using the paired resampling above). On the
smaller windows the individual fit intervals included zero.

### Keeping the two sample axes separate

For a rectangular scan the predicted heights are `A @ H @ B.T`, where
`H` is the height net and `A` and `B` are the two spline bases. Use this
form for every line-search trial on layouts within the same workspace
limit. Build each tensor row in scratch space only when accumulating
its contribution to the Newton system. The damping term still uses
all rows. Larger layouts and runs without JIT retain the explicit
sparse Kronecker product.

Compare the joined polish command with `daa96cdf`. On the 49 × 49
scan with 7 × 7 poles, the CSR arrays for the sample weights shrank
from 970,676 to 7,192 bytes. This counts the sparse basis storage alone.
All seven layouts retained the same active rays and all 206 Newton
matrices matched exactly. Applying the axes separately changes rounding.
On 640 × 640 independent cell centres per window the largest reopened
position change was 1.32 × 10⁻¹¹ mm on the windshield. The other four
STEP data sections and all four zebra images were byte-identical.
The wiper control still failed the distance gate and the uncut roof
still failed 8 of 39 bracketed curvature checks.

In 24 alternating warm pairs on one logical CPU with one BLAS thread,
median band fitting time fell from 125 to 80 ms across the five windows.
The fit stages together took 340 → 294 ms (13.5% less). With one decode,
STEP export and routine checks, batch time fell from 860 to 821 ms
(4.6% less, 95% bootstrap interval 1.1–9.4% less as above). Reloading
the GLB per window in 16 more pairs gave no clear wall time change
(1.825 → 1.817 s, interval −6.2% to +3.2%) despite a 14.7% drop in fit
time. The separate three-trial benchmark runs gave lower throughput
with one decode (6.14 → 5.53 panels/s). The median uncached compile
and first call of the assembly kernel alone rose from 200 to 325 ms
over six pairs, so short runs can take longer.

### Assembling the quintic band in contiguous groups

A full quintic row along V contributes six consecutive weights for each
U weight. Update those groups together in the lower triangle, keeping
the same ray order. Check the column span first. Short or gapped rows
still use individual indices. Gather the active products into the sparse
matrix while checking for exact cancellations, then pack the permuted
band directly. The memory limit and full residual check are unchanged.

Against `fb361b6f` on the joined polish command, all 206 Newton matrices,
right-hand sides and steps matched byte for byte across seven layouts.
So did the five STEP data sections and four zebra views. Reopened
positions and normals matched at 640 × 640 independent cell centres
per window. The windshield p99 stayed at 0.44551 mm with 1,186 of
409,600 rays above 0.5 mm. The wiper control still failed.

In 48 alternating warm pairs on one logical CPU with one BLAS thread,
the seven band fits went from 94.7 to 77.8 ms (median, 17.8% less,
95% paired bootstrap interval 15.2–20.2% less). The five fit stages
together took 334 → 317 ms. With one decode, STEP export and routine
checks, the batch took 736 → 717 ms (interval −6.5% to +2.4%). The
separate three-trial benchmark with one decode fell from 7.87 to 6.79
panels/s. End-to-end speed remains uncertain. With JIT caching disabled
and fresh compilation of the band kernels in eight alternating pairs,
the first seven fits took 457 → 817 ms after library warmup.

### Assembling six-by-six blocks in the band solve

For six consecutive V weights, form one group of six tensor weights
per active U pole. Accumulate the lower half of the diagonal block as
the weights become available. Load each earlier group once for the
whole off-diagonal block. This preserves training ray order for every
matrix entry. Short and gapped V rows still use individual indices.

Against `fbf08f00` on the pinned `--joined --polish` command, all 213
products and 206 Newton matrices, right-hand sides and steps matched
byte for byte. So did all five STEP data sections and four zebra views.
Reopened positions and normals matched at 768² independent cell centres
and 200,000 fresh random sites per window (PCG64 seed 126 in benchmark
order). All 16 joins on the passing windows kept A+ through 389 stations.
The wiper control still failed the distance check.

In 48 alternating warm pairs on one logical CPU with one BLAS thread,
replaying the products took 19.40 → 12.58 ms median CPU time. The seven
band fits including those products took 67.00 → 61.14 ms (8.8% less,
95% bootstrap interval 4.8–12.0% less, resampling adjacent pairs of
opposite order). The sum of all five fit stages fell from 292 to 282 ms
(0.6–7.3% less). With one decode, STEP export and routine checks,
batch wall time was inconclusive at 637 → 622 ms (−5.8% to +2.9%).
Separate three-trial runs with one decode gave 8.91 → 7.47 panels/s.
With Numba initialized and caching disabled, compiling and calling the
product kernel took 473 → 659 ms median CPU time across eight pairs.

### Scoring trial heights in one grid

The Newton solve consumes the current excesses before the line search.
Each trial can therefore write its predicted heights into the same grid
and replace them with signed distances outside the band in one pass.
The compiled path keeps the two matrix products and both dot products
in the original order. It uses the existing size limit for factored
double-precision fits. The NumPy calculation remains available without
JIT and under strict floating-point error handling.

On the five Carrera windows with `--joined --polish`, all 695 trial
scores and excess vectors matched `7ee4eadc` exactly, including rejected
trials. All 206 Newton steps, seven height nets, five STEP data sections
and four zebra images matched. The wiper control still failed.

Across 48 alternating warm pairs on one logical CPU with one BLAS
thread, replaying the same 695 trials took 16.58 → 13.35 ms (median,
19.5% less, 95% paired bootstrap interval 13.8–24.4% less). The seven
complete band fits took 79.1 → 75.5 ms (interval −8.6% to +0.7%).
Including one decode, STEP export and checks, the batch took 736 →
728 ms (interval −6.9% to +4.8%). Only scoring showed a clear time
gain. With caching disabled and fresh compilation after library warmup,
the first seven fits took 803 → 997 ms over eight alternating pairs.

### Choosing a step when rays cross the band

Keep a full Newton step whenever it lowers the objective. If it fails,
look along the same direction. A ray with error `e` and projected
direction `s` has error `e − t s` at step `t`. Outside the band it adds
`−s × signed excess` to half the objective derivative and `s²` to the
slope of that derivative. Inside, both contributions vanish. The jerk
term contributes a linear derivative. Solve for a zero within the
current quadratic piece and bisect if the proposed zero leaves the
bracket. Recompute the full objective to check for strict decrease.
Keep halving as a fallback. The search uses the existing compiled
trial path and one extra grid within the 2 MiB workspace limit.

Against `14158b2c` on the joined polish command, the eight band fits
used 295 → 239 Newton solves and 1,075 → 422 full objective evaluations.
The new method also ran 181 derivative searches after rejected steps.
Three exported panels changed slightly. On both 768² cell centres and
200,000 independent random sites per window (PCG64 seed 23601 in
benchmark order), the largest reopened position change was below
1.2 × 10⁻⁹ mm. The four intended windows kept A+ and the wiper control
still failed distance. All 270,336 windshield walks passed and all
nine PNGs matched byte for byte.

On one logical CPU with one BLAS thread, median CPU time for all eight
fits fell from 163.1 to 137.3 ms in 80 alternating warm pairs (15.1%
less within pairs, 95% interval 11.9–16.7% less, resampling adjacent
pairs of opposite order). The first call to the extra kernel with
caching disabled cost 303 ms median CPU time over eight compilations
after library warmup. The search can also take more Newton solves on
some inputs. Across 64 generated scans, 12 needed more solves while
the total fell from 1,609 to 1,423.

The five-window batch with one decode, STEP export and routine checks
took 1.858 → 1.621 s across 20 warm pairs with separate packages and
other checks running on other cores (paired change −10.6%, 95% interval
−28.4% to −1.0%). With shared compiled kernels and no concurrent local
benchmark, 24 pairs gave 1.197 → 1.213 s (+0.5%, interval −11.3% to
+8.2%). The full batch speed change remains uncertain.

### Skipping rays inside the band throughout a step

The first derivative scan already evaluates `e − s`. If both `e` and
`e − s` lie in the closed band, so does every intermediate error.
These rays contribute zero throughout the search. Pack the remaining
errors and slopes in their original order into the same scratch arrays.
Keep rays outside at either end, even those entering the band on the
first scan. Every candidate still faces the full objective check.

Against `b6dc361b` on the joined polish command, the 181 searches
visited 13,550,155 → 3,594,505 rays across all derivative scans.
All eight band fits returned identical control nets with the same
239 Newton solves and 422 full objective evaluations. All five STEP
data sections and nine PNGs matched byte for byte. Reopened positions
and normals matched on the 768² grid and 200,000 fresh sites per
window (PCG64 seed 23701 in benchmark order). The four intended
windows kept A+ and the wiper control still failed distance.

On one logical CPU with one BLAS thread, replaying the 181 searches
took 13.98 → 6.99 ms median CPU time over 100 alternating warm pairs.
The eight complete band fits used 8.9% less CPU time within 80 pairs
(95% interval 6.6–11.0% less, resampling adjacent pairs of opposite
order). Filtering costs time if few rays can be skipped. When every
ray crossed both limits, 40 pairs of 48 synthetic searches took 6.9%
more CPU time within pairs. With caching disabled, the first call
after library warmup took 384 → 503 ms over eight compilations.

The full five-window batch with one decode, STEP export and routine
checks showed no clear speed change. Sharing compiled dependencies
over 24 warm pairs gave 1.492 → 1.381 s (paired change −1.5%, 95%
interval −10.2% to +4.6%). Separate packages with other checks on
other cores gave 1.383 → 1.428 s over 20 pairs (+4.2%, interval
−4.5% to +7.0%).

### Reusing signed errors after a shortened step

The derivative search needs the signed height error at every ray,
including rays inside the band where the excess is zero. Preserve
these errors while testing a full Newton step. Accepting the full
step discards them. On rejection, use the saved grid if available
or project the current net again. The search compacts that grid in
place, so each shorter trial refills it while computing the excesses.
Only an accepted trial supplies errors for the next iteration. This
uses the existing scratch grid and its 2 MiB limit.

Against `79270cbc` on the joined polish command, the 177 derivative
searches needed 31 fresh projections of the current net, down from
177. That saved 1,188,626 repeated height evaluations. All 413 trial
scores and excess vectors, 234 Newton directions, 177 search inputs
and proposals and eight control nets matched exactly. On 64 synthetic
scans both versions took 1,609 Newton steps and returned the same nets.

All five STEP data sections and nine PNGs matched byte for byte. The
reopened positions and normals matched on 768² independent cell centres
and 200,000 fresh sites per window (PCG64 seed 24301 in benchmark order).
All 270,336 windshield curvature walks passed. The four intended windows
retained A+ and the wiper control still failed distance.

Replay the recorded Newton updates to time scoring and line search
without assembling and solving the systems. On one logical CPU with
one BLAS thread, 120 alternating warm pairs took 44.40 → 41.32 ms
median CPU time (paired change −8.2%, 95% interval −11.8% to −5.8%).
The eight band fits including live solves took 123.58 → 112.54 ms
over 80 pairs (−7.6%, interval −11.4% to −2.4%). The full batch with
one decode, five exports and routine checks took 1.083 → 1.150 s
wall time over 24 pairs (+11.0%, interval −2.4% to +15.7%).
The full batch result is inconclusive.

Saving errors adds a write on shortened trials and saves work only
if the next full step fails. With caching disabled and the libraries
warm, compiling the excess routine for both a full and a shorter
trial took 133 → 275 ms median CPU time over eight pairs. At that
revision the shorter trial needed a second compiled specialization.

### Compiling trial scoring once

For a full Newton step, pass an empty view of the heights to the
compiled scorer. A shorter step passes the grid for signed errors.
Both are contiguous arrays of doubles, so Numba can reuse the same
code. Check any supplied buffer against the ray count before making
the substitution. Only a missing buffer may skip the writes.

Against `6b2b3d38` on one CPU with one BLAS thread, scoring a full
and then a shortened trial on a 145 × 145 grid took 358 → 163 ms
median CPU time with fresh compilation. The full trial alone showed
no clear gain. In a separate test, start all five band kernels
uncompiled and solve the eight fits from the joined polish command.
Median CPU time fell from 2,170 to 1,890 ms over 16 alternating pairs
(median paired change −12.7%, 95% interval −15.0% to −7.3%).
Both tests disable disk caching after library warmup.

Creating the view still costs time on each full trial.
The eight warm fits took 122.51 → 117.91 ms median CPU time over
80 alternating pairs (−1.1%, interval −6.9% to +2.0%).
Including one decode, five STEP exports and routine checks, the
warm batch took 1.107 → 1.127 s wall time over 24 pairs (+2.9%,
interval −7.0% to +7.1%). Neither warm result was conclusive.

All 413 trial scores and excess vectors, 234 Newton directions and
eight control nets matched exactly. The five STEP data sections and
nine images were byte-identical. Reopened positions and normals
matched on 768² shifted grid points and 200,000 fresh rays per
window (PCG64 seed 24401 in benchmark order). The four intended
windows retained A+ and the wiper control still failed distance.

### Factoring the damping term on a rectangular scan

The band solver stabilizes each Newton step using all training rays.
For the base matrix, two small axis Grams can replace the sum over
tensor rows. Reuse the jerk matrix's sparse structure when it contains
every overlapping pole pair. Changing summation order can change the
last bits, so use the axis product only if both bounds on the original
sum round identically after damping and addition to the jerk term.
Otherwise accumulate in ray order. This check costs extra on ambiguous
inputs. Active products still use the individual rays.

Compare the pinned `--joined --polish` run with `7ca73521`. Three of
eight fits skipped the full sum, including the 145 × 145 windshield
refit. All 305 Newton matrices, right-hand sides and steps matched
exactly, as did 1,062 trial excess vectors, all five STEP data sections
and nine images. Reopened positions and normals matched on 768 × 768
cell centres and 200,000 fresh rays per window (PCG64 seed 22801).
The four intended windows kept A+ and the wiper control failed distance.

With one logical CPU and one BLAS thread, replaying the eight fits in
80 alternating warm pairs took 25.27 → 12.40 ms of median CPU time for
setup alone (53.3% less within pairs, 95% bootstrap interval 49.2–57.5%
less). The windshield refit including setup took 90.77 → 84.60 ms
(6.0% less, interval 2.0–10.3% less). The eight fits together took
185.46 → 177.55 ms (interval −8.5% to +1.4%).
In 20 more pairs, one decode, five exports and routine checks took
1.252 → 1.188 s (interval −10.0% to +2.0%). Both comparisons varied
only the system builder with the same compiled kernels. The setup
saving was clear but the full batch interval included zero.

#### Recomputing only uncertain damping entries

If the two bounds round differently, identify the corresponding pole
pairs. Both triangles share the same ray sum, even if adding the jerk
term cancels it on only one side. Form each of the two tensor weights
before multiplying them and accumulate the products in training-ray
order. Use the full sum if the dense axes do not fit the Gram workspace,
the two outer products together exceed its memory budget, or visiting
every ray for each pair would take at least as many visits as there
are nonzero tensor weights.

Against `aef714f9` on the same joined polish command, five fits that
formerly needed full sums required just 6, 16, 4, 8 and 20 distinct
pairs. The two temporary grids held 2,401 doubles each. The other
three fits needed no replay. All 295 Newton matrices, right-hand sides
and steps and 1,075 trial excess vectors matched exactly. So did the
five STEP data sections and nine PNGs. On readback, all four intended
windows stayed A+ and the wiper control still failed distance. Positions
and normals matched on 768 × 768 cell centres and 200,000 independent
random rays per window (PCG64 seed 23201).

In 80 alternating warm pairs on one logical CPU with one BLAS thread,
median CPU time for setup across the eight fits fell from 12.67 to
10.09 ms. The median within-pair saving was 20.9% (95% interval 15.8%
to 24.2%, resampling adjacent pairs of opposite order). The complete
fits including setup took 191.97 → 192.79 ms (paired change +2.8%,
interval −3.4% to +6.3%). With shared compiled kernels, one decode,
five exports and routine checks took 1.247 → 1.272 s over 20 pairs
(+0.3%, interval −7.9% to +13.8%). Only setup showed a clear saving.

### Reusing geometry on STEP readback

For one unchanged STEP shell, keep the topology, part size and face
evaluators through both grades and the deviation map. Release them after
that panel. For each join, keep both sides’ knot crossings, their common
refinement and probes for speed and weight extrema. Each grade still
counts regular sites per span, adds probes to sparse intervals and
measures the edge samples and face combs anew. Refining only the face
grid could miss a join that passes at 12 edge samples and fails at 36.

In the earlier comparison with `d53b1dd4`, the joined windshield used
282 and 295 edge sites. Per four-face window, topology walks fell from
three to one, size calculations from two to one and face evaluator
constructions from 20 to four. Across the five windows, 24 alternating
warm pairs on one logical CPU with one BLAS thread gave median times
of 155 → 113 ms for both grades and map setup on reopened shells.
STEP export and checks together took 213 → 169 ms. The full batch
with one GLB decode took 833 → 783 ms (6.0% less, 95% bootstrap interval
2.0–9.9% less, resampling adjacent pairs of opposite order).

All five STEP data sections and all four benchmark zebras matched byte
for byte. Positions and normals matched exactly on 640 × 640 independent
cell centres per window. All four joins per window still graded A+ at
72 samples per edge. The wiper control still failed the distance gate.

Compared with `1e1d6a6e` on the joined polish command, the two grades
prepared each oriented side once, cutting 80 preparations to 40 across
five windows. The windshield used 373 then 394 edge sites including
span probes. All probe parameters and detailed grades matched at
12, 36, 72, 13 and 12 stations in sequence. The retained arrays used
128–448 bytes per window. Joins that would exceed 2 MiB of arrays per
inspection are recomputed. Only an explicit `_Inspection` retains them.

Across five reopened shells on one logical CPU and one BLAS thread,
median time to construct both grids of edge parameters fell from
11.77 to 7.65 ms (200 alternating warm pairs). Both grades together
including inspection setup took 147.3 → 143.4 ms (80 pairs, paired
change −1.7%, 95% bootstrap interval −7.6% to +4.3%). The full batch
with one GLB decode took 1.074 → 1.097 s (24 pairs, +1.1%, interval
−7.6% to +4.5%). Only parameter setup showed a clear saving.

All STEP data sections and nine images matched byte for byte. Positions
and normals matched exactly on a shifted 768² grid and 200,000 fresh
rays per window (PCG64 seed 24801 in benchmark order).

### Evaluating STEP grids for validation and zebra views

Group each axis once per grid. A face whose rows and columns are
consecutive can write directly to its rectangle, even on a reversed
axis. Compute each normal there in XYZ order. Interleaved hits still
need indexed placement. A zero or nonfinite length sends the entire
rectangle through NumPy to preserve its diagnostics.

Compare the joined polish command with `434fefd5`. On the four reopened
zebra views, all 2,483,150 positions and normals matched byte for byte
in the 128 strips used by `bench/porsche_panels.py`. So did the five
STEP data sections, nine images and 35,040 withheld errors. The clean
windows kept A+ across all 16 joins and the wiper control failed distance.
The dense comparison used 768² cell centres per window. Another 200,000
fresh rays per window used PCG64 seed 24901 in benchmark order.

On one logical CPU and one BLAS thread, warm median times for the STEP
grids alone exclude source rays, stripe shading and file output. The
intervals resample adjacent pairs of opposite order together.

| Work | Pairs | Before → after | Median paired change (95% interval) | Peak traced allocation |
|---|---:|---:|---:|---:|
| Four zebra views | 32 | 476 → 172 ms | −64.5% (−66.9% to −58.2%) | 3.24 → 2.30 MB |
| Windshield, 768² points and normals | 48 | 90.3 → 35.9 ms | −58.0% (−61.3% to −55.6%) | 62.55 → 39.35 MB |
| Staggered deviation, five windows | 120 | 11.42 → 9.07 ms | −16.5% (−21.6% to −11.1%) | 1.19 → 1.19 MB |

Compilation costs time on first use. In a separate empty-cache run
the first windshield grid took 286 ms and the second 34 ms, against
82 ms for the warmed original. In 24 warm pairs the five fits with
one GLB decode, export and checks took 1.125 → 1.088 s, excluding
rendering. The batch change was inconclusive (−4.0%, interval −11.4%
to +2.3%).

### Measuring the three withheld groups

The six panel views only reorder and sign the XYZ axes. Use that
mapping to subtract each coordinate directly from the reopened grid
and reuse one scalar buffer for the squares. Add in world XYZ order
to preserve rounding at the tolerance. Keep the three p99 checks and
recover the first worst pair in group order for the report.

Against `2a487bea`, the joined polish command gave identical distances
on all 35,040 withheld rays. All five STEP data sections and nine images
matched byte for byte. The four clean windows retained A+ across 16
joins and the wiper control failed distance. Reopened points and normals
also matched at 768² cell centres and 200,000 fresh rays per window
(PCG64 seed 25001 in benchmark order).

Warm medians on one logical CPU with one BLAS thread include STEP point
evaluation and exclude source ray tracing. The 769² stress case uses
the same windshield with a denser check lattice. Peak allocations use
`tracemalloc` after preparing inputs. The 95% bootstrap intervals
resample adjacent pairs of opposite order together.

| Staggered deviation | Pairs | Before → after | Median paired change (95% interval) | Peak traced allocation |
|---|---:|---:|---:|---:|
| Five 97² lattices | 200 | 6.76 → 4.63 ms | −29.2% (−32.9% to −23.8%) | 1.19 → 0.375 MB |
| One 769² windshield lattice | 48 | 55.08 → 25.94 ms | −49.3% (−54.5% to −45.8%) | 74.46 → 22.47 MB |

Validation accounts for only a few milliseconds of the full batch.
With one decode, five fits, STEP export and checks, the 24 warm pairs
took 1.044 → 1.083 s excluding rendering. The paired change was
inconclusive (+1.6%, interval −7.2% to +9.6%).

### Scattered rays on joined STEP panels

The independent audit groups rays by face once. A stable sort keeps
each face's probes in input order. Rays on a seam still use the lower
cell. Keep the UV multiply before the division so rounding cannot
move a probe across a knot. Scattered and staggered distances share
the same XYZ calculation.

Against `06ec992d`, positions, normals and distances matched byte for
byte for the 50,000 random rays on each of the five joined polish
windows (seed 5731). The four clean windows kept A+ across 16 joins.
The wiper control still failed distance. A second check used 200,000
fresh rays per window (PCG64 seed 25101 in benchmark order).

With source hits ready, checking all 250,000 distances including STEP
evaluation and statistics took 106.88 → 85.88 ms. Peak traced allocation
fell from 5.61 to 2.41 MB. The median paired time fell 17.2% (95%
bootstrap interval 12.7–22.3% less, 64 warm pairs on one logical CPU
with one BLAS thread, resampling adjacent pairs of opposite order).

The complete five-window audit adds full-assembly ray casting and
A+ inspection on the already opened faces. Excluding plots, its median
was 421 → 389 ms. The change was inconclusive (12 pairs, −4.5% with
interval −17.5% to +6.3%). Both versions peaked at 18.0 MB. The
standard fit timer excludes this audit.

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

## From two or three concept views

```sh
loadpath views-step side.png top.png --length 120 --out body.step
loadpath views-step side.png top.png --front front.png --length 120 --out body.step
```

`viewfit.py` builds one smooth closed body from orthographic pictures on a plain background, with no mesh and
no depth to supply. The side and top outlines share the length, so height and width are both measured. The
front outline sets the section shape, and its height is an independent check: views that disagree are refused.

Measured on shaded renders of known forms, 1000 px wide (2026-12-31, 4 shared cores). "Off" is the two-way
distance to the form, mm RMS (p99). `outline-step` was given the true depth and a filled silhouette.

| Form | `outline-step`, one view | side + top | side + top + front | Class (surface suite) | Seconds |
| --- | --- | --- | --- | --- | --- |
| grip, 120 mm | 1.38 (3.96) | 0.75 (2.00) | 0.27 (0.71) | A+, A | 2-3 |
| mouse, 110 mm | 4.98 (10.9) | 2.83 (7.82) | 0.17 (0.63) | A, A | 4-5 |
| remote, 140 mm | not run | 1.77 (4.48) | 0.40 (1.80) | A, none | 4-5 |
| bottle, 150 mm | not run | 0.10 (0.18) | 0.09 (0.17) | none, none | 5 |

`python -m loadpath.evals.surfaces.run views` grades the first two. The remote and the bottle
were not used to shape the method: their sharp rims come out rounded, and the ripple this costs fails the extrema count.

### Edges and line drawings

With a front view, the outlines are also read as walls that meet in edges (`body_with_edges`), and that body is
kept when it follows the pictures closer than one smooth skin. A line drawing always goes this way.

- `drawingview.py` finds the ink outline, turns a skew sheet level, and splits the outline into lines and
  arcs with no angle chosen by hand. A corner tighter than half a stroke is sharp, a rounder one has a radius.
  Feet, buttons, cords and grooves under a twentieth of the view are left out and listed (`leftOut`).
- `drawnbody.py` makes each wall the sum of the two outlines that show it edge-on, lets the walls cut each other, and blends
  the edges drawn round: curvature continuous where one radius closes, rolling balls where unlike radii meet.
  An end that comes to a point is where two walls meet. Where a body narrows so much that the sum misses the drawing,
  its sides are scaled with the width instead (`sides`).
- `drawnround.py` takes over when the front view is a circle or an ellipse: the side view is a profile, turned exactly, with
  its corners sharp and its rounds curvature continuous. Such a drawing needs no top view. Where one long view shows the body thinner,
  a scoop is cut, and the line drawn inside the other view sets how its floor runs across (`scoops`); with no such line the drawing is refused.
  A hollow floor cannot be told from a flat one this way, flat is assumed and reported. The same turning makes a round part that stands
  on a body (`raised`: a dome, a knob), when side and front both show it and the top view has its circle.
- `drawnarm.py` takes a front view that is a circle with one or two arms sticking out: a handle, a spout. The side view of a turned body is
  its own mirror image, so what has no image there is an arm. Each arm is its side shape run across, kept inside its front view's width. Assumed and
  reported: flat sides, and a closed area inside an arm, clear of its rim, is a through hole. Under arms on both sides the body's full radius is
  taken only if its line is drawn there. Arms not opposite each other, or drawn in one view only, are refused.
- `drawnhollow.py` reads a hatched lengthwise section (`--section`): paper wider than the hatching's strips is air, and so are
  the far longer strips between shading lines beside it. On a turned body the hollow is
  turned with it, on any other it runs straight across inside the rim line of the top view. A section without hatching, one broken short, and a rim the
  top view does not show are refused.
- `viewmatch.py` uses the lines inside the views. Lines right across the side and top views say whether
  the top view is drawn end for end (refused; `--turn-top` turns it). Lines round the body count only when the side and front views
  both have them (`linesRoundMm`). Sharp edges of the solid are looked up in the ink (`innerLines`). These lines check the body; only a scoop's and a dome's shape it.

The remote above goes from 0.39 (1.74) to 0.02 (0.06) mm this way. It has unlike radii, so it is still not Class A.

Published drawings, read 2026-12-31: nineteen US design patents at 300 dpi, all printed before March 1989.
"Miss" is p99 between the drawn and the solid's outline, px, with the limit (two half strokes). The first version of this route built three.
D283,868, D283,856 and D189,373 shaped the round route, D280,452 the pointed one, D286,967, D270,602 and D279,948 the arms, D283,818, D269,127 and D278,060 the walls. The rest were run
without adjusting to them, except that D281,776 exposed a bug (steps left out one after another) D283,795 an arc read as a rounding, and D283,793 a limit taken on the wrong side of a circle. D283,773's plan is 3 % out of
round; with no other view to speak for an oval it is taken as a circle, like any two views that differ by less than 5 % (`crossCheck`).

| Design patent | Result | Miss side / top / front (limit) |
| --- | --- | --- |
| [D189,373](https://patents.google.com/patent/USD189373S/en) bottle with thumb scoops, 1960 | solid, Class A; its thread comes out as rings | 2.2 (4) / 1.3 (4) / 1.1 (4) |
| [D283,868](https://patents.google.com/patent/USD283868S/en) knife holder, 1986, two views | solid, Class A | 1.0 (5) / - / 1.1 (4) |
| [D283,856](https://patents.google.com/patent/USD283856S/en) stool, 1986, two views | solid, Class A | 1.4 (5) / - / 1.0 (5) |
| [D283,791](https://patents.google.com/patent/USD283791S/en) jar, 1986, two views | solid, Class A | 2.3 (5) / - / 1.4 (13) |
| [D283,793](https://patents.google.com/patent/USD283793S/en) shaker, 1986, two views | solid, Class A | 1.1 (5) / - / 0.7 (5) |
| [D283,773](https://patents.google.com/patent/USD283773S/en) stemmed glass, 1986, two views | solid outside only; one seam on the stem 0.002 mm open, so no grade | 3.7 (5) / - / 2.5 (4) |
| [D286,967](https://patents.google.com/patent/USD286967S/en) covered mug, 1986, two views | solid with its handle, Class A | 3.7 (5) / - / 1.7 (4) |
| [D270,602](https://patents.google.com/patent/USD270602S/en) jug, 1983, two views and a section | solid with handle and spout, hollow (walls and floor 4 mm), Class A; handle and spout are solid though the section draws both open | 3.9 (6) / - / 3.4 (5) |
| [D279,948](https://patents.google.com/patent/USD279948S/en) mug, 1985, two views | solid with its slotted handle; the handle's arc has one extremum too many for Class A; the slot runs on through the arc's ends | 2.1 (7) / - / 3.4 (5) |
| [D280,452](https://patents.google.com/patent/USD280452S/en) hand vacuum, 1985 | solid; rolling balls, one corner rough, one edge left sharp | 1.5 (4) / 2.9 (4) / 2.5 (4) |
| [D283,818](https://patents.google.com/patent/USD283818S/en) mouse, 1986 | solid; rolling balls | 3.6 (6) / 2.5 (7) / 3.9 (7) |
| [D269,127](https://patents.google.com/patent/USD269127S/en) soap bar, 1983 | solid, Class A | 2.3 (8) / 2.6 (5) / 2.1 (9) |
| [D278,060](https://patents.google.com/patent/USD278060S/en) pocket computer, 1985 | solid, Class A apart from its drawn edges | 2.5 (6) / 1.1 (7) / 4.6 (6) |
| [D280,725](https://patents.google.com/patent/USD280725S/en) cursor, 1985 | built, reported as missing the drawing: three unlike radii meet at its corners | 28.6 (4) / 39.0 (5) / 38.4 (8) |
| [D283,795](https://patents.google.com/patent/USD283795S/en) flask, 1986 | solid, Class A; its neck is turned, the clip on the cap comes out as part of it, and the shoulder shows faint facets where the drawn lines change slope | 8.5 (10) / 10.4 (16) / 5.4 (10) |
| [D284,284](https://patents.google.com/patent/USD284284S/en) mouse, 1986 | refused: heights differ 11 % once small parts are left out | |
| [D288,930](https://patents.google.com/patent/USD288930S/en) mouse with a dome, 1987 | refused: heights differ 8 %; the base agrees, the dome is drawn about 16 mm high from the side and 14 from the front | |
| [D266,730](https://patents.google.com/patent/USD266730S/en) teapot, 1982 | refused: spout and handle cover the curved body on both sides | |
| [D281,776](https://patents.google.com/patent/USD281776S/en) switch with a dome, 1985 | refused: dome still lost with the left-out steps, so heights differ | |

So no published drawing of a dome has been built yet; the dome is checked on a known form only (39.9 mm wide for 40, 9.9 high for 10).
A mug drawn in simulated ink comes back with its handle and spout within 0.3 mm in reach and width, volume within 2.5 %.
Hollows too: a cup and a dish drawn in simulated ink come back Class A, wall volume within 2 %. D270,602's is a published one (until the evening of 2026-12-31 this page called it hollow when it was not: the cut had silently done nothing, which `booleans` now catches). D283,868 has a section too, but it is broken short and is refused.

Whether the top view is the right way round was decided for four of the first nine, all four correctly as judged by eye; D280,725 has its buttons at opposite ends in the two
views and came out undetermined, just short of the bar.

Limits, in the order they will bite:

- Boxes with walls, turned bodies, and one round part on top, a handle and a spout on a round body. Round spouts and grips come out
  with flat sides; arms on a body that is not round, and round parts on an end or a side, are not read.
- A hollow needs the section view. Without one a soap dish comes out solid: its depth is in none of the three views. Walls across the length are taken as upright.
- The edge route needs a front view. A shaded picture without one still gives one smooth skin.
- Unlike radii at one corner are rolling balls, so a highlight kinks there.
- One section shape for the whole length on the smooth route. Two views alone assume an ellipse, which is where the mouse's 2.8 mm goes.
- A shaded top view drawn end for end cannot be told from the right one, and still grades A.
- These drawings are inked by draughtsmen. The rougher hand is simulated only (`evals/surfaces/views.py`, `sketch`): 1.2 px of drift, 1 degree askew.

## The camera of one shaded picture

`loadpath.viewpose.read_camera` reads where the camera stood and how long its lens was from the edges of one picture, with an
uncertainty for each number and no assumption about the form beyond square directions (boxy products) or rings about an upright
axis (round ones). `usbc_scale` turns the four corners of a USB-C opening into the picture's true scale, to 5%. A picture with neither
kind of edge is refused.

On the pictures of the one-picture benchmark (docs/ONESHOT.md; true lens 26.5 degrees across), 2026-12-31:

| Product | Height of the camera, true | read | Lens read |
|---|---|---|---|
| tinywatch | 38 | 38.03 ± 0.20 | 26.5 ± 0.3 |
| multisensor | 30 | 30.03 ± 0.05 | 26.7 ± 0.3 |
| omi, round | 35 | 33.8 ± 1.8 | 13.5 ± 17.6 |

What it does not do: a right camera does not by itself make the size right. Given to `oneview.fit_picture` as a prior, it takes the lens from 38 to 27
degrees on the multisensor and halves the time (55 to 35 s), but the body's height stays at 35.9 mm where 40.4 is true, and the
outline fits worse (p95 5.6 to 11.9 px): the wrong lens had been hiding what the form cannot draw.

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

## Parts of flats and cylinders (2026-12-22)

A part made of flats and cylinders is no longer laid with a cage: `primitiveread.py` reads its surfaces off the mesh and
`primitivesolid.py` builds the solid from them, with exact lines and circles where they meet and one spline face per
blend. A shape that is not made of them (the mouse, a creased freeform shell) is declined. Numbers:
[TRUTH-EVALS.md](development-notes/TRUTH-EVALS.md).

## Clean shells with creases (2026-12-23)

A clean mesh (a CAD export, not a generated one) whose sharp edges run in whole lines is cut along them by `creasedread.py`, and
`primitivesolid.py` gives each region one trimmed face: planes where it is flat, one cubic spline net where it is not. The skins are fitted not to
the facets but to the smooth surface they were cut from (`unfacet.py`). Sharp lines stay sharp, curved where the mesh had chords; a crease that fades out is run on to the next line, and joins that are smooth in the mesh are fitted
smooth. A rounding too tight for its region's net to follow is cut out as a strip, along the shortest line that parts it from
the calm ground. A mesh whose walls run through each other is first cut down to the solid it encloses, exactly
(`patches.crossedItself`): the button cover's do along 20 mm of one slot, 38 mm³ of it. Lines that stop short, or lie all over the mesh, mean noise: those meshes go on as below. The result carries
its Class-A grade, or why it has none (`quality.error`: a face too thin to grade), and is kept either way.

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
- Hollow parts that open through one mouth (2026-12-13; a generated pod: a shell 2 mm thick round an empty
  inside, a pipe opening into it). Every ball loses them: one that passes the mouth fills the inside as outside
  and leaves only the wall's slab; one that does not webs the part's own concavities. With no candidate kept,
  `seal` tries rooms and doors (`envelope._rooms`). Of the centres a small ball reaches from outside, those the
  ladder's largest ball does not sweep fall into pieces, each meeting that sweep across a door. A piece wider
  and deeper behind its door than that ball is a room: it is filled, and the big ball's surface closes the door.
  The door sits where the big ball's sweep ends; past it a lip thinner than the grid would be a fin outside the
  skin. A sample that bounds a filled room (`envelope.room_walls`) is buried at any depth: the inner face of a
  wall round it, a bore that opens into it. It must lie within reach of the room's centres with no source
  between them, so the outer face of the same wall still counts, however thin the wall. With nothing kept, the
  candidate that loses least is chosen from the room skins too, and `tried` lists them (`rooms`).
  On the synthetic pod (`tests/test_seal.py`: walls 2 mm, 6 mm on one side, and 20 mm on another with a 40 mm
  bore into the hollow), at pitch 5 mm and the pod's 3.95 mm limit, every ball misses. Balls to 80 mm miss by
  510-550 mm, and 120-160 mm by 78-88 mm. Rooms at 7.5 mm give genus 0, the inside and the bore filled, and the
  bosses' gap open. The p99 is 2.74 mm off the field and 3.19 mm by resurface's gate off the marched skin, with
  49% of the samples buried as the room's walls. At 8 mm nothing is kept, and the refusal names the room skin
  (5.66 mm) rather than the 96 mm ball (66 mm).

`auto` seals when the mesh is not watertight or has more than one shell (a closed skin with holes is not sealed); `--seal`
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
  gate fails (`cage.fallback`, `cage.routes`). It is also tried when the box search's estimate met the form
  but its result misses the skin it was laid on by the gate's measure. A loss over a small share of the
  surface, such as a leg or a neck, does not move an RMS estimate (a generated pod: 5.94 mm estimated, 13.0 mm
  measured, p99 89.8 mm). The result that passes the gate is kept, or else the one closer to the source. When
  neither passes, the quad_cage cage is laid again with its edges cut where its result misses the skin
  (`resurface._grown`). A round first grows the cage in place: a ring of quads is inset in the faces that
  miss, and the rest keep their faces (`resurface._inset_cage`, subdedit's edit). Only where no clean edit
  comes out is it laid afresh to a finer edge field. A fresh lay that loses a handle is drawn again with
  the next seeds (up to 4), and carries as creases the found lines its own span cannot carry smooth
  (`edge_kind` at that span). Growth stops when a cage that keeps the mesh's handles passes, at 2000 quads,
  when the field asks no more quads, or after two rounds running that are no closer, and the log says
  which. Rounds are entered in `cage.routes` with `grown: true`.
  - A pod-like box with a neck, two legs and four bosses, 3.6 mm lumps, on 4 cores: grown in place, 474 to
    564 quads in one round, p99 20.4 mm for a 23.9 mm bound, 331 s, G1 breaks 6, kinks 3, wiggle faces 63.
    Laid afresh it took two rounds to 579 quads, p99 16.0 mm, 682 s, with 25, 18 and 58. The fresh lays
    keep 12 Class-A creases to the inset cage's 1. Lines laid as creases on the inset cage put G1 back to
    25, so they are not laid there.
  - tests/test_cage_growth.py's box with a 60 mm leg, laid afresh: 64 quads lose the leg (p99 21.7 mm). Two
    rounds give 132 quads, p99 4.3 mm, with all 1714 mm of the lines taken as edges laid as creases.
- (2026-12-14) A feature lost in one place fails the gate where the p99 lets it through
  (`resurface.lost_features`, `shapeGate.features`). Samples past the bound are joined within two sample
  spacings. A region larger than lambda^2 is a lost feature: a lump's crest past the bound covers at most
  pi lambda^2 / 16, and Adler's excursion area at level u is lambda^2 / (pi u^2). lambda is the lumps'
  wavelength, read off the semivariogram of the signed miss within the bound (`lump_wavelength`; fair_fit's
  own reading, 297 mm for a 60 mm truth on the pod, is pulled by the body's lean). A pod's lost neck end
  reads 7,964 mm^2, 52.6 mm off, on a share the p99 passes.
- A found symmetry is imposed only where the whole mesh carries it (`resurface.whole_symmetries`,
  `symmetryUnheld`): the shape gate applied to the mesh's own image, tau = hypot(sqrt 2 x its noise, floor),
  a lost feature failing it. `find_symmetries` accepts a robust (partial) mirror. On the pods it returned
  x = 0, which the neck breaks, and z = 140, which the legs break; the exactly symmetric fit then made the legs
  cones and the neck's fittings blobs. Sigma is still read from every found symmetry.
- A fit that folds (fair_fit's `folds`) fails the gate: a folded limit surface bounds no solid. A pod's box
  cage (304 quads) passed at p99 13.6 mm with 2 folds, the legs spikes with a fin and 23 cm^3 of the result
  overlapping itself (winding number); the two-way distance and the lost-feature check both missed it.
- fairfit's plane hold is unchanged. Held only where every face a point's limit samples weigh in lies in
  the plane, the pod with legs at x +-150 kept its box cage (384 quads, p99 10.4 mm, 78 faces, wiggle 22),
  but the bench mouse's base held no point (its border faces are part fillet). With the mirrors fixed, the
  old rule carries the neck too: its erasure came with the imposed x mirror. On the old rule the pod's box
  cage folds at 4 faces and the quad route is kept.

  | pod, 4 cores, `check` | before (fb4fc35 + lost features) | after |
  |---|---|---|
  | neck, legs at x +-150, 4 bosses | 564 quads grown, p99 20.4, 331 s, G1 6, kink 3, wiggle 63 | box refused (folds), quad route 474, p99 11.5, 222 s, 317 faces, G1 0, kink 0, wiggle 38 |
  | neck, legs at x -100 and +250 | 1949 quads, p99 16.9, 449 s, 680 faces, G1 23, kink 21, wiggle 146 | box refused (folds), quad route 1245, p99 10.9, 203 s, 394 faces, G1 0, kink 0, wiggle 34 |

  After: two runs at once on the 4 cores (the second alone: 155 s).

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

## Coarse layout on the fine surface: `--layout` (2026-12-13)

Where the quad route's dense cage is kept over the box cage, `resurface` lays the box cage's rectangles
(8 star points) on the dense cage's limit surface S (`subdlayout.lay_on`, wired as `_layout_brep`;
`--no-layout` turns it off). Each rectangle is one B-spline fitted to the SOURCE mesh's own points, carried
into the rectangle's parameters through S's closest triangle, with knots halved where it misses most until
it reads the points as well as S does (p99): the fewest poles that keep S's accuracy. It is kept when the
faces sew into a valid solid whose source p99 is no worse than S's plus the tolerance; else today's export
runs and `patches.coarseLayout` says why. Its Class-A check grades each iso-curve's comb less S's comb
(`classa.check(form=MeshForm(...))`).

Since 2026-12-14 it is also kept only when its STEP file reads back valid (`_brep_faults` names what BRepCheck
finds on each failing face: wire statuses, edges, tolerance, self-intersection) and, with `check`, when it
fails no more of its area on the Class-A check than the lines layout built beside it (`_failing_share`:
wiggling faces and faces beside a G0, G1 or stripe break that is not a crease). Otherwise the lines layout
is delivered and `patches.coarseLayout.refused` says why. A generated pod came out as 6 faces of 11,400
poles, valid in memory, with face 3 (0.33 m^2) invalid on read-back though its wires passed, every face
wiggling, the legs gone and a needle at the pipe end, against 69 wiggling faces of the lines layout's 809.
Not reproduced here: with its mirrors held only where the whole mesh carries them, the pods keep the box
cage or refuse the layout ("two layout paths cannot be laid apart"). The coarse layout came in with #54.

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

A closed line network as the layout: `subdlayout.lay_network(fine, network, tol, source=)` lays each region
of a `linenet.to_json` network on S the same way (each segment routed on S inside a corridor round its
polyline; segments that follow each other along a region's side fitted as one curve, so the faces on both
sides share it; opposite sides may hold different segment counts). A side may only run straight through its
T-points: one that turns there by more than the crease angle (10 degrees) is no one G1 curve, and the region
is left out. On the 2026-12-14 networks that is most of each body (turn over 10 mm chords; per-region lists
(working files, not in this repo)):

| network | regions | regions with a side turning > 10 / > 45 degrees | share of their area | laid | s |
|---|---|---|---|---|---|
| CarConcept body | 97 | 81 / 59 | 97 % / 85 % | 17 faces, 2 % of S | 15 |
| Tripo truck body | 79 | 62 / 44 | 90 % / 73 % | 18 faces, 10 % of S | 18 |
| Porsche Mission X skin | 107 | 83 / 62 | 94 % / 86 % | 22 faces, 5 % of S | 17 |

Four corners chosen as the sharpest-turning junctions leave the other turns on the sides, so most regions
are five- to eight-sided in shape. A tensor face cannot follow a side that kinks; such regions need the
turns as corners and the n-sided regions cut into four-sided ones (or one face trimmed by its lines).

Second networks (curvenet, 2026-12-14 04:10Z: every kink past 10 degrees a corner, n-gons split into n quads
from the centre; car 474 regions, truck 514, Porsche 677). Side joins are now judged by curvenet's own kink
measure (turn over 10 mm chords less half the turn over 20 mm, both inside the segments). Most regions that
still do not lay are at split centres where two spokes leave within 15 degrees of each other (car 74 nodes,
truck 111, Porsche 122): there is no room for two paths of S's 0.8 mm edges between them, and those segments
are left out with their regions. Laid faces fit (median face p99 to the source 0.07 mm past S's own miss)
but every one of them fails the wiggle check, and some folded maps fly off:

| network v2 | faces laid of regions | poles | wiggle | G1 fails | lay s |
|---|---|---|---|---|---|
| CarConcept body | 191 / 474 (35 % of S) | 87k | 191 / 191 | 24 / 222 edges | 160 |
| Tripo truck body | 149 / 514 (22 % of S) | 95k | 149 / 149 | 15 / 148 edges | 228 |
| Porsche Mission X skin | 146 / 677 (17 % of S) | 65k | 146 / 146 | 4 / 122 edges | 337 |

## Curves first: where a face has to end (2026-12-14, `curvenet.py`, `imagelines.py`)

Why the six coarse-layout faces of the car fail the wiggle check (18-26 significant curvature extrema on an
iso-curve, limit 2-5): the surface itself ripples (its mean curvature turns ~100 times along one long
iso-curve), and fairing cannot take it out. Fitting every iso-section of those faces with the fairest cubic
within +-0.15 to 0.3 mm of it (least integrated squared third derivative, squared excess past the band)
removed about 30 % of the extrema and no face passed: the sections cross crisp lines (arch flares, sill,
shoulder, fascia edges), and a fair curve forced over a crisp line rings on both sides of it. A face has to
end at such a line.

`curvenet.character_lines(mesh, band)` finds the lines by that test: the mesh cut by three families of planes
(its principal axes, one every size/120), each section cut at its creases (a turn of 10 degrees, classa's
crease angle, within one plane spacing, read on both the samples and the fair curve) and then wherever the
fairest curve within the band still has more curvature extrema than an open Class-A iso-curve may have;
cuts that repeat on 4 neighbouring planes are a line, and each line is faired the same way. A box gives its
12 edges exactly (tests/test_curvenet.py).

| model (sealed skin, band) | sections | lines (creases) | s |
|---|---|---|---|
| CarConcept body (0.14 mm) | 316 | 180 (180) | 33 |
| Tripo truck body (0.17 mm = 2.58 sigma) | 302 | 156 (156) | 33 |
| Porsche Mission X skin (0.025 mm) | 354 | 194 (194) | 33 |

Pictures: (working files, not in this repo) On the car the lines are the arch flares (in pairs, one at
each edge of the flare's round), sill, roof and hood edges and fascia edges; on the truck also the belt line,
window frames and the spare wheel.

Faces between the lines, first measurement (car, lines at a 0.4 mm band, the noise's p99): a region closed
by lines and fitted as one band-faired height field (0.4 mm) has 1-6 extrema on most small regions (11 on
two), against 18-26 on the layout faces. The network does not close yet: 52 regions, one of them 65 % of
the body, because lines end short of each other. Next: a closed network (lines ending on lines) as the
patch layout, so each face is skinned between faired curves.

`linenet.build(mesh, lines)` closes them (lines laid as paths on the skin, an end that meets no line carried
on along its tangent for at most the line's own length, dangling ends pruned, regions with several boundary
loops cut between them) and `linenet.to_json` gives four corners per region (the sharpest-turning
junctions; the rest stay T-junctions on the sides): car 97 regions, truck 79, Porsche 107, ~15 s
((working files, not in this repo)). Fitting each closed region of the car as one
band-faired height field: median ~10 extrema at a 0.4 mm band, ~5 at 1 mm (18-26 on the layout faces):
better, not a pass. The fits sit on the band over most of their samples, so the sealed skin's lumps,
not the lines, now set the count; the strips between paired lines (the rounds) are their own thin regions.

`imagelines.image_lines(mesh, images)` reads lines from concept pictures with no marks: a foreground mask
that keeps a soft cast shadow out, colour-gradient edges above the picture's own gradient noise, the
sharpness of each edge against the silhouette's blur (a crease is as sharp as the blur, a round is wider:
its radius from the excess width and the camera scale), then `viewlines` puts them on the mesh and lines
seen from two views are kept with a higher confidence. On the Tripo truck's four renders: camera fits 9-15 px
(5-7 mm), 176 lines; 94 of them lie within two plane spacings (11 mm) of a curvenet line of the body skin.
The rest are mostly reflections on the photoreal paint, the wheels and the roof rack: a render's highlight
edge reads as a line, so a picture line needs the mesh's confirmation before it is held.

### Hard-band face fit, and where the wiggle really comes from (2026-12-14, `bandfit.py`)

`bandfit.fair_face(surface, samples, band)`: the fairest face (third-difference energy on the poles) whose every sample stays within +-band along the face normal, the two outer pole rows held, solved as a convex QP by ADMM (OSQP splitting, adaptive rho). Band = noise p99 (2.576 x resurface's sigma; car 0.39 mm). 1-10 s a face (200 s for a 9k-pole whole side). Not wired into `resurface`: it does not pass the wiggle check yet, for a reason outside the interior.

| CarConcept, band 0.39 mm | faces | extrema per face (median) before -> after | source p99 |
|---|---|---|---|
| six-face box layout | 6 | 20-27 -> 20-25 (same at a 5 mm band) | 0.49 -> about equal |
| laid on the linenet network | 189 | 15 -> 14 (13 with the interior entirely free) | 0.86 -> 0.66 (offset) |
| same, lines band-faired first | 181 | 14 -> 14 | |

What the check reads: the face edges as space curves are fair (median 2 extrema, 55% pass), but the normal curvature along the same edges has a median of 8 (14 of 756 sides pass), because the held G1 ribbon row is built from S's normal field, which carries S's span ripple. Band-fairing the network lines in 1D works (segments with at most 2 extrema: car 79 -> 349 of 454, truck 121 -> 368 of 577, Porsche 66 -> 262 of 481), but the layout re-fits each line to S's paths and its ribbon to S's normals, so it does not reach the faces. Later the same day this was ruled out too (faired ribbon normals: 13 -> 13). The cause is the source fit's knot halving, which chases the source's own lumps. The same network laid on S's fit gives plane sections a median of 2 extrema (60% pass, against 8%), iso-curves 7, and a per-face source p99 of 0.75 mm. `fair_face` on top of that changes nothing, because most samples already miss by more than the band. What remains is the face parameterisation (pinches and uneven speed along the sides), which is the layout's job. Calibration of `classa` wiggle: an analytic crown-and-shoulder B-spline passes, a 10 um ripple at 40 mm passes and a 50 um one fails. On the Flipper One B.1 designer STEP, 49 of 68 freeform blends pass and 13 of the 19 failures sit at 3 extrema. The metric is sound.

## Exit codes of `loadpath resurface`

0: a valid closed solid that kept the source's shape. 1: the solid is not valid or has free edges. 2: no result
(the error is in the JSON; a seal that lost the shape stops here, before fitting, and its numbers are in the
`.json` beside the STEP's path under `seal`). 3: the shape gate failed, the result lost part of the source; the JSON carries
`"ok": false` and `"failed"`, and one line goes to stderr. The Class-A grade (`quality`) is not an exit code.

Every mesh file the package reads (study mesh shapes, MCP, the CLI's part loads, interface sources) is welded by
position (`exterior.load_mesh`), so a glTF's or an OBJ's UV and normal splits are not read as shells.

## Not there yet

- Alias-editable Class A (a few hundred untrimmed patches on the character lines, G2, accuracy gate) is tracked in [issue #64](https://github.com/connorwhite-online/loadpath/issues/64).
- REAL MESHES (2026-12-12, (working files, not in this repo), seven free artist meshes wrapped to one skin): the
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

### Repeatability of registered fusion

`python -m loadpath.benchmarks.fusion_trials out` registers three disjoint
batches per form (seeds 0–4, 5–9 and 10–14). Each batch has one fixed
anchor and four randomly oriented 5° pose errors with up to 5 mm translation
per axis. Assume common scale, a single closed skin and similar proportions.
Stream pseudonormal signed distances into one 1 mm grid and keep the largest
component. The one-input control uses the same remeshing as the averages.

The following sensitivity check uses a different filter from the two-octave
score above. Subtract Gaussian averages at widths λ/(2π) and λ/π on 6,000
clean surface points, where λ is the generator's ripple wavelength.
Take RMS within each batch, then the arithmetic mean across batches.

| Form | One input mm | Three mm | Five mm | Two-way distance RMS, one → five mm |
|---|---:|---:|---:|---:|
| Mouse | 0.110 | 0.067 | 0.053 | 0.305 → 0.145 |
| Bottle | 0.165 | 0.097 | 0.076 | 0.525 → 0.225 |
| Remote | 0.151 | 0.093 | 0.077 | 0.422 → 0.223 |

Ripple RMS, two-way RMS and p99 all decreased at each step in all nine
batches. Registration plus fusion averaged 15, 36 and 3 seconds per
five-input batch respectively on a shared CPU. The same generator makes
all inputs. Real exports may share bias or disagree on feature layout.

### Predict individual nets at sites chosen on the noisy mesh

`python -m loadpath.benchmarks.local_prior out` samples 64 sites per mesh.
It keeps visible low-slope 24 mm squares, predicts the non-affine part of a
4 × 4 bicubic net from 13 × 13 measurements and scores between the stations.
Train on seeds 0–3 of two products. Test on seeds 4–5 of the excluded product.

| Product | Accepted test sites / 128 | Quadratic RMS mm | Prior RMS mm |
|---|---:|---:|---:|
| Mouse | 47 | 0.197 | 0.193 |
| Bottle | 69 | 0.230 | 0.230 |
| Remote | 27 | 0.173 | 0.164 |

The 208 weights took 8–12 ms per fold after 36 s of CPU preparation in
one run. A plane still beat the prior on the remote at 0.137 mm. With only
three parent designs, overlapping samples and 143/384 accepted test sites,
the small improvements give little evidence for scaling. No external data
entered the fit.

For scope, 500 usable parts × four seeds × 24 accepted patches would
produce 48,000 pairs. Allow 93 MB for two 13 × 13 grids and one 12 × 12
test grid per pair at float32. At 0.5–2 s per degraded mesh plus an assumed
2–20 s per part for STEP import and checks, allow 0.6–3.9 serial CPU hours
before manual review. This is a planning estimate for the linear model.

### STEP sources for screening

The following deposits declare [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
in their published metadata. Keep author credits, DOI, licence and changes
with each example. Verify archive-level exceptions before ingest. No files
from these collections entered the experiment.

| Deposit | Scope |
|---|---|
| [FilletRec](https://doi.org/10.21227/zat5-6d83), Gao | 4,486 STEP parts with labelled fillets. Check archive access before planning a pilot. |
| [ParaturboCAD](https://doi.org/10.5281/zenodo.11352178), Massoudi et al. | Related STEP and STL compressor assemblies for a curved-part test. Group repeated components together. |
| [HybridCAD](https://doi.org/10.5281/zenodo.14039055), Chen and Khan | 8,938 synthetic machining models. Check overlap with MFCAD++ before splitting by family. |
| [MFCAD++](https://doi.org/10.17034/d1fec5a0-8c10-4630-b02e-b92dc81df823), Colligan et al. | 59,665 synthetic machining parts with labelled faces |
| [CADSynth](https://doi.org/10.57760/sciencedb.17011), Zhang et al. | 100,000 synthetic labelled solids |
| [A Synthetic CAD Models Dataset for Deep Learning](https://doi.org/10.57760/sciencedb.13446), Zhang et al. | One million STEP models with modelling history. Check overlap with CADSynth. |
| [Automotive feature lines](https://doi.org/10.5281/zenodo.25150721), Montalvá-Colomer | 260 STEP entries in 65 groups of four variants. Extruded feature profiles for testing reflections. |
| [U-Channel](https://doi.org/10.5281/zenodo.15327950), Lehrer et al. | 2,533 geometries from four parametric models. Hold out entire templates. |
| [Multi-feature parts](https://doi.org/10.5281/zenodo.17035762), Schmitz et al. | 10 STEP files. Parts 7, 9 and 10 reopened as valid, with six ruled degree 5 × 1 splines among 82 faces. |
| [Aerospace sheet metal](https://doi.org/10.5281/zenodo.6970030), Ghaffarishahri et al. | 26 models for testing bends and ruled patches |

These are stronger sources of analytic patches than sculpted consumer
skins. Screen for usable topology, smooth spans and duplicate families
before assigning a training budget. Exclude [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/LICENSE.md)
from commercial use under its research-only terms.

### Predict a cage within a known product family

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.control_prior --out prior
```

`control_prior` predicts a complete fixed-topology subdivision cage
from 32 mesh quantiles. It assumes known axes and family. Each family
uses 12 training shapes and four new test shapes at 1.25 mm pitch,
including one canonical test. Clean labels and the direct baseline use
six iterations of `subd.fit_cage`. The regression improved on the direct
fit on all 12 tests, reducing pooled two-way RMS from 0.288 to 0.222 mm.
The mouse, bottle and remote nets
have 210, 258 and 162 control points respectively. Predicting a cage took
6.5 ms median CPU time. A separate 41 × 17 check on the seed 12 remote
found 0.410 mm peak-to-valley departure from a plane on the top. This test establishes
neither generalization to other families nor a Class A result.

Two further STEP sources have explicit synthetic data grants.
[Autodesk Zero-to-CAD 100K](https://huggingface.co/datasets/ADSKAILab/Zero-To-CAD-100k/blob/48bcf0a8c6fbfb47a27f5662007c24dff8d754ae/README.md)
uses Apache 2.0. [Ayt1da's 22,800 tube solids](https://huggingface.co/datasets/Ayt1da/tube-cad-synthetic/blob/b05962f1bcbdb1551a31c864bab67482c737fe59/docs/DATASET_DETAILS.md)
use CC0. Both need an audit for suitable smooth faces. At an assumed
0.1–0.5 accepted faces per solid, 10,000 faces would need 20,000–100,000
solids. At 0.5–5 CPU seconds per solid that is 3–139 CPU hours of preparation.
At four degradations per face and 30 epochs, 200–2,000 examples per second
would take 10–100 GPU minutes. These are planning estimates. The pilot
used only the local synthetic generator on CPU.
