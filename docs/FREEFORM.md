# Freeform surfacing: a skin drawn from curves, checked before anyone looks

A product's outside starts as curves: a few sections across it, the
silhouettes it shows from the front, side and top, a part line. A
surfacing package builds the skin through them. Built instead from boxes,
cylinders and fillets, or from blended distance fields, the skin picks up
what nobody drew: a lump where two blends overlap, a phantom ridge where
one blend runs into another, a flat spot where a fillet runs out. Then the
loop is a person spotting each flaw in a render.

Three modules close that loop in code, on OpenCascade (`pip install
"loadpath[step,surface]"`):

| Module | Does |
|---|---|
| `loadpath.surfacing` | builds surfaces from curves |
| `loadpath.surfacequality` | measures how fair they are |
| `loadpath.sketchmatch` | measures them against the designer's sketches, in mm |

## Surfacing

```python
from loadpath import surfacing as S

c = S.fit_curve(points, closed=True)              # C2, periodic; pencil wobble smoothed
s = S.fit_surface(grid, poles=(20, 10), uperiodic=True)
p = S.fair_patch((x0, x1), (z0, z1), pins, soft=soft)   # the fairest height field through pins
L = S.loft(sections, rails=[silhouette])          # sections warped onto rails, Gordon surface
cap, err = S.cap([(edge, neighbour_face, "G2")])  # N-sided patch carrying its neighbours' curvature
b = S.blend((face_a, edge_a), (face_b, edge_b))   # G2 across a gap; lead=0.7 turns sooner
a2, bl, b2 = S.fillet(face_a, face_b, 3.0)        # two crossing faces, cut back and blended G2
holed = S.cut(face, loop)                         # an opening, its edge on the surface
s2 = S.edit(s, [(0.5, 0.5, (0, 3, 0))], freeze=3) # pull a handle; the surface stays fair
solid = S.sew_solid([L.face(), cap, ...])
S.write_step(solid, "skin.step")                  # opens in Fusion, Rhino, SolidWorks
f = S.sdf(solid, pitch=0.4)                       # exact signed distance, for field pipelines
```

- **One surface, no seams.** `fit_surface`, `network` and `fair_patch`
  each make one B-spline surface, C2 inside. A region that has to carry
  curvature across (a sweep up to a plateau, a grip into a head) is best
  built as one surface: there is then no edge to break.
- **Body panels.** For shallow panels on a uniform grid, use
  `S.fit_panel(grid, rms_tolerance=0.25, poles=(12, 12))` or set
  `"rmsTolerance": 0.25` on a freeform `points` surface without `fair` or `tolerance`.
  This minimizes the integrated squared third derivatives, scaled by the
  measured lengths of the two spans. A quadratic crown is free of that
  penalty. The default degree is three. For a quintic panel, pass
  `degree=5` or set `"degree": 5` on the grid. Each axis needs more poles
  than the degree and at least as many samples as poles.
  If even the least-squares fit exceeds the budget, the call raises with
  the achievable RMS. Read `.fit` for RMS
  and maximum 3D sample errors in mm. The budget only covers corresponding
  grid points. Check between samples and grade the reopened STEP separately.
  For a local error limit, add `"maxDeviation": 0.5` alongside
  `"rmsTolerance": 0.25` on a grid with jerk energy. The solver backs
  off smoothing to meet both limits at the sampled points by default.
  For quintics, `"peakMethod": "project"` corrects the largest errors locally.
  On small quintic nets, `"peakMethod": "fair"` solves for smoothness under
  both limits together. It can spend more of the RMS budget. Inspect
  `maxDeviation` and `maxDeviationLimit` in the result.
  With `"peakMethod": "fair"` or `"project"`, use `"peakSamples"` for extra rows of
  `[u, v, x, y, z]` between grid points. Parameters run from 0 to 1.
  For `"project"`, the grid must be rectangular in XY and the extra
  XY coordinates must match the linear mapping from the supplied UV.
  These measurements in mm count towards the maximum error only.
  See the [Porsche zebra comparison](CLASS-A.md#porsche-panel-comparison).
  For periodic or custom grid parameters use
  `S.fit_surface(grid, degree=5, energy="jerk", rms_tolerance=0.25)`.
  The RMS mode of `fit_surface` overrides `fair`, keeps the pole count
  fixed and accepts either `"bending"` or `"jerk"` as the energy.
- **Fair by construction.** The default fit minimizes the surface's bending
  energy (thin plate) against the points it has to meet. `fair_patch` is
  the variational patch: pinned flat where a plateau is, held softly to a
  body away from it, and nothing else. The sweep between is the
  minimum-bending surface, so it has no ridge or dip nobody asked for.
- **Lofts with rails.** `loft` resamples each section by arc length from
  a common start (so the surface does not twist), warps it smoothly round
  its loop until it meets every rail, then surfaces the network of sections
  and rails as a Gordon surface (S = Lu + Lv - T), which interpolates every
  curve.
- **Fills, to G2.** `cap` (and `fill` with "G2") closes an N-sided
  boundary with one trimmed B-spline surface that shares each neighbour's
  position, tangent plane and curvature across the edge. It is the fairest
  such surface, free in all three coordinates, so a tube's end closes as a
  dome. G0 and G1 fills still go to OpenCascade's `BRepFill_Filling`, which
  cannot hold a bounded edge G2.
- **Blends, to G2.** `blend((face_a, edge_a), (face_b, edge_b))` is one
  surface across a gap. Every section leaves face a as that face's own
  curve would and arrives on face b the same way. How far each face's shape
  reaches into the blend (the lead) is the length that changes the
  section's curvature least. `lead` scales it, per side.
- **Fillets that carry curvature.** `fillet(face_a, face_b, radius)` takes
  two faces that cross, cuts each back to the radius from the other's
  surface (`setback`: the face's intersection with the other's offset, so
  the new edge lies on the face exactly) and lays a `blend` across. A
  rolling-ball fillet is an arc, tangent with a curvature jump where it
  starts; this leaves each face with that face's own curvature.
- **Openings.** `cut(face, loop)` cuts an opening along a curve projected
  onto the face, so the new edge lies on the surface exactly, ready for
  `blend` or `cap`. `hole_edges` lists them.
- **Edits.** `edit(surface, moves, hold, freeze)` moves a surface by
  handles with the fairest displacement that does it: a pulled point takes
  a smooth swell with it and no ripple. `freeze=3` leaves the three pole
  rows along each side alone, so joins keep their G2.
- **Two meanings of fair.** `energy="bending"` is the thin plate.
  `energy="jerk"` is the least change of curvature: a sweep leaves a flat
  plateau with its curvature growing from zero (peak curvature a third
  lower, its rate of change a fifth, in the test), and it is what a G2
  constraint needs. A thin plate's curvature is free to jump where a
  constraint ends, so it cannot hold one.
- **Into fields.** `sdf` turns a closed B-rep into a signed distance that
  is exact within a band of the skin. A field model (cuts, shells, halves,
  ducts) then runs unchanged on a surfaced skin, and blends between exact
  fields come out even.

## Porsche 911 Carrera 4S zebra comparison

This test uses the freeform document defaults for the baseline and
compares two RMS budgets. For the denser Python API benchmark with
16 × 16 poles, see [Class A](CLASS-A.md#porsche-panel-benchmark).

Download the [PlayCanvas GLB](https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb)
and run with the surface and render extras, trimesh 5 and DracoPy installed.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche porsche-911-carrera-4s.glb --out checks
```

The benchmark writes STEP patches, a zebra comparison and `results.json`.
Each of four panel interiors (roof, hood, windshield and rear glass) uses
a 17 × 17 fit grid and the remaining 800 points of a 33 × 33 grid for
evaluation. Distances compare the fitted grid to the triangulated model.
The Class A checks run on the reopened STEP faces. These open patches
test ripple only. They have no shared seams to grade.

| 12 × 12 poles | Withheld RMS (mm) | Withheld max (mm) | Pass at 12 × 12 | Pass at 36 × 36 |
|---|---:|---:|---:|---:|
| Freeform default | 0.140 | 0.605 | 1/4 | 0/4 |
| Same training RMS per panel | 0.136 | 0.682 | 3/4 | 1/4 |
| 0.25 mm RMS budget | 0.221 | 0.990 | 4/4 | 4/4 |

At matched training RMS, curvature variation (`cvEnergy`, 36 × 36)
fell by 63–91% per panel. Only the hood passed the dense check.
Times in the JSON are medians of seven warm calls per panel, excluding
file I/O, sampling and rendering.

Use `surfacequality.zebra_surface(surface, camera)` on one regular
untrimmed surface or `surfacequality.zebra_surfaces(patches, camera)`
on a flat list of patches. By default the renderer interpolates the
unit normals at the tessellation vertices. For a closer look at a
reflection, pass `spline_normals=True` to either function.

```python
image = surfacequality.zebra_surfaces(
    patches, camera, stripes=64, n=(81, 81), spline_normals=True)
```

This mode interpolates the visible triangle's parameters with perspective
correction, then evaluates both spline tangents at each pixel. It costs
more per visible pixel and can show slope changes between vertex samples.
For unweighted splines, the renderer uses only the local control points
that influence each pixel. The first call can take longer while Numba
compiles this calculation. Weighted NURBS retain the batched evaluator.
Each side of a sharp knot keeps its own limiting normal. The triangle
grid still determines visibility, depth and the mapping from screen
coordinates to surface parameters. Increase `n` to check silhouettes and
use matching edge knots and sampling to avoid cracks between patches.

A small change of slope can disappear inside a dark or bright stripe.
Use `zebra_sweep` to slide one full period of the pattern across the
patches with the camera and light axis fixed. The iterator computes
visibility, normals and reflection angles once and yields independent
RGB images. The first frame matches `zebra_surfaces`. The last stops
one step short of repeating the first so the sequence can loop.

```python
from PIL import Image

frames = surfacequality.zebra_sweep(
    patches, camera, frames=36, stripes=64, n=(81, 81), spline_normals=True)
for i, rgb in enumerate(frames):
    Image.fromarray(rgb).save(f"zebra-{i:02d}.png")
```

For a single patch, pass `[surface]`. To reproduce frame `i` in a still,
set `phase=2 * np.pi * i / 36` on `zebra_surface` or `zebra_surfaces`.
`zebra_image` accepts the same phase in radians for a mesh comparison.
Changing the phase moves the stripe edges without changing the geometry
or its continuity grade.

To inspect the same view under crossing lights, add
`axes=[(1, 0, 0), (0, 1, 0)]` to the sweep above. This yields 36 frames
along the world X axis, then 36 along Y. Use `frames=1` for one still per
direction as the light rotates. The camera and patches stay fixed, even
for perspective views with overlapping patches. The iterator keeps three
extra float64 ray components per visible sample and computes one light's
stripe pattern at a time.

For repeated inspections, prepare a `ZebraView` once. Jump to any phase
in radians or switch stripe density and light direction while reusing
the same visible samples and reflected rays.

```python
view = surfacequality.ZebraView(patches, camera, ray_steps=2, supersample=2)
detail = view.image(stripes=180, phase=0.3)
for stripes in (45, 90, 180):
    frames = view.sweep(36, stripes=stripes, axes=[(1, 0, 0), (0, 1, 0)])
    for i, rgb in enumerate(frames):
        Image.fromarray(rgb).save(f"zebra-{stripes}-{i:02d}.png")
```

For a phase slider, call `view.image(stripes=180, phase=radians)` on
each change. The view keeps three ray components and the last light's
angle per visible sample, plus coverage. On a second still at the same
light and density, large views can index the stripe pattern with two
more bytes per sample. Samples near a gray-level transition still use
the original angles. Changing the light or density replaces the index.
Build a new view after changing the patches, camera, sampling or
background. For a single sweep, `zebra_sweep` can free the rays earlier.

For a triangle mesh, prepare the same controls with `ZebraView.from_mesh`.
It uses the same sampling and vertex normals as `zebra_image`. The default
two smoothing passes run once when building the view. Set `smooth=0` to
inspect the original vertex normals.

```python
view = surfacequality.ZebraView.from_mesh(mesh, camera, smooth=0, supersample=2)
still = view.image(stripes=24, phase=0.3)
frames = view.sweep(24, stripes=24, axes=[camera.right, camera.up])
```

Rebuild the view after editing the mesh or changing the smoothing count.
For a single mesh still, `zebra_image` avoids storing rays for later use.

When fine stripes flicker or break into steps, try `supersample=2` on
`zebra_image` or `ZebraView.from_mesh` for meshes, or on `zebra_surface`,
`zebra_surfaces` or `zebra_sweep` for patches. The default is one ray at
the pixel centre. A value of 2 shades a 2 × 2 grid per pixel and
averages the resulting RGB bytes, including the background at silhouettes.
The output size and camera framing stay fixed. A sweep shares the sample
rays across lights and frames. Ray count and sample storage grow with the
square of the setting. Check narrow creases at higher image resolution
as well, since averaging can hide features smaller than a pixel.

For edges nearly parallel to the image axes, try `sample_pattern="rotated"`
with `supersample=2`. The four rays then occupy four distinct horizontal
and vertical positions per pixel. A vertical edge one quarter of the
way across a pixel covers one ray. The default `sample_pattern="grid"`
uses two rows and two columns at this setting. Both patterns use the
same number of rays. Narrow diagonal stripes can favour the regular
grid, so inspect both patterns if a stripe appears to break.

Add `--joins` to generate `joins.png`, `joins.json` and paired STEP files.
The benchmark splits each panel down the middle and fits each half
independently using a 9 × 17 training grid, 9 × 12 poles and the specified
RMS budget before matching. These are test seams inside the four crops.
G2 and C3 use the same cubic fits. A third run raises the degree to five
at the same pole count, then applies C3. The JSON separates the time to
fit both halves from the time for `match_all` including its in-memory
checks. It reports the reopened STEP grade at 64 edge samples and a
36 × 36 face grid. The chart shows the centre section. The reported
comb angle is the worst sampled anywhere along the seam.

| Match | Reopened grade | Worst comb kink | Withheld RMS (mm) | Largest measured move (mm) |
|---|---|---:|---:|---:|
| Cubic G2 | 4/4 A | 59.58° | 0.228 | 0.143 |
| Cubic [C3](SURFACE-EDIT.md#c3-on-aligned-patch-grids) | 4/4 A+ | < 0.0001° | 0.228 | 0.343 |
| Quintic C3 | 4/4 A+ | < 0.0001° | 0.228 | 0.282 |

These results use the default 0.25 mm budget. RMS pools the 3,200
withheld points. Maximum error was 1.017 mm for both cubic fits and
1.022 mm for quintic. Simple knots inside each quintic panel keep C4
continuity. Compared with cubic C3, the mean curvature variation energy
of the two reopened faces fell by 53% on the roof, 6% on the hood,
26% on the windshield and 53% on the rear glass. Use
`surfacing.fit_panel(points, 0.25, poles=(9, 12), degree=5)` for each half,
then `surfaceedit.match_all([[left], [right]], "C3")` for the join.

## From a document

An agent that writes JSON, not Python, gives the same steps as a document
(`loadpath schema freeform`; MCP `loadpath_freeform`):

```
loadpath freeform examples/freeform/pod.json --out out/pod
```

`surfaces` names each `loft` through sections (a list of points or a ring
`{centre, radii, x, y, exponent}`), grid of `points`, `flat`, `nurbs` patch
or `revolve` surface. `steps` then run in order, each one of `cut` (an
opening along a loop), `fillet` (two crossing surfaces), `blend` (across
the gap between two open edges), `cap` (a loop of open edges closed by one
patch), `refine` (knot insertion) and `edit` (handles). An open edge is named by
a point near it (`{"surface": "body", "edge": [0, -10, 0]}` is the body's
open end nearest that point), so a document survives a change of section
count or pole count. Joins are G2 unless a step says otherwise.

For a fixed pole count and a uniform parameter-space penalty, use
`S.fit_surface(grid, degree=5, energy="jerk", rms_tolerance=0.1)`.
This minimizes integrated squared third derivatives in normalized U and V
within a 0.1 mm grid RMS budget. The quintic requires at least six poles
per direction and at least as many independent stations as poles.
The freeform JSON option `rmsTolerance` defaults to the span-scaled cubic
`fit_panel` described above. Set `"degree": 5` for its quintic variant.
An explicit `"energy": "bending"` uses the grid parameterization of
`fit_surface` instead. Both report RMS and maximum errors in mm.
A local peak can exceed the RMS budget.

Run `python -m loadpath.benchmarks.porsche_paint porsche.glb --out panels`
with the [pinned 911](https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb)
by Karol Miklas (CC BY-SA 4.0). Each 16 × 16 pole net fits 33 × 33 paint
samples. After STEP import the benchmark projects 1,024 unseen cell centres
and grades each face on 12 × 12 and 36 × 36 grids. The roof, hood and side
interiors exercise curvature variation. These isolated faces have no
joins to test. Cold timings include building a fresh basis and the warm
median reuses it. Both exclude file I/O and inspection.

Out: `<name>.step`, `.stl`, `<name>-joins.png` (the close-up sheet below)
and `<name>.json`: what each step measured (gap mm, tangent degrees,
curvature jump 1/mm), every join graded, and `closed`. The pod document
builds the eight-face solid of the example below in 10 s, all seven joins
graded curvature.

### Exact curves and NURBS

```sh
loadpath freeform examples/freeform/o-ring.json --out out/ring
```

This 16 mm bore O-ring closes as a single rational face. A 2 mm radius
circle centred 10 mm from the rotation axis gives a 4 mm round section.
The test reopens the STEP solid and measures section radii between knots.
When there are no shared edges, the inspection sheet shows the entire
shape shaded and striped. STEP readers may represent the closed seams as
periodic. Edit the control net before export in that case.

```python
from loadpath import surfacing as S

profile = S.arc([10, 0, 0], 2, y=[0, 0, 1])
ring = S.revolve(profile)
solid = S.sew_solid([ring])
S.write_step(solid, "o-ring.step")
```

In JSON, `revolve.profile` accepts a circle or ellipse (`centre` and
`radii`, optionally `x`, `y`, `start`, `angle`) or a curve with `poles`,
`degree`, `knots` and `weights`. The JSON arc profile defaults to the XZ
plane. Python's standalone `S.arc` defaults to XY. The rotation axis
defaults to +Z through the origin. Set `revolve.axis` and `revolve.origin`
to change it. All angles are signed radians. Both the profile arc and the
revolution default to one full turn. Check the profile for overlap with
its rotated copies, especially if it crosses the axis.

For a control net, supply Cartesian poles indexed by u then v. This
quarter cylinder has radius 3 mm, length 4 mm, and an axial knot at 0.2.

```json
{
  "surfaces": {
    "shell": {
      "nurbs": {
        "udeg": 2, "vdeg": 1,
        "vknots": [0, 0, 0.2, 1, 1],
        "poles": [
          [[3,0,0], [3,0,1], [3,0,4]],
          [[3,3,0], [3,3,1], [3,3,4]],
          [[0,3,0], [0,3,1], [0,3,4]]
        ],
        "weights": [[1,1,1], [0.7071067811865476,0.7071067811865476,0.7071067811865476], [1,1,1]]
      }
    }
  }
}
```

`S.Surface` accepts the same fields. Each degree defaults to 3 and must
be less than the corresponding pole count. Weights are positive and
default to one. Omitted knot vectors are uniform. For n poles of degree p,
give n + p + 1 nondecreasing knots, including p + 1 copies each of 0 and 1.
Interior knots can repeat up to p times.

By default `edit` freezes two rows along every side. To gain room for a
handle on this 3 × 3 net, insert a step before the edit using
`{"op":"refine","surface":"shell","u":[0.25,0.75],"v":[0.25,0.75]}`.
It gives a 5 × 5 net with the same shape, equivalent to
`s.insert_knots(u=[0.25, 0.75], v=[0.25, 0.75])`. Refine an untrimmed,
nonperiodic surface before cutting it. The build stops before export if
the handles miss their targets or the edit opens a closed seam.

### Fitting measured points

For a grid of at least four rows and four columns, add `"tolerance": 0.05`
next to `points` to request a maximum grid error of 0.05 mm. This makes
`poles` a pair of upper limits and `fair` the maximum smoothing weight.
The `fits` report gives the chosen pole counts and the actual deviation
before edits. An unmet tolerance stops export. The check covers the
supplied samples only. In Python, inspect
`S.fit_surface(grid, poles=(16, 12), tolerance=0.05).fit["withinTolerance"]`.

To compare the original grid contraction with the two matrix products
used by `Surface`, run `OPENBLAS_NUM_THREADS=1 python bench/nurbs.py`
from an editable install. The benchmark also measures maximum error on a
cubic shoulder for fixed and adaptive fits with the same 5 × 4 pole budget.

## Quality

```python
from loadpath import surfacequality as Q

rows, worst = Q.edge_continuity(solid)    # G0 gap, G1 angle, G2 jump on every shared edge
k = Q.surface_curvature(face)             # principal curvatures over a face
js = Q.join_sheet(solid, "joins.png")     # every join graded (crease / tangent / curvature), a close-up of each
r = Q.fairness(mesh, min_radius=2.5, ignore=grooves)
r["wobble"], r["tight"], r["score"]       # flaws, clustered and placed
Q.quality_sheet([before, after], "q.png", cameras)   # zebra + curvature maps
```

`joins` groups the shared edges by the pair of faces they join (a boss's
root, an opening's lip, a cap's rim) and grades each: a crease, tangent
only, or curvature continuous. `join_sheet` frames a zebra close-up on
every one. It reads any B-rep, so a designer's STEP exterior can be
audited for where its reflections will bend before anything is built on it.

`fairness` works on any mesh (a field model's marching-cubes skin, a scan,
a tessellated B-rep). Curvature comes from a weighted quadric fitted at each
vertex in the frame of its smoothed normal, so mesh noise and long thin CAD
triangles do not read as curvature. It flags:

- **tight** spots, where a radius is under the smallest the design means
  to have;
- **wobbles**, where the mean curvature departs from itself smoothed over
  `scale` mm: lumps, dips and phantom ridges. The broad form is the
  smoothed part and is not counted.

`ignore` leaves out what is meant to be sharp (grooves, grilles, rims).
Zebra stripes are the reflection of a row of strip lights. They stay smooth
over a G2 surface, bend sharply at a curvature break, kink at a tangent
break and wobble over a lump.

### Any exterior, read only

`loadpath joins exterior.step` (MCP `loadpath_check_joins`) runs
`join_sheet` on a file and changes nothing. A STEP is read face by face as
above. A mesh has no faces to say where one surface ends, so
`mesh_joins` finds its edges and rounds from the mesh itself: an edge's
dihedral angle over the mean height of its two triangles is the curvature
across it; edges that turn more than 40 degrees at once are creases, and
faces tighter than the part's smallest extent gather into rounds. Each
round is read across its width: curvature already at its full value at the
rim is a constant radius (an arc: graded `tangent`, the curvature jumps
where it starts), curvature that grows in from the rim is `curvature`, and
under four facets across the mesh cannot tell (`unresolved`). Tests hold
it to an arc and an eased round of the same corner at 8, 16 and 32 facets.

What it cannot see on a mesh: a tangent-only join between two broad
surfaces (no round between them), since both sides are below the
threshold; that needs the STEP.

## Sketch matching

```python
from loadpath import sketchmatch as SM

m = SM.match_view(mesh, "back", "page.jpg", crop=(x0, y0, x1, y1), seed=(0.5, 0.8))
m["mean"], m["p95"], m["iou"], m["segments"]   # mm both ways; signed, round the outline
rail = SM.outline_curve(m)                      # the sketch's outline as a curve in model mm
SM.match_sheet([m, ...], "vs-sketch.png")
```

The sketch's outermost closed stroke is traced (`reference.sketch_strokes`
and `sketch_silhouette`: the page's light divided out, grid dots dropped,
gaps bridged). It is laid over the model's orthographic silhouette by a
similarity fit (scale and position, rotation optional) from several
starts, and the two outlines are compared point by point, both ways. `+`
is where the model stands outside the drawing (fat), `-` where it falls
inside (thin). A photographed page has no scale of its own, so the fitted
scale absorbs overall size and the numbers measure shape. Pass `scale` to
hold one view's scale for the others. `exclude` drops a neighbouring
view's strokes that run into this one.

The page is a photo of a pencil drawing, so a few millimetres is the
drawing's own wobble. The numbers say where the model departs from the
drawing by more than that.

## Example: a handheld scanner's shell

A handheld 3D scanner had a shell built from blended fields. Its face (two camera standoffs and
an optics island, lofted up from the body) and its grip were rebuilt with
`fair_patch` and `loft`, and the head-grip blend now runs between exact
fields. Same pitch, same checks, designed grooves left out:

| | fields | surfaced |
|---|---|---|
| Wobble area (lumps, dips, ridges) | 16,100 mm² | 5,600 mm² |
| Curvature off its smoothed self, RMS | 43 /m | 18 /m |
| Spots tighter than R 2.5 | 529 mm² | 45 mm² |

## Example: a pod where every join carries curvature

`examples/freeform/pod.py` lofts a body from six sections, closes both
ends with caps, fillets a mount boss standing through the top, and
blends a recessed flat seat down from a second opening. Eight faces, a
closed solid, 17 s. Built tangent-only and then curvature-continuous:

| Largest over every shared edge | G1 | G2 |
|---|---|---|
| Gap | 0.0004 mm | 0.0004 mm |
| Angle between tangent planes | 0.04° | 0.04° |
| Jump in curvature across the edge | 0.069 /mm | 0.0002 /mm |

Known limits: a cap's boundary has to project onto its best plane as a
simple loop; `cut` does not cross a periodic surface's seam. A `blend`
between unlike loops (a round post over an oval opening) is wider where
the gap is wider, so its curvature varies round the loop; where an even
join is wanted, `fillet` cuts both faces back by the same distance.


## Cookbook for agents

Recipes that won the bake-offs, each run against current main. Prefer these
calls to raw OpenCascade: they never edit your inputs and they report
instead of raising.

### A body as matched sections fitted into one surface

Sections are closed (n, 3) polylines, one per station. Resample each to the
same number of points, start at the same place, stack them, fit once:

```python
import numpy as np
from loadpath import surfacing as S

grid = np.array([S.resample(P, 96, closed=True) for P in sections])   # (stations, 96, 3)
skin = S.fit_surface(grid, poles=(10, 24), vperiodic=True, fair=1e-9)
```

- Rows (u) run along the body, columns (v) round the section; `vperiodic`
  closes each section.
- `fair` multiplies a bending energy that grows with the grid: the bake-off
  used 1e-10 to 1e-9 for a 200 x 80 grid, and 1e-7 ruined a fit. Start at
  1e-9, raise it only while `surfacequality` shows the form still holds.
- Sharp lines: `loadpath.sections` builds sections with corner radii whose
  points correspond across stations (`section`, `place`) and `fit_skin`
  fits one panel per span between creases (`creases_v=`), panels sharing
  their crease lines to rounding. On a box-like body the crease panels
  deviate 0.0 and 0.34 mm from the sections where one surface missed by
  1.07 mm and rounded the edges.
- `fair` is weighted by rows x columns inside `fit_surface`, so a bigger
  grid already bends harder in total (see `sections` docstring).
- Point 0 of every section must be the same feature (e.g. the top
  centreline). `S.resample(P, n, closed=True, start=i)` picks the start.

### The three-view intersection solid

Extrude each silhouette through everything and intersect:

```python
from loadpath import booleans as B, brepcheck as C
body = prism(front, axis=1)                        # front outline (x, z) along y
body, rep = B.common(body, prism(side, axis=0))    # side outline (y, z) along x
body, rep = B.common(body, prism(top, axis=2))     # top outline (x, y) along z
print(C.check(body)["summary"])
```

where `prism(outline, axis)` is a `BRepBuilderAPI_MakePolygon` of the
outline in the plane normal to `axis`, a `BRepBuilderAPI_MakeFace`, and a
`BRepPrimAPI_MakePrism` several times longer than the part. Three ellipses
give one valid solid (192 faces, 200 x 80 x 60 mm) in one second.

### Guarded attachments

```python
from loadpath import booleans as B, softedge as E, brepcheck as C, recess

body, rep = B.fuse(body, [flare_l, flare_r, bumper, lamp_l, lamp_r])
print(rep["skipped"], rep.get("failed"))      # tools that did not attach, and why
body, rep = B.cut(body, [grille_tool, window_tool])
body, rep = E.soften(body, "all", 2.0)        # round the creases the booleans left
body, rep = recess.pocket(body, lamp_outline, depth=3.0, direction=(-1, 0, 0), draft=5)  # recess, floor parallel to the skin
print(C.check(body)["summary"])
```

On CarBody a tool floating off the surface came back as `skipped [5]`
("2 solids, expected 1") where raw `BRepAlgoAPI_Fuse` returned two solids
without a word. Pass `expect_solids=None` to allow detached results.

### OpenCascade names that cost runs

| You want | Write |
|---|---|
| a list of shapes for a boolean | `from OCP.OCP.collections import List_TopoDS_Shape` (`TopTools_ListOfShape` does not exist) |
| a map of shapes | `from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher` |
| cast to an edge or face | `TopoDS.Edge(s)` or `TopoDS.Edge_s(s)` depending on the build; `loadpath.softedge._cast("Edge", s)` takes either |
| iterate edges | `TopExp_Explorer(shape, TopAbs_EDGE)` with `.More()`, `.Current()`, `.Next()`; or `softedge.edge_list(shape)` |
| the exact bounding box | `brepcheck.bbox(shape)` (`BRepBndLib.AddOptimal_s(shape, box, False, False)`); plain `Add_s` is the loose control-point box |
| volume | `booleans.volume(shape)` from the mesh; GProp is wrong on trimmed B-spline solids |
| did a boolean work | `algo.IsDone()` (some builds have no `HasErrors`) |
| a pcurve at an edge | `BRepAdaptor_Curve2d(edge, face)`; `BRep_Tool.CurveOnSurface_s` returns only the curve here |
| is an edge a crease | compare face normals (`softedge._sharp`); STEP edges all report C0 |

### Editing a finished skin

| Task | Call |
|---|---|
| pull a region of a NURBS skin, report what moved outside it | `regionpull.region_pull`, then `regionpull.compare` |
| a groove or part line along a curve, with an optional lip | `groove.groove(body, curve, width, depth, direction, lip=(extra_width, depth))` |
| a recess or opening whose floor follows the skin | `recess.pocket` |
| trim or cut a skin along a direction (no nearest-point jumps) | `trim.trim(shape, outline, direction, keep, reach)` |
| a body from depth pictures, undercuts from side pictures | `depthskin.render`, `depthskin.carve(views)` |
| a groove as a smooth inset in the skin itself, no boolean | `groove.seam(faces, curve, width, depth, direction)` (regionpull under it) |
| booleans or checks on a big B-spline skin | `B.fuse(a, b, fast=True, budget=60)`, `check(shape, fast=True)` |
| a fitted skin through chosen points exactly | `sections.fit_skin(grid, ..., hold=[(row, col)])` |
| close a lofted tube at a rounded tip, keep its seam off the booleans | `tube.dome`, `tube.fit_tube`, `tube.roll_seam` |
| a feature-line check from any angle or the object's own front | `brepcheck.feature_preview(shape, path, ("az30el20",), frame=(front, up))` |

### A body from a depth picture and its floor

A top-view depth picture gives the top skin; the floor (a flat plane or a
curve you know) gives the bottom. Cut the picture at stations into closed
sections, close the end with a dome, fit one tube:

```python
from loadpath import depthskin as D, tube as T

view = D.load_depth("mouse-top.png")                       # the PNG and its .json sidecar
grid = D.sections_from_depth(view, stations=np.linspace(-45, 45, 40), floor=0.0, axis=0, n=64)
grid = T.roll_seam(grid, (0, 0, -1))                       # seam under the body, away from the top booleans
capped = T.dome(grid, rows=8)                              # a rounded tip, one point, square to the axis
skin = T.fit_tube(capped)                                  # one periodic surface; skin.fit has the deviation
```

`floor` may be a function of the across coordinate (`floor=lambda y: ...`). A
station with no skin in the picture raises, so trim the stations to the
body's length first. Check the result with `loadpath.regionpull.compare` or
`brepcheck.feature_preview` before editing it.

### Error messages and their fixes

| Message | Fix |
|---|---|
| `cannot import name 'TopTools_ListOfShape'` | `List_TopoDS_Shape`, above |
| `module 'TopoDS' has no attribute 'Face_s'` (or `Edge`) | the other spelling; use `softedge._cast` |
| `object has no attribute 'HasErrors'` / `'HashCode'` | `IsDone()`; compare shapes with `IsSame` or by mesh |
| `no suitable edges for chamfer or fillet` | the edge is a smooth join or too short for the radius; select creases only (`soften(..., "all", r)` does) or lower `r` |
| fuse gives 2 solids, no error | the tool does not touch the body; `B.fuse` reports `expected 1` and skips it |
| `sew_solid: the shell has unpaired edges` | the faces do not close; `S.boundary_edges(shell)` lists the gaps |
| a "valid" solid breaks the next boolean | it came from a ShapeFix on shared input; use `loadpath.booleans`, which works on copies and probes the result |
| a fitted skin loses its creases | `fair` too high for the grid, or a crease inside one patch; fit each side of the crease as its own surface |

### Fairing a SubD cage before Class A

Ripples in a cage's control points become stripe wiggle in the STEP. `cagefair.fair(cage, max_move=0.1, grade=True)` smooths the control net (bi-Laplacian) with every control point held within `max_move` mm of where it was (so the limit surface moves no more), keeps creased edges and connectivity, and reports `maxMove` and where, `p99Move`, and class-A wiggle and G3 before and after. `fair_obj(src, dst, 0.1, sharp=pairs)` does it on an OBJ. A rippled rounded-cube cage: wiggle 7 to 3 (a clean cage grades 2), move 0.048 mm under a 0.1 cap. G3 kinks at extraordinary vertices are intrinsic to Catmull-Clark and do not fall (the class-A grade does not limit them, A+ does).

### Creases for an automatic cage

`cagecreases.sharp_pairs(cage, mesh)` finds the source mesh's hard edges (dihedral over 30 degrees) and returns the cage edges that run along them as vertex pairs for `Cage(V, Q, sharp=pairs)`; `snap=True` also moves those vertices onto the hard edges. An edge qualifies when its midpoint is within 0.4 x its length of a hard edge and it runs within 30 degrees of it, so a neighbouring row or a crossing edge is not picked. Checked on a box: exactly its 12 edges (48 cage edges), none on a sphere.

### A concept line as a crease, and where a cage drifted from its concept

`cagestep.crease_along(cage, polyline)` is `insert_loop` plus marking the loop's edges along the curve sharp (the rest of the ring stays smooth) and pulling them until their limit points sit on the curve; the report has `creaseEdges` and `creaseDeviation` (mm, at the creased vertices). `cagedev.by_face(cage, mesh=...)` or `by_face(cage, views=[View, ...])` measures the cage's limit surface against a reference mesh (signed when watertight, and how far the reference lies from the cage by face) or depth pictures (signed along the ray), one row per cage quad: `faces["max"]`, `["signed"]`, `["mean"]`, `["referenceMiss"]`, the quad centres and the worst faces. On a rounded-cube cage a 1 mm bump on the reference lights only the faces beside it.

Open creases end in a dart: Catmull-Clark has no sharpness that fades, so a crease that stops mid-surface (a `sharp_pairs` fragment, or `crease_along` on a curve that ends on a smooth face) makes the class-A grade report a stripe kink of about 180 degrees at its tip (a small rounded-cube cage with a two-edge crease: kink 180, G1 3.4 degrees, STEP still valid). Closed loops, and creases that end on another crease, do not. `sharp_pairs(min_chain=n)` drops chains shorter than n edges. On the Ploopy mouse shell's 8,183-quad cage the hard-edge pairs are 148 fragments with 297 open ends, and marking even the 50 edges of the longest ones made the grade far worse.

Fading creases (semi-sharp, DeRose et al. 1998): `Cage(sharp=pairs)` takes `pairs.levels`, how many subdivision steps each crease edge stays sharp (infinity, the default, always). `cagecreases.taper(pairs, n, steps=3)` fades an open chain over `steps` edges at each free end; `sharp_pairs(fade=3)` and `crease_along(fade=3)` use it. On the two-edge-crease test cage the limit surface's worst fine-edge angle falls from 22 degrees (a dart) to 5 (a smooth cage is 1.8). `cage_to_step` subdivides such a cage until the levels have run out (same limit surface, only infinite creases left, 4x the faces a step) so every face is one exact bicubic: the two-edge-crease test cage (levels 1, 2, 2, 1) grades kink 0.77 degrees (a dart: 180), G1 0.0015, regular-patch deviation 4e-14. `fade` 3 means up to 64x the faces, so on a big cage use `fade=1` or 2.
