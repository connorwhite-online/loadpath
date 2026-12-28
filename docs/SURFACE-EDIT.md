# Editing B-splines and NURBS by intent

`loadpath/surfaceedit.py`: an agent says what it wants of a B-spline surface
and gets it back with the measured proof. Each tool adjusts control points
by a small optimisation, re-measures the real result and returns one shape:

```
{"surface": new Surface, "moved": {"max", "rms", "max_pole"}  (mm),
 "before": {...}, "after": {...}   (G0 mm, G1 degrees, G2 1/mm),
 "ok": bool against the asked tolerance, "seconds": ..., ...}
```

No hidden state, deterministic. Tolerances are an argument (`tol={"g0": mm,
"g1": degrees, "g2": 1/mm}`), defaulting to what the rest of the repo grades
with (`default_tolerances()`: 1e-3 mm from `surfacing.sew`, 0.5 degrees and
0.002 /mm from `surfacequality.joins`). A `check=` callable gets the result
and may return a bool or `{"ok": ...}` (a Class-A grading function plugs in
here); `ok` is the and of both.

| Tool | What it does |
|---|---|
| `match(a, side_a, b, side_b, continuity)` | `a` meets `b` along an edge to G0, G1 or G2, changing as little of `a` as possible |
| `match_all(grid, continuity)` | every interior edge of a regular grid of patches at once |
| `fair(s, max_move)` | the least variation of curvature that no point may be more than `max_move` mm from |
| `move(s, targets)` | points pulled exactly to places, edges untouched |
| `blend(a, b)` | `surfacing.blend` across a gap with both joins measured on the sewn faces |
| `refine(s)` | exact knot halving, the freedom an edit needs |
| `curvature_variation(s)` | rms and max of the surface gradient of mean curvature, and the isophote bend |

## Working with a NURBS patch

`surfacing.Surface` takes Cartesian poles in mm, one positive weight per
pole and a full knot vector per direction, including repetitions. Both
parameters run from 0 to 1. Omit weights for a polynomial surface or a knot
vector for uniform spacing in that direction.

For example, pull the centre of a quarter-cylinder out while keeping its
circular end curves. Add a span near one end first so the edit has more
freedom there.

```python
import numpy as np
from loadpath import surfacing, surfaceedit

poles = np.array([[[x, y, z] for z in (0, 4, 8, 12)]
                  for x, y in [(6, 0), (6, 6), (0, 6)]])
weights = np.repeat([[1], [np.sqrt(0.5)], [1]], 4, axis=1)
wall = surfacing.Surface(poles, udeg=2, vdeg=3, weights=weights)
wall = wall.insert_knots(v=[0.25])
target = wall(0.5, 0.5)[0, 0] + [0.1, 0.1, 0]
result = surfaceedit.move(wall, [((0.5, 0.5), target)], hold="G0")
assert result["ok"]
edited = result["surface"]
```

Knot insertion acts on weighted coordinates and preserves the surface.
Editing moves only Cartesian poles. A rational basis function is the
polynomial basis times its weight divided by the sum of all weighted
basis functions. For fixed weights it is linear in the pole coordinates.
The position and derivative operators use that quotient, including
derivatives of the denominator. The positive basis still sums to one,
so bounding each pole displacement also bounds the surface displacement.

## The maths

Turn the edge to u = 0. At sample points along it the jets (position,
A_u, A_v, A_uu, A_uv, A_vv) are linear in the poles, from rows 0, 1, 2 only.
A join is a set of residuals of those jets against the far side B (a Surface,
an OpenCascade face, or the other patch of a grid):

- G0: A - B = 0.
- G1: n_B . A_u / |A_u| = 0 (and n_A . B_u = 0 when B moves too): one shared
  tangent plane. The scalar alpha relating the cross slopes is not set by
  hand; it is whatever the minimiser leaves, reported as `alpha` and required
  to stay positive (a join that continues, not folds back).
- G2: d'(W_A - W_B)d = 0 with W the Weingarten form (T I^-1 II I^-1 T') and
  d the in-plane direction square to the edge: equal normal curvature across.
  The alpha^2 / beta terms of the classical beta-constraints are inside
  W_A(A_u, A_uu); they are found, not set. With G0 and G1 holding along the
  edge, the other entries of the curvature tensor follow.

Residuals are taken at the Greville abscissae. Tangent and curvature
matching on rational patches also use the midpoints between them. A grid
join uses sites from both sides. Each residual is differentiated by the complex step
(exact to rounding) on the six jets and chained through the linear jet
operators. The solve is Gauss-Newton on the constraint manifold, staged (G0,
then G1, then G2, each from the last: curvature is far from linear at a rough
start) and damped: each step is

    min |dX|^2_M   subject to   J dX = J (X_k - X_0) - r(X_k)

over the poles of the first k + 1 rows only (k = 0, 1, 2), M the L2 mass
matrix of the displacement field, so the norm is a real displacement in mm,
independent of pole count. One sparse KKT factorisation per step. Between
collocation points the gap is the interpolation error; poles are added
(`refine`, exact) until the measured gaps meet `tol`, up to `max_poles`.

For G0 through G2, `match_all` uses the same system over every interface of the grid with all
poles unknown, so corner poles shared by two or four edges are solved with
everything else (the twist at a valence-4 vertex is a constraint, not a
hope).

`fair` uses `Surface.energy("jerk")`, the integral of squared third
derivatives over the knot spans. Poles move along
their control-net normals, each at most `max_move`; as B-spline weights sum
to one the surface cannot move more than that anywhere, so the bound is
certified by the control net. For rational surfaces, Gauss quadrature
approximates the energy on each knot cell. Projected Newton minimises
this quadratic form within the displacement bound. A band larger than the ripple flattens the shape's own
variation too, so give the ripple's amplitude. `hold_edges="G2"` freezes 3
pole rows at every side, which keeps G2 with the neighbours exactly.

`move` uses `surfacing.edit` to minimise the energy of the displacement
through the handles. The number of frozen rows per side comes from `hold`.

## C3 on aligned patch grids

For a curvature comb that changes slope abruptly at a G2 join, try
`surfaceedit.match_all(grid, continuity="C3")`. Use non-periodic polynomial
patches of degree three or higher across each join with identical degrees,
knots and directions along it. For two patches meeting at the first
patch's u = 1 edge, run

```sh
loadpath surface-edit match-all panel.step --faces "0;1" --continuity C3 --c3-widths auto --class A+ --out joined.step
```

The default gives every patch a unit interval. When a surface is split
at unequal intervals, pass `c3_widths=([100, 5], [50])` or
`--c3-widths '[[100,5],[50]]'` for two rows of widths 100 and 5 in u and
one column of width 50 in v. Only ratios within each axis matter. For
a patch of width h, the kth derivative in the common parameter is the
local derivative divided by h to the kth power. The displacement
integral also accounts for the width.

`c3_widths="auto"` estimates the ratio of adjacent widths from the ratio of
the RMS transverse speeds along their shared edges, taking all patches
in each strip together. This recovers unequal affine subdivisions even
on curved panels. Check the reported `c3Widths` (normalized per axis)
when the two sides come from independent fits. Prefer G2 for nonlinear changes in parameter speed.
A sampled normal reversal or collapse relative to the input stops a C3
edit before export. This local check cannot rule out all self-intersections.

The solver projects the four rows of poles on either side of each join
onto equal position and first through third derivatives. A QR factorization
per axis handles all columns at once. The two projections commute, so a
four-way corner keeps both sets of constraints.
Check `moved.max` and inspect the outer boundaries, which can move too.

To limit the displacement of the entire grid, add `--max-move 0.01`
or pass `max_move=.01` in Python for 10 µm. The solver tries the
original degrees first. If necessary it raises the degree one step at
a time in joining directions, up to quintic and within `max_poles`.
Each attempt starts from an exact representation of the input. An
elevated patch has more poles available near the seam and retains the
existing knot locations and continuity away from the edit.

For a tighter bound, `--max-move 0.001 --c3-refine 2` allows up to
two rounds of span halving after degree elevation. The Python and MCP
keyword is `c3_refine` and defaults to zero. Each round inserts exact
midpoint knots in joining directions where the pole limit allows it.
New knots have at least C3 continuity because insertion requires degree
four or higher. Check `edit.refined` for the rounds used. More knots
increase file size and inspection time.

B-spline basis functions are nonnegative and sum to one. At any
parameter the displacement is a weighted average of pole displacements,
so `moved.max_pole` bounds its magnitude. This conservative test can
refuse an edit even if the sampled maximum is small. The editor refuses
to write if none of these projections meets the requested bound.
On STEP readback `file.movementBound` includes any additional pole
displacement from serialization. If the basis changes or the bound
is lost the report has `ok=false`.

The Python result includes `joinCheck`, an A+ check of the sewn interior
edges. The file editor writes 17 significant digits for C3 to preserve
the comb on translated panels. It checks each intended pair of faces
again in `file.joinCheck` after reopening STEP, using 64 edge samples.
An absent or failing join makes `ok` false. The whole-part grade is in
`gate`, with one entry per affected pair in `gate.touched`. Check the face interiors
separately. Simple knots inside a cubic patch still give only C2 continuity.
See the [Porsche comparison](FREEFORM.md#porsche-911-carrera-4s-zebra-comparison).

### Porsche repair across unequal patches

Run this on the [Porsche GLB](FREEFORM.md#porsche-911-carrera-4s-zebra-comparison)
with the surface and render extras, trimesh 5 and DracoPy.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_repair porsche.glb --out repairs
```

Each 11 × 11 cubic fit has eight spans per axis. Exact knot insertion
splits those into strips of 2, 3 and 3 spans in u and 3, 3 and 2 in v.
This exposes twelve C2 joins per panel without adding noise. The file
editor reads that STEP, matches all nine faces and reopens the result.
All three matching modes pass A+ on all four crops at 64 edge samples and
36 × 36 samples per face. Their movement differs substantially.

| Widths | Peak movement (mm) | Peak normal component (mm) | Withheld RMS (mm) |
|---|---:|---:|---:|
| Original split | 0 | 0 | 0.222 |
| Unit | 10.228 | 0.328 | 2.401 |
| Auto | 0.125 | 0.111 | 0.227 |
| Auto with a 0.010 mm limit | 0.00209 | 0.00186 | 0.222 |
| Auto with a 0.001 mm limit and up to two refinements | 0.000263 | 0.000253 | 0.222 |

The first two columns use a 257 × 257 grid at corresponding parameters
and the original unit normals. Much of the displacement with unit
widths is tangential. The RMS compares corresponding 3D positions with
the 3,200 withheld mesh samples across all four panel interiors. The
auto edit reduced the worst join angle on the curvature comb from
16.47° to below 0.0001°. With the 10 µm limit, the roof and rear
glass needed degree four, the hood and windshield degree five. The
largest control net bound on the reopened files was 8.994 µm. The
output contains sixteen STEP files, `repair.png`, `bounded.png` and
`repair.json`. Edit times include file I/O and checks. Use `--max-move`
to change the budget of the bounded run. To reproduce the last row,
add `--max-move 0.001 --c3-refine 2` and choose another output directory.
The hood and windshield needed two rounds each, the roof and rear glass
none. All 48 test joins again passed A+ on readback. The largest bound
was 0.793 µm rounded up. The movement budget limits change from the
input STEP. The fit to the original mesh still has 0.222 mm withheld RMS.

On a Xeon Platinum 8573C the median nine-face edit took 268 ms with
automatic widths, 379 ms with the 10 µm bound and 486 ms with the
1 µm bound. Each crop contributed the median of seven warm edits.
The 1 µm case took 1,986 ms before using Bézier subdivision to find
the part size for the stripe and comb checks. The two refined shell
diagonals agreed with OpenCascade within 0.00000001 mm. At the time,
a partial trim, a rational patch or an unresolved bound sent the
entire shell back to OpenCascade for sizing. The [current sizing
checks](CLASS-A.md) also handle full multispan rational rectangles.

## What it was checked against

All in `tests/test_surfaceedit.py` (5 s), measured on the real faces with
`surfacequality.edge_continuity` on the sewn faces:

| Case | Before | After | Moved (max, mm) | Time |
|---|---|---|---|---|
| two bicubic patches, 2 degree kink, G1 | G1 2.0 deg | G1 < 1e-9 deg, G0 < 1e-13 mm (OCC: 1e-9 deg) | 0.052 (only rows 0, 1) | 0.03 s |
| the same, G2 | G2 jump 0 | G2 1e-14 /mm | 0.131 | 0.05 s |
| flat patch to a cylinder R = 20 (exact OCC face), tangent, G2 | G2 jump 0.05 /mm | 1e-14 /mm, G1 < 1e-9 deg (OCC agrees) | 0.37 | 0.09 s |
| 2x2 grid of bicubic patches, poles perturbed 0.01 mm, G2 | G0 0.034 mm, G1 1.7 deg, G2 0.012 | G0 1e-13, G1 0.007 deg, G2 5e-5 on all 4 interior edges (OCC: same) | 0.02 | 1.0 s |
| 3x3 grid (12 interior edges), same | G1 2.7 deg, G2 0.032 | G1 0.013 deg, G2 3e-4 | 0.026 | 2.4 s |
| ripple 0.04 mm on a 60 mm panel, `fair(max_move=0.04)` | mean-curvature gradient rms 3.1e-4 | 135x lower, isophote bend 144x lower | 0.024 (bound 0.04) | 0.7 s |
| `move` two targets, edges held G2 with a neighbour | | targets met to 5e-12 mm; the join with the neighbour bit-for-bit as before | 7.5 | 0.02 s |

Not claimed: the G1 floor of match_all is the interpolation error between
collocation points (0.007 deg here), not a tolerance. Tighten `tol` and
poles are added, but from a very rough start (noise 0.05 mm per pole on a 10
mm patch) the staged solve still converges, more slowly, to G1 0.03 deg.

## Against OpenCascade doing the same job

The nearest OpenCascade job is `BRepFill_Filling`: re-fill the patch with its
three far edges held G0 and the near edge held G1 (or G2) to the neighbour.
Same cases, quality by `edge_continuity` on the sewn faces, "deviation" the
largest distance of the original patch from the result (sampling floor about
0.01 mm), warm times:

| Case | | G0 mm | G1 deg | G2 /mm | Deviation mm | Time |
|---|---|---|---|---|---|---|
| kink, G1 | `surfaceedit.match` | 2e-14 | 3e-13 | 0.014 | 0.053 | 22 ms |
| | `BRepFill_Filling` | 1e-4 | 0.168 | 0.015 | 0.157 | 16 ms |
| kink, G2 | `surfaceedit.match` | 7e-14 | 3e-12 | 9e-15 | 0.135 | 54 ms |
| | `BRepFill_Filling` | refused: "The continuity is not G0 G1 or G2" | | | | |
| plane to cylinder, G1 | `surfaceedit.match` | 2e-15 | 6e-28 | 0.05 | 0.014 (floor) | 67 ms |
| | `BRepFill_Filling` | 2e-13 | 5e-15 | 0.05 | 0.020 | 18 ms |
| plane to cylinder, G2 | `surfaceedit.match` | 2e-13 | 7e-12 | 3e-14 | 0.37 | 85 ms |
| | `BRepFill_Filling` | refused (as above) | | | | |

Where OpenCascade is better: it is faster (about 4 times, a re-approximation
has no Newton loop), it takes any trimmed face and any boundary in one call,
and on a case that is already tangent it is exact too. Where this is better:
G1 to rounding where the filling leaves 0.17 degrees and 1e-4 mm; G2 at all
(OpenCascade's filling does not take G2 on a bounded edge); a third of the
deviation, because the change is the least displacement that does it and only
the rows next to the edge; the result is reported and verified, and the same
call serves a patch grid. Not tried: `GeomPlate_BuildPlateSurface` with
order-2 curve constraints driven directly (the filling is built on it).

## Limits

- General geometric G3 matching remains unsupported. The C3 option in
  `match_all` imposes a stricter parametric condition on aligned grids.
  The single-edge `match` supports G0 through G2.
- Surfaces must be non-periodic across an edge being matched (a tube's seam
  is not an edge to match); periodic along an edge is not supported either.
- `match` matches a's edge along its whole length, corresponding to the far
  edge by closest point: a's edge must lie within b's edge's extent.
- `match_all`: a rectangular grid of patches whose parameter directions
  agree, valence-4 interior vertices (valence 3 and 2 on the outer boundary).
  Not supported: extraordinary vertices (valence 3, 5, ...: a G2 patchwork
  there needs another patch layout, not another solution of these
  equations), T-junctions, periodic patches.
- `fair` moves poles along their control-net normals, so it removes
  wobble (a normal deviation) and does not reparametrise; its energy is the
  parametric jerk, which is the variation of curvature when the
  parametrisation is near arc length.
- Open directions require clamped knots. `refine` halves every nonempty
  span and leaves the degree unchanged. Repeated interior knots can lower
  smoothness inside a face. Matching an edge does not remove these knots.
- Measurements use at least 64 samples along each edge, with additional
  samples in narrow spans. The reported maxima are sampled values.

## From the command line and MCP

The tools above take `surfacing.Surface` objects; an agent holds STEP files.
`loadpath/stepedit.py` is the round trip: read the STEP, take one face by
index, edit it, write a STEP with that face replaced and every other face as
it was, sew again, read the result back and grade it Class A.

```
loadpath surface-edit info  part.step [--list]
loadpath surface-edit match part.step --face 12 --edge 628 [--continuity G0|G1|G2] [--to-face N --to-side u1] [--hold auto]
loadpath surface-edit fair  part.step --face 12 --max-move 0.02 [--hold G1]
loadpath surface-edit move  part.step --face 12 --targets targets.json [--keep '[[0.5, 0.9]]']
loadpath surface-edit match-all part.step --faces "12,13;20,21" [--continuity G0|G1|G2|C3]
```

Each writes `--out` (default `<part>-edit.step`; the input is overwritten only
with `--overwrite`), prints the report as JSON and exits 0 when `ok`, 1 when
the edit did not hold, 2 when it was refused. MCP: `loadpath_edit_surface`
(one tool, `op` = info | match | fair | move | match-all, the same
arguments; `list_faces` for `info --list`). Python: `stepedit.edit(path, op,
...)`.

Numbering is `surface-check`'s: a face is the 0-based index in a failure's
`faces` (or `face`), an edge the `edge` it names. With `--edge` the side of the
face the edge runs along (`u0`, `u1`, `v0`, `v1`) and the neighbour across it
are read off the B-rep. `move` targets are `{"at": [u, v] (0..1 on the face) or
[x, y, z] (a point on it), "to": [x, y, z]}`.

Read both `ok` and `gate.after.pass`. The first requires the measured edit
to hold, a valid file with the same solid count and no more open edges,
and a successful readback of the edited faces. `file.readbackMax` is the
largest position change in mm between the intended surface and a fresh
OpenCascade evaluation from disk. It samples the knots, span midpoints and
Greville abscissae in each direction. The limit `file.readbackTol` is the
edit's G0 tolerance. If face mapping fails the maximum is null and `ok`
is false.

`gate` gives the Class A checks of both files, each neighbour's worst
G0 / G1 / G2 before and after and the failures at the edited face. A move
can hit a target exactly and still add a curvature wiggle. The other sides of the
face stay as they are (`hold auto`: three pole rows where the file has G2 with
the neighbour, two for G1, one, the edge curve, otherwise; relaxed one
level at a time when the face has too few poles, and said in `note`), so an
edit does not undo a join, and `gate.touched` shows when it did anyway.

Worked example, two bicubic patches with a 2 degree kink (the file of
`tests/test_stepedit.py`):

```
$ loadpath surface-check kink.step          # exit 1
  failures: [{"metric": "G1", "value": 2.0, "limit": 0.1, "edge": 3, "faces": [0, 1]}]
$ loadpath surface-edit match kink.step --face 1 --edge 3 --continuity G1 --out kink-fixed.step      # exit 0
  ok: true   side: u0   to: {"face": 0, "edge": 3}
  edit.before.G1 2.0 deg  ->  edit.after.G1 0.0     edit.moved.max 0.052 mm (rows 0 and 1 of face 1 only)
  gate.before: pass false, class none   gate.after: pass true, class A
  gate.touched: face 1 / face 0, G1 2.0 -> 3e-13 deg, G2 6e-14 -> 0.014 /mm   (G2 opened: ask for G2 to close it)
$ loadpath surface-check kink-fixed.step    # exit 0, class A
```

### Which faces can be edited

The file editor accepts non-periodic, clamped B-spline and NURBS faces
whose four boundary edges follow the full parameter rectangle.
`surface-edit info --list` gives each editable face's degrees, pole and
span counts, `uniform` knot flag and `rational` weight flag. For other
faces it explains the refusal. A `match` can use any neighbour as its
reference, including trimmed or analytic faces. T-junctions are excluded.
`match-all` requires parameter directions that agree across the grid.

The CLI, MCP, `stepedit.info` and `stepedit.edit` use the full NURBS basis.
For direct conversion use `surface, reasons = stepedit.to_surface(face,
nurbs=True)`. Omitting the flag keeps the older uniform polynomial
restriction for callers that retain only poles and degrees.

Here are three generated STEP solids from the fixtures in
`tests/test_subdg2.py`. For each, write the first result of
`_solid(fixture())` with `surfacing.write_step` and run `surface-edit info`.
The newly editable faces are degree-six caps with repeated knots. The
remaining faces have trimmed corners.

| Fixture | Uniform polynomial only | NURBS |
|---|---:|---:|
| `_cube` | 0 / 30 | 24 / 30 |
| `_icosahedron` | 0 / 180 | 120 / 180 |
| `_hexagonal_prism` | 0 / 66 | 48 / 66 |

Moving the first editable cap's centre at (0.5, 0.5) by +0.01 mm in Z
with automatic holds left all three solids valid and closed on readback.
The icosahedron kept its Class A grade. The cube kept four faces with
wiggle failures. The prism gained one such failure and lost its grade.

The taper test in `tests/test_stepedit.py` joins a conical band to a
quarter-cylinder. Their rational circular edge has extra knots at 0.22
and 0.59. Matching to G2 reduced the angle between normals from 2.29°
to below 0.000001° on STEP readback. The curvature jump was below
1e-9 /mm and the result passed Class A.

### File limitations

- The editor reads a single shape, discarding STEP names, colours and
  assembly structure. Check `file.faceOrderKept` before reusing a face
  index. If the order changed, `file.faceMap` gives each new index.
- The editor sews the whole shape again and grades both files. Faces
  outside the edit keep their original surfaces.
- A face with few poles cannot keep every side's G2 and also match an edge:
  `hold auto` relaxes, and when even the edge curves cannot be kept it says so.
  Where the held sides' own edges meet the matched edge at a kink (the corner
  of two kinked patches), G1 at that corner is infeasible with those sides
  held and the report says `ok: false` with the numbers.
- The requested `--class` can tighten the default G0 and G1 tolerances.
  The G2 tolerance comes from `surfacequality.joins`.

Not exposed yet: `blend` (it takes a face and an edge on each side, which the
file route would need a second face-and-edge addressing for) and the
freeform document's `edit` list.

## Editing a resurfaced part by its handles

`loadpath/surfedit.py` edits a resurface output without a new resurface run. The run writes `<stem>.handles.json`
(faces `F000..` with stable ids, character lines `L000..`, 3 x 3 nets, sections); `edit_surface(prev, edits, out)`
moves a line, pulls a crown or changes a section radius and refits only the faces that share the handle plus a G2
collar, keeping every other face bit-identical. The result carries handles changed, faces refit/untouched, seconds,
classa before/after (with p99 over edge rows) and the seam G2 residual, and says `fullRefit` when the collar had to
be the whole part. Measured on the concept car (126 faces, full resurface about 73 s on 4 cores): a crown pull of 1 mm
refits one face in 1.9 s. Line moves of 5 and 8 mm on L001, L010 (the whole-part line, about 1 m), L011 and L017 are
applied whole, with G0, G1 and kink failures at 0 and no `partial`:

| line | move | rings | faces refit | edit seconds | p99 kink (limit 1) | p99 G1 deg (limit 0.1) | wiggle faces (as delivered 22) |
|---|---|---|---|---|---|---|---|
| L001 | 5 / 8 mm | 3 / 3 | 57 / 57 | 14 / 18 | 0.21 / 0.33 | 0.0004 / 0.0006 | 23 / 24 |
| L010 | 5 / 8 mm | 3 / 3 (whole part) | 126 / 126 | 34 / 38 | 0.14 / 0.20 | 0.0005 / 0.0006 | 21 / 21 |
| L011 | 5 / 8 mm | 3 / 4 | 59 / 73 | 27 / 28 | 0.17 / 0.20 | 0.0003 / 0.0025 | 21 / 22 |
| L017 | 5 / 8 mm | 2 / 3 | 31 / 54 | 32 / 63 | 0.24 / 0.21 | 0.0009 / 0.0003 | 25 / 20 |

(Seconds are edit to written file on a shared 4-core machine at load 5 to 10, so they carry about a factor two of noise;
L010 at 5 mm was 139 s and L017 at 5 mm stopped at 2.5 mm before.) Face-level wiggle counts are not part of the held
check; they stay within 3 of the untouched part (20 to 25 against 22).

Why large moves used to fail. Three causes, all fixed in `surfedit.py`.

- Each collar face was fitted to field values alone, so two faces that miss the field by e differ in curvature
  across their seam by about e/h^2 (h is the knot span), as large as the kink limit and linear in the move. The fit
  now also follows the field's exact first and second derivatives (`_Field.jets`) along every edge shared with
  another moved face, each row weighed by what the class allows, and bisects only the knot spans whose rows still
  miss. Pole counts stay small instead of growing with uniform refinement.
- 24 of the 126 faces (24 of 88) are L-shaped: a corner patch is trimmed out of a larger face, so the edge to it
  runs along an interior iso-line, not a side. Edges were assigned to sides by 3D distance, which froze the wrong
  pole rows and left the notch edges unconstrained. Edges are now classified from their curve in the face's own
  parameters, and a notch edge gets the same seam rows as a side.
- A face whose own derivative rows missed more than what the class allows (or that hit MAX_POLES) made the collar
  fail before any seam was graded, at every ring, so a 5 mm move on L017 was halved to 2.5 mm. Measured: at ring 1
  (field width 20 mm, spans down to 0.8 mm) faces missed what the class allows by 10 to 49 times, and at ring 3 one
  still read 1.8 times alone, yet the seam grade passes from ring 2 on: a row is a bound on one face, the seam is what
  two faces do together. A face now returns its best fit (at the pole cap too) and the seam grade decides; only a
  face off the field by more than the whole G0
  limit still stops a ring early. The cost was the failing rings (a ring of 88 faces took 96 s on L010 at 5 mm),
  so a ring is no longer fitted when `_span_needed` says it cannot hold: a cubic spline misses a second derivative
  by at most 3/8 h^2 max|f''''| (Hall and Meyer 1976), the field's f'''' is the move times 622.5 over the width to the
  4th, and the seam may differ by the stripe-kink curvature, so the span needed is
  width^2 sqrt(8 curv / (3 move 622.5)); under half the finest span the refinement makes (EDGE_STEP) the ring is
  skipped (5 mm on a field 20 mm wide asks 0.04 mm). It is optimistic, so it only drops rings that cannot hold: L017 at
  5 mm 52 s to 32 s, L010 at 5 mm 139 s to 34 s. A ring of 90 % or more of the faces (`NEAR`) goes to the whole part,
  which costs about the same per face and has the widest field.

Assumed: the seam rows use the class limits (`classa` kink 1 deg, G1 0.1 deg, half the G0 limit) as the allowed
residual. Per-face fits run in forked workers when the process has no other threads.
