# Surface editing by intent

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

Residuals are taken at as many collocation points as the edge has poles, so
they can always hold together. Each is differentiated by the complex step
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

`match_all` is the same system over every interface of the grid with all
poles unknown, so corner poles shared by two or four edges are solved with
everything else (the twist at a valence-4 vertex is a constraint, not a
hope).

`fair`: the energy is the jerk of `surfacing._energy` (the integral of the
squared third derivatives, the variation of curvature). Poles move along
their control-net normals, each at most `max_move`; as B-spline weights sum
to one the surface cannot move more than that anywhere, so the bound is
certified, not sampled. Inside that box the energy is minimised exactly (a
convex quadratic program, projected Newton): a ripple the size of the band is
taken out whole. A band larger than the ripple flattens the shape's own
variation too, so give the ripple's amplitude. `hold_edges="G2"` freezes 3
pole rows at every side, which keeps G2 with the neighbours exactly.

`move` is `surfacing.edit` (minimal-energy displacement through the handles)
with `freeze` given per side (the one additive change to `surfacing.py`: a
dict of rows by side, as well as a count), rows from `hold`.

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

- G3 is not offered: after G2 holds, the third-order condition (the
  derivative of the cross curvature, with the mixed terms) is not linear in
  the poles, and a parametric C3 stand-in would be stricter than G3 and
  would fail whenever the two sides are not parametrised alike. It raises
  `NotImplementedError` rather than approximating.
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
- Uniform clamped knots only (what `surfacing.Surface` is); `refine` halves
  every span. No degree elevation.
- Tolerances are on 64 samples along the edge, and OpenCascade's reading on
  its own 24; between samples a spline cannot do worse than its
  interpolation error.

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
loadpath surface-edit match-all part.step --faces "12,13;20,21" [--continuity G2]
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

The report: `ok` (the edit's own measured verdict, the shell as closed as it
was and valid), `edit` (the `surfaceedit` result: `before`, `after`, `moved`),
`file` (valid, open edges, sewing tolerance, whether face order was kept) and
`gate`: `classa.check` on the input and on the file as read back (pass and
class), each neighbour of the edited face with its worst G0 / G1 / G2 before and
after, and the gate's failures at the edited face. The other sides of the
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

Only a face that is a B-spline surface of uniform clamped knots, not
rational, not periodic and untrimmed (its boundary is the four sides of the
parameter rectangle). Anything else is refused with the reason, never
approximated, and `info` counts them. The face a `match` is matched *to* can be
any face (a plane, a cone, a trimmed B-spline): it is only read. A side that
meets several faces (a T-junction) is refused for `match`; `match-all` needs
the faces' parameter directions to agree across the grid (face a's `u1` meets
face c's `u0`) and says which sides it found if they do not; it does not turn
faces.

On `pebble-after.step` (`loadpath surface`'s class-A example, 508 faces,
measured with `surface-edit info`): **1 of 508** can be edited (face 18, a
bicubic 7 x 9 with uniform knots). The other 507:

| Faces | Why |
|---|---|
| 312 | the bi-6 cap faces: degree 6 with interior knots of multiplicity 4 (a C2 piecewise surface); not one uniform-knot span set, and no exact re-expression as one (it would be C5) |
| 192 | trimmed (a rectangle with a corner cut out, an L) and also graded knots (1/16, 1/8, 1/4, 1/2, ... toward the edges) |
| 1 | trimmed, uniform knots |
| 2 | untrimmed bicubic with graded knots (exactly re-expressible with uniform knots by knot insertion; not done, two faces) |

So on a part from `loadpath surface` the intent tools reach the plain bicubic
patches and not its caps or trimmed faces; they are made for a part whose
faces came from `surfacing.Surface` (a fitted, lofted or blended skin) or from
a designer's CAD of uniform-knot patches. Supporting non-uniform knots means
`surfaceedit` carrying a knot vector through its basis and refinement code;
not done. Further limits of this layer:

- STEP names, colours and assembly structure are not carried (the file is read
  as one shape, as everywhere in loadpath); the shape type (a solid, a shell)
  and the face order are kept, so indices stay valid (`file.faceOrderKept`).
- The whole shape is sewn again and graded twice (5 to 11 s for the pebble's
  508 faces, 1 s for two patches); other faces keep their surfaces exactly.
- A face with few poles cannot keep every side's G2 and also match an edge:
  `hold auto` relaxes, and when even the edge curves cannot be kept it says so.
  Where the held sides' own edges meet the matched edge at a kink (the corner
  of two kinked patches), G1 at that corner is infeasible with those sides
  held and the report says `ok: false` with the numbers.
- `ok` is the tolerance of the `--class` asked (G0, G1 as the class limits,
  G2 as `surfacequality.joins`), not 1e-9; the report carries the measured
  values.

Not exposed yet: `blend` (it takes a face and an edge on each side, which the
file route would need a second face-and-edge addressing for) and the
freeform document's `edit` list.
