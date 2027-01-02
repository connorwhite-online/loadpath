# Class-A surface quality, as a check an agent can read

A designer judges a skin by zebra stripes, highlight lines and curvature
combs. `loadpath/classa.py` reads the same things as numbers, analytically
on the B-rep (surface derivatives to third order at every edge sample and
face grid point, in batch), and returns one pass/fail with the place to
fix. It does not look at pixels or a mesh.

```
loadpath surface-check part.step [--class A|A+] [--grid 12] [--sheet fails.png] [--crease-deg 10] [--creases 4,17] [--panel-gaps REACH_MM PITCH_MM] [--detail]
```

Exit code 0 passes, 1 fails, 2 is an error. `loadpath surface` adds the same
grade to its report as `quality` (and to the `.json` beside the STEP). MCP:
`loadpath_check_surface`. A failure it names (face, edge) can be fixed with
`loadpath surface-edit` (docs/SURFACE-EDIT.md). Python: `classa.check(shape, target="A")`,
`classa.check_file(path, sheet=...)`, `classa.edge_metrics(shape)` (every
edge), `classa.face_metrics(shape)` (every face). `surfacequality.edge_continuity`
now runs on the same batched engine (the old per-sample loop stays as
`edge_continuity_slow`).

## Gap and flush between open panels

Use `loadpath surface-check panels.step --panel-gaps 20 1` to look for
opposing rims within 20 mm at a maximum sampling pitch of 1 mm. Python
accepts `classa.check_file(path, panel_gaps=(20, 1))` and the MCP tool
accepts `panel_gaps=[20, 1]`. The optional `panelGaps` report leaves the
grade unchanged. G0 through G3 still apply only to shared edges.

Each pair uses the lower face index as the datum. At equal arc intervals
on each open edge, intersect the other rim with a plane perpendicular
to the datum tangent. Keep the nearest crossing if the rims face each
other and their tangents agree within `--crease-deg` (0 to 90°). The
bisector of their aligned normal lines in this section gives the height
direction. The report includes the following measurements.

* `gapMm` measures outward across the opening. Negative values indicate
  overlap in projection. `overlapMm` is the sampled length of datum rim
  with negative gap. Recessed glass can overlap a trim in projection
  without the two faces touching.
* `absFlushMm` measures the absolute height difference. `separationMm`
  gives the full distance, and `normalDeg` the acute normal angle.
* Median and p95 weight each station by its length on the datum.
  `--detail` includes both 3D endpoints for every station.

Choose reach for the assembly and reduce pitch to check convergence.
A coarse pitch can miss short runs or multiple crossings in one interval.
These are geometric candidates. Confirm the intended panel pairing before
applying a manufacturing tolerance. Face indices start at zero. Add one
to match the labels on the Carrera trim sheet.

## Areas meant to be flat

A mounting face or a lid can pass every edge limit above as hundreds of facets a few hundredths of a millimetre off each other.
`surface-check` reads every area that looks flat as one (`loadpath/flatfaces.py`) and reports `flatFaces`: how many faces each is
made of, how far it is from its own plane and the largest step between pieces within 2 mm. An area in many pieces with a step
over 0.01 mm fails the grade as metric `flat`. A crown, a drawn recess, a shallow taper of a few large faces and the round at a rim do not.
`python -m loadpath.flatfaces part.stl` reads a mesh the same way.

## Raw facets

Where smoothing stops short of a keep-out or the design space's edge, a stub's end or a torn rim is left as bare triangles. Every run
reads for them (`unevenness.facets`, `facets` in the `surface` block): four or more bare triangles that touch at sharp angles and are
together over 0.1 mm2, and are not the facets of a shape somebody drew. None on 25 designers' files.

## What is measured

At a point of an edge: T the edge tangent, n the normal, d = n x T (across
the edge, in the surface). II in the frame (T, d) has components W_TT, W_Td,
W_dd. The faces share the curve, so once they are G1 they share W_TT and
W_Td; the only thing left to differ is W_dd, the normal curvature of the
cross-section square to the edge, which is what a curvature comb across the
edge draws. Each edge uses 12 uniform interior samples by default.
On a B-spline face, the check solves for crossings of knot
lines in the edge parameter. This includes C4 knots that OpenCascade
can group into a single continuity interval. Straight UV lines use a
direct solve. For nonlinear UV curves, intersect the trimmed curve
with each distinct interior U and V knot line. Include repeated
crossings, isolated touches and interior ends of overlaps. Keep the
original continuity-interval probes as well. Treat the axes separately
on a periodic face. For each wrapped axis include the seam and translate
knots by whole periods. A straight trace stays between its endpoints.
For a continuous nonlinear trace, start in the period of its midpoint
and intersect successive seams in both directions until each side
has a miss. A curve can visit another period and return between its
endpoints, but it must meet every intervening seam.

Check every internal interval boundary, even between two well-sampled
spans. A quintic can peak exactly at the knot. For a span containing at
most `d` uniform samples, where `d` is the larger surface degree, also
check at least `d + 1` equally spaced interior points, rounded up to an
odd count to include the midpoint. A sample near a knot can miss a peak,
and opposite lobes can cancel at the midpoint. Extra probes contribute
to worst values. Only the uniform samples set the join centre and
reference curvature for the comb. Maxima remain sampled estimates.

On each side of an internal knot, check the nearest root and first
interior extremum of the degree-`n` Chebyshev polynomial, where `n` is
the odd probe count above. These lie `sin²(π/(4n))` and `sin²(π/(2n))`
of the adjacent span from the knot. Keep them on dense grids too.
Normal curvature depends on the squared transverse speed, so even
matching tangent planes can hide a peak between the knot and the first
uniform probe. On a widening STEP strip the jump measured 0.834 stripes
at the previous sites and 1.302 with these probes. The analytic peak
was 1.304.

At the default density the six unmodified Carrera networks used 45
sites per join, up from 37. All 24 joins retained A+. In a separate
stress test, reduce the transverse speed near one knot on each of six
joins, then offset the third control row on one side. Across seven
speed ratios, the jump exceeded one stripe in 18 of 42 cases before
and all 42 after, matching the independent STEP curvature check. The
slow regions triggered the face-comb mask on both patches. Only the
shared edge is under test here.

On split joins and on single spans with `d ≥ 5` (the quintic panel
degree or higher), also probe just inside each end. The `n` equally
spaced probes above divide a span into `n + 1` cells. In the cell
next to the vertex, take the nearest first-kind Chebyshev node, a
fraction `sin²(π/(4n))` of the cell width from the vertex. Keep this
spacing even on well-sampled spans. With a linear edge parameter,
a clamped quintic end basis retains 99.2% of its peak there, versus
51% at the first of seven equally spaced probes. The vertex itself
stays out of the grade.

On a two-patch Carrera hood test, lifting one pole in the third row
preserved tangency but introduced a curvature break. After STEP
readback the nearest probe moved from 12.50 to 0.16 mm along the
projected edge. The measured jump went from 0.769 to 1.488 stripes,
above the one-stripe limit. At the default density each unedited
Carrera join went from 35 to 37 sites. All 24 retained A+.

For a single quintic span, the first of 12 uniform edge samples sees
only `(12/13)⁵` of a clamped end basis. Inserting a knot without changing
the surface could turn a pass into a failure. From each of the four
passing joined Carrera windows, take a Bézier cell and orient its
quintic direction along U. Split it at mid-V. Move an end pole of the
third row from the join along the surface normal to introduce a
jump of about 1.22 stripes while preserving tangency. Test
both ends and both signs. After STEP readback all 16 breaks went from
0.818–0.819 stripes to 1.212 at the default density, versus 1.221–1.222
at 8,192 independent OpenCascade derivative sites. All 16 now fail the
one-stripe limit with or without a midpoint knot. All four smooth and
16 sub-limit controls still pass. At 36 uniform samples the original
check already caught these breaks.

On a polynomial patch of degree two through four in both directions,
check for a rapid drop in bending along a straight isoparametric
trace. Only the direction along the join needs to be a single Bézier
span. Write the trace as `v = constant` with `u` increasing from
the corner. On a Bézier boundary the second differences across
the first three rows are the Bernstein coefficients of `D = S_vv`
up to a common factor. Call the first two
coefficients `d` and `e`. With degree `p` along the join, the inward
derivative at the corner is `p (e − d)` in the same units. If
`d · (d + p (e − d)) < 0`, the tangent line to `|D|` reaches zero
before the far end. Add the same Chebyshev inset at that end of
the retained trace. Test both directions independently. This only
selects samples. The grade still uses the actual normal curvature
and can miss peaks, including breaks just above one stripe.

At an interior trim, evaluate the second derivative of the transverse
basis on the retained span. At a knot the discarded side can be flat
while the retained side bends. At a clamped boundary with transverse
knots, scale the second pole step by the ratio of the first to the
second derivative knot width before differencing the two steps.

Interpolate one cell from each of the six Carrera STEP windows at
degrees two, three and four. Split at mid-V and offset a third-row
end pole in either normal direction at either end. After STEP readback
the default check caught 72 of 72 injected breaks, up from zero.
The jump rose from 0.828–0.976 to 1.102–1.127 stripes, compared with
1.140–1.145 from 8,192 independent OpenCascade samples plus both
ends per join. All 18 smooth and 72 sub-limit controls kept their
grades. Inserting a midpoint knot or using 36 regular samples already
caught all 72 breaks. These are inspection fixtures, separate from
the 24 joins on the original windows.

Extend the second patch of each pair and trim it back to the same
join. This used to hide all 72 breaks again. Probing the retained
side caught all 72 after STEP readback, both with and without an
inserted transverse knot at the trim. All 90 controls kept their
grades. These counts describe the same 162 shapes in each representation.

A polynomial join can still pass those probes with a narrow break
just over one stripe. For two non-rational B-spline faces, let `p`
be their largest degree and `J` the measured stripe jump. If all
jumps are at most one, fit a line through the two nearest samples of
`J^(1/p)` at each end. This is exact for a jump proportional to a
clamped end basis `(1-s)^p`. Where the line predicts a crossing
between the outer sample and the vertex, measure again halfway
from that crossing to the vertex. Recheck only those joins, once,
with all previous sites and the original network comb reference.
The prediction can overshoot. Only interior measurements count.

On the same 162 trimmed Carrera pairs with the edits rescaled to
0.999 and 1.001 stripes, the default check caught all 72 breaks
at 1.001, up from zero. All 90 smooth or sub-limit cases kept their
grades. Independent STEP derivatives confirmed each new measurement.
The end model alone can miss peaks between interior sites.

On a rational spline, the weights can compress the same physical
break into a much shorter parameter interval. For a straight,
affinely parameterized UV trace along a constant-u or constant-v
line of a clamped nonperiodic surface, keep all the existing probes
and add an inset from each end. Read the first `p + 1` boundary weights,
where `p` is the degree along the edge. Choose the smallest `r ≥ 1`
such that `w[i] ≤ w[0] r^i`. For the Chebyshev inset fraction `s`
above, use `s / (r (1 − s) + s)` of the terminal span. Bézier
extraction at the clamped end blends only weights 0 through i for
control i, so the rational end basis retains at least `(1 − s)^p`.
This bounds the basis contribution. Curvature maxima remain sampled.

Across 960 analytic STEP cases this caught 448 previously missed A+
failures, kept 32 existing failures and passed all 480 controls.
On split cells from six Carrera regions, weights `4^i` hid a deliberate
curvature break at either end in both directions, with and without a
midpoint knot. All 48 false A grades now fail the one-stripe check.
All 72 controls kept their grades. On the hood, the nearest probe moved
from 0.833 to 0.209 mm along the join. The measured jump rose from
0.984 to 1.007 stripes, versus 1.013 at 8,192 independent interior
OpenCascade sites. The 24 original joins kept identical reports at
six densities. Grading 12 loaded rational cases took 341 vs 340 ms
against `d5770470` (median CPU time over 24 alternating warm pairs).

Even the weight-adjusted inset can miss a jump only slightly above
one stripe. When either B-spline face is rational, use the same
two nearest sites and degree `p` as in the polynomial check above.
Let `s` be the edge parameter fraction from the end under test and
`z = s/(1-s)`. For weights proportional to `r^i`, an end basis gives
`J = A/(1+r z)^p`. The reciprocal root `J^(-1/p)` is a straight line
in `z`. Fit that line only for positive jumps decreasing into the edge.
An intercept strictly between zero and one suggests a crossing.
Map the crossing back to edge parameters and measure halfway to
the vertex. Keep all previous measurements and the original comb
reference. Neither the predicted intercept nor the vertex is graded.
Other weight profiles and peaks between sites can still escape.

Against `dbff6ffb`, this caught 36 of 36 previously missed analytic
STEP breaks at 1.001 stripes. All 108 controls retained their grades.
For a separate check, take the widest knot cell of the first face
in each passing Carrera `--joined --polish` window and split at mid-V.
Use weights `4^i` along U, reversed for the opposite end. Displace a
third-row end pole along the normal in either direction, with and
without subsequent midpoint knot insertion. Set the displacement
from the unedited diagonal and the squared transverse speed normal
to the join. The new measurement caught all 32 marginal breaks, up
from zero. Independent OpenCascade derivatives at 8,192 interior
sites per reopened join confirmed the failures. The other 80 pairs
(smooth, 0.999 and 1.05 stripe targets) kept identical results.
On one edited hood join, the closest site measured 0.993152 stripes
at 0.714 mm from the vertex. The added site measured 1.000500 at
0.045 mm. This costs a second evaluation of the affected join.

The same end checks apply when a B-spline meets a native STEP
plane. A plane contributes zero normal curvature in every direction,
so the spline alone supplies the degree and weight model. This
does not extend to cylinders or other curved supports. As before,
only an interior measurement can overturn a passing grade.

Against `f29a0c8c`, 24 analytic plane joins at 1.001 stripes went
from passing to failing. All 72 controls kept their grades. For
a separate test on the four passing Carrera windows, take the
upper half of the widest knot cell described above. Straighten
the common edge to its chord, give the next row a constant
transverse offset and project the third row into that plane.
Attach a rectangular plane and repeat the third-row edits with
uniform or geometric weights. Reopen each pair again with the
rectangle represented by a bilinear spline.

The stripe check caught 64 of 64 marginal breaks on native planes,
up from eight. Independent OpenCascade derivatives at 8,192 interior
sites per join confirmed the 56 new failures. The other 168 native
plane reports and all 224 bilinear controls were unchanged. Both
representations now agree on the stripe decision. Separate G0
failures on some rational STEP joins remain. On the unedited
windows all 20 spline faces and four accepted zebra images matched.
Timing the 56 newly rechecked joins in memory, including part size
and edge grading, took 17% and 11% more CPU in two blocks of 16
alternating warm pairs. Full grading of the five original shells
changed by less than 0.4% in either block of 32 pairs (median
paired changes).

A peak can also lie between regular samples in the middle of a
join. On joins eligible for the end checks, fit a parabola through
each sampled local maximum and its two neighbours in edge parameter
order. Use the actual spacing, including knot probes. Keep all
measurements but skip fits across gaps within machine epsilon on
the normalized edge. If a fit exceeds one stripe while the measured
jumps all pass, include its peak in the same recheck. Two equal
high samples can suggest the same midpoint. Measure it once. Only
surface measurements count. A peak without a nearby sampled maximum
or with a different profile can still escape.

Against `ca74aab2`, this caught 72 of 72 analytic STEP breaks, up
from 24. All 84 controls passed, including 12 flat-topped profiles
where the quadratic predicted a break. On the six Carrera cell
interpolants at degrees two through four, retain the middle eighth
across the join. Offset the third row along a fixed normal with a
quadratic profile peaking at one third, one half or two thirds of
the join. Test both signs after STEP readback. At 12 regular sites
the check caught all 108 injected 1.001-stripe breaks, up from zero.
Each needed one additional measurement. The 108 controls at 0.999,
18 smooth joins and 108 clear breaks at 1.05 kept their grades.
The same decisions held after reversing and exchanging parameters
on the trimmed face. At 36 sites both versions caught every break.
Independent OpenCascade derivatives at 8,192 interior sites per join
confirmed the peaks. These edits test inspection only. The original
24 shared joins kept their A+ grades at all six densities.

Grading 18 loaded midpoint breaks at 1.001 took 74.1 ms before and
91.1 ms after, including the second pass on those joins. For the
six unedited networks the batch medians were 46.6 and 46.1 ms.
The median paired CPU changes were +21.2% and -0.7% respectively
over 32 alternating warm pairs after STEP import.

A rational change of parameter can move the sampled maximum even
when the physical join stays fixed. For example, on the tangent
graph `z = 4 h x (1-x) y²`, the jump at `y=0` peaks at `x=0.5`.
With weights `r^i` on both surfaces this point is at `u=1/(1+r)`.
Fitting a parabola in `u` can miss the peak altogether.

On rational joins, also fit the parabola using the two 3D chord
lengths between the three samples. On a straight edge with evenly
spaced Bézier poles and geometric weights, the chord fraction `z`
and the parameter fraction `u` within any such triple satisfy
`z/(1-z) = R u/(1-u)`. Infer `R` from the middle sample and invert
at the predicted peak. Use one representative for edge parameters
within machine epsilon of the normalized span in this fit. Keep
all earlier samples and predictions. On curved edges the mapping
is approximate. Only the measured jump at a probe can fail a join.

Against `365620b7` this caught 72 of 72 analytic 1.001-stripe
breaks after STEP readback, up from 39. All 144 controls retained
their grades. On each passing Carrera window, split the widest
knot cell of the first face at mid-V and retain the middle quarter
across the join. Interpolate third-row normal displacements at six
evenly spaced U sites for a quadratic jump peaking at one third,
one half or two thirds. Test both signs at weight ratios 1, 4,
1/4, 16 and 1/16. The default check caught 120 of 120 marginal
breaks, up from 58. Independent OpenCascade derivatives at 8,192
interior sites per join confirmed all 62 corrections. The 260 smooth,
0.999 and 1.1 stripe controls kept identical reports.

This is a sampling check. On a separate set of asymmetric cubic
profiles both versions caught 28 of 32 marginal breaks and passed
all 32 below-limit controls. Both missed the peak at 0.683 of the
original span with a weight ratio of 1/8 on all four panels.
For the 120 quadratic marginal joins, 62 needed a new measurement
pass and 31 added a point to an existing pass. Two blocks of 12
alternating warm pairs took 21.0% and 11.6% more CPU by median
paired change, including part sizing and edge checks. Grading the
five original shells changed by -0.1% and +0.5% over 32 pairs each.

A stripe can turn more than one degree even when the curvature
jump is well below one stripe. Fit the visible angle separately,
using both parameter and chord spacing on rational joins. Measure
the proposed sites together with any curvature probes. Keep the
original samples and comb scale. A prediction alone cannot fail a join.

Against `020e137b`, the default check caught 72 of 72 analytic
1.001° turns after STEP readback, up from 24. All 84 controls passed,
including 12 flat peaks at 0.99995°. With geometric weights it caught
36 of 36, up from 16, and passed all 48 controls. These are sampled
maxima. The worst remaining underestimate on the reweighted breaks
was 0.00082°.

For the six Carrera windows, use the same middle-eighth trims and
third-row edits as above. Set visibility from the source car's
5910 mm diagonal and scale each edit by its peak stripe angle.
At 12 sites the check caught 108 of 108 injected 1.001° turns, up
from 33. Each correction needed one extra site. Independent STEP
derivatives at 8,192 interior sites per join confirmed the breaks.
Both representations agreed. All 108 controls at 0.999°, 18 smooth
joins and 108 clear breaks at 1.05° kept their decisions. At 36 sites
both versions caught every turn above the limit. On the original
networks all 24 joins retained A+ at six densities.

### Asymmetric peaks between samples

A three-point parabola can underestimate a skewed peak or predict a
crossing at the wrong location. For four consecutive samples, blend
the two overlapping parabolas linearly between the outer sites. This
gives a cubic interpolant. Only use its middle interval, with rising
and falling flanks and a derivative changing from positive to negative
inside. If the cubic predicts a break at the existing quadratic probe,
keep that probe alone. Otherwise also measure the cubic peak if it
exceeds the limit. For a rational join, repeat in chord distance.
Estimate the local fractional linear map from both outer sites and
use the geometric mean of their ratios so reversing the join gives
the reciprocal ratio.

Against `8321d3b4`, the default check caught all 32 of the asymmetric
Carrera breaks above, up from 28. On the same four curved cells,
also interpolate a quartic profile
`1 - ((U-c) (1+s (U-c)) / (1+|s|))²` at the six displacement sites.
Use centres 1/4, 3/8, 5/8 and 3/4, skew ±1/2, weight ratios 1, 6,
1/6, 12 and 1/12, and positive targets 0.9995 and 1.0005 stripes.
Detection rose from 156 to 160 of 160. All 192 below-limit controls
across both families passed. Independent OpenCascade derivatives
at 8,192 other sites per reopened join confirmed each decision.
All 380 earlier quadratic cases retained their grades.

In a separate angle check, the two graphs have equal curvature
along the join and a cubic difference across it. At four regular
sites the checker caught 48 of 48 turns over one degree, up from
28. At 12 sites it caught 48, up from 44. All 32 controls at
0.999° passed. The curvature jump stayed below one stripe.

These are sampled checks. A peak outside a bracket or poorly
modelled by both fits can still escape. The extra measurements
share the existing recheck pass and can cost time on safe joins.

### Stripe turns near a vertex

A turn that grows towards a vertex has no interior maximum to fit.
Use the two nearest sites to extrapolate `sin(1°)/sin(turn)` in
`z = s/(1-s)`, where `s` is the edge parameter fraction from that
end. For a common principal direction along the edge and same-sign
transverse curvatures `a,b`, the maximum satisfies
`sin(turn) = |b-a|/|b+a|` when visible. With constant `a` and a
change `b-a` proportional to `(1+r*z)^(-p)`, the reciprocal sine is
convex. Its secant can predict a crossing even when the join passes.
If the extrapolated intercept lies strictly between zero and one,
measure inside the predicted interval at the first Chebyshev root
from the vertex, using the current sample count. Only the measured
angle can fail the one-degree test.

Against `c8176c70`, this caught 96 of 96 analytic STEP breaks at
1.001° and 1.05°, up from 36. All 96 controls passed. On trims
from the six Carrera windows, move just the first or last pole in
the third row in either normal direction. At car scale the check
caught 144 of 144 injected breaks, up from zero, starting with
either 12 or 36 sites. OpenCascade derivatives at 8,192 interior
sites per join confirmed the turns. Both STEP representations
agreed. At 12 sites all 72 edits at 0.999° also needed a second
pass and stayed below the limit. The 18 smooth pairs needed no
extra sites.

The secant can put that probe outside a narrow break. The visible
maximum can also follow a moving boundary of the light directions.
At a double root of `|W γ|² = visible²`, a first-order change along
the edge can move the boundary by the square root of that change.
Fit the two nearest turns separately against the square root of
parameter distance from the vertex. If the line crosses the limit
before the first site, take the first Chebyshev root in that
coordinate and square it to recover the inward distance. Skip this
fit for sites separated by at most machine epsilon times the edge
parameter range. Keep every previous probe and measure the new
site in the same recheck, strictly inside the edge.

Against `41f0ef57`, this caught all eight 1.0001° polynomial turns
of degrees two through five at 12 sites, up from four. On 156
reopened STEP pairs from the roof, hood, windshield and rear window,
change one terminal pole in the third row or leave the join smooth.
Use three weight progressions per shape and the full car diagonal
for visibility. Independent OpenCascade derivatives at 8,192
interior sites per pair found 102 breaks. Detection rose from 93
to 100 at 12 sites and from 94 to 102 at 36. All 54 controls
stayed clear. At 12 sites the recheck ran on 130 pairs, up from
99. Two hood edits with sub-limit ends still missed an interior
peak around 1.15°. The unedited Carrera grades were unchanged.

### Stripe turns where visibility changes

The largest turn can occur between two falling angle samples.
For a shape operator `W`, the extreme lengths of `W γ` over unit
directions are the magnitudes of its principal curvatures. Track
the **signed** curvatures on each side. A curvature can cross both
`−v` and `+v` in one interval even if its magnitude looks constant
at the two samples, where `v` is the stripe pitch divided by part size.
At either crossing the range of visible directions can change.

Interpolate each crossing in distance along the join. Convert a
distance fraction `z` to a parameter fraction
`z / (z + (1−z) sqrt(speed_left / speed_right))`. This is exact
for a fractional linear distance map. At G1, two visible gradients
separated by angle `θ` need a transverse curvature jump of at least
`2 v sin(θ/2)`. Skip this prediction if both sampled jumps are too
small for a one-degree break. These assumptions only select probes.
The existing recheck measures the actual surfaces at each site.

Against `e41ba7a2`, the two missed hood joins above now measure
1.131° and 1.133° at 12 sites. All 102 breaks were detected at
both densities. On the same four windows, repeat the third-row
edits at both ends in both directions with vertex turns of 0.7°,
0.88°, 0.97° and 0.995° and successive weight ratios of 2, 3, 6
and 8 from the edited end. Independent STEP derivatives at 8,192
other sites per join found 24 interior breaks in these 256 pairs.
Detection rose from 0 to 21 at 12 sites and from 8 to 20 at 36.
All 232 safe pairs stayed clear. Missed peaks ranged from 1.015°
to 1.017°. The two grids use different sites, so a denser run
can still miss a peak found at the lower density.

The limiting light can continue to turn past a crossing. For example,
when the shape operators are `diag(k, ±d)` with `k > v > d > 0`,
both gradients reach visibility at
`tan² ψ = (k²−v²)/(v²−d²)`. Their turn there is
`2 atan(d |tan ψ|/k)`. On a saddle where the transverse curvatures
change sign, this can exceed one degree **between** crossings.

Keep the predicted crossings from both faces and use them to split
each affected gap in distance. Sample each piece as for a sparse
spline span, with at least degree plus one interior points, rounded
up to include the midpoint. If a sampled local maximum borders the
gap, also sample the gap across that maximum when its jumps pass
the same screen. Extend only once. All sites go into the existing
recheck. The prediction still needs a visible turn somewhere on
the join and can miss a stripe hidden at every initial sample.

Against `e234de28`, the 256-pair sweep above went from 21 to 24
of 24 detected breaks at 12 sites and from 20 to 24 at 36. All
232 controls stayed clear. The 156 earlier pairs retained every
decision. Together they used 9,065 distinct sites at the default
density, up from 7,931, with the same 220 joins rechecked. On the
other three faces of each window, repeat the edits with vertex
turns of 0.85°, 0.925° and 0.999° and ratios of 1.5 and 5.
Both versions caught all eight breaks and passed all 280 controls
at both densities. The unedited STEP grades were unchanged.

### Stripes hidden at every initial sample

Two spline faces can show a stripe only in a short interval between
samples. A zero turn everywhere on the grid gives no angle peak to
fit. Instead, on each side take the largest absolute principal
curvature `ρ = max |W γ|` over unit directions. Both gradients must
reach the visibility threshold `v` for the same light. The smaller
of the two radii therefore bounds their common visibility from above.

If every sampled turn is zero and this bound never exceeds `v`,
look for an interior peak above `v` with the existing quadratic and
cubic fits. For rational joins also fit in chord distance. Use the
same transverse jump screen as for visibility crossings. The bound
can overestimate visibility because the principal directions can
differ. Only the measured turn at a new site can fail the check.

Against `683f27ca`, use the widest quintic span and widest transverse
span of each of the 16 faces of the four passing joined windows.
Bisect across the span and retain the middle quarter as above.
Set `v` from the unedited trim pair's diagonal. At the six Greville
stations prescribe a principal curvature
`k = v (1 ± 0.0001 − (u−c)²)`, with `c` at 0.37 or 0.5. Solve
`dd = k − Td²/(k−TT)` for the transverse curvature. Move the third
pole rows to realize this value on one side and add 0.1 or 0.6
times `v` on the other. Use successive weight ratios 1, 3 and 1/3.
The targets at the design stations do not determine the grade.

Independent STEP derivatives at 8,192 other positions per pair found
60 one-degree breaks among 384 cases. Detection rose from 48 to 60
at 12 samples and from 56 to 60 at 36, with all 324 controls clear.
At 12 samples 256 pairs needed a second pass, up from zero. Using
each edited pair's own diagonal gave the same decisions. The 700
earlier Carrera cases retained every probe and result. A join with
an already visible but underestimated turn can still miss the limit.

### Stripes visible at only some samples

The measured turn can drop to zero at a visibility cutoff while
the principal curvatures stay smooth. On joins already selected
for a visibility crossing recheck, fit the bound if some samples
exceed the cutoff and others do not. Measure the predicted peak
in that same recheck. The strongest turn can be offset from the
peak, so also apply the sparse span rule to the
gap containing it. Keep the transverse jump screen and all prior
sites, including any cuts already inside that gap.

For a repeatable check against `614b5364`, use the same spans and
weights as above. Set `k/v = 1 + m − (u−c)²` with `m` at 0.001 or
0.006 and `c` at 0.4 or 0.6. At `c`, take a limiting light `γ`
with transverse component `w` and unit vector `(x,y) = Wγ/v`.
Adding `j v` to the transverse curvature gives
`tan θ = |x j w| / (1 + y j w)`. For each target of 0.97°, 1.001°
or 1.05°, take the smallest positive `j < 0.95` with `y w > 0`.
Of 192 designs, 30 on the roof and 36 on the hood admit such a
jump. Export each in three parameterizations. The peak can occur
away from `c`.

Independent STEP derivatives at 8,192 other positions per pair
found 147 breaks and 51 controls. With the unedited trim diagonal,
detection at 12 samples rose from 143 to 147 with all controls
clear. The four additional detections cover three roof edits.
Final sites rose from 6,116 to 6,501 with the same 69 joins
rechecked. With each edited pair's own diagonal, detection rose
from 145 to 147. Both versions caught all 147 at 36 samples.
Strong reparameterization or jumps too small to trigger a
crossing recheck can still hide a peak.

### Narrow peaks on unevenly spaced joins

A local fit to the curvature can miss the visibility cutoff when
the peak lies near the end of a wide gap. For a parabolic normal
section `z = a x²/2`, the curvature is `K = |a|/(1+a²x²)^(3/2)`.
Thus `K^(-2/3)` is quadratic in `x` and the affine arc length
element `K^(1/3) ds` is proportional to `|dx|`. If `x` is fractional
linear in the edge parameter, its speed varies as the inverse
square of a linear function. The mean speed across a gap then
equals the geometric mean of its endpoint speeds.

Use the common visibility bound above as a local estimate of `K`.
Fit the inverse power at three samples around a maximum, including
the first or last three for an end maximum. Only probe a positive
minimum inside the sampled interval that predicts visibility.
Keep every earlier site. On a general join the limiting curvature
may be transverse to the edge or switch sides. The fit only suggests
a location to measure the actual turn.

Against `8c605fb1`, use bicubic graphs `z = (x² ± d y²)/2` with
`x = w(u−c)`, `0 ≤ u ≤ 1`, joined at `y = 0`. Set
`h = tan(θ/2)`, `d = v h / sqrt(1−v²+h²)` for a maximum turn
of `θ`. Use widths 1.75 and 3.5 with uniform geometry scales 10
and 0.25 respectively, scaling the inspection size by the same
factor. Combine centres 0.085, 0.216, 0.346, 0.582, 0.767 and
0.915 with `v` of 0.9986 and 0.9996, angles 0.9998°, 1.0002°
and 1.0125°, and successive weight ratios 1, 2.5, 0.4, 6 and 1/6.
Across these 360 reopened STEP pairs detection rose from 98 to
240 of 240 breaks at 12 samples and from 195 to 240 at 36.
All 120 controls stayed clear.

Repeat the preceding Carrera edit with centres 0.18, 0.31, 0.69
and 0.82, margins 0.0003, 0.0018 and 0.004, targets 0.98°,
1.0005° and 1.02°, and weight ratios 1, 4 and 1/4. Set the jump
at the specified centre before solving at the six Greville sites.
Of 576 designs, 228 admit a jump in range. On their 684 STEP pairs,
the independent 8,192-site check found 564 breaks. Both versions
caught 548 at 12 samples and 562 at 36, with all 120 controls
clear. At 12 samples the mean absolute peak error fell from
0.016328° to 0.016325°, using 24,185 sites instead of 23,861.
A visibility peak can still be offset from the worst turn.

### Stripe turns away from the curvature peak

When the jump or mixed curvature varies along a join, a stripe can
turn most sharply just before it disappears. For each gap with a
predicted visibility peak, estimate distance from the geometric
mean of endpoint speeds on each neighbouring interval. Interpolate
the common visibility bound in that distance using `p+1` consecutive
sites around the gap, rounded up to an even count when available,
for the larger spline degree `p`. Merge sites coincident to edge precision
only for the fit.

Use the peak proposal with the largest positive fitted margin.
On either side, stop at a bracketed cutoff or the gap endpoint.
Apply the sparse span rule on each side, including the outer
Chebyshev node near each end. Keep all earlier sites. Only actual
surface derivatives enter the grade, in the same single recheck.

Against `2a39399a` on the 684 reopened Carrera pairs above, the
12-sample check caught 564 of 564 breaks, up from 548. Mean absolute
peak error against the independent 8,192-site check fell from
0.016325° to 0.014546°. The same 324 joins needed a second pass,
with 29,369 total sites across the set, up from 24,185. At 36
samples the count rose from 562 to 564 breaks and from 41,565 to
45,661 sites. All 120 controls stayed clear at both densities.

This remains a sampled test. For example, on
`z = (x² ± A(x)y²)/2` with linear `A`, set `u = 1+x²`. Within the
visible interval, when `|A|/sqrt(u) < v`, the squared tangent of
half the turn is `A²(1−v²u³)/(v²u−A²)`. The maximum can lie
between probes even with an accurate cutoff.

For a separate check, take `−c ≤ x ≤ 1−c` with `c` at 0.43, 0.5
and 0.57. Use `v` of 0.9964 and 0.998 and weight ratios 1, 3 and
1/3. Choose the value and slope of `A` as in
`test_hidden_stripe_turn_off_the_curvature_peak` for turns of
0.995°, 1.001° and 1.005° stationary at `x = ±0.0045` or `±0.0056`.
On these 216 STEP pairs detection rose from 88 to 136 of 144 at 12
samples and from 126 to 136 at 36. All eight misses at each
density were 1.001° turns. The 72 controls stayed clear.

### A turn maximum between visibility probes

The curvature vertex and the strongest turn can even lie on opposite
sides of a regular sample. Use the whole three-site affine fit above
to predict an additional measurement. Keep the curvature vertex and
all earlier probes in the same recheck.

At G1, if the transverse curvature changes by `J`, the two stripe
gradients differ only in their transverse components, by `J γ_y` up
to sign. For a small jump and light direction `γ`, the turn in
radians is approximately `|J γ_y (Wγ)_x| / |Wγ|²`. Take the side
with smaller spectral radius. Write its principal curvatures as
`k,l`, with `|k| > |l|`, and the direction of `k` as `(c,s)`.
Turning the light by a small angle `φ` from that axis gives

```text
γ_y (Wγ)_x / k ≈ cs + (c² − (l/k)s²) φ
|sin φ| ≤ sqrt(1 − (v/k)²) / sqrt(1 − (l/k)²)
```

Near the visibility cutoff `v`, approximate `|Wγ|` and `|k|` by
`v` in the turn scale. Estimate the constant and angular terms at
both ends of the triple, taking the larger turn over the two light
directions. In units of the fitted half-width, call the displacement
from the vertex `u`. Approximate the angular range by its value at
the vertex times `sqrt(1−u²)`. Keeping the slope `m` of the two
terms at the vertex and the angular term's height `h` gives the
profile `constant + m u + h sqrt(1−u²)`. Its maximum is at
`u = m / hypot(m,h)`. Skip the shift for equal principal magnitudes
or a zero height or slope. This local approximation can be poor
for a broad visible interval or a change of limiting side. Only
the measured angle on the actual join determines the grade.

Against `9b9f27e3`, the 216 varying-curvature pairs above gave 144
of 144 detections at both 12 and 36 samples, up from 136 at each.
All 72 controls stayed clear. On the 684 edited Carrera pairs at
the fixed reference size the 12-sample mean absolute peak error
fell from 0.014546° to 0.014470°. The same 324 joins were rechecked,
with 29,721 total sites across the set, up from 29,369.

Using each edited STEP pair's own diagonal changes the visibility
cutoff. An independent 4,096-site check found 594 breaks. At 12
samples, detection rose from 592 to 594. Both recoveries were the
same roof edit with weight ratios 4 and 1/4, peaking at 1.000236°.
Both versions caught all 594 at 36 samples. All 90 controls stayed
clear. The one-degree limit is unchanged.

### A visible stripe before the first sample

A sampled maximum at the first or last site can hide a turn in the
gap to the vertex. Continue the three-site affine fit above into
that gap. For the outermost two sites `a,b` in inward order, let
`q = sqrt(speed) K^(1/6)`. One unit of outward distance in the fit
is the affine length of the interval from `a` to `b`. At distance
`z`, the fractional linear inverse gives

```text
t = a + (a−b) z q₁ / (q₀ + z (q₀−q₁))
```

Require a positive denominator and a site strictly between `a` and
the vertex. Check the curvature maximum and the shifted turn
separately. Even a maximum beyond the edge can put the turn inside.
For a convex inverse curvature power, the continued secant through
the two outer samples lies below the curve. If that line reaches
the visibility cutoff in the gap, try the outer Chebyshev node of
the remaining interval toward the vertex. If the larger absolute
normal curvature switches between the edge and transverse directions
in the outer triple, also fit the smaller absolute edge curvature of
the two sides. These are sampling models. The original derivative
checks, open endpoints and single recheck still apply.

Against `47c8f451`, repeat the 360 scaled bicubic pairs above with
centres 0.0008, 0.005, 0.017, 0.983, 0.995 and 0.9992. Detection
rose from 156 to 240 of 240 breaks at 12 samples and from 162 to
240 at 36. All 120 controls stayed clear.

For the Carrera edits above, use these two sets of inputs with the
unedited trim diagonal. Counts include three parameterizations per
edit. The independent check uses 8,192 shifted sites on each reopened
STEP join. Both densities gave the same counts.

| Centres | Margins | Targets (degrees) | Weight ratios | Breaks detected before → after | Controls clear |
|---|---|---|---|---|---|
| 0.0005, 0.002 and their reflections | 0.00002, 0.0002 | 0.98, 1.0005, 1.02 | 1, 4, 1/4 | 80 → 96 of 96 | 72 |
| 0.0009, 0.004 and their reflections | 0.000045, 0.0008 | 0.985, 1.001, 1.01 | 1, 3, 1/3 | 136 → 144 of 144 | 72 |

At 12 samples, 214 of the 384 joins needed a recheck, up from
178. Total sites rose from 15,634 to 15,792. Using each edited
pair's own diagonal instead changes the visible light range.
Detection then rose from 244 to 270 of 270 breaks with 114 controls
clear. A finite set of probes can still miss narrow turns.

The first interior row also matters. On a clamped side the transverse
derivative scales with the ratio of the interior and boundary weight
sums. A fast increase in the interior sum can suppress the measured
curvature even when the boundary weights are constant. Compute the
same growth bound for the first interior row. If it exceeds the
boundary bound, add its closer inset and retain the boundary probe.
An affine UV trace can miss a corner by STEP roundoff. Use the UV
classifier tolerance to select these extra probes, requiring exact
ends on terminal spans no wider than twice that tolerance. Evaluate
on the actual trace, including any gap.

On the graph `z = h (1−x)^p y² / (1+a x)²` joined to a plane at
`y=0`, the curvature jump is `2 |h| (1−x)^p / (1+a x)²`. Across
256 reopened cases with both parameter directions and both ends,
the new probes caught 96 missed breaks and kept 32 existing failures.
All 128 smooth or below-limit controls retained A+.

For each of the four passing joined Carrera windows in
[RESURFACE.md](RESURFACE.md#constraining-the-polish-on-individual-rays),
split a single quintic span across its middle and replace the upper
cell's transverse parameter `v` by `r v / (1−v+r v)`, with
`r = (1+128 u)/16` or its mirror. Multiplying homogeneous control
row j by the polynomial `r^j` preserves the surface. Displace the
end pole two rows in along the surface normal to target 0.95 or 1.05
stripes at the endpoint, in both signs, with and without a midpoint
knot. At 12 samples all 32 above-limit joins changed from A to failing
and all 48 controls retained their grades. On the split hood cell the
sampled jump rose from 0.993 to 1.043 stripes against 1.050 at 2,048
independent OpenCascade sites. These are manufactured defects.
The probe rule still samples peaks and excludes nonlinear UV traces.

Against `b856b982`, grading the five original shells at A+ took
74 vs 69 ms. Grading 12 modified cells at A took 617 vs 578 ms
(first end, midpoint knot, targets 0, 0.95 and 1.05). These are
median wall times over 24 alternating warm pairs on one CPU with
STEP already loaded. The original shells kept identical grades.

**Partial sides and interior trims.** A trim can start inside a span.
Use de Boor's triangle at the cut to recover the first `p + 1` weights
in the direction of the join. For a join inside the surface, also
apply this construction across the join. The wire orientation selects
the retained side, including at repeated knots. Its first two rows
give the boundary and inward weights for the same growth tests.
Only the active controls enter this calculation. The surface and its
UV trace stay unchanged. Interior lines require an exactly constant
coordinate. The near-corner allowance above still applies on outer sides.

Across 768 reopened analytic STEP cases the default check caught 192
previously missed breaks, kept 192 existing failures and preserved
all 384 control grades. On the Carrera cells above, trim both faces
to `[1/65536, 7/8]` in u measured from the edited end. At 12 samples
all 32 above-limit cases changed from A to failing. All 48 controls
kept their grades. On the split hood cell the jump rose from 0.989
to 1.039 stripes, against 1.046 at 2,048 independent OpenCascade
sites. These defects were introduced on purpose. The original
five shells kept identical reports.

Against `c5b1d24e`, the original five A+ checks took 55.5 vs 53.6 ms
and the same 12 modified A cases as above with the new trims took
823 vs 863 ms (24 alternating warm pairs on one CPU, STEP loaded).
The extra probes cost work on trimmed rational joins. The paired
95% intervals for total grading time included zero change in both
batches.

**Interior peaks.** The end probes can miss a break inside the join.
For a degree `p` Bézier boundary with weights proportional to
`r^i`, the rational basis is the ordinary Bernstein basis evaluated at
`x = r u / (1−u+r u)`. Its interior functions peak at `x = i/p`.
With unequal end weights, take `r = (w[last]/w[first])^(1/p)` and
also probe `u = i / (i+(p−i)r)` for `0 < i < p`. Use the whole retained
interval and the boundary weights at its ends, including at cuts.
Knot insertion preserves the end weights and these sites. General
weights and curvature profiles still have no guarantee of a sampled
maximum. Uniform markers and the comb reference stay unchanged.

On 504 analytic STEP joins with unmasked face checks, this corrected
40 false A+ grades and retained all 252 below-limit control grades.
On 84 circular joins it caught eight missed stripe direction changes
at 1.01° even though the jump stayed below 0.03 stripes.

On one split quintic cell from each of the six Carrera windows,
displace an interior pole two rows from the join along the normal.
With weights `4^i`, both directions and signs, with and without a
midpoint knot, all 48 deliberate breaks went from A to failing. All
72 controls kept their grades. The hood jump rose from 0.980 to
1.015 stripes, matching 8,192 independent OpenCascade samples.
Repeating with the trims above reduced the part diagonal. Only 16
jumps still exceeded one stripe at 4,096 independent sites. All 16
went from A to failing and the other 104 grades were unchanged.

Against `c26916fe`, default grading of the six original windows took
80.3 vs 83.2 ms and all 24 joins retained A+ at six densities. With
each knot cell represented as a rational patch, all 360 joins retained
A+ and grading took 569 vs 590 ms (median CPU times over 24 and 12
alternating warm pairs respectively, with STEP already loaded).
The paired 95% intervals included no change for both batches.

**Opposing weight progressions.** The weights on a quintic join can
grow by a factor of four per pole up to a fivefold knot, then shrink
by the same factor. Both ends have the same weight even though each
piece compresses an interior peak. At a knot of multiplicity `p` the
two pieces share one control row. Use its weight on the join, blending
across the surface for an interior trim. Apply the inverse map above
to each piece between these knots in edge order, retaining the probes
over the entire edge. Inserting lower-multiplicity knots within a piece
leaves its probes in place. The rule locates the peak of a single
Bernstein factor under geometric weights. More general curvature
profiles can still peak between probes.

For a STEP stress test, split each of the six Carrera cells above
in half along the join. On one half, displace the second pole two
rows in from the join, counting from the outer end. Test both ends
and signs with the opposing weights above. All 24 above-limit breaks
previously graded A and now fail. Inserting a simple knot in each
half left all 24 failures intact. All 72 smooth and below-limit controls
kept their grades. The worst difference from 8,192 independent
OpenCascade derivative samples fell from 0.429 to 0.00000112 stripes.
On the hood the measured peak moved from 28.09 to 13.34 mm along
the join and rose from 0.586 to 1.015 stripes.

On 624 analytic STEP joins that passed a separate diagonal check,
the probes corrected 92 false A+ grades and kept all 312 controls
below the stripe limit. Another 16 reversed trims exceeded the
1e−7 mm diagonal tolerance in both builds. The largest absolute
error was 1.03e−6 mm. Using the analytic diagonal left every stripe
decision unchanged. The correction for extended linear trims below
subsequently brought all 640 joins within tolerance.

Against `19f32c64`, grading 12 modified cells took 136.3 vs 136.5 ms.
Using opposing weights and fivefold knots along both axes of each
unmodified Carrera cell preserved all 360 A+ joins at densities 12
and 36. Default grading took 1,311 vs 1,369 ms. These are median CPU
times over 24 and 12 alternating warm pairs respectively, with STEP
already loaded.

**Degree elevation.** Raising a rational quintic to degree seven
preserves the surface, but the sites computed for seven can miss a
quintic peak. Geometric weights give a denominator `W = (c+d u)^q`
up to a constant factor. Degree elevation preserves this function.
When `d` is nonzero, `W/W′` has slope `1/q`. Estimate `q` from its
change across the retained interval and on each piece above. Use the
derivative from inside each piece. At a trim, take the derivative
before clamping shortens the knot span. If the nearest integer lies
between one and the stored degree, also probe the inverse map for
that degree. Keep every existing site. For general weights this adds
samples without guaranteeing the maximum.

On the six Carrera cells, use ratios of two from one end or from
both ends to a fivefold midpoint knot. Raise the degree along the
join from five to seven. Test both ends and signs, with and without
extra knots. After STEP readback all 240 grades matched their
quintic counterparts. The extra probes corrected 48 false A grades
and retained 48 failures, 96 below-limit A grades and 48 smooth A+
grades. The worst difference from 8,192 independent OpenCascade
derivative samples per join fell from 0.03831 to 1.48e−7 stripes.
On 800 analytic STEP joins, 16 false A+ grades became failures and
all 400 below-limit controls retained A+.

Against `a97d0e13`, default grading of the original six windows took
42.6 vs 42.8 ms. With opposing weights and both degrees raised to
seven on each knot cell, all 360 joins retained A+ at densities 12
and 36. Default grading took 838 vs 863 ms. These are median CPU
times over 24 and 12 alternating warm pairs with STEP already loaded.

Equal end weights can hide a peak inside a single piece. Probe the
maxima of the rational Bernstein factors even if the weights change
in only one direction. With local parameter `s`, degree
`p` and weight denominator `W`, solve
`p*s + s*(1-s)*W'(s)/W(s) = i` for each interior index `i`.
For a Bézier piece with positive weights, the left side is the mean
control index and increases strictly from zero to `p`. Evaluating
the denominator on the spline preserves these sites after simple
knot insertion. These probes cannot bound the curvature of a general
join, where several factors can contribute to the same peak.

Split a quintic cell from each of the six Carrera windows. Give both
halves weights `[1, 1, 8, 1, 1, 1]` along the join or their reverse.
Move one pole two rows in from the join, testing both signs, a zero
control and extra knots. Of 120 STEP cases, 12 false A grades became
failures. Worst jump error against 8,192 independent OpenCascade
samples per join fell from 0.03133 to 4.30e−7 stripes. Repeating with
weight 64 kept all grades and both slow-tangent flags per case.
On 512 analytic STEP joins, 48 false A+ grades became failures and
all 256 below-limit controls retained A+.

Against `73f11641`, the original 24 joins retained A+ at six densities.
Default grading took 47.1 vs 49.3 ms for the six original windows and
135.5 vs 157.2 ms for 24 modified pairs spanning both weights. These
are median CPU times over 24 alternating warm pairs after STEP loading.

Each trial in the peak search needs both `W` and its slope. The compiled
evaluator now finds their common knot span once and shares the basis
calculation. Without JIT, the search still uses SciPy. Both paths
matched all 10,231 reference roots bit for bit in a comparison that
included reversed trims, repeated knots and multiple spans.

To exercise the search without changing the Carrera geometry, split
the six windows at their knots and multiply all four homogeneous
coordinates of each cell by `F(u) F(v)`, where `F(t) = 1 + 2t(1-t)`.
The factor cancels in XYZ but makes the weights rise and fall.
After STEP readback, all 360 joins retained A+ at densities 12 and
36. All 8,280 default probe rows matched `8c956c6c`. On two CPU cores
tested separately, median warm grading time for the six networks
went from 1,568 to 1,435 ms and from 648 to 548 ms. The median
within-pair reduction was 15% on each core over 12 alternating pairs.
Compiling the extra evaluator costs time on first use. With empty
compiler caches, the first inspection of one modified hood pair
took 5.73 vs 6.93 s of CPU time over four paired runs (medians).

Monotone weights can grow at very different rates. For example,
a cubic with weights `[1, 2, 192, 256]` has its first interior basis
maximum at `u = 0.03932`. Treating the end weights as a geometric
progression predicts `u = 0.07300`. Keep the end estimates and solve
the equation above for nonconstant weights. Skip that solve when the
span has Bézier coefficients in geometric progression. A simple knot
can make the active spline controls differ from the Bézier coefficients.
Within one inspection, reuse roots only for the same degree, local
knots, weights and directed parameter interval.

On the six split Carrera cells, repeat the signed edits with weights
`[1, 1, r, r, r, r]` or their reverse, for `r` of 8 and 64. Against
8,192 independent OpenCascade samples per reopened join, the worst
jump error over 240 cases fell from 0.25155 to 6.32e−7 stripes.
The check detected 96 of 96 over-limit jumps, up from 72. Four false
A grades now fail. The other 20 already failed on stripe angle.
All 144 lower-jump and smooth controls kept their grades. On 640
analytic STEP joins of degrees three through six, 56 false A+ grades
now fail and all 320 below-limit cases kept their grades.

Against `04765caa`, all 24 original joins retained A+ at six densities.
Default grading took 87.9 vs 90.0 ms for the original windows and
244.5 vs 269.1 ms for 24 edited pairs without extra knots. These
are median CPU times over 24 alternating warm pairs after STEP
readback. Each edited join gained four probes.

Reusing roots helped on the six degree-seven networks with the
common factor `F(u) F(v)` above. All 360 joins kept A+ at both
densities. Default grading took 1,258 vs 953 ms over 12 alternating
warm pairs, with a median paired saving of 23%. On the opposing
degree-elevated weight progressions, the corresponding times were
1,769 vs 1,908 ms. These shapes gained extra probes.

**Interior peaks from transverse speed.** Even on a constant-weight
boundary the first inward weight sum `W(s)` can vary. When transverse
speed is proportional to this sum, a normal edit two rows in gives
a curvature term proportional to `B_i^p(s)/W(s)²`. Probe where
`p s + 2 s (1−s) W′(s)/W(s) = i` on the retained piece. Keep these
roots separate from the boundary roots in the cache. For positive
affine `W` each interior factor has one peak. For general profiles
these are candidate sites and the measured derivatives decide the
grade. In 640 analytic STEP cases this caught 208 missed breaks and
preserved all 320 below-limit A grades.

On the six Carrera cells use the transverse map above with linear
`r` from `1/√R` to `√R` or its reverse, for `R` of 4 and 8. Edit
the second pole from either end two rows in. Test both signs, with
and without extra knots. After STEP readback 24 false A grades became
failures, giving 96 of 96 breaks detected. All 144 smooth and below-limit
controls kept their grades. Worst jump error against 8,192 independent
OpenCascade samples per join fell from 0.08765 to 6.33e−7 stripes.
The edited hood peak moved from 10.27 to 6.73 mm along the join.
At much larger ratios of 32 and 128, four of eight smooth hood checks
missed the independent diagonal tolerance of 1e−7 mm in both builds.
Those cases are separate from the grade comparison.

Against `92367e66`, all 24 original joins kept A+ at six densities.
Default grading took 39.4 vs 40.1 ms for the six windows and 109.1 vs
117.2 ms for 24 edited pairs without extra knots (median CPU times
over 24 alternating warm pairs after STEP loading). Each edited join
gained nine probes.

**Varying weights on both rows.** Let `A` be the boundary weight sum
and `W` the first inward sum. If transverse speed scales as `W/A`, a
normal edit two rows in contributes a curvature term proportional to
`B_i^p A/W²`. Probe the roots of
`p s + s (1−s) (2 W′/W − A′/A) = i` in the directed trim coordinate
`s`. Keep the original boundary probes even when the new ones differ.
Proportional rows give the original sites. A geometric progression on
the boundary alone does not imply proportional rows. The two sums
share one basis evaluation, and the cache distinguishes both rows.
For general profiles the search brackets one root per interior index
and can miss other extrema.

Against `3292d191`, 72 false A grades became failures on 640 analytic
STEP pairs with affine sums. All 320 below-limit grades stayed A.
For the four passing `--joined --polish` Carrera windows, split the
widest knot cell of the first face halfway across V. Use the transverse
map above on the second half with `R` of 4 and 8, multiplying all
homogeneous coordinates by `1+u` in the direction of increasing speed.
This leaves XYZ unchanged before editing. Move the second pole from
the slow end two rows in along the original normal, targeting 0.95
and 1.05 stripes with both signs. Include both directions, a smooth
control and versions with knots inserted at 1/4 and 3/4.

On 160 reopened pairs, 16 false A grades became failures. All 64
breaks were detected and all 96 controls retained their grades.
Worst jump error against 8,192 independent OpenCascade samples per
join fell from 0.14446 to 3.6e−7 stripes. On the edited hood the
measured peak moved from 35.0 to 21.8 mm along the join, raising the
jump from 0.935 to 1.050 stripes. The extra nine or ten sites cost
time. Over 24 alternating warm pairs on one CPU, median wall time
for 16 positive over-limit edits rose from 189 to 214 ms without
extra knots and from 153 to 163 ms with them. Timing was noisy.
All five original windows retained identical grading reports apart
from timing, including the wiper control which still fails the fit.

**Polynomial sides with varying transverse speed.** Even with unit
weights, a small step across a join can concentrate a curvature break
near one end. On a complete clamped side with an affine edge trace,
project the inward derivative perpendicular to the join at each end.
Measure `s` from the slower end. If the projected speed varies linearly
as `h(s) = a + b s`, a normal edit two rows in at the first interior
Bernstein index contributes a factor `s (1−s)^(p−1) / h(s)²` to the
curvature jump. Its peak solves
`(p−2) b s² + (p a + b) s − a = 0`. Add that site if it falls before
the first degree-based site on the whole side. Keep all earlier probes
and evaluate the actual surfaces there. This estimate can miss other
peaks or nonlinear speed changes.

Against `11c7177b`, 18 false A grades became failures on 128 analytic
STEP pairs. All 64 below-limit controls still passed. On six Carrera
cells split across V, reparameterize one half by `v² + r(u) v (1−v)`
with `r` linear between 1 and 1/8 or 1/32 in either direction. Use the
signed edits and knot insertions above. Of 240 reopened pairs, all 96
over-limit edits failed, up from 48. The 144 controls kept their grades.
Worst jump discrepancy against 8,192 offset OpenCascade samples and
both endpoints fell from 0.51118 to 0.00000239 stripes. For 24 positive
over-limit edits without extra knots, median CPU time over 24 warm
rounds rose from 827 to 860 ms and from 473 to 485 ms on repeat.
The six original networks retained identical reports on all 24 joins.

**Trimmed polynomial joins.** Shortening the edge leaves the peak at
the same surface parameter. Estimate it on the full isoparametric
curve, then map it through the affine trace only if it lies inside
the trim. For a cut through the interior of the surface, evaluate
the tangent and inward derivative at both ends of that curve. At a
repeated knot use the derivative from the retained side.

Against `30c4912a`, the extra site caught 108 missed breaks on 672
analytic STEP joins. All 432 controls still passed, including 192
where the trim removed the peak. On the six Carrera cells above,
retain the first 3/4 of the parameter range from the slow end, with
and without removing the first 1/128. Scale the same edits to the
trimmed size. Detection rose from 144 to 192 of 192 over-limit edits.
All 288 controls and the original 240 untrimmed pairs kept their
grades. Worst jump discrepancy against the separate OpenCascade
survey fell from 0.33319 to 9.67e−7 stripes. The edited hood reached
1.050 stripes where the prior samples reported at most 0.717, even
though the edit moved the surface by at most 0.000150 mm.
On the 24 positive edits with a 32-fold speed change and no inserted
knots, median grading CPU time over 24 warm rounds rose from 642 to
668 ms. The median paired change was +2.1% with a 95% bootstrap
interval from −1.6% to +8.5%.

**Piecewise polynomial joins.** Equal speeds at the two ends can
hide a slow region at a knot. At a knot of multiplicity p on a
degree-p curve, the pieces share one control row. Use each piece's
own end tangents to estimate the peak above, even if a trim removes
the knot. Keep the site only inside the retained edge. Lower knot
multiplicities leave the piece intact. The affine speed assumption
suggests extra samples and gives no bound for nonlinear speed changes.

Against `0047b625`, test the six Carrera cells with two opposing
linear speed ramps, either slow at the middle knot or slow at both
ends. Edit either half, with and without extra knots, on the whole
edge and three trims. After STEP readback, detection rose from 264
to 576 of 576 over-limit edits. All 1,344 controls kept their grades.
Where the peak remained, the worst stripe jump discrepancy against
the separate OpenCascade survey fell from 0.561 to 0.00000623 stripes.
Where the trim removed it, the discrepancy stayed at 0.00202 stripes
or less. The survey includes endpoints and the join samples exclude
them. On 1,152 analytic STEP pairs, missed breaks fell from 272 to
zero with all 720 controls accepted. The original 24 Carrera joins
kept identical reports. For 24 positive full-edge edits at a 32-fold
speed change without extra knots, median grading CPU time over 24
warm rounds went from 222 to 231 ms and from 220 to 223 ms on repeat.

**Interior dips in polynomial speed.** A smooth piece can slow down
and speed up again between samples. Let T be the derivative along
the join, D the inward derivative and V = D − k T the part normal to
T in the tangent plane. Then `(|V|²)' / 2 = V · (D' − k T')` since
`V · T = 0`. When the end slopes bracket a minimum and either end
tangent to the speed reaches zero within the piece, solve for a
stationary point. Probe it only inside the trim. This can miss
shallow dips or a peak away from the minimum.

On 792 analytic STEP joins with quadratic speed and shear, missed
breaks fell from 162 to zero with all 540 controls accepted. On the
six Carrera cells, set the minimum speed factor to 1/32 or 1/128
at four interior locations and offset the third row. Of 1,440
reopened pairs, detection rose from 312 to 384 of 384 over-limit
edits. All 1,056 controls passed A. Three unedited reparameterized
controls dropped from A+ to A. A separate 60-digit calculation on
the reopened poles confirmed comb angles of 1.28° to 1.59° there.
The original 24 joins retained identical A+ reports.

With the minimum retained, the worst stripe jump discrepancy against
8,192 independent OpenCascade samples and both endpoints fell from
0.306 to 0.00000359 stripes. The 480 trims excluding the minimum
kept identical samples. Against `b4562109`, median grading CPU time
over 24 warm rounds rose from 883 to 919 ms for 24 positive full-edge
edits at a speed ratio of 128 without extra knots.

**Interior dips on rational joins.** Weight peaks alone can miss a
change in transverse speed. Apply the same speed test after taking
the quotient derivatives of the homogeneous trace and inward row.
At an interior cut use the inward derivative from the retained side.
For a linear two-pole STEP trim, identical pole coordinates establish
the fixed parameter even if evaluating one end rounds it by an ulp.
Keep all existing probes. A speed minimum need not coincide with the
curvature maximum, so this remains a sampling test.

On 1,404 reopened rational graphs with transverse speed `H/W` and
curvature `2 A W/H²`, detection rose from 172 to 432 of 432 breaks.
All 972 controls passed A. The worst retained stripe jump error
against the analytic extrema fell from 0.39621 to 0.000512 or less.

On the 1,440 Carrera pairs above, reparameterize the edited side
across the join by `v → rv/(1−v+rv)` with r = 2 or 1/2. This keeps
the geometry while making the surface rational. Detection rose from
312 to 384 of 384 breaks. All 1,056 controls passed A. Three unedited
controls dropped from A+ to A, matching their polynomial grades.
Independent 60-digit calculations on the reopened poles confirmed
comb angles of 1.28° to 1.59° at the added sites. Each stress pair
had one low-speed face flag and one graded join. The original 24
Carrera joins kept identical A+ reports.

The 480 trims excluding the dip kept identical samples. On the other
960 pairs the worst stripe jump discrepancy against 8,192 OpenCascade
samples and both endpoints fell from 0.306 to 0.00000581 stripes.
Against `053a21d5`, grading 24 positive full-edge edits at a speed
ratio of 128 without extra knots cost 276 ms before and 307 ms after
at the median over 24 alternating warm rounds after STEP import.

**Several dips on one piece.** A single root of the speed derivative
can be a maximum between two minima. Keep that probe and check the
slopes at the degree-based sites across the same clamped piece. Solve
each additional interval where the slope goes from negative to
nonnegative. As before, only sites inside the retained edge count.

On 880 analytic STEP joins with separated dips, missed curvature
breaks fell from 103 to zero out of 320. All 560 controls passed A.
Two of four additional breaks still passed on both builds when both
minima and the intervening maximum fell in one sampling interval.

On six split Carrera cells, vary the transverse speed with a quartic
and offset the third control row near one dip. Across 1,440 reopened
polynomial and rational pairs, detection rose from 322 to 384 of 384
breaks. All 1,056 controls passed A. Two unedited reparameterizations
of the hood dropped from A+ to A. A separate 60-digit calculation on
the reopened poles confirmed a 1.63° comb angle at the added site.
The original 24 joins kept identical A+ reports.

On the 960 pairs retaining both dips, the worst stripe jump error
against 8,192 OpenCascade samples and both endpoints fell from 0.284
to under 0.00000621 stripes. Against `20b619b3`, grading 24 positive
full-edge edits at a speed ratio of 128 without extra knots took
201 ms before and 254 ms after at the median over 24 alternating
warm rounds after STEP import. The median paired increase was 14.6%
and 7.1% on a repeat. Neither run resolved a timing difference on
the six original networks.

**Closely spaced dips.** Two minima and a maximum can fall between
successive sites. For a quartic transverse speed, its derivative is
cubic even though the derivative of its square has degree seven.
Interpolate the speed derivative at the existing sites with a cubic
spline. Use its turning points to subdivide the search, retaining
all previous probes. Check signs and solve for additional minima
on the surface itself. Shallow dips can still escape the initial
search and peak curvature can occur away from a speed minimum.

On 616 analytic STEP pairs, missed breaks fell from 76 to zero out
of 224, including the two misses above. All 392 controls passed A.
On six split Carrera cells with speed ratios of 4,096 and 8,192,
detection rose from 440 to 480 of 480 breaks in 1,440 reopened
pairs. All 960 controls passed A. Trimming away the edited dip
still left 96 cases above the limit at the new endpoint. Both
builds caught those. Against 8,192 independent OpenCascade samples
and both endpoints, the worst absolute jump error fell from 0.123
to 0.041 stripes or less. A separate 60-digit evaluation of the
reopened poles confirmed all 40 grade changes. The 24 original
joins kept identical A+ reports.

Against `b264a59b`, grading 24 positive full-edge edits at a speed
ratio of 4,096 without extra knots took 200 ms before and 228 ms
after at the median over 24 alternating warm rounds after STEP
import. The paired increase was 14.2% and 13.3% on a repeat.
Neither run resolved a difference on the six original networks.

**Cost of the interior search.** Keep the endpoint checks in NumPy.
Only compile the transverse projection if those checks request a
search. The basis products, root brackets and curvature probes stay
the same. On 2,880 reopened Carrera pairs and 904 analytic STEP
pairs, both sides of every probe and all grades matched `65939ee0`.
None of the 24 original joins needed the compiled search.

On the 24 full-edge edits at a speed ratio of 4,096 above, median
CPU time after STEP import fell from 233 to 204 ms over 48 alternating
warm rounds. The median paired reduction was 10.4%. First use costs
more. With the basis and solver loaded, one search on a sheared
quartic took 1.1 ms before and 878 ms after with an empty compiler
cache. A new process using the populated cache took 0.94 and 5.88 ms.

**A dip between two rises.** Speed can rise inward at both ends
and still have a deep minimum between two maxima. Apply the same
tangent test at the degree-based interior sites before ruling out a
search. With transverse vector V, test whether the tangent to |V|
reaches zero by either end using |V|² and V · V′. Reuse these slopes
to bracket roots. Only the geometry at actual probes sets a grade.
This still samples the speed profile and can miss shallow or narrow
dips. A minimum of speed need not maximize curvature.

In `test_transverse_speed_minimum_between_two_rises_after_step` the
reopened curvature jump at the midpoint is 0.002/mm. The old check
reported 0.0000198/mm and passed A+. The extra probe finds 1.401
stripes and fails the join. Halving the edit gives 0.701 stripes
and passes. Across 72 reopened analytic strips including shear,
swapped axes, rational weights and partial trims, missed jumps
fell from 36 to zero. All 36 below-limit grades stayed unchanged.

For a curved control, split the first knot cell of the first face
of each passing Carrera joined polish window at its transverse
midpoint. Repeat with the axes exchanged. On the second patch scale
the first and second transverse derivatives at the join by h and h²,
where h = 1/1024 + 4s²(1 − 3s²), s = u − c and c is 0.445, 0.470,
0.495 or its mirror. Use Bernstein products and elevate the other
rows to degree 13 along the join. Add a constant vector to the third
row along the original normal at c to target −1.05, 0, 0.95 or
1.05 stripes there. Repeat with transverse weights 2^j, starting at
j = 0. Sew each pair and reopen full-precision STEP.

Against `929acd4a`, detected jumps rose from 4 to 192 of 192. All
192 controls kept A. Every pair also had a curvature-rate break.
Using OpenCascade D2 at (i + √0.5) / 2048 for i = 0…2047, the endpoints
and a bounded search around the largest sample, worst absolute jump
error fell from 0.4222 to under 0.0000012 stripes. The five original
windows kept identical STEP data, images and 11,030 edge parameters
across 12, 33, 65, 129 and 257 requested samples.

Checking the 20 original joins took 54.70 → 64.11 ms after STEP import
over 48 alternating warm pairs on one CPU. The median paired increase
was 14.0% (95% interval 9.0% to 23.2%, resampling adjacent pairs of
opposite order). The 24 positive polynomial edits along the original
U direction took 144.94 → 157.20 ms over 24 pairs. Here the interval
for the paired change included zero (−4.7% to +22.9%).
Over 24 warm pairs the five-window joined polish batch with one GLB
decode, STEP export and readback took 1.049 → 1.097 s (paired +4.7%,
95% interval +2.6% to +7.5%).

When both faces are splines, also apply the rule to the intervals
formed by the **combined** knot crossings, using the largest degree
across both faces. Work in the shared edge parameter, since UV
coordinates need not agree. Keep the original probes from each face.
For the combined pass only, crossings within machine epsilon of the
same normalized edge parameter count as coincident. STEP readback
can otherwise create tiny artificial intervals between matching knots.

For example, on a test join with matching tangents, a quintic
curvature peak at the central knot measured 0.147/mm at the nearest
of 12 uniform points and 0.220/mm on the knot after STEP readback.
The corresponding stripe jump rose from 0.841 to 1.254, above the
one-stripe limit. The four unmodified Carrera networks below kept A+
on all 16 internal joins at 12, 36, 72 and 257 samples per edge.

| number | meaning |
|---|---|
| G0 (mm) | gap between the two faces |
| G1 (deg) | angle between the normals |
| G2 (1/mm), G2rel | jump of W_dd; relative to both sides, \|ka-kb\|/(\|ka\|+\|kb\|), which is Alias's (R1-R2)/(R1+R2) |
| G3 (1/mm^2) | jump of the arclength derivative of the cross-section's curvature, k' = (3 H[w1,w2] + T3[w1,w1,w1]).n - 3 k (H[w1,w1].d) (derived from the section as a graph over the tangent plane; checked against a numeric plane section in the tests) |
| stripeOffset (deg) | a G1 break turns the normal by theta, so a reflection line jumps 2 theta (mirror law); worst over every light and viewer direction |
| stripeKink (deg) | worst bend of a stripe across the edge over every light direction (below) |
| stripeJump | G2 x part size / stripe pitch: how many stripes appear or vanish across the part (a stripe on one side that ends at the edge) |
| combKink (deg) | absolute difference between the two signed comb tangent angles, scaling the 99th percentile of edge curvature to a tooth height of 5 % of the part (Alias auto-scales to the object) |

Stripe kink in closed form. Every zebra or isophote pattern is a level set
of a function f(n) of the normal, with gradient gamma in the tangent plane;
its surface gradient is G = -W gamma. Across a G1 edge only W_dd changes,
so the stripe direction jumps by the angle between W_a gamma and W_b gamma.
The tangent of that angle is a ratio of two quadratic forms in gamma, whose
stationary points are the roots of a third quadratic form (plus the cusp
where the vectors are opposite), so the worst direction is found by
evaluating a few directions, not by sweeping. The tests check it against a
sweep and against a closed-form case: z = c x^2/2 + k y^2/2 with k jumping
from ka to kb across y = 0 kinks the stripes by atan((kb-ka)/(2 sqrt(ka kb))),
independent of c. A stripe is only counted where it is seen: its gradient
must reach one stripe pitch (2 pi/16, the pitch of the repo's zebra sheets)
over the part's size.

Each face uses a 12 × 12 grid over its outline by default. Each continuous
stretch of an iso-curve inside the trim is graded independently. At
a spline knot on a cut, the comb takes derivatives from a retained
side, including at the edge of a notch. In the detailed report, `combSections` counts stretches with at least three usable
points, by direction. If either direction has no such stretch, the check
reports an error. For a thin trim, increase `--grid` (CLI) or `grid` (Python
and MCP) and inspect the face for a collapsed parameter direction.
The face metrics include `kmax`, `rate` (max |dk/ds| x
size^2), `cvEnergy` (size^4 mean (dk/ds)^2, scale free, 0 for a circle),
`extrema` (significant curvature extrema on one iso-curve: the change in
curvature times the arclength between them is over 1 degree of turning),
`inflections`, `wiggle` (three or more extrema, the comb has two bumps; an
iso-curve whose ends meet within the G0 and G1 limits is `closed` and is
allowed the four extrema closure forces, failing at six: by the four-vertex
theorem every closed plane curve but a circle has at least four, so an
elliptic section is not a ripple; an open iso-curve that is straight
between two bumps, two rounded corners with a flat between, is counted
stretch by stretch between such rests, so a rounded box's section is not a
ripple either, while a flat that carries a crown of its own still is; each
face reports its `extremaLimit`),
`turn` (where: the middle extremum of the iso-curve with the most) and
`singular` (an iso-curve whose speed collapses near a corner, a star point;
speed is compared with the median in the same parameter direction so a
narrow strip keeps its transverse comb. Those samples at collapsed corners are left out of the comb numbers and the faces are counted).

## Grade

`check` returns `{"pass", "class", "target", "size", "worst": {metric: {value, limit, edge, faces, point}}, "failures": [...], "counts", "creases", "thresholds", "seconds"}`.
`class` is the best met of `A+`, `A`, `none`; `pass` is whether `target`
is met. `failures` lists the worst edges per metric with their 3D point;
`--sheet` centres a zebra view on each reported edge peak or face ripple,
one view per feature up to the sheet limit. A disappearing stripe is
labelled in pitches.

| limit | A | A+ | source |
|---|---|---|---|
| G0 | 0.01 mm | 0.001 mm | Autodesk Alias help, "Continuity 2: Construction Tolerances": a typical Maximum Gap Distance is 0.01 to 0.001 mm; 0.01 mm for class A in US 11,941,325. Those are car-body numbers, so the limit scales with the part: 0.01 mm per 4 m of bounding diagonal, never above that |
| G1 | 0.1 deg | 0.05 deg | Alias, same page: "a tangent break of less than 0.1 degrees will normally not be visible on most products". 0.05 deg: ImageWare training figure quoted on Eng-Tips (0.001 mm, 0.05 deg) and the OEM list in the public "Class A" guideline (DCX 0.05, GM 0.05, Ford 0.07, Bertone 0.1; units not stated in the excerpt, treat as indicative) |
| G2 | stripeKink <= 1 deg and stripeJump <= 1 | same | No curvature number is published (Alias: "no absolute rules"; a failing number is "a prompt to look closer"). Perceptual argument: about 1 degree of orientation between two lines is what a person sees; under one stripe appearing across the part is not seen. These two are chosen by that argument, not copied from a standard |
| G3 | not graded | combKink <= 1 deg | Alias, "Curvature Continuity In Surface Modeling": G3 across patches is used for highlight quality. Same 1 deg perceptual limit |
| wiggle | none | none | an open iso-curve with three significant curvature extrema, a closed one with six (see above), or a bump that cancels itself and turns the normal 1 deg or more |

Edges that turn more than `--crease-deg` (default 10 degrees, a design-intent
switch and not a standard) or are named in `--creases` are design creases:
counted and listed, not graded. Open edges are counted (`openEdges`).
When a closed face uses an edge twice, the checker compares the two
parameter curves along the seam. A tangent break can occur there even
on a single face. Such a join lists the same face index twice. For
example, `[0, 0]` means both sides belong to face zero. The two-face
editing graph stays unchanged.

## Benchmarks

`python -m loadpath.benchmarks.classa [--out DIR] [step ...]` (about 40 s)
writes `classa-benchmark.json`; the pictures are in
(working files, not in this repo). Measured on a shared 4-core
machine, so seconds are indicative.

### Speed and agreement, 12 samples per edge

| file | edges | faces | per-sample OpenCascade loop (old) | batched (`edge_continuity`) | OpenCascade `LocalAnalysis_SurfaceContinuity` | full `check` (edges + faces + grade) |
|---|---|---|---|---|---|---|
| pebble-new.step | 602 | 240 | 1.53 s | 0.34 s | 0.19 s | 0.79 s |
| arm-link-inplace.step | 1602 | 653 | 4.34 s | 1.01 s | 0.52 s | 2.08 s |

The batched path is 4.3x faster than the loop it replaces and matches it:
G0 to 2e-13 mm, G2 to 1e-8 /mm, G1 to 9e-7 degrees (the old path takes an
arccos of a near-1 number; the new one uses atan2). It matches OpenCascade's
LocalAnalysis at the same samples: G0 to 3e-14 mm and G1 to 2e-10 degrees.
OpenCascade's own G2 "gap" reads 0.025 = 1/(2R) where a plane meets a
cylinder of radius R = 20 mm tangentially (this check reads 0.05 = 1/R),
so the two do not agree on G2 (median relative difference 0.53 on the
large files); and it gives no G3, no stripe numbers and no per-face comb.
It is also faster than this check for the three numbers it does give: it is
C++ per sample, this check evaluates third derivatives and the stripe
analysis for every sample in numpy. This check is not faster than OpenCascade
at what OpenCascade does; it is 4x faster than the loop it replaced and does
the work OpenCascade does not (about 0.6 s per thousand edges for the
edge numbers, 1.3 s per thousand edges with the face combs and the grade).

### Finding seam peaks during validation

For each of the nine edge metrics, scan the contiguous sample runs in
report order. Check every value for finiteness and record the absolute
index of each run's first maximum. This preserves the first failing
metric and edge, including for probes appended after the regular grid.
Reuse the indices for marker locations and for deciding which visibility
crossings to search. The jump marker still follows unscaled G2. Build
the report for a rechecked edge only after its second pass.

Against `f07a3059`, reopen the five joined polish windows and run
`edge_metrics` at 12 and 36 samples per edge. For a denser network,
divide each face of the four accepted windows into thirds in each
parameter, sew at 1e-6 mm and reopen full-precision STEP. All 240
joins retained A+ at both densities. All edge rows, markers and
probe locations matched on the 1,068 edited pairs above.

Replay validation, nine maxima and five marker indices on the captured
arrays, including rechecks. Median wall time fell from 1.64 to 0.28 ms
on the original windows (2,086 sites) and from 14.86 to 2.01 ms on
the denser networks (14,460 sites). These are 48 alternating warm
pairs on one logical CPU, with five replays per original measurement.
The paired savings were 83.8% and 84.9% respectively.

For whole edge inspections, 32 warm pairs gave inconclusive changes
on both networks (95% intervals −15.8% to +8.2% and −13.2% to +6.0%,
resampling adjacent opposite-order pairs together). With Numba already
initialized, one first call to the peak routine took 642 ms with an
empty compiler cache and 6.9 ms from disk in a fresh process. The new
loop is most useful for repeated inspections.

### Evaluating stripe directions together

For each seam site, `stripe_kink` tests 16 fixed directions and up to
14 candidates from the shape operators. The axes and diagonals already
belong to the fixed grid. Share its unit vectors across sites and evaluate
the other directions together at their original precision. Block the
direction arrays using the spline probe budget. On 295 synthetic sites
this raised peak traced allocations from 193 to 491 kB. On 19,224 sites
they fell from 12.1 to 8.7 MB.

Compare `8c54bc5c` using the four joint networks below and the five
[joined polish windows](RESURFACE.md#constraining-the-polish-on-individual-rays).
Reopen each shell and check all four joins with `crease_deg=180` and
equal `samples` and `grid` at 12, 36, 72, 101, 211, 256, 307 and 389.
All 50,927 kink angles matched exactly, including span probes. All nine
shells retained A+ on those joins. The wiper crop still failed on distance.

Across the five polish windows, replay the ten calls at 12 and 36
samples per edge (1,345 sites). With another test running on a separate
CPU this took 22.65 → 7.97 ms. Repeating alone gave 18.29 → 6.27 ms
(65.7% less). Both grades and map setup on the reopened shells took
138 → 117 ms alone. The full batch with one GLB decode took 881 → 855 ms,
an inconclusive change (95% interval −8.3% to +5.6%). Each series used
24 alternating warm pairs on one logical CPU. The bootstrap resampled
adjacent pairs of opposite order together.

### Computing stripe angles from the three shape coefficients

Each shape operator is symmetric. Use its TT, Td and dd entries
directly for the cross and dot products on double-precision seams.
Keep the order of the mixed terms and accumulate from positive zero.
At a vanishing gradient the sign of zero can change which limiting
direction is tested. Other precisions retain NumPy's matrix accumulation
for dot products. Compute the candidate directions in the same blocks
as their angles so temporary root arrays span only one block.

Compare with `aba90275` using the two Carrera commands and the eight
sample counts above. All 50,850 stripe angles and the reported worst
locations matched across nine reopened shells. Each retained all four
A+ joins. The STEP data and zebra images were identical. The wiper
crop still failed the separate distance check.

To test a curvature break, take the first face of each joint network
and offset its interior poles by ±0.25 mm along the face-centre normal.
Keep the two outer rows on each side fixed to preserve boundary positions
and tangents. Sew and reopen each copy. At 12, 36, 72 and 389 samples
per edge both graders rejected all 32 checks for A+ and matched on
17,216 angles. The largest stripe kink was 45.30° on the windshield.

On the five joined polish windows, capture the arguments to
`classa.stripe_kink` during each check, including the extra span
probes. Replaying the ten calls at 12 and 36 samples per edge
(1,300 sites) took 6.34 → 4.64 ms of CPU time. Replaying all eight
densities (28,114 sites) took 70.74 → 46.73 ms, a 33.9% reduction
(95% bootstrap interval 29.5–37.0%). These are medians of 48
alternating warm pairs on one logical CPU with one BLAS thread,
resampling adjacent opposite-order pairs together. Peak traced
allocations for all eight densities fell from 2.09 to 1.65 MB
over six separate pairs, excluding untracked native memory.

Across another 48 warm pairs, the routine stripe checks took
5.85 → 4.67 ms wall time. Both grades and panel map setup together
took 100.45 → 98.26 ms. Building all five windows with one GLB
decode, fitting, STEP export and checks took 663.2 → 663.6 ms
(95% interval −3.6% to +2.6%). Only the stripe calculation showed
a clear speedup.

### Ruling out a two-sided stripe

For a unit direction, the magnitudes of the two components of
`W gamma` are at most `|TT| + |Td|` and `|Td| + |dd|`. Take the
length of those bounds with the same arithmetic as the visibility
test. If at each site at least one side falls strictly below the
cutoff, the block has zero angular kink. The limiting side can vary
by site. Keep the full search if even one site remains unresolved.
A stripe can still end at the seam, so always measure the curvature jump.

On a reopened quartic Carrera hood trim with a third-row pole edit,
both builds measured zero angular kink and rejected the join. The
first 13 sites reached 0.98477 stripes. The extra interior measurement
reached 1.00050 against a peak of 1.00100 from OpenCascade derivatives.

Against `e50193d5`, grading 18 such 1.001-stripe edits across six
Carrera windows at degrees two through four took 101.03 → 88.23 ms.
All 36 angle searches could be skipped across the two passes.
The measured sites, jumps and grades matched on all 162 smooth and
edited pairs in both STEP representations. Median CPU savings on the
18 edits were 12.7% (95% bootstrap interval 10.6–14.8%, 32 alternating
warm pairs on one core after import, resampling adjacent pairs together).
Mixed blocks still pay for the bound. Grading the six original networks
was inconclusive at 48.82 → 49.05 ms. All 24 joins retained A+.

### Solving four stripe equations together

For each block of double-precision seam sites, solve the stationary
angle equation, the zero cross product and the two visibility boundaries
in one array operation. For a directional quadratic with coefficients
`a, b, c` on `cos², cos sin, sin²`, the double-angle phase is
`atan2(b, a−c)`. Half that phase gives the direction of maximum gradient
for each visibility equation, even when its level has no crossing.
Reuse it for both principal axes. Keep separate solves for other
precisions so stacking cannot promote a radius near the cutoff.

Against `cb3b51f4`, replay every `stripe_kink` call from the five
reopened joined polish windows at the eight densities above, including
rechecks. All 32,946 angles matched bit for bit. At 12 and 36 samples
per edge together (12 calls, 2,086 sites), median wall time fell from
9.98 to 8.06 ms. The median paired reduction was 18.7% (95% bootstrap
interval 13.6–23.3%). At all eight densities it fell from 79.50 to
69.27 ms, a paired reduction of 10.3% (6.0–15.5%). Both series used
48 alternating warm pairs on one logical CPU with one BLAS thread,
resampling adjacent opposite-order pairs together. These timings cover
only the stripe search. All 60 inspection reports and all 45 zebra
image checks matched. The wiper crop still failed the distance check.

### Single-direction seam sections

Each side of a seam has one tangent per site. For contiguous float64
inputs, `classa.local` builds the tangent frame and reciprocal tangents
in one pass, then uses the same projection as a dense direction sweep.
Against `13121a8b`, both frames, all three curvature components and
the cross-section curvature rate matched bit for bit on both sides of
50,927 sites across the nine shells and eight densities above. The same
held for 17,216 sites on the offset copies. All 32 A+ rejections stood.

Replay both calls per shell (`DA` and `DB`) on the five polished windows
with the timing protocol above, averaging three replays per measurement.
At 12 and 36 samples per edge (1,345 sites including span probes), median
CPU time fell from 5.17 to 1.27 ms. At all eight densities (28,191 sites)
it fell from 43.44 to 15.47 ms (64.4% less, 95% interval 62.5–65.9%).
Peak traced allocations for that replay fell from 471 to 205 kB.

This benefits repeated inspections. With Numba initialized, the first
48-site roof call took 1.55 s with an empty compiler cache and 12.9 ms
with a populated disk cache (medians of three fresh processes each,
about 1 ms for NumPy). The full warm five-window batch took 835.9 →
841.6 ms wall time (95% interval −7.7% to +8.8%). An end-to-end speed
change was unresolved.

### Knot crossings on nonlinear edge curves

A straight 3D edge can have a nonlinear UV curve on one side. In
`test_nonlinear_pcurve_finds_a_quintic_break_inside_one_cn_interval`,
the edge parameter is x and the second face uses x = u + 0.04 u(1−u).
Its tangent break peaks at u = 0.5, x = 0.51. After STEP readback the
12-sample check at `63008b4f` reported less than 0.000001° and passed
the join. Intersecting the UV curve with the seven simple knots found
the expected atan(0.01 × 11/20) = 0.315124°, above the 0.05° A+ limit.

For a separate check, split the central knot cell of each of the six
`balancedRim` Carrera surfaces at V = 0.5. Reparameterize the lower
half along U by the quadratic above. Insert seven equally spaced
simple knots from 0.482 to 0.518 on the upper half in local U.
Keep a smooth copy. On two other copies move the central pole of the
first or second interior row along the local control net normal by
1% of the first transverse pole spacing. Sew and reopen all 18 copies.

With 12 regular samples and `faces=False`, false A+ passes fell from
eight to zero. Both versions passed all six smooth copies. All revised
grades matched a separate 2,047-sample check. On the four affected
windows the new search used 61 sites per join including span probes.
The two doors already had a straight UV line on the knotted side.
For the nine unmodified shells above, all 50,927 sites and their
edge reports stayed unchanged. Median warm CPU time for their
12-sample checks was 91.21 → 91.44 ms across 48 alternating pairs
on one logical CPU with one BLAS thread. The extra probes have a
measurable cost. With topology, size and evaluators already prepared,
edge measurements across the 12 affected copies took 27.74 → 42.78 ms,
about 1.25 ms more per join.

### Periodic faces and short spans

At `205e51af` a periodic V axis also disabled explicit U knot checks.
On two quarters of a periodic quintic tube the reopened 12-sample
join passed A+ with both straight and nonlinear UV traces. Seven
simple axial knots hid a 0.695005° tangent break between regular
samples. Probing those knots recovers the analytic angle in both
cases. The A+ limit remains 0.05°.

Repeat the six-window experiment above with a periodic support for
the upper patch. Append a quintic return span beyond the trim,
matching positions and end tangents. Make V periodic and retain
only its first half. Of the 12 deliberate edits, the old check missed
eight. The revised check rejected all 12 for A+ and passed all six
smooth copies. Repeating with U periodic instead gave the same correct
grades on both revisions. These are edited controls. The original
windows have open, nonperiodic patches.

All 36 checks agreed with the 2,047-sample grades. On each reopened
join, evaluate OpenCascade derivatives independently at 8,192 edge
fractions `(i + sqrt(0.5))/8192`, disjoint from the three probe sets.
Peak tangent angles on the tilted copies agreed within 0.000020°.
On second-row edits the maximum normal curvature differences agreed
within 4.11 × 10⁻⁸/mm. These are comparisons of sampled maxima.

The 12 V-periodic copies of the roof, hood and two glass panels
went from 12 to 61 sites each. Across 24 alternating warm pairs
on one logical CPU with one BLAS thread, median edge CPU time with
topology, size and evaluators prepared rose from 22.52 to 35.15 ms
for those 12 joins. Including preparation on the reopened shells
took 635.7 → 661.0 ms. The nine original shells retained identical
edge reports and all 50,927 sites at the eight densities above.

### A short span between knots on opposite faces

In `test_join_span_bounded_by_knots_on_opposite_faces`, the first
face has a knot at 0.47 and the second at 0.53. Each face has six
regular samples per span. The two surfaces agree at both knots
and all 12 samples. At `247960fa` both reopened joins passed A+.
Probing the common intervals finds the analytic 0.114591° tangent
break in one case and the 0.5/mm curvature jump in the other.

For a separate check, take the central U span of each of the six
`balancedRim` surfaces and split a strip at V = 0.5. Insert one
quintuple knot per half at the two local U values above. Keep a
smooth copy and edit the transverse slope or curvature on two more
copies. At 12 regular samples the original checker missed all 12
edits. Seven extra sites between the knots caught all 12. All six
smooth copies kept A+. Inserting the missing knot in each half
without changing the geometry gave the same grades on both revisions.

All 18 revised edge grades agreed with the original at 2,047 samples.
At 8,192 independent edge fractions `(i + sqrt(0.5))/8192`, OpenCascade
derivatives gave tangent and curvature peaks about 0.8% higher on
the respective edits. The nine unmodified Carrera shells kept all
50,927 probes and identical edge reports across eight densities.

Across 24 alternating warm pairs on one logical CPU with one BLAS
thread, median CPU time on the 18 staggered joins with topology,
size and evaluators prepared was 26.46 → 28.22 ms (95% bootstrap
interval −1.3% to +13.7%). The five-window batch with one GLB
decode, polished fits, export and checks took 545.7 → 541.0 ms wall
time (−3.8% to +2.9%). Neither timing change was conclusive.

### Batching seam derivatives by edge

Each edge has one face per side for its entire range of regular and
extra probes. Group those ranges by face, merging adjacent ranges.
A single range lets `_derivs_for` read UVs and trim flags through
views and write directly to output slices. Separated ranges still
use one ordered index array to keep the same batch per face.

Against `47bb3fca`, all ten vectors per side matched byte for byte on
the 50,927 sites above. All 432 face batches used views. Replay both
sides on the nine reopened shells with the samples already prepared.
Across 24 alternating warm pairs on one logical CPU with one BLAS
thread, median CPU time at 12 and 36 samples per edge fell from
16.84 to 14.12 ms (2,513 sites, three replays per measurement).
At all eight densities it fell from 117.36 to 96.14 ms (18.1% less,
95% bootstrap interval 1.2–31.0%, resampling adjacent pairs together).
The five-window batch including decode, fit, export and checks took
918.7 → 909.9 ms wall time (95% interval −8.7% to +10.9%).

Edge order matters. Trim the first reopened roof patch into a 12 × 12
grid, sew and reopen at full precision. All 264 internal joins kept
A+ at 12, 36 and 72 samples. At 12 samples, derivative CPU time fell
from 44.76 to 31.82 ms. Shuffling edges with
`np.random.default_rng(136).permutation(264)` left only 46 of 286
batches contiguous, down from 165. The shuffled median rose from
36.09 to 38.65 ms (95% interval −0.3% to +20.5%).

### Reporting complete curvature combs

An open row across a rectangular patch is one continuous stretch.
The full report now counts these rows together with the same walk
used between trim gaps. It keeps the first tied turn marker and the
largest inflection count separately. Ambiguous range tests and possible
flat rests still trigger the individual walks. When every sample
survives classification and the spline kernel verifies finite curvatures
and rates, the report can also skip NaN handling. The classifier checks
each new grid independently.

Compare `b2938b79` on the [Porsche patches](#porsche-panel-benchmark)
and the [joined polish windows](RESURFACE.md#constraining-the-polish-on-individual-rays).
Reopen each STEP once and reuse the face evaluators and part size.
For the four open `fit_panel` patches at grid 36, median time for the
comb reports fell from 2.71 to 1.75 ms. For the five joined shells
at grids 12 and 36, all 1,920 sections now ran in batches, up from
1,440. The reports matched exactly and took 39.91 → 35.08 ms (12.1%
less, 95% interval 8.5–14.6% less).

Including edge grades on those shells took 92.37 → 89.63 ms. The full
batch with one GLB load took 673 → 684 ms (interval −3.5% to +4.9%).
Neither change was conclusive. Each comparison used 48 alternating
warm pairs on one logical CPU with one BLAS thread and the paired
bootstrap above. First use on an open patch costs more when the batch
walk needs compiling. With only the turn kernels uncached, the first
roof comb report took 269 → 769 ms (median of six alternating pairs).

### Counting curvature turns without storing every index

The span and open-row screens count turns with the same walk that
records their locations. Finish the walk even after crossing the limit.
A late reversal can still require a second pass with a different starting
point for the next leg, and a flat rest can split the two walks differently.
For a trimmed grid, replay only the first stretch with the highest
nonzero count to locate its middle turn. An excess still triggers the
individual rest checks.

Against `d729fcd6`, capture the calls to `_count_open_rows`,
`_clear_span_walks` and `_walk_trimmed_rows` on the five
[joined polish windows](RESURFACE.md#constraining-the-polish-on-individual-rays)
and the six projected windows with both stripe options below. Replay
the same arrays, including rejected trials. The table gives median CPU
time for these calls over 48 alternating warm pairs on one logical CPU
with one BLAS thread. The 95% bootstrap intervals resample adjacent
opposite-order pairs together.

| Carrera benchmark | Calls | Before → after, ms | CPU saved (95% interval) |
|---|---:|---:|---:|
| Joined polish, including the wiper control | 324 | 12.95 → 10.19 | 21.3% (13.0–26.9%) |
| Six windows, 45,735 probes | 1,039 | 35.34 → 27.31 | 22.7% (19.1–26.2%) |
| Six windows, 438,951 probes | 1,141 | 40.69 → 31.46 | 22.7% (19.3–25.2%) |

Including spline evaluation, the 625 dense span checks took
108.9 → 100.6 ms over 40 warm pairs (7.6% less, interval 1.5–17.4%).
The 547 standard checks took 92.6 → 87.4 ms with an interval spanning
zero. Across 48 more pairs the complete five-window polish build with
one decode, STEP export and inspection took 754.5 → 763.6 ms wall time
(−3.1% to +6.5%), also inconclusive. Compiling the extra specialization
costs time. With only the turn kernels uncached, the first open roof
comb report at grid 36 took 1.03 → 1.25 s of CPU time over six pairs.

All replay decisions, fit reports and six-window control nets matched.
The joined STEP data and zebra images were identical. All four clean
windows retained four A+ joins at the eight densities above. On a
separate 640 × 640 grid of cell centres per window the largest p99 was
0.446 mm on the windshield. The hood still reached 3.011 mm locally.
The wiper control still failed the distance check.

For trims, repeat the `--regions --split-returns --trim-pinches
--max-deviation 2.5` case below. The STEP data and full reports,
including turn locations, matched on all 22 reopened faces at grids
12, 36, 72 and 143. Each face retained A+.

### Sharing parameter intervals across curvature walks

On a rectangular fitting grid, every section along one axis has the
same parameter intervals. Compute their widths once. Read curvature
and speed directly along each row or column, multiplying each width by
the speed at the start of the leg as the walk advances. Returning along
the section uses the opposite endpoint of each interval. This keeps
the original arc length sums even for unequal knot spans.

Against `73c233ff`, repeat the [joined polish](RESURFACE.md#constraining-the-polish-on-individual-rays)
and [projected network](#checking-curvature-across-short-knot-spans)
fits. Replay every `_clear_span_walks` call, including rejected trials,
then repeat with spline evaluation and the full `_regular_span_combs`
check. Each comparison uses 48 alternating warm pairs and the CPU and
bootstrap method above.

| Carrera benchmark | Calls | Walks, ms | CPU saved (95% interval) | Full checks, ms | CPU saved (95% interval) |
|---|---:|---:|---:|---:|---:|
| Joined polish | 121 | 4.65 → 2.88 | 38.2% (34.8–40.8%) | 25.94 → 24.53 | 5.5% (2.9–8.8%) |
| Six windows, 45,735 probes | 547 | 19.51 → 13.98 | 28.3% (24.4–30.9%) | 72.31 → 66.90 | 7.5% (2.5–10.3%) |
| Six windows, 438,951 probes | 625 | 22.48 → 17.29 | 23.1% (20.0–27.1%) | 84.54 → 76.85 | 9.1% (6.7–12.4%) |

Across 48 more pairs, one GLB decode, five exports and inspection took
632.9 → 632.3 ms wall time (95% interval −5.9% to +5.3%).
With just the walk functions uncached, the first 143 × 143 grid cost
0.77 → 1.01 s of CPU time including compilation over six alternating pairs.

All 1,293 decisions, network control nets, joined STEP data and zebra
images matched. The four clean windows retained 16 A+ joins through
389 stations. On a separate 768 × 768 grid of cell centres per window,
the highest passing p99 was 0.444 mm on the windshield. The hood still
reached 3.030 mm locally and the wiper control still failed at 14.855 mm
p99.

### What OpenCascade builds, measured by this check

Holes of 3 and 5 lobes (radius about 9 mm) cut in a known smooth surface
(sphere R 50 mm, torus 40/14 mm, saddle z = (x^2-y^2)/80), filled by
loadpath's `surfacing.cap` (G2), OpenCascade `BRepFill_Filling` (the
G2-capable engine over GeomPlate; surrounding face as the constraint) and
the same patch interpolated in two halves by `GeomAPI_PointsToBSplineSurface`.
The true surface has G1 = G2 = G3 = 0 across the old boundary, so every
number is an error. Seconds are build time; "dev" is the largest distance of
the fill from the true surface, "curv" the largest mean-curvature error over
the true surface's curvature. The surrounding face is a 24 x 24 B-spline fit
of the analytic surface (as the repo's tests use, because the cap needs a
B-spline neighbour): its own deviation is 4e-4 mm (sphere), 2e-4 (torus), 0
(saddle).

| surface, sides | method | G1 deg | G2 /mm | G3 /mm^2 | stripe kink deg | dev mm | curv | s |
|---|---|---|---|---|---|---|---|---|
| sphere 3 | loadpath cap G2 | 1.4e-4 | 5.1e-6 | 1.0e-4 | 0.017 | 2.2e-4 | 0.005 | 0.24 |
| sphere 3 | OCCT Filling G1 | 1.3e-3 | 4.6e-4 | 3.6e-4 | 0.65 | 1.7e-3 | 0.012 | 0.012 |
| sphere 3 | OCCT Filling order 2 | 0.19 | 0.037 | 0.03 | 180 | 0.096 | 0.99 | 0.09 |
| sphere 5 | loadpath cap G2 | 3.2e-4 | 5.2e-6 | 3.1e-5 | 0.016 | 1.1e-4 | 0.003 | 0.21 |
| sphere 5 | OCCT Filling G1 | 6.4e-3 | 3.0e-4 | 2.9e-4 | 0.48 | 1.6e-4 | 0.009 | 0.014 |
| sphere 5 | OCCT Filling order 2 | 5.3 | 0.88 | 2.1 | 180 | 1.7 | 30 | 0.11 |
| torus 3 | loadpath cap G2 | 3.8e-3 | 3.7e-5 | 2.3e-3 | 0.15 | 8.8e-3 | 0.032 | 0.22 |
| torus 3 | OCCT Filling G1 | 0.044 | 0.014 | 0.011 | 16 | 0.035 | 0.10 | 0.014 |
| torus 3 | OCCT Filling order 2 | 1.0 | 0.093 | 0.079 | 180 | 0.29 | 0.61 | 0.09 |
| torus 5 | loadpath cap G2 | 5.4e-3 | 7.9e-5 | 1.3e-3 | 0.28 | 8.9e-3 | 0.046 | 0.22 |
| torus 5 | OCCT Filling G1 | 0.012 | 9.8e-3 | 0.012 | 11 | 6.3e-3 | 0.075 | 0.024 |
| torus 5 | OCCT Filling order 2 | 1.0 | 0.18 | 0.70 | 180 | 0.27 | 1.7 | 0.12 |
| saddle 3 | loadpath cap G2 | 2.5e-5 | 2.5e-7 | 3.3e-6 | 5e-4 | 3.8e-5 | 2e-4 | 0.22 |
| saddle 3 | OCCT Filling G1 | 2.1e-3 | 1.7e-4 | 9e-5 | 0.26 | 8.3e-4 | 0.004 | 0.008 |
| saddle 3 | OCCT Filling order 2 | 0.26 | 0.040 | 0.055 | 180 | 0.11 | 0.98 | 0.09 |
| saddle 5 | loadpath cap G2 | 2.2e-4 | 3.2e-8 | 1.1e-8 | 4e-5 | 4.4e-7 | 1e-6 | 0.24 |
| saddle 5 | OCCT Filling G1 | 3.0e-3 | 6.7e-5 | 5.5e-5 | 0.13 | 6.8e-5 | 0.003 | 0.011 |
| saddle 5 | OCCT Filling order 2 | 2.5 | 0.63 | 1.3 | 180 | 0.94 | 14 | 0.11 |
| sphere (2 halves) | PointsToBSplineSurface | 0.026 | 4e-15 | 1.3e-4 | 0.081 | | | 0.001 |
| torus (2 halves) | PointsToBSplineSurface | 0.0051 | 2e-14 | 7e-5 | 0.073 | | | 0.001 |
| saddle (2 halves) | PointsToBSplineSurface | 0.014 | 1e-15 | 1.8e-4 | 0.047 | | | 0.001 |

Read as: loadpath's G2 cap is 10 to 100x closer to the true surface in G1
and G2, with stripe kinks under 0.3 degrees where OpenCascade's best
working mode (G1 constraints) kinks stripes by 0.1 to 16 degrees, at about
20x the build time (0.2 s against 0.01 s). OpenCascade's order-2 request
does not work in this build: `Add(edge, face, GeomAbs_G2)` is refused ("The
continuity is not G0 G1 or G2") and the enum value that reaches order 2
(`GeomAbs_C1`) returns surfaces that miss by 0.1 to 1.7 mm; they are listed
as measured. The two-halves interpolation is G2-clean here only because
the data are symmetric about the seam; its G1 break of 0.005 to 0.026
degrees passes class A (0.1 deg) and A+ (0.05 deg). No
speed claim beyond what the tables show: the cap is slower than
OpenCascade's, better by orders of magnitude in accuracy.

### loadpath's current outputs against the gate (`check`, class A)

| file | size | edges / faces | worst G0 (limit) | worst G1 deg (limit 0.1) | edges over G1 | worst stripe kink deg | edges failing G2 | faces with a wiggle | class |
|---|---|---|---|---|---|---|---|---|---|
| pebble-new.step (`loadpath surface`) | 86 mm | 602 / 240 | 2e-11 (2.2e-4) | 0.32 (3.2x) | 20 | 180 | 334 | 138 | none |
| arm-link-inplace.step | 183 mm | 1602 / 653 | 5e-11 (4.6e-4) | 2.81 (28x) | 89 | 180 | 1060 | 313 | none |
| pod.step (`loadpath freeform` example) | 156 mm | 10 / 8 | 3e-4 (3.9e-4) | 0.044 | 0 | 5.1 | 6 | 4 | none |

Position is exact everywhere. Tangent breaks are the arm's and pebble's
first failure (the arm's worst is 28 times the limit, at the edge between
faces 481 and 535, point (76.8, 10.4, -10.5)). On the surfaces from the SubD
fit the curvature jump across patch edges is large and the stripes bend by
several degrees on most edges (median 1.5 to 2.6 degrees); G3 jumps are
everywhere (cubic patches that are C2 cannot be G3), so A+ is out of reach
until the patches are fitted G3. About 60 % of the pebble's faces and half
the arm's have a curvature comb with three or more extrema, and 139 and 293
faces have a collapsed corner (star point), where the comb is not
evaluated. The pod (G2 caps and blends) has no tangent break and G2 jumps
of 2e-4 /mm, and still fails on the stripe kink (up to 5 degrees at its
caps) and on comb ripple in its lofts (curvature ripples of 1.5 % in 13
extrema along face 2).

An enclosure exterior was not run: it needs a full design run.

## Porsche panel benchmark

Run `OPENBLAS_NUM_THREADS=1 python tools/porsche_panels.py porsche.glb results`
with the PlayCanvas asset pinned in the script. The benchmark fits four
49 × 49 grids from the hood, roof, windshield and rear glass in mm with
16 × 16 poles. It gives `fit_panel` the RMS error of `fit_surface` on each
grid, measures 7,008 additional intersections per region, then grades the
reopened STEP patches at 36 × 36. The JSON contains median fit time in ms
over seven warm runs, excluding extraction, export and grading.

The roof and windshield fell from three significant extrema to one each.
All four open patches passed. These samples do not cover panel joins.
Peak error on the extra samples fell on all four, while RMS rose by
0.005 to 0.027 mm. The hood still had 1.10 mm peak error.

## Limits

- Faces that are not B-splines (planes, cylinders, spheres from other CAD)
  are evaluated through OpenCascade's adaptor sample by sample: right, but
  not batched, so a part that is mostly analytic faces is not faster.
- The 12 x 12 grid has 11 samples round a closed iso-curve, so a ripple of
  five or more lobes on a closed section is not seen at the default grid.
- The open-curve rule cannot tell a form's own curvature from a ripple: an
  iso-curve that crosses two rounded corners with a flat between (the
  remote's faces 14, 15, 19, 20 from `resurface`) or a fillet then a neck
  along a profile counts three extrema and fails.
- Stripe numbers assume the two faces are close to G1 (frames of both are
  taken at the edge); on a crease they are meaningless and the edge is
  graded on G1 alone.
- G0 limit scaling, the 1 degree stripe/comb limit, the stripe pitch and the
  crease angle are the choices made here, each with its argument above; the
  published numbers are G0 and G1 only.

## Fair a sampled panel

For evenly spaced points on one open panel, use the allowed RMS distance
in the grid's units to control the fit. For example, with a grid in mm,

```python
from loadpath import classa, surfacing

panel = surfacing.fit_panel(points, rms_tolerance=0.25, degree=5)
print(panel.fit)
print(classa.check(panel, grid=36))
```

This example uses a 12 × 12 quintic control net. The default degree is cubic. The solver minimizes the
integral of squared third derivatives using mean section lengths along
each axis. This approximates curvature variation on shallow panels.
An RMS budget controls the average squared distance at the supplied grid
points. Use `max_deviation` to cap each of those 3D distances as well.

```python
panel = surfacing.fit_panel(points, rms_tolerance=0.25, degree=5, max_deviation=0.5)
print(panel.fit["maxDeviation"], panel.fit["rmsDeviation"])
```

The peak limit is optional on cubic and quintic panels and on
`fit_panel_grid`. By default the solver reduces smoothing along the same family
of fits until it finds one satisfying both limits. If it needs to back
off and the unsmoothed least-squares fit also exceeds the peak limit,
it raises an error. The peak can move from one station to another, so
this search cannot prove that every possible fit would miss the limit.
Check between stations separately. Large nets use sparse normal equations.
For smaller quintic nets, changing a budget reuses the matrix decomposition
when the sample metric, knot vectors and measured lengths match. Each
fit recomputes the control points. Check the sewn shape separately for
continuity.

To reproduce the Porsche comparison, install the surface extra and use the
[911 Carrera 4S by Karol Miklas](https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb)
via PlayCanvas ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).

```sh
OPENBLAS_NUM_THREADS=1 python tools/porsche_bench.py porsche-911-carrera-4s.glb out/porsche
```

Each rectangle uses 41 × 41 paint samples for fitting and 40 × 40 cell
centres for testing. Both methods use the same net and training RMS, set
by the default bending penalty in `fit_surface`. The JSON gives the median
of 20 alternating warm fits in milliseconds, excluding import, sampling,
rendering, STEP export and inspection. Grades and curvature variation
come from a 36 × 36 check of each reopened STEP face. The images show
four-degree reflection stripes under identical lighting.

## Fit adjoining patches on one skin

Use `fit_panel_grid` for a uniformly sampled, continuous panel where the
delivered STEP needs several editable faces. A seam is a shared sample row
or column. Keep intentional character edges and physical gaps out of the grid.

```python
from loadpath import classa, surfacing as S

# points has shape (33, 33, 3), in mm
whole, patches = S.fit_panel_grid(points, 0.25, u_seams=[16], v_seams=[16])
print(whole.fit, classa.check(whole, target="A+", grid=36))
S.write_step(S.sew([s for row in patches for s in row]), "panel.step")
print(classa.check_file("panel.step", target="A+", grid=36, samples=36))
```

Each face has 8 × 8 poles by default. A double knot on a quintic leaves
three continuous derivatives in the original grid parameters. Knot
insertion extracts the faces exactly. Each local parameter then runs
from 0 to 1, so scale derivatives by interval length when comparing
unequal patches. The solver charges each shared sample once against
one RMS budget. Check the unsplit surface too, since a ripple may span
two faces. On readback, verify the number of graded edges. Four loose
faces could pass a face check without a single join being tested.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche porsche.glb --network --out network
```

This uses the Carrera file above. Each 65 × 65 window supplies a 33 × 33
training grid and 1,024 withheld cell centres. The comparison fits the
four quadrants independently at 0.25 mm RMS each, then jointly at
0.25 mm RMS overall. `network.json` reports peak gaps and normal angles at
201 samples along each shared edge before sewing, errors on withheld
points, and the median of ten warm fits in alternating order. STEP I/O,
grading, sampling and rendering are outside those times. A separate
36 × 36 check on the reopened shell grades all four joins at 36 samples
each. The PNGs show reflections at a four-degree pitch.

| Panel interior | Independent gap (mm) | Joint gap (mm) | Independent RMS (mm) | Joint RMS (mm) | Joint STEP |
|---|---:|---:|---:|---:|---|
| Roof | 0.553 | 0.000 | 0.191 | 0.216 | A+ |
| Hood | 0.431 | 0.000 | 0.208 | 0.204 | A+ |
| Windshield | 0.315 | 0.000 | 0.233 | 0.233 | A+ |
| Rear glass | 0.541 | 0.000 | 0.180 | 0.205 | A+ |

The joins run through the middle of each window. The largest withheld
error was 0.983 mm on the roof. No grade here covers the joints between
the glass and bodywork.

### Bound the error at every fitting point

Pass `max_deviation=0.5, peak_method="project"` to the grid fit above to limit the Euclidean
error at each input sample to 0.5 mm as well as the overall RMS to 0.25 mm.
A loose limit leaves the original solution unchanged. When a peak exceeds
the limit, the solver first estimates the size of the smoothing displacement
using the Gaussian maximum scale over the grid. This sets a starting weight.
It then corrects the control net along the directions of the worst residuals,
solving for the active constraints together. The original knot vectors and
C3 joins remain intact. The solver measures both errors on the resulting
net and raises `ValueError` if it cannot meet the limits. Curvature quality
and errors between samples still need separate checks.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche porsche.glb --network --peak 0.5 --out bounded
python bench/porsche_network_check.py porsche.glb --bounded bounded > bounded/random.json
```

The first command compares joint fits on the **same** 33 × 33 samples,
records both sets of fit times and grades in `bounded.json`, and writes
paired zebra PNGs and STEP shells. Both versions graded A+ on all four
panels after readback. All 16 internal edges were graded for each version.

| Panel | Cell-centre RMS, mm | Cell-centre peak, mm | Random nearest p99, mm | Random nearest peak, mm |
|---|---:|---:|---:|---:|
| Roof | 0.216 → 0.124 | 0.983 → 0.362 | 0.573 → 0.345 | 1.596 → 0.502 |
| Hood | 0.204 → 0.118 | 0.830 → 0.546 | 0.577 → 0.362 | 1.131 → 0.534 |
| Windshield | 0.233 → 0.185 | 0.817 → 0.676 | 0.525 → 0.407 | 0.720 → 0.575 |
| Rear glass | 0.205 → 0.125 | 0.824 → 0.389 | 0.605 → 0.333 | 1.102 → 0.429 |

Arrows compare RMS alone with RMS plus the pointwise limit. Cell centres
use the corresponding surface parameters. The second command casts 10,000
fresh rays per window (seed 17329) into the original GLB and compares
each hit with the reopened STEP at the same projected coordinates and
at the nearest point on the four shallow faces. Distances above 0.5 mm
fell from 752 to 22 out of 40,000 for the nearest-point check. Neither
sampling scheme certifies a continuous maximum over the panel.

### Solve for smoothness under both limits

For a quintic, `peak_method="fair"` solves for the RMS and individual
point weights together. For example, on a uniform grid in mm,

```python
panel = surfacing.fit_panel(points, 0.25, (16, 16), degree=5,
                            max_deviation=0.5, peak_method="fair")
```

The same options work on `fit_panel_grid` before splitting the net.
The objective is integrated squared third derivatives. In the
sample-orthonormal basis the jerk matrix is diagonal. The solver
updates the RMS multiplier and the multipliers for individual 3D
error balls by Newton steps, checking the full grid for new violations
after every step. A small positive RMS weight stabilizes the six
zero-cost quadratic modes. The returned fit is checked in Cartesian
coordinates against the original bounds.

Use this option for well-conditioned dense nets (at most 512 independent
poles across the whole network at the current memory limit). The solver
raises `ValueError` if it cannot resolve the limits. This can also happen
near the precision of the coordinates. For larger networks use
`"project"`. For a fast fit that reduces smoothing globally use the
default `"backoff"`. Joint optimization may spend more of the RMS budget
and increase error between samples. Inspect both the zebra reflections
and independent distances before choosing a fit.

An extra set of measurements can constrain the worst error without
reweighting the grid RMS. Supply `peak_samples` to either panel function
with `peak_method="fair"` and `max_deviation`. Each row is
`[u, v, x, y, z]` with parameters in [0, 1] on the unsplit surface and
XYZ in the grid's units. Supply measured points between stations, for
example the intersections of a scanner with mesh edges. Keep validation
points separate. The returned `.fit` includes `peakSampleCount`,
`peakSampleMax` and `gridMaxDeviation`. The larger of the two maxima
is `maxDeviation`. RMS and mean error still describe the grid alone.

### Constraining the mesh between grid samples

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche porsche.glb --network --peak .5 --edge-peak .48 --out edges
python bench/porsche_network_check.py porsche.glb --bounded edges > edges/random.json
python bench/porsche_network_check.py porsche.glb --bounded edges --samples 25000 --seed 8675309 > edges/independent.json
python bench/porsche_network_bound.py porsche.glb edges > edges/bound.json
```

In this comparison the `joint` files are the previous grid fit capped at
0.50 mm. The `bounded` files use a 0.48 mm working limit to leave 0.02 mm
for excursions between samples. The inspection limit stays at 0.50 mm.
Both fits use 33 × 33 training grids, 8 × 8 poles per patch, C3 joins
and a 0.25 mm grid RMS budget. For these single-sheet windows, clip
every source edge to the window, include its endpoints and divide it
into intervals no longer than one training interval in normalized XY.
Pass those 8,129 extra UV and XYZ rows across the four windows to
`fit_panel_grid` as `peak_samples` with `peak_method="project"`.
The probes constrain deviations without adding extra RMS weight near
denser tessellation. This option requires a regular rectangular XY scan
and a modest, well-conditioned net.

| Panel | Nearest above 0.50 mm | Nearest peak, mm | Nearest RMS, mm |
|---|---:|---:|---:|
| Roof | 1 → 0 | 0.502 → 0.447 | 0.124 → 0.125 |
| Hood | 4 → 0 | 0.534 → 0.457 | 0.116 → 0.113 |
| Windshield | 17 → 0 | 0.575 → 0.421 | 0.164 → 0.190 |
| Rear glass | 0 → 0 | 0.429 → 0.437 | 0.121 → 0.125 |

On the original 40,000 rays, corresponding XY misses also fell from
74 to zero. The nearest RMS rose from 0.133 to 0.141 mm. Inspect the
windshield corners in the zebra images for the change in reflection
shape. All four constrained panels graded A+ as whole surfaces and as
reopened STEP networks at both 36 and 72 samples, with all 16 joins
graded. A second seed produced zero misses in 100,000 rays.

The last command independently checks every clipped triangle against
the exported polynomial faces. It bounds interpolation error from
second derivative poles and subdivides uncertain triangles. All 16
patches passed. This is a floating-point upper bound on distance from
the GLB to the STEP inside these windows. It does not bound the reverse
direction or establish the shape of the original vehicle's CAD skin.

### Bounding the final XYZ check on projected networks

The projection solver constrains height. Check the full XYZ distance
before accepting a panel, even on a grid that reproduces XY to within
roundoff. Apply the two spline bases in blocks sized from their widths
and the basis cache budget. Keep the largest distance across all blocks
and use it for the fit report. This saves a second scan on an accepted
quadratic. At this revision both bases still stored one row per sample.

Compared with `651faca`, the four-window commands above gave identical
STEP data, grades, triangle bounds and ray errors. For a denser check
use `bench.porsche_reflection.six_faces(path, guard=True)`, adding
the clipped vertices from `bench.porsche_window_mesh.meshes` to each
window's probes. Apply the same 33 × 33 grid, central seams, 8 × 8
poles per patch and 0.25/0.48 mm budgets to all six windows.

All 45,735 probes, 4,186 clipped triangles and 442,368 fresh rays stayed
inside 0.50 mm. The largest triangle upper bound was 0.485549 mm on
the windshield at 0.000001 mm precision. Whole surfaces and reopened
networks passed A+ at 36, 65, 72, 129 and 257 stations. The 24 joins
are internal to the six separate windows. Analytic zebra pixels at
35°, 80° and 125° matched the unsplit surfaces and the previous STEP.

| Complete grid fit | Peak traced MiB | Median CPU, ms |
|---|---:|---:|
| Hood, 16,720 probes | 8.36 → 4.29 | 21.5 → 18.2 |
| Roof, 10,482 probes | 5.26 → 2.80 | 12.3 → 12.8 |
| Cubic, 262,145 probes | 110.05 → 50.33 | 258.9 → 208.1 |
| Quadratic, 262,145 probes | 110.04 → 48.00 | 293.7 → 191.7 |

The dense controls use 512² midpoints plus a seam intersection on
a 33 × 25 grid with a 0.10 mm limit. Both retained four A+ joins.
Measure warm fits including patch extraction, excluding input arrays,
preparation, STEP and grading. Use four pairs for tracemalloc peaks
and 20 alternating pairs for CPU on one logical CPU and one BLAS
thread. The six Porsche fits took 77.3 → 71.7 ms together. Resampling
adjacent pairs gave a 95% interval of −5.4% to +14.8% savings, so the
overall speed change is inconclusive. Blocked products may round
differently on other BLAS implementations.

### Reusing spline rows at repeated scan coordinates

For a projected grid fit, if an axis exceeds the basis cache budget,
evaluate its spline rows once per distinct coordinate when the table
fits the budget and the indices plus table save space. Gather rows
in the original order for each block or active set. Only exact matches
share a row. Two measurements at the same position still impose two
constraints, even if their heights disagree.

Compare with `7f1a8f0` using the same six networks and budgets above.
For a second comparison add a 256 × 256 grid of first-hit GLB rays
at cell centres in each window, taking the total from 45,735 to
438,951 probes. Keep the 442,368 independent rays separate from both
training sets. The STEP data, grades, triangle bounds and all three
zebra views matched the corresponding baseline for each set. With the
extra probes, the worst triangle upper bound was 0.482908 mm on the
+X door. All 24 internal joins retained A+ at all five densities.

| Dense fit | Peak traced MiB | Median CPU, ms |
|---|---:|---:|
| Hood, 82,256 probes | 17.46 → 6.30 | 110.7 → 86.0 |
| Roof, 76,018 probes | 15.83 → 4.24 | 99.0 → 63.7 |
| Cubic, 262,145 probes | 50.33 → 10.43 | 321.1 → 164.2 |
| Quadratic, 262,145 probes | 48.00 → 8.01 | 273.5 → 113.4 |

Using the same timing protocol, all six dense fits took 675.1 → 501.4 ms
together (95% interval for savings 20.9–29.4%). The original six took
123.4 → 122.4 ms, within timing noise. Checking for repeats adds work
on scattered scans. On a cubic with 65,537 irregular probes, memory
stayed at 13.08 MiB and median CPU rose from 49.6 to 51.0 ms over
60 pairs (95% interval for savings −9.4% to +1.9%).

### Repeating a fit across several panels

The six windows above need 11 distinct probe bases because the doors
share one axis. Keeping only eight axes caused 11 misses on each
repeat pass. Cache up to two axes per panel layout, evicting the least
recently used tables to keep their combined matrices within 16 MiB.
All 12 lookups now hit on a repeat pass. Retained matrices and parameter
bytes for the 45,735 probes rose from 5.96 to 8.29 MiB.

Compare with `3d0e364c` in 40 alternating pairs on one logical CPU
with one BLAS thread. Start with an empty probe cache, fit all six at
each successive peak limit and then repeat the first limit. Keep the
0.25 mm RMS budget. Time fitting through patch extraction and bootstrap
adjacent pairs of opposite order together.

| Six-window workload | Median CPU, ms | 95% interval for savings |
|---|---:|---:|
| First pass at 0.48 mm | 57.5 → 56.5 | −6.0% to 8.5% |
| Full sweep at 0.48, 0.47 and 0.46 mm | 170.8 → 134.5 | 18.9% to 26.1% |
| Repeat at 0.48 mm | 55.8 → 38.1 | 26.1% to 35.3% |

All 18 fits matched the previous control nets and fit reports exactly.
At 0.48 mm both the original and denser probe sets reproduced their
respective STEP data, triangle bounds, independent ray errors and zebra
pixels at all three light angles. All 24 internal joins retained A+
at five sampling densities. The six windows remain separate.

### Enforcing the peak between grid probes

For a rectangular XY scan, pass source triangles as zero-based indices
into the probe rows. Additional probes can lie outside those triangles.

```python
whole, patches = surfacing.fit_panel_grid(
    grid, .25, u_seams=[16], v_seams=[16], poles=(8, 8),
    max_deviation=.48, peak_method="project", peak_samples=probes,
    peak_triangles=triangles, triangle_precision=.000002)
print(whole.fit["trianglePeak"], whole.fit["triangleWitnessUV"])
```

The bound covers the supplied triangles at the affine UV correspondence.
Check coverage separately. A triangle can cross several patches because
the check uses the whole C3 spline before knot insertion. If its upper
bound exceeds the limit, add the worst observed violation per triangle
and solve again from the original grid. The extra constraints leave the
grid RMS weights unchanged. Retries reserve the requested precision
from the peak budget, half for subdivision and half for STEP readback.
An unresolved fit raises `ValueError`.

Against `3c6cc0a6`, use the same six windows and 45,735 probes above.
Reopen the exported STEP and check all 4,186 clipped triangles at
0.000001 mm precision. The roof, hood and rear glass kept their control
nets. The other three windows needed 61 additional constraints in total.

| Reopened network | Probes only | With triangles |
|---|---:|---:|
| Windshield upper bound, mm | 0.485549 | 0.479999 |
| +X door upper bound, mm | 0.482908 | 0.479999 |
| −X door upper bound, mm | 0.480476 | 0.479999 |
| Peak on 442,368 independent rays, mm | 0.483720 | 0.479902 |
| Midpoint RMS on 221,184 rays, mm | 0.147878 | 0.147578 |
| Stripe direction RMS, rad/m | 1.41240 | 1.42295 |
| Log spacing RMS, /m | 3.53573 | 3.53994 |

Round peaks up. All 24 internal joins passed A+ at five densities.
The six windows remain separate. The tighter local fit slightly increased
stripe variation, measured over 32 light angles and a 128 × 128 midpoint
grid with equal weight per window. Median CPU for all six fits rose
from 37.7 to 188.6 ms over 20 alternating warm pairs on one logical CPU
with one BLAS thread. This includes patch extraction and excludes STEP
and the independent checks.

Triangle retries now reuse the original probe rows. Temporary contacts
stay out of the shared basis cache. Against `8e00ddd3`, with triangle
checks enabled on both sides and the same timing protocol, median CPU
fell from 212.2 to 173.5 ms for 45,735 probes and from 761.1 to 663.8 ms
for 438,951 probes. Clearing the probe cache before each fit still saved
8.7% and 17.4% respectively over eight alternating pairs. Both sets kept
their exact control nets, STEP data, triangle bounds, independent ray
errors and zebra pixels at all three light angles.

### Refining stripe direction and spacing across the grid

Add `refine_stripes=True` to the triangle example above to try one
Gauss–Newton step before splitting. This assumes an orthographic view
along Z. The solver moves only heights, integrating over the actual
knot spans with six Gauss nodes per direction and 12 light angles
spaced 15° apart. At the starting net, curvature variation has half
the weight and the regularized rates of stripe direction and log spacing
have a quarter each. All three integrated squared rates must decrease.

The step must keep the measured grid RMS at or below its starting value.
The solver checks XYZ deviations, adds contacts for moving triangle peaks
and screens the unsplit surface for curvature reversals. Read
`whole.fit["stripeRefinement"]` for `"accepted"` or `"fallback"`. A fallback
keeps the original net and triangle certificate, including when the dense
solve would exceed the matrix budget. Grade the exported joins separately.

Against the triangle fit at `efb14993`, the two Carrera doors accepted
the step. The roof, hood and both glass windows retained their original
nets. On reopened STEP, sample 128 × 128 midpoints and 32 independent
lights at half steps of 180°/32. Include a 129 × 129 lattice for sampled
peaks. Measure curvature variation from full surface derivatives.

| Door metric, before → after | +X | −X |
|---|---:|---:|
| Curvature variation RMS, /m² | 8.527 → 8.489 | 8.956 → 8.914 |
| Stripe direction RMS, rad/m | 1.020 → 0.833 | 0.942 → 0.785 |
| Stripe direction peak, rad/m | 13.404 → 10.373 | 8.114 → 6.124 |
| Log spacing RMS, /m | 5.341 → 5.245 | 5.658 → 5.556 |
| Log spacing peak, /m | 21.755 → 19.445 | 21.695 → 19.187 |

Direction RMS fell at every inspection angle. Spacing RMS increased at
7 of 32 angles on each door, by up to 4.3%. Across the six windows,
midpoint distance RMS fell from 0.147578 to 0.147451 mm. The upper bound
on all 4,186 clipped triangles stayed at 0.480000 mm rounded up.
All 24 internal joins passed A+ at five densities. The 48 exterior edges
remain open. Median CPU time for the six fits including patch extraction
rose from 255 to 1,618 ms for 45,735 probes and from 960 to 3,121 ms
for 438,951 probes over ten alternating warm pairs on one logical CPU
with one BLAS thread. Both runs exclude STEP and independent checks.

The grid solver now evaluates the initial field once for normalization,
reference energies and the first linearization. It reuses the analytic
mirror-law derivatives from `highlightfit` for the nine height derivatives,
keeping both rate weights fixed during the step. The two temporary Jacobian
layouts share a block budget. On the six standard windows, calls to
`zebra_field` fell from 146 to 80 including the line searches.

| Six fits against `76bf0471` | Median CPU, ms | CPU saved | Peak traced MiB |
|---|---:|---:|---:|
| 45,735 probes | 730 → 597 | 18.2% | 12.20 → 10.12 |
| 438,951 probes | 1,549 → 1,457 | 6.0% | 17.99 → 15.91 |

Use the same setup with stripe refinement enabled on both sides.
Time 20 alternating warm pairs, then trace allocations over four
more pairs. Resampling adjacent pairs together gave 95% intervals
of 12.0–25.5% and 0.5–15.2% CPU savings respectively.

Only the doors accepted refinement in each run. Analytic derivatives
changed their poles by less than 5 × 10⁻¹² mm. Both probe sets retained
the 0.480000 mm upper bound on 4,186 triangles after STEP readback.
Across 442,368 independent rays the largest corresponding error was
0.479893 mm to six decimal places. All 24 joins passed A+ at 12, 36,
65, 72, 129 and 257 stations. Zebra pixels matched at 35°, 80° and
125° using 90 stripes and 1,212 pixels along each window's longer side.

After normalization, real double-precision line searches now write the
four weighted rates per light directly into the residual. Direction and
spacing still have separate energies. Against `f7c53d73` with
`refine_stripes=True`, median CPU time over 20 alternating warm pairs
fell from 1,185 to 1,008 ms for 45,735 probes and from 1,831 to 1,678 ms
for 438,951 probes. Savings concentrated on the hood, roof and rear
glass. With Numba initialized, the first 36 × 36 trial alone took
4.42 s to compile and run with an empty cache, or 13.3 ms when loading
the disk cache in a fresh process. Both probe sets kept all 74 trial
decisions, identical STEP geometry, the 0.480000 mm bound and all 24
A+ joins at the six densities above. All 14,747,616 zebra pixels matched.

### Shortening a stripe step at a curvature reversal

The grid line search now checks the comb before adding triangle contacts.
If a proposed step introduces a reversal, halve it and check the new
surface again. Alongside the standard comb grids, test each original
station count `m` and its midpoint refinement `2*m-1` when the respective
XYZ grid fits the matrix budget. A successful step still needs all three
energy decreases, the triangle certificate and the final XYZ checks.

Against `b3235b99` on the 45,735-probe case above, the windshield now
accepts a shorter step. The other five windows kept their control nets.
The same 32 inspection lights and midpoint grids on reopened STEP gave
the following windshield results.

| Windshield metric | Before | After |
|---|---:|---:|
| Stripe direction RMS, rad/m | 2.70463 | 2.68882 |
| Log spacing RMS, /m | 3.24634 | 3.24374 |
| Curvature variation RMS, /m² | 1.87431 | 1.87167 |
| Midpoint distance RMS, mm | 0.216138 | 0.216112 |

At the 180 half-degree offsets from 0.5° through 179.5°, direction RMS
fell at every angle. Spacing RMS rose at 86 angles by up to 0.33%.
The largest corresponding error on 442,368 fresh rays across the six
windows rose from 0.479876 to 0.479878 mm. All 4,186 clipped triangles
remained within 0.48 mm and all 24 internal joins retained A+.

Median CPU time for the six fits over 20 alternating warm pairs on one
logical CPU and one BLAS thread was 527 → 554 ms with 45,735 probes and
1,399 → 1,381 ms with 438,951. Both 95% intervals for the time change
included zero. These times include patch extraction and exclude STEP
export and independent checks.

### Checking curvature across short knot spans

The stripe step also checks the unsplit grid at the knots and inside
each span, subject to the same XYZ grid budget. Divide every span into
six cells to match the quadrature order and include their midpoints.
Use each interval's own parameter length in the curvature walk. A short
span beside a seam can otherwise fall between uniform sections.

On the Carrera windshield, sweep the bracketed comb at 12 through 259
stations and at 333, 385, 513 and 721. Against `d51d2b42`, grids exceeding
the two-turn limit fell from 6 to 0 in the scan direction and from 18 to
12 with U reversed. All remaining flags were at 68 stations or fewer.
Both probe sets gave these counts. This is a sampling check sensitive
to walk direction. The ordinary walk alone missed the extra turn at
73 stations, on the section at v = 22/72.

The shorter windshield step gives up some smoothing. On the standard
32-light STEP inspection, direction RMS rose from 2.68882 to 2.69670 rad/m
and log spacing RMS from 3.24374 to 3.24500 /m. Both stayed below the
unrefined fit. The other five windows kept identical poles. All 24 internal
joins retained A+ at six densities and the 4,186 clipped triangles stayed
within 0.48 mm. The 48 exterior edges remain open.

Over 20 alternating warm pairs on one logical CPU and one BLAS thread,
median CPU for all six fits including patch extraction rose from 659 to
680 ms at 45,735 probes and from 1,682 to 1,695 ms at 438,951. The dense
timing interval included zero change. STEP and inspection are excluded.

### When the three stripe refinement objectives disagree

Halving a step can keep increasing one rate even as the weighted sum
falls. If the original search fails and a component has positive slope,
try a second direction. Reuse the Gauss–Newton matrix and tilt the linear
term toward the component with the largest fractional increase. Estimate
the blend that minimizes the worst of the three relative slopes at a
fixed RMS multiplier, then solve again for the actual RMS and point
limits. When shortening this step, project the starting net into the
tighter point limits reserved for triangle checks. All three energies
must still fall and the same comb, triangle and XYZ checks apply.

Against `4334e416` with `refine_stripes=True`, acceptance rose from three
to six windows on both probe sets. The doors and windshield kept their
control nets. The 32-light inspection above gave these RMS values on
the three changed windows after STEP readback.

| Window | Direction, rad/m | Log spacing, /m | Curvature variation, /m² |
|---|---:|---:|---:|
| Roof | 0.485306 → 0.484963 | 0.671513 → 0.670871 | 0.539954 → 0.539818 |
| Hood | 1.606194 → 1.606193 | 1.774028 → 1.772635 | 1.414272 → 1.414270 |
| Rear glass | 0.299521 → 0.297325 | 0.710662 → 0.710485 | 0.412380 → 0.411437 |

The gains are small and depend on the light. Rear glass peak log spacing
variation rose from 1.784 to 1.830 /m. At 180 half-degree offsets, 341
of 4,320 patch and light pairs had a higher spacing peak even though
their panel peak fell. Across 442,368 fresh rays, corresponding RMS
rose from 0.147493 to 0.147506 mm. The maximum stayed at 0.479932 mm.
All 4,186 clipped triangles stayed within 0.48 mm and all 24 internal
joins retained A+ at six densities. The 48 exterior edges remain open.

Over 20 alternating warm pairs with one logical CPU and one BLAS thread,
median CPU time for six fits rose from 555 to 601 ms at 45,735 probes
and from 1,399 to 1,647 ms at 438,951 probes. These times include patch
extraction and exclude STEP export and inspection.

### Projecting grids mixed with scattered probes

When both probe axes use indexed bases, look for a rectangular scan
at either end of the fixed measurements. Each row must repeat one U
index and the same sequence of V indices. Multiply the height net once
per grid row, padding to the original block size to preserve the BLAS
operation shape. Keep partial blocks, boundary crossings and appended
contacts in their original blocks. Equal coordinates can still have
different targets.

Against `67091feb` on the six refined Carrera networks, this reduced
rows in the dense projection matrix products from 19.32 million to
3.89 million including padding. Rechecking boundary blocks increased
the final dot products from 19.32 million to 20.42 million. The 45,735
standard probes used the original products throughout.

Over 20 alternating warm pairs on one logical CPU with one BLAS thread,
median CPU for all six fits at 438,951 probes fell from 1,826 to 1,455 ms
(20.3% saved, 95% paired bootstrap interval 19.5–22.3%). The standard
set took 764 → 763 ms, within timing noise. These times include patch
extraction and exclude STEP and inspection. The largest per-window
median peak traced by Python stayed at 10.30 MiB over four dense pairs.

On the 262,145-probe cubic, median CPU fell from 85.4 to 68.8 ms
while peak traced memory rose from 10.33 to 10.74 MiB. Shuffled and
scattered controls at 65,537 probes showed no clear timing change in
120 pairs each.

On both probe sets, the poles, STEP geometry, triangle bounds and
14,747,616 zebra pixels per set matched exactly. All 24 internal joins
retained A+ at six densities. The 48 exterior edges remain open.

### Reducing work in C3 stripe searches

For packed double-precision trials, sum the squared X and Y components
of each rate together before adding the pair to the running total.
Keep direction and spacing separate and visit sites and lights in
order. During repeated height projections, remember the layout of the
fixed probes, including unsuccessful rectangle searches. Rebuild the
padded basis locally and check updated targets and appended contacts
on every accepted net. Dense rectangle searches fell from 149 to 20.

| Six refined windows against `ac36fca6` | Median CPU, ms | Saved | 95% interval |
|---|---:|---:|---:|
| 45,735 probes | 662.5 → 531.3 | 19.8% | 17.1–21.9% |
| 438,951 probes | 1,429.5 → 1,173.3 | 17.9% | 9.7–20.4% |

We timed 20 alternating warm pairs on one logical CPU with one BLAS
thread, including patch extraction and excluding STEP export and inspection.
The intervals resample adjacent pairs together. The largest median
peak traced per window in four dense pairs stayed at 10.32 MiB. With
Numba initialized, the first reduction of a 36 × 36 grid at 12 lights
took 124 ms including compilation and 2.5 ms loading the disk cache
in a fresh process. These are single measurements.

All 91 field evaluations in each set matched, including rejected
trials. The 150 standard and 149 dense projections matched exactly.
So did the control nets, STEP geometry and 14,747,616 zebra pixels per
set. All 4,186 clipped triangles remained within 0.48 mm and all 24
internal joins passed A+ at six densities. The 48 exterior edges remain
open.

### Reducing the worst reflection rates on each C3 patch

Use `refine_stripe_peaks=True` with `refine_stripes=True` in
`fit_panel_grid` for a second, optional step on a shallow height scan.
It starts from the accepted stripe fit. For each future patch, find
the worst direction and log-spacing rates over all strip angles at
12 intervals per knot span. Both patches include a shared edge. Seek
a direction that lowers those peaks, the three integrated energies
and grid RMS together. Shorten the step against all height constraints
and recheck the moving peaks, combs, XYZ deviations and triangle bound.
The net stays unsplit until both steps finish.

Check `fit["stripePeakRefinement"]`. A skipped step includes cases
where the derivative control nets cannot bound the slope below one.
At unit slope a reflected ray reaches the horizon and the stripe phase
can be singular. A fallback keeps the first fit and its certificate.
An accepted step lowers both peak bounds on every patch at the sampled
stations. A peak between stations or under an individual light can rise.

Against `06823bd5`, an independent search on the six reopened Carrera
networks started with 33 × 33 sites per patch and 180 lights and
refined position and angle together. All 48 local peak estimates fell
on both probe sets. The largest window change was on the −X door.
Its direction peak fell from 6.596 to 5.608 rad/m and its log-spacing
peak from 19.198 to 18.891 /m. Across all six windows the 32-light RMS
changes were small, 1.38357 → 1.38334 rad/m and 3.48825 → 3.48743 /m
on the standard set. Of 2,160 individual perimeter maxima, 514 rose,
by up to 18.5% on the −X door. The windshield still showed extra turns
at 12 of 252 reversed-U scan densities and none in the forward scan.

All 4,186 clipped triangles stayed within 0.48 mm after STEP readback.
All 24 internal joins retained A+ at six densities. The 48 outer edges
are open. In 20 alternating warm pairs on one logical CPU, median time
for the six fits including extraction rose from 0.910 to 1.516 s with
45,735 probes and from 1.595 to 2.406 s with 438,951 probes. Timing
excludes export and inspection. On 12 synthetic scans in opposite
orientations, eight accepted the step and reduced all three independent
RMS measures. Four retained the original fit.

### Finding the same peak lights faster

Multiply the homogeneous stripe polynomials across probes in coefficient
order. Carry the original arc index through subdivision and reconstruct
angles only at the two winning endpoints. Differentiate the winning
site and light pairs together, keeping each two-component dot product
in the original column layout. The six Carrera windows need six batches
of peak derivatives instead of 48 single-site calls.

With both stripe options enabled, compare against `8d03db1f` using 20
alternating warm pairs on one logical CPU with one BLAS thread. The
timings include patch extraction and exclude STEP export and inspection.
The first column of times replays only the angle searches. The intervals
resample adjacent pairs together.

| Probes | Angle searches, ms (saved) | Six fits, ms | CPU saved | 95% interval for fits |
|---|---:|---:|---:|---:|
| 45,735 | 168.0 → 134.2 (20.1%) | 905.8 → 843.0 | 6.9% | 2.4–10.6% |
| 438,951 | 193.3 → 146.2 (24.3%) | 1,734.4 → 1,649.6 | 4.9% | −0.6% to 9.9% |

The dense fits used less CPU in 17 of 20 pairs. Their interval includes
zero, so the size of the overall saving is uncertain.

The 51 standard and 55 dense searches matched the original polynomial
controls, peak bounds, winning sites and angles, including rejected
trials. All 96 gradient rows matched. With Numba already initialized,
the first polynomial product on 1,369 sites took 440 ms including
compilation and 4.1 ms loading the cache in a fresh process. These
are single measurements.

The six reopened STEP networks matched in geometry and in all
14,747,616 zebra pixels per set at 35°, 80° and 125°. An independent
search starting at 33 × 33 sites and 180 lights per patch found the
same peaks. Corresponding RMS over 442,368 independent rays stayed
at 0.1475 mm. All 4,186 clipped triangles remained within 0.48 mm.
All 24 internal joins retained A+ at six densities. The 48 exterior
edges remain open.

### Reducing curvature turns that depend on scan direction

After an accepted patch peak step, walk uniform sections in both
directions at the quadrature sample count. If bracketing a reversal
alone takes a section over the open-turn limit, linearize the curvature
change times arc length on the interior legs. Include the change in
arc length. Scale each leg by the existing visibility angle and average
its squared cost over the transverse stations.

This cost steers one proposal. Require all three integrated energies
to fall across the grid and both peak rates to fall on each patch.
Keep the previous fit if RMS rises or the point or triangle checks
fail. Repeat the comb checks in both directions at the scan, midpoint,
span and proposal densities. A successful step sets `fit["stripeCombRepair"]` to
`"accepted"`. Other scan densities can still reveal turns.

Against `45ecfd95`, only the Carrera windshield changed. On both probe
sets, 12 of 252 reversed-U scans flagged extra turns before correction
and none afterward. Forward scans stayed clear. A separate check
located the central curvature extrema on 513 sections and integrated
arc length between them. On the standard set the largest excursion fell
from 0.936° to 0.844°. Both were below 1° even though the coarse reverse
walks sometimes crossed that threshold.

The windshield's 32-light RMS direction rate fell 2.72%, log-spacing
rate 0.09% and grid RMS from 0.22423 to 0.22396 mm. All eight local
peak estimates fell on the reopened patches. On the outer boundary
alone, the worst direction rate over 180 lights rose from 12.28 to
13.69 rad/m and RMS log-spacing rate rose 6.8%. All 4,186 clipped
triangles stayed within 0.48 mm at matching XY. All 24 internal joins
retained A+ after STEP readback. The 48 exterior edges remain open.

With both stripe options enabled, median CPU time for the six fits
including patch extraction rose from 3.14 to 3.42 s on 45,735 probes
and from 5.08 to 5.68 s on 438,951. Each series used 20 alternating
warm pairs on one logical CPU on a shared host, excluding export and
inspection. Repeating the fits on `66da090c` gave identical nets and
reports for each version.

### Writing stripe derivatives directly into the grid Jacobian

For a double-precision grid with one quadrature weight per site, write
the four rows for each light directly into the solver's matrix. Keep
NumPy's complex phase derivatives and apply the quadrature weight
before the frozen direction or spacing factor. The compiled loop and
the NumPy fallback share the real chain rule.

Against `fa8bdf48`, all 7,884,864 entries in the 13 derivative matrices
matched byte for byte per Carrera probe set. The table gives median
CPU milliseconds over 20 alternating warm pairs on a shared host.
Each set used one logical CPU and one BLAS thread. The six fits include
patch extraction and exclude export and inspection. The derivative
replay times the same inputs separately.

| Probes | Derivative replay | Six fits | CPU saved on fits | Faster pairs |
|---|---:|---:|---:|---:|
| 45,735 | 542 → 227 | 3,555 → 3,154 | 11.3% | 20/20 |
| 438,951 | 567 → 235 | 5,566 → 5,272 | 5.3% | 17/20 |

Peak traced allocations during replay fell from 7.74 to 5.48 MiB.
On this host a first call with Numba initialized took 3.81 s CPU with
an empty cache and 21 ms in a fresh process with a populated cache.
Compilation can outweigh the saving on a single job.

The control nets, STEP geometry, 48 local reflection peak estimates and
14,747,616 zebra pixels matched per set. The 4,186 clipped triangles
stayed within 0.48 mm at matching XY. The 24 internal joins retained
A+ at six readback densities. All 48 exterior edges remain open.

### Evaluating the full stripe field

For real double-precision derivatives, angles and panel size,
`highlightfit.zebra_field` writes the four rate components directly
into the output. It shares the weighted trial calculation, omitting
the quadrature and balance factors. The squared vertical component
of the reflected ray bounds the phase denominator from below. Near
unit slope, check every requested light for singularities before
evaluating that site's rates. Other precisions, complex steps and
runs with JIT disabled retain the NumPy calculation.

Against `5fa1d71e`, take the six reopened Carrera networks with both
stripe options enabled. Prepare the nine height derivatives in mm at
64 × 64 cell centres per patch, then evaluate the 32 half-step lights
above, one patch at a time. The warm sweep covers 3,145,728 site and
light pairs. It excludes STEP import, differentiation and rendering.

| Fit probes | Field CPU, ms | Peak traced MiB during sweep | Six fits, ms |
|---|---:|---:|---:|
| 45,735 | 217.7 → 19.2 | 17.10 → 4.01 | 894 → 875 |
| 438,951 | 222.5 → 20.0 | 17.10 → 4.01 | 1,673 → 1,667 |

Each sweep was faster in 20 of 20 alternating warm pairs on one
logical CPU with one BLAS thread. The complete fits include patch
extraction. Their 95% intervals for CPU savings both include zero.
Compilation can dominate a single inspection. With Numba initialized,
the first roof patch took 2.10 s CPU with an empty cache and 13 ms
in a fresh process with the cached kernel.

All 12,582,912 rate components per set matched byte for byte. An
independent complex-log calculation agreed within 1.5 × 10⁻¹⁴ rad/m
for direction and 1.5 × 10⁻¹⁴ /m for log spacing. The control nets,
reopened STEP geometry and 14,747,616 zebra pixels per set matched.
All 24 internal joins retained A+ at six densities. Corresponding
RMS on 442,368 independent rays stayed at 0.1475 mm. All 4,186 clipped
triangles stayed within 0.48 mm at matching XY. The 48 exterior edges
remain open.

### Reusing repeated probe rows in peak checks

On a rectangular scan, the XYZ acceptance check can multiply each
distinct U row by the control net once and reuse it across V. Keep the
usual block shape with padding so the matrix product rounds as before.
Only full blocks inside the rectangle share products. Check crossing
blocks, tails and separate triangle contacts in their original order.
The stripe peak step also uses the height projection's rectangular
evaluation for both the starting surface and the proposed change.

Compare the six Carrera windows against `952d7ce9` with both stripe
options enabled. The dense set adds 256 × 256 first hits per window.
Across 48 dense XYZ checks, the U products processed 285,209 rows
including padding, down from 1,944,089. All 1,944,089 XYZ results and
23,130,066 scalar heights matched the paired evaluations exactly.

| Probes | XYZ checks, ms | Stripe step limits, ms | Six fits, ms | Peak traced MiB |
|---|---:|---:|---:|---:|
| 45,735 | 14.87 → 15.27 | 3.85 → 3.90 | 847 → 877 | 8.84 → 8.83 |
| 438,951 | 190.55 → 164.11 | 32.54 → 21.06 | 1,874 → 1,865 | 12.58 → 12.98 |

Medians use 20 alternating warm pairs on one logical CPU with one BLAS
thread. The first two timings replay the checks separately, holding the
search direction fixed for the stripe step. On dense probes they saved
13.9% and 35.3% CPU respectively. Each was faster in 19 of 20 pairs.
The standard probes had no reusable XYZ blocks.

The six fits include patch extraction and exclude input preparation,
STEP export, inspection and memory tracing. Overall timing was
inconclusive. Resampling adjacent pairs together gave 95% intervals
for CPU savings of −9.2% to 0.7% on the standard set and −3.6% to 5.7%
on the dense set.

Both sets retained identical control nets, fit reports and reopened STEP
geometry. All 14,747,616 zebra pixels per set matched at 35°, 80° and
125°. Corresponding RMS stayed at 0.1475 mm over 442,368 independent
rays. All 4,186 clipped triangles stayed within 0.48 mm at matching XY.
All 24 internal joins retained A+ at six densities. The 48 outer edges
remain open.

### Following a moving reflection peak on a C3 grid

With both stripe options enabled, try one correction after the patch
peak step and any curvature repair. Scale damping by the local gradient.
If a height sample stops the step, add its outward normal and solve
again. If a new light or station would spoil a patch maximum, include
its rising derivative on one retry. Require both peaks to fall on every
patch and all three integrated energies to fall. Repeat the deviation
and comb checks. Only an accepted correction sets
`fit["stripePeakCorrection"]` to `"accepted"`.

On a six-by-two span synthetic scan, twelve transverse stations missed
a reversal on the return walk. Checking both axes at the denser spacing
kept the repaired net and its 14 flagged walks. An unchecked correction
gave 99. On twelve other analytic scans eight improved all three RMS
rates and four retained their original fits.

Against `1c2ce788`, a separate search on reopened Carrera patches
started at the worst of 33 × 33 stations and 180 light angles per rate,
then varied position and angle together. All 48 local peak estimates
fell on each probe set. These are observed peaks. On 45,735 probes the
worst direction rate fell from 17.384 to 17.136 rad/m and log-spacing
rate from 19.437 to 19.225 /m. On the windshield perimeter alone the
peak log-spacing rate rose 1.98%. Its largest central curvature excursion
rose from 0.844° to 0.867°. All 252 densities stayed clear in both directions.

RMS over 442,368 separate rays fell from 0.14746 to 0.14741 mm. The
worst ray rose from 0.479904 to 0.479909 mm. All 4,186 clipped triangles
stayed within 0.48 mm at matching XY. All 24 internal joins retained
A+ at six STEP readback densities. The 48 exterior edges remain open.

Median CPU for six fits with patch extraction rose from 3.30 to 4.49 s
on 45,735 probes and from 5.09 to 6.69 s on 438,951 probes. Each series
used ten alternating warm pairs on one logical CPU with one BLAS thread
on a shared host, excluding export and inspection.

### Limiting a step at the first height contact

Each proposed direction still visits the whole grid and every probe.
At the starting heights, compute the signed travel to both limits
once. Only moving samples that would cross a limit need a step
fraction. Keep the first sample in scan order on ties. Comparing
travel directly catches crossings that would round back onto the
limit if the proposed change were added to the height error first.

Against `115d148c`, replay all 14 calls to the step limiter on the six
Carrera windows above. Hold the 38 proposed directions fixed, including
all contact and light retries. The active rows and limited steps matched
exactly. The counts include repeated visits to the same sample.

| Probes | Fractions before → after | Limiter CPU, ms | Limiter peak traced MiB | Six fits, ms |
|---|---:|---:|---:|---:|
| 45,735 | 217,452 → 390 | 17.37 → 15.58 | 1.13 → 0.92 | 1,261 → 1,206 |
| 438,951 | 2,707,742 → 1,184 | 116.14 → 90.29 | 4.87 → 3.16 | 2,242 → 2,244 |

Use 20 alternating warm pairs on one logical CPU with one BLAS thread.
Resampling adjacent pairs together gave 95% intervals for limiter CPU
savings of 7.3–21.2% and 16.6–31.4%. Time the full fits separately with
patch extraction, excluding input preparation, STEP export and checks
on the reopened surfaces. Both full-fit intervals include zero.

On both sets all six corrections were accepted. Control nets, fit
reports, reopened STEP geometry and 14,747,616 zebra pixels matched.
RMS over 442,368 separate rays stayed at 0.14741 mm. All 4,186 clipped
triangles stayed within 0.48 mm at matching XY. The 24 internal joins
retained A+ at six densities. The 48 exterior edges remain open.

### Accumulating the three grid gradients together

At each grid site, read the nine partials for each residual once.
Accumulate curvature, stripe direction and log spacing separately.
Adding X and Y in order keeps the same rounding as the original NumPy
contractions, including in nearly tied descent directions. Strided
residuals and runs with compilation disabled still use NumPy.

Against `0a86c844`, replaying all 19 linearizations on the six Carrera
windows reproduced all 664,848 gradient entries bit for bit per probe
set. The table shows median CPU time for 40 alternating warm pairs of
gradient replays and 16 pairs of complete fits with patch extraction.
Each series used one logical CPU and one BLAS thread on a shared host.
The timings exclude export and inspection.

| Probes | Gradient sums, ms | Six fits, ms | Fits faster |
|---|---:|---:|---:|
| 45,735 | 249 → 43 | 4,019 → 3,789 | 16/16 |
| 438,951 | 253 → 40 | 6,008 → 5,915 | 14/16 |

Resampling adjacent pairs together gave 95% intervals for full-fit CPU
savings of 4.2–6.9% and 0.4–3.7%, respectively.
The first gradient call took 753 ms with an empty compilation cache
and 10 ms on restart, so a single cold job can take longer. The nets,
STEP geometry, 48 local stripe peak estimates and 14,747,616 zebra
pixels matched on each set. The 24 internal joins retained A+ at six
STEP readback densities. All 48 exterior edges remain open.

### Tracking winning lights through subdivision

The all-angle search keeps the original probe and quadrant together as
one index. When a peak improves, record that index and the winning end
of the current interval. Pass the index and half intervals to surviving
children in subdivision order. Copy reflected controls with their odd
coefficients negated. This preserves the matrix products, tie order and
final checks of both rates in the original frame.

Against `b2469f0e`, all 186 Carrera searches including rejected trials
returned the same bounds, probes and angles. All 4,104 batches of child
controls matched byte for byte. The table gives median CPU time over
20 alternating warm pairs per set on one logical CPU with one BLAS
thread. The full fits include patch extraction and exclude input
preparation, STEP export and inspection.

| Probes | Searches | Search CPU, ms | Search CPU saved (95% interval) | Six fits, ms |
|---|---:|---:|---:|---:|
| 45,735 | 91 | 244.9 → 199.7 | 18.5% (14.4–20.4%) | 1,184 → 1,163 |
| 438,951 | 95 | 257.1 → 218.4 | 15.1% (9.4–18.4%) | 2,146 → 2,077 |

Resampling adjacent pairs together gave inconclusive full-fit savings
(−0.7% to 4.6% and −4.4% to 5.5%). A first roof search with an empty
compilation cache took 4.43 → 5.36 s, one observation per version.
On each set the reopened STEP geometry and 14,747,616 zebra pixels
matched. RMS at matching XY on 442,368 independent rays stayed at
0.14741 mm. All 4,186 clipped triangles stayed within 0.48 mm.
The 24 internal joins retained A+ at six densities. The 48 exterior
edges remain open.

### Building the squared stripe bounds one probe at a time

The all-angle search squares five degree-six polynomials at each probe.
Reuse two rows of 13 coefficients to write the squared direction,
spacing and denominator controls directly. Accumulate each product
in the original order before adding vector components. This preserves
ties and keeps the temporary storage for those products independent of
the number of probes. The common-frame comparison still uses signed
degree-six vectors.

Against `22273f05`, all 9,930,726 coefficients matched bit for bit on the
two Carrera sets. All 186 searches, including rejected trials, returned
identical bounds, probes and angles. On 1,369 probes, peak traced memory
for building the controls fell from 1,590 to 1,301 KiB. The 24 internal
joins retained A+ on STEP readback at all six densities. The 48 exterior
edges remain open. All 14,747,616 zebra pixels matched on each set.

| Probes | Control construction, ms | All-angle search, ms | Search CPU saved (95% interval) | Six fits, ms |
|---|---:|---:|---:|---:|
| 45,735 | 253 → 203 | 598 → 550 | 8.0% (6.2–10.7%) | 3,882 → 3,856 |
| 438,951 | 271 → 217 | 628 → 575 | 8.4% (6.1–13.9%) | 6,123 → 5,999 |

Each column gives median CPU time over 20 alternating warm pairs with
one logical CPU and one BLAS thread per series. Search includes control
construction. The full fits include patch extraction and exclude STEP
export and checks. Resampling adjacent pairs together gave inconclusive
full-fit savings on both sets. With empty compilation caches the first
roof search took 11.24 → 12.37 s on average over two runs per version.

### Protecting the perimeter during local correction

An interior peak can fall while spacing variation rises along the edge.
With both stripe options enabled, require the last local
correction to lower both all-angle peak rates on the combined outer
perimeter as well as on every patch. Use the same knot-aligned stations.
If the largest attained value of each rate is already on the perimeter,
the patch checks imply this result. Otherwise include the perimeter
maxima in the common descent and check them again on each candidate.
A shared witness contributes its gradient only once.

The comparison with `cf55d6d0` used 256 separate midpoints per side
of each reopened Carrera window and 180 strip angles from 0.5° to 179.5°.
Both windshield perimeter maxima fell at every tested angle on both
probe sets. The table gives the largest rates across angles and median
CPU time for six fits including extraction over 20 alternating warm
pairs on one logical CPU with one BLAS thread.

| Probes | Windshield rim direction, rad/m | Rim log spacing, /m | Six fits |
|---|---:|---:|---:|
| 45,735 | 13.736 → 13.557 | 14.645 → 13.763 | 1,047 → 1,131 ms |
| 438,951 | 13.738 → 13.559 | 14.645 → 13.770 | 1,613 → 1,699 ms |

The −X door was the only other window to change. Its worst perimeter
rates fell, but 58 of its 360 individual maxima rose by up to 0.224%.
On the standard set, pooled 32-light RMS rose from 1.35708 to 1.35717
rad/m and 3.48397 to 3.48402 /m. Matching-XY RMS over 442,368 fresh
rays rose from 0.147413 to 0.147417 mm. Both sets kept all 4,186
clipped triangles within 0.48 mm and all 24 internal joins at A+
across six STEP readback densities. The 48 exterior edges remain open.

Timing excludes STEP export and inspection. Resampling adjacent pairs
in blocks of two gave 95% intervals for CPU change of −2.2% to 13.0%
and −8.8% to 10.3% respectively on a shared host.

### Reducing reflection variation along each side

The worst perimeter rate can fall while a quieter side gets worse.
After an accepted local peak correction, try a final step with eight
additional objectives. Integrate squared direction and log-spacing
rates separately along each projected side using the span quadrature
and 12 light angles. Require all eight to fall alongside the existing
patch, perimeter, whole-grid, comb and deviation checks. Only success
sets `fit["stripeRimCorrection"]` to `"accepted"`.

Against `5300afe9`, all 48 side RMS values fell on each Carrera probe
set at 256 independent midpoints per side and 180 lights on reopened
STEP. The median decrease was 0.032%. On the −X door at u = 0, direction
fell from 0.56543 to 0.51032 rad/m and log spacing from 0.82760 to
0.79332 /m. All 48 patch peak estimates fell in a separate search over
position and angle. Individual lights can worsen. On the standard set
383 of 2,160 perimeter peaks at fixed lights rose, by up to 2.86%.

The largest central windshield curvature excursion rose from 0.868°
to 0.882° with no extra turns across 252 densities. RMS over 442,368
fresh rays fell from 0.147409 to 0.147403 mm and the worst ray rose
from 0.479909 to 0.479912 mm. All 4,186 clipped triangles stayed within
0.48 mm at matching XY. All 24 internal joins retained A+ at six STEP
readback densities. The 48 exterior edges remain open.

Median CPU for six fits with patch extraction rose from 3.45 to 4.61 s
on 45,735 probes and 5.53 to 7.14 s on 438,951 probes. Each series used
ten alternating warm pairs on one logical CPU with one BLAS thread on
a shared host, excluding STEP export and inspection.

### Evaluating the four sides of a C3 window

Compute the quintic basis and its first three derivatives together on
each explicit knot vector. The initial curvature norm still sets the
two stripe scales on each side. Only direction and log spacing enter
the side constraints, so form just those two gradients and evaluate
just those two energies on trials. The whole-grid curvature check stays
in force.

Against `0aace78c`, each Carrera probe set gave identical values for
296 basis tables, 6,912 side gradient entries and 64 trial energies.
The side timings replay the 24 sides and 32 trial evaluations with
stored trial derivatives over 40 alternating warm pairs. The six fits
include patch extraction over 20 alternating warm pairs and exclude
input preparation, STEP export and inspection. Each comparison used
one logical CPU and one BLAS thread on a shared host.

| Probes | Median side CPU, ms | Side CPU saved (95% interval) | Median six fits, ms |
|---|---:|---:|---:|
| 45,735 | 57.3 → 30.5 | 46.9% (44.9–48.4%) | 1,641 → 1,598 |
| 438,951 | 52.0 → 29.0 | 44.1% (43.3–44.8%) | 2,563 → 2,537 |

Resampling adjacent pairs in blocks of two gave 95% intervals for
full-fit savings of 0.1% to 6.3% and −4.5% to 4.2%. The dense full-fit
result is inconclusive. On each set the fit reports, control nets,
reopened STEP geometry and 14,747,616 zebra pixels matched. RMS at
matching XY on 442,368 independent rays stayed at 0.14741 mm. All
4,186 clipped triangles met 0.48 mm. The 24 internal joins retained
A+ at six readback densities. The 48 exterior edges remain open.

### Building all-angle reflection bounds one probe at a time

For float64 slope frames, form and square the five degree-six
polynomials at each probe before moving on. Keeping the convolution
order preserves near ties. Comparisons between two surfaces still
use a common frame and the original array products.

Against `cb84b7b9`, replaying every search from the six Carrera fits,
including rejected trials, gave identical coefficients, peak angles,
winning sites and bounds. Peak traced memory while building the
largest control array (1,369 sites) fell from 1.33 to 0.48 MB.

| Probes | Searches | Median search CPU, ms | Search CPU saved (95% interval) | Median six fits, ms |
|---|---:|---:|---:|---:|
| 45,735 | 166 | 1,091 → 852 | 21.9% (17.5–24.1%) | 5,632 → 5,409 |
| 438,951 | 170 | 1,094 → 820 | 25.0% (24.3–26.3%) | 8,349 → 8,219 |

Each series used 20 alternating warm pairs on one logical CPU and
one BLAS thread on a shared host. The fits include patch extraction
and exclude STEP export and inspection. Resampling adjacent pairs in
blocks of two gave 95% intervals for full-fit savings of 1.1% to 5.6%
and −0.3% to 4.0%. The dense full-fit result is inconclusive.

First use can cost more. The first roof search averaged 23.9 → 25.3 s
CPU with an empty Numba cache and 1.39 → 2.09 s on restart with a
populated cache (two runs each).

Both probe sets preserved all fit reports, reopened STEP geometry,
48 side RMS rates and 14,747,616 zebra pixels per set. All 4,186
clipped triangles stayed within 0.48 mm at matching XY and all 24
internal joins retained A+ at six densities. The 48 outer edges stay open.

### Checking perimeter peaks at individual lights

With both stripe options enabled, an accepted rim correction now
allows one further step. Seed the direction and log-spacing peaks at
the 12 integration lights. If an intervening light blocks the step,
consider the old and new peak locations at the worst relative rise
in each interval. Keep the step only if both perimeter peaks fall at
every whole degree on the knot-aligned stations and all prior checks
pass. Only then set `fit["stripeLightCorrection"]` to `"accepted"`.

The first trial exposed a third turn on a reverse windshield walk at
22 stations. Screen both directions at every density from the coarse
to the fine panel grade (12 through 36) before accepting this step.
This shortened the windshield step. Both reopened windshield networks
passed 252 walk densities, including those used for screening.

Against `49b0411d` on each Carrera probe set, all 2,160 fitted maxima
fell after STEP export. Inspecting 256 separate midpoints per side at
180 half-degree lights, 2,157 fell by a median 0.04% across all checks.
Three rose by up to 0.085%. All 48 side RMS rates fell. A separate
search over position and angle found 47 of 48 patch peak estimates
lower and one hood direction peak up 0.0133%.

| Probes | Matching-XY RMS, mm | Median CPU for six fits, ms | Extra CPU (95% interval) |
|---|---:|---:|---:|
| 45,735 | 0.147410 → 0.147412 | 1,542 → 2,074 | 34.4% (28.8–37.2%) |
| 438,951 | 0.147409 → 0.147411 | 2,666 → 3,303 | 23.9% (17.9–31.1%) |

The 442,368 independent rays and all 4,186 clipped triangles stayed
within 0.48 mm. All 24 internal joins retained A+ at six densities.
The 48 outer edges remain open. Each timing used 20 alternating warm
pairs on one logical CPU with one BLAS thread. Intervals resample
adjacent pairs in blocks of two. Fits include patch extraction and
exclude input preparation, STEP export and inspection.

### Subdividing reflection arcs without a parent copy

Each column of the degree-12 midpoint matrix contributes to 14
consecutive rows across the two children. Accumulate those rows
directly from the selected arc, reflecting odd coefficients for the
second quadrant. Preserve the order of the products and account for
signed zeros after underflow. A nearly cancelling denominator can
change which arcs survive. Compare a trial split with the local
matrix multiply once and use the dense path if the results differ
or compilation is disabled.

Across the six Carrera regions and both probe sets, all 460 peak
searches, including rejected trials, returned the same bounds and
witnesses as `2280b28a`. All 67,390,752 child coefficients matched bit
for bit. Peak traced allocations on the largest split in each set
fell from 1.28 to 0.85 MB including the output. Other allocations
set the full-fit peak.

| Probes | Subdivision, ms | All-angle searches, ms | Six fits, ms | Fit CPU saved (95% interval) |
|---|---:|---:|---:|---:|
| 45,735 | 572 → 445 | 1,272 → 1,172 | 7,646 → 7,400 | 3.2% (0.9% to 6.0%) |
| 438,951 | 575 → 456 | 1,357 → 1,204 | 12,821 → 12,352 | 3.7% (−3.1% to 8.0%) |

Timings are separate CPU medians over 20 alternating warm
pairs on one logical CPU per series with one BLAS thread on a shared
host. Intervals resample adjacent pairs in blocks of two. Fits include
patch extraction and exclude input preparation, STEP export and
inspection. The dense full-fit result is inconclusive.
The first roof search averaged 15.24 → 15.41 s CPU with an empty
Numba cache and 0.89 → 0.80 s on restart (two runs each).

On both sets, STEP geometry, all 48 side RMS rates and 14,747,616
zebra pixels matched. All 4,186 clipped triangles remained within
0.48 mm at matching XY. All 24 internal joins retained A+ at six
densities. The 48 exterior edges remain open.

A separate off-grid check flagged a windshield reversal on both
revisions and both probe sets. Walking U backwards at 22 stations
and V = 0.2925 gives three bracketed turns (limit two). The 22 × 22
screen misses that section. Using the knot-aligned transverse
stations with the same U walk reproduces it at V = 7/24. This
concerns the curvature within the surface, separate from join grades.

### Reusing spline rows during curvature checks

Height trials share the same XY poles and knots. Cache the spline
rows within one fit and refresh the Z origin and centred heights on
every trial. Walk the knot grid in both directions together. On a
retry, check the last failed uniform grid after any lights that can
change the search direction. An accepted step still has to pass
every distinct grid, including the rectangular walks.

Against `d5f1f733`, replaying the spline and curvature calculations
for all six Carrera fits, including rejected steps, took less CPU in
all 40 alternating warm pairs per set. The replay omits turn counting
and face construction. The full fits include both and patch extraction.

| Probes | Grid calls | Grid CPU, ms | Six fits, ms | Fit CPU saved (95% interval) |
|---|---:|---:|---:|---:|
| 45,735 | 575 → 506 | 162.9 → 112.4 | 1,955 → 1,926 | 1.5% (−3.5% to 6.7%) |
| 438,951 | 582 → 513 | 168.0 → 124.1 | 3,260 → 3,141 | 3.6% (0.6% to 7.3%) |

Full-fit medians use 20 alternating warm pairs on one logical CPU
with one BLAS thread on a shared host, excluding preparation, STEP
export and inspection. Intervals resample adjacent pairs in blocks
of two. The standard full-fit change is inconclusive. Peak traced
allocations rose from 10.24 to 10.87 MiB and 13.03 to 14.26 MiB.

The nets, fit reports, reopened STEP geometry, 2,160 independent
perimeter peaks and 14,747,616 zebra pixels matched on each set.
All 4,186 clipped triangles met 0.48 mm. All 24 internal joins kept
A+ at six densities. The 48 exterior edges remain open. At 1,000
transverse midpoints the 22-station reverse windshield walk above
still found three turns on four standard and nine dense sections.

### Checking return walks between square grid sections

The final light correction repeats each walk of 12 through 36 stations
at the knot-aligned transverse stations. Keep the intervals along the
walk intact. A finer walk can miss the same reversal. If a bracketed
turn blocks the step, try one direction that also reduces the rising
squared turn angles. Use derivatives only along uniform walks. Check
both directions on every grid before accepting the correction.

Against `3cb5901c`, only the Carrera windshield changed. At 22
stations along reverse U, OCCT derivatives on the reopened STEP
patches gave the following counts of sections exceeding two turns.
The last two columns show the largest local reflection rates found
by searching patch position and light angle together.

| Probes | Flags per 1,000 | Flags per 4,096 | Direction, rad/m | Log spacing, 1/m |
|---|---:|---:|---:|---:|
| 45,735 | 4 → 0 | 15 → 0 | 16.989 → 16.924 | 19.089 → 19.050 |
| 438,951 | 9 → 0 | 35 → 0 | 16.992 → 16.964 | 19.094 → 19.078 |

The fit entering the lighting step had zero flags on both sets.
The curvature extrema remain. The larger central excursion measured
between stationary points over 513 dense-fit sections fell from
0.884° to 0.882°. With integrated arc lengths in the 22-station
test, flags per 4,096 fell from nine to zero on the dense fit and
stayed at zero on the standard fit. These are sampled checks.

Across 180 half-degree offset lights and 256 midpoints per outer
side, one of eight windshield RMS rates rose on the standard fit
and three rose on the dense fit, by at most 0.029%. The dense
perimeter direction peak rose 0.025%. All eight rates and both
perimeter peaks still fell relative to the fit entering the step.

All 4,186 clipped triangles remained within 0.48 mm at matching XY.
The 24 internal joins across the six separate windows retained A+
at six densities. The 48 outer edges remain open.

The extra checks cost time on the optional light correction.
These are six-fit CPU medians over 20 alternating warm pairs per
set, including patch extraction and excluding preparation and STEP
inspection. Each set ran on one logical CPU with one BLAS thread
on a shared host. Intervals resample adjacent pairs in blocks of two.

| Probes | Six fits, ms | Extra CPU (95% interval) |
|---|---:|---:|
| 45,735 | 4,462 → 4,829 | 8.2% (6.5% to 13.5%) |
| 438,951 | 8,493 → 9,637 | 13.5% (5.9% to 13.7%) |

### Counting turns before checking flat rests

On a complete open grid, an inactive section or a flat rest can
only reduce the number of turns. The compiled fitter first walks
the actual intervals in each requested direction, including the
bracketed alternative when it can differ. If any count exceeds
two, it repeats the full check with the original NumPy reductions
at the angular threshold. This happened on three grids per set.

Against `9fdc77eb`, all 547 standard and 625 dense decisions matched,
including the rejected trials. Replaying those grids with warm spline
rows took 194 → 104 ms and 260 → 133 ms respectively (40 alternating
pairs each). The six-fit times below use 20 alternating warm pairs
on one logical CPU with the same interval method as above. After
warming the shared routines, the first new check took a median
533 ms with an empty compiler cache and 5 ms with a populated
cache (three fresh processes each).

| Probes | Six fits, ms | CPU saved (95% interval) |
|---|---:|---:|
| 45,735 | 2,069 → 1,960 | 5.3% (1.4% to 10.0%) |
| 438,951 | 3,363 → 3,234 | 3.8% (0.4% to 8.8%) |

Both sets kept identical control nets and reopened STEP geometry.
All 4,186 clipped triangles met 0.48 mm, all 24 internal joins kept
A+ at six densities and all 14,747,616 zebra pixels per set matched
at 35°, 80° and 125°. On each windshield, OCCT derivatives at 1,024
shifted transverse positions gave no excess turns across the four
directions and 25 walk densities. This is a sampled check.

### Using the sample that confirmed each turn

The bracketed walk can start a new leg one station before the
previous turn was confirmed. That confirmation station has already
been visited. Searching again from the new extreme can use it twice.
Even without overlap, restarting the arc sum or assuming identical
floating-point intervals can change a decision at 1°.

During correction, use the screen's actual parameter intervals
and record each confirmation alongside its extreme. Keep this
pairing when splitting at flat rests. The ordinary grade, turn
limit and uniform-grid derivative stay unchanged.

In `test_bracket_penalty_cannot_confirm_two_turns_at_one_station`,
station 3 confirms turn 1 on a six-station quintic section. The
second penalty now spans stations 2 to 4 instead of 2 to 3. Its
signed value divided by 1° × √2 changes from −1.01624 to −3.04967,
matching the walk. Station numbers start at zero.

Against `f566f04e`, all 116 penalty rows matched on the Carrera
joined polish run and the two six-window probe sets above. Replaying
the 25 calls with precomputed curvature and speeds took 21.00 → 20.88
ms median CPU on one core (80 alternating warm pairs, ten replays
per timing). The 95% bootstrap interval for the change included zero
(−6.3% to +6.3%). STEP geometry and zebra images stayed identical.

## Fairing a shallow panel from mesh vertices

Use `surfacing.fit_scattered_panel(points, rms_tolerance=0.5)` for
unstructured vertices from one open patch that is a
height field over its principal plane. Give it XYZ samples in mm, after
separating the panel from rolled edges, adjacent sheets and any duplicate
clearcoat. Each point has equal weight. The result is a rectangular
quintic B-spline in the input frame. The RMS budget measures height error at the samples.
Read `surface.fit["maxDeviation"]` separately for local departures.

The solver minimises the integrated squared third derivatives of height.
The six quadratic modes cost nothing. Diagonalising the data and fairness
forms together lets a one-dimensional search spend the error budget
without repeatedly factoring the system. This dense solve suits small
control nets (default 10 × 10). An unreachable budget raises `ValueError`.

If the curvature comb turns back near the end of a section, try
`edge_jerk_width` in the same units as the vertices. The fitter adds
this width times the integral along the four support edges of the
squared third derivative of height perpendicular to the edge. This
penalises rapid curvature changes as sections approach the boundary.
The width sets the weight. The support dimensions and sample locations
stay fixed. For short waves throughout the panel, `ripple_wavelength`
weights the squared fourth derivatives over the full rectangle. Both
options leave quadratics unpenalised and can be used together.
Check the support and the trimmed face separately, since an edge of
the rectangle can lie outside the sampled footprint.

For a welded mesh with consistent winding, retain the original triangle
indices and trim the surface to its projected footprint. The trim lifts
each straight outline segment onto the spline and preserves concavities
and openings. It assumes a single sheet without folds. The rim follows
the polygon in projection, so each mesh boundary segment gives one STEP
edge. The trim does not force a match to adjacent panels.

```python
from loadpath import surfacing as S

surface = S.fit_scattered_panel(mesh.vertices, rms_tolerance=0.5)
panel = S.trim_panel(surface, mesh.faces)
S.write_step(panel, "panel.step")
```

To repeat the vertex evaluation using the same Carrera model as above,
install the surface and render extras and run

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_vertices porsche-911-carrera-4s.glb out --zebra
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_zebra porsche-911-carrera-4s.glb out
```

The pinned reference uses `fair_patch` on the same points, plane, quintic
net and jerk energy with its default weights. The benchmark writes both fits,
reopens each STEP, grades the full rectangle on a 36 × 36 grid and reports
median wall times over seven warm runs. Fit times exclude GLB intake and
STEP writing. Inspection times include STEP reading.

| Panel | Vertices | Pinned RMS (mm) | Support extrema, pinned → fair | Fair max (mm) | Trimmed grade | Triangle centre RMS (mm) |
|---|---:|---:|---:|---:|---|---:|
| Hood | 2353 | 0.155 | 5 → 2 | 1.77 | A+ | 0.534 |
| Roof | 1214 | 0.110 | 5 → 1 | 2.02 | A+ | 0.335 |
| Windshield | 147 | 0.146 | 8 → 1 | 1.37 | A+ | 0.651 |
| Rear glass | 351 | 0.083 | 5 → 1 | 2.23 | A+ | 0.396 |

At 0.50 mm vertex RMS all four fair supports and all four trimmed faces
pass separately. The additional check compares the reopened face with
the centre of every source triangle, weighted by triangle area. This
measures agreement with the faceted model between the fitted vertices.

`porsche-panels.step` contains the four trimmed faces in the glTF scene
frame in mm. The front and rear comparisons interpolate the reopened STEP
positions and normals on the source triangles. The rest of the car keeps
its original geometry. The grades cover individual faces only.

### Extracting panels from an assembly

For a mesh with multiple panels, `paneltrim.panel_regions` first separates
sharp edges. A rounded lip can turn back on itself even when each triangle
turns less than 10°. To find those lips, the extractor compares triangle
normals with an area-weighted quadratic fit. It recovers small islands of
triangles surrounded by one panel, preserving actual openings.

```python
from loadpath import paneltrim, surfacing as S

for patch in paneltrim.panel_regions(mesh, min_area=100_000):
    surface = S.fit_scattered_panel(patch.vertices, rms_tolerance=0.5)
    face = S.trim_panel(surface, patch.faces)
```

Choose the minimum area in squared mesh units. A region can still fold in
projection or exceed the RMS budget. The Carrera benchmark records rejected
fits and measures coverage against the full area of seven paint and glass
nodes, including the bumpers and folded returns. It excludes the duplicate
coat, ground, cabin and wheels.

For broad returns, set `split_returns=True` in `panel_regions`. This
preserves every original patch. Each unused connected region large
enough for two more patches is split once along the principal direction
of its surface normals, weighted by triangle area. The same crown and
area checks then apply to each side. To check the trim before export,
call `surface, face = paneltrim.fit_trimmed_panel(patch, 0.5)`. If the
comb ripples, it tries smaller quintic nets while keeping the trim and
vertex RMS budget fixed. It raises `ValueError` if none passes Class A.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_vertices porsche-911-carrera-4s.glb out --regions --zebra --repeats 3
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_zebra porsche-911-carrera-4s.glb out --regions
```

The second command reads `panels.step` and `trimmed.json` from the first.
It compares the source with the fitted patches in front, rear and side
views under the same lights. It checks the source triangle assignments
and covered area before rendering, leaving all other triangles unchanged.

Add `--spline-normals` to the renderer to get `front-spline.png`,
`rear-spline.png` and `side-spline.png`. The triangles still determine
visibility. Each fitted hit interpolates the parameter coordinates
within that triangle and uses the two STEP partial derivatives there
to compute the reflection. This keeps a coarse triangle from hiding a
change of slope. The source view and unfitted parts keep their shading.

`normals.json` compares the default interpolated vertex normals with
these STEP normals at the fitted triangle centres. On the 30-face
`--wraps` run, interpolation differed by 0.053° RMS, 0.192° at p99 and
0.655° at worst, weighted by triangle area on the display mesh. These
angles measure the rendering approximation. The STEP grade is unchanged.

To locate the errors, rerun the renderer with `--regions --deviation`.
It writes `front-deviation.png`, `rear-deviation.png` and
`side-deviation.png` without overwriting the zebra pairs. Grey shows
unfitted source geometry. Each coloured triangle shows the absolute
distance in mm from its centre to the reopened STEP at the corresponding
projected coordinates. This is a sample between fit vertices. A triangle
can have zero vertex error and a curved surface over its interior.
The scale runs from zero to the run's measured maximum. The renderer
checks the sample count, area-weighted RMS, p99 and maximum against
`trimmed.json` before it draws.

The default cut removes triangles with two sides against the return.
Add `--split-returns` to the first command to try the extra cuts and
check the trimmed fits before export. The second command reads the
settings from the results. Use `--keep-spurs` to compare the original
cut. With the 0.1 m² cutoff and a 0.5 mm RMS height budget at fitted
vertices, the runs retained the
door handle openings. Errors below compare the reopened STEP with source
triangle centres, weighted by triangle area.

| Cut | Open faces | Source area fitted (of 12.84 m²) | RMS mm | p99 mm | Max mm |
|---|---:|---:|---:|---:|---:|
| Default | 16 | 6.26 m² | 0.476 | 1.196 | 1.956 |
| Keep spurs | 18 | 6.51 m² | 0.471 | 1.201 | 2.201 |
| Split returns | 21 | 7.27 m² | 0.474 | 1.201 | 2.569 |
| Split returns and open pinched rims | 22 | 7.43 m² | 0.473 | 1.201 | 2.716 |
| Same cuts with a 2.5 mm vertex limit | 22 | 7.43 m² | 0.462 | 1.194 | 2.244 |
| Recover local panels | 24 | 7.33 m² | 0.470 | 1.201 | 2.159 |
| Search folded regions | 30 | 9.02 m² | 0.485 | 1.265 | 2.517 |
| Fill remaining sheets | 32 | 9.28 m² | 0.489 | 1.285 | 2.517 |
| Fill and refine the same sheets | 32 | 9.28 m² | 0.440 | 1.136 | 2.410 |
| Search folded regions with a 2.5 mm vertex limit | 30 | 9.02 m² | 0.478 | 1.245 | 2.329 |
| Search folded regions with a 2.0 mm vertex limit | 34 | 9.00 m² | 0.475 | 1.240 | 2.024 |

The 21 reopened faces each graded A+ at grids 12, 36 and 72. One
needed a 9 × 9 net to clear the wiggle check. The remaining 20 used
10 × 10. Three other candidates failed the outline or RMS checks.
All 32,430 fitted triangles have distinct source assignments.

Add `--trim-pinches` to `--split-returns` (Python `trim_pinches=True`)
to allow a cut where rim loops meet at a vertex. Only new split patches
are eligible. The extractor keeps the largest incident fan by area and
requires the remaining panel to stay connected and above the area cutoff.
On the Carrera this removed one 4.24 mm² triangle and recovered a
0.152 m² trim. The original area stays in the denominator and
`pinchTrim` records the omitted faces and area in `trimmed.json`.

To bound individual vertex errors as well as RMS, pass `max_deviation`
to `fit_scattered_panel` or `fit_trimmed_panel`. The fitter backs off
the smoothing weight if necessary. It rejects a net when the least-squares
endpoint needed for this search exceeds the limit. On the same 22 faces,
adding `--max-deviation 2.5` lowered the worst vertex error from 3.726 to
2.500 mm. All 22 reopened trims graded A+ at grid 72. The table reports
a separate check on 36,893 triangle centres. Neither check bounds the
error everywhere between samples.

Add `--recover` to the first command in place of `--split-returns` to try `paneltrim.panel_region_groups`.
It returns the original panels and a second list from unused triangles.
On a bumper or fender a single quadratic can miss the entire crown. The
second pass groups adjacent triangles by the principal direction they
face, then fits a crown locally. It limits tilt from the group mean to
twice the crease angle to keep narrow returns out of the local fit.
The benchmark appends these faces after the original 16. All 24 reopened
faces graded A+ individually. Two additional rear bumper corners exceeded
the same 0.5 mm vertex budget with 10 × 10 poles and remain in `rejected`.
The renderer picks up the extraction mode from the report.

`panels.step` contains separate open faces in world mm, Y up.
`trims.png` shows their analytical reflections at independent scales.
`trimmed.json` reports individual grades, errors and median warm timings
from GLB import through STEP readback and inspection, excluding rendering.
There are no shared edges to grade for continuity across panels.

### Fenders, quarters and bumpers

Use `--wraps` for the larger search. The original 0.1 m² minimum area
and 0.5 mm RMS vertex budget still apply. The extra area costs more fits
and raises the worst error. On the Carrera, 52,223 unique triangle centres
contribute to the result. Both doors still have their handle openings.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_vertices porsche-911-carrera-4s.glb out --wraps --zebra --repeats 3
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_zebra porsche-911-carrera-4s.glb out --regions
```

`paneltrim.fit_panel_regions(mesh, min_area, rms_tolerance)` retains a
single continuous crown if it passes. Where the crown fails or breaks
apart, local views in the principal frame collect connected groups with
similar normals. Only the normals used for segmentation are averaged.
The quintic fits use the original vertices, with 6 to 10 poles per axis.
The search checks curvature combs on 12, 36 and 72 samples per direction.

The cone search reuses the two unit spheres and rotates them into each
sheet's frame. It projects a block of views at once, keeping a single
column per matrix product and summing areas in face order to preserve
threshold ties. The dot products now occupy up to 2 MiB per block
(at least one view) in place of one value per face.

Across 92 searches on 87 distinct Carrera sheets at both resolutions,
all 369,840 scores and 1,979 ordered proposals matched `5ce66011`.
Median CPU time for cone search fell from 2.475 to 1.808 s across eight
paired runs on one CPU, alternating the order after warmup.
This excludes fitting and export. The 163 disjoint open faces, STEP
geometry and three zebra views were unchanged.

The two resolutions now share the sheet normals, frame and adjacency.
Subdivision can change a direction by one unit in the last place.
Only directions equal after rotation share a score. Restore each
sphere's original order before choosing local maxima. Identical
triangle masks need only one connected-component search per sheet.

Against `3d71bc34`, the 92 Carrera searches scored 61,636 directions
instead of 73,968. All 369,840 scores and the 1,730 distinct proposals
in first occurrence order matched. Median CPU time for both sweeps
including proposal deduplication fell from 2.730 to 2.287 s in eight
alternating warm pairs on one core. Peak traced allocations on the
largest sheet rose from 9.96 to 10.05 MB. These timings exclude fitting
and export. The STEP data and all four reopened zebra views matched.
The 163 A+ faces remain open. Only separate windows tested joins.

Within each smooth component a binary optimisation chooses the largest
total source area from the proposals, allowing each source vertex in at
most one patch. A failed fit leaves its triangles available to other
proposals. Rejected proposals can overlap, so their areas cannot be added.
The search returns triples of source patch, support and trimmed face,
plus the rejection records. Each patch stores the input triangle indices
in `face_attributes["source"]`. The benchmark saves these in
`triangles.npz` for the renderer to replay without fitting again.

Use `--wraps --disjoint-vertices` (Python `disjoint_vertices=True`) when
separate smooth components of one input mesh must also have distinct
source vertices. By default they may meet at a point or a sharp edge.
For each touching fit the search removes the triangles incident to
vertices shared with one neighbour at a time and with all neighbours
together. It refits the largest connected piece of each distinct cut
under the same error and curvature checks. This lets a sheet between
two others give up one corner while retaining the other. At each area
level the selector maximises retained area among the original fits
and successful alternatives. Earlier levels keep their vertices.
This checks source ownership only. It gives no clearance or continuity
guarantee between the fitted surfaces.

Add `--reselect` (Python `reselect=True`) to `--disjoint-vertices` to
compare successful fits across all area levels after the final pass.
A view can lose to a larger proposal that later shrinks to satisfy the
normal limit. Reselection scores the actual retained triangles and
checks vertex conflicts on the original welded mesh. Each alternative
must have grid-72 `cvEnergy` no higher than any staged trim whose
vertices it would take. This is each face's own dimensionless energy
over its own trim. The outlines and principal frames can differ.
The search keeps the staged choice on equal area. It stores alternative
fits in memory and solves one more area selection when alternatives
qualify. This can replace earlier patches and change their indices.
The staged search still determines which views get tried.

Add `--fill` to `--wraps` (Python `fill=True`) to fit whole sheets left
between the selected patches. Exclude every triangle touching an occupied
vertex after welding. Process the remaining connected regions in descending
area, cutting at the same crease angle. Each must still meet the area,
vertex error and curvature requirements. The benchmark appends successful
fits to preserve the original face numbers. The Carrera gains two patches
above the rear wheels, covering 1,550 more triangles. All 32 reopened
faces grade A+ individually, including at grid 72.

Use `--wraps --fill --refine` for a closer fit on the same cuts.
`fit_panel_regions(..., refine=True)` tries `surfacing.scattered_refinements`
only on selected faces. It pulls harder on high residuals and halves the
jerk penalty. It then halves the proposed change until the vertex peak
falls, the actual vertex RMS stays within its original value and the
trim passes the curvature checks. If no step qualifies, the face stays
unchanged. Triangle centres remain independent of the fit.

The refined face must have at most as many significant curvature turns
at grids 72 and 143 as the original at 72. The second grid retains the
original lines and adds their midpoints. A door trim showed a third
turn on this grid that grids 72 and 216 both missed. After backing off,
all 32 reopened trims passed the comb checks at all three densities.
Refinement improved the peak centre error on every face but raised
median `cvEnergy` at grid 72 from 202 to 272. Leave it off when smoother
curvature matters more than proximity to the mesh.

Use `--wraps --fair` (Python `fair=True`) for lower curvature variation
on the selected cuts. This alternative to `--refine` leaves the input
triangles and UV trims fixed. It runs after any optional reselection.
For a single-span quintic, first try five spans along the first
principal direction (10 × 6 poles). If this fails, try five along the
second (6 × 10), then five along both (10 × 10). If none passes,
try two spans in the same order. Each trial starts from the original
6 × 6 net.

If both groups fail, trisect the single span in both directions
(8 × 8 poles). Fit the heights to vertex positions and the slopes to
facet normals. At each triangle centre, penalize the squared dot
products of the two graph tangents with the triangle's unit normal,
weighted by triangle area. Balance that mean against the mean squared
vertex error using the original fit's RMS errors in radians and mm.
Keep the jerk weight from the position fit on this net. The normal
term uses first derivatives only. The check on oblique curvature
variation still measures third derivatives independently.

If trisection fails too, retry the midpoint layouts with facet normals
(7 × 6, 6 × 7, then 7 × 7). On these coarser nets, average the two
normalized squared errors instead of summing them. This keeps their
combined weight relative to jerk at that of the position-only fit.
Keep the first passing layout and leave earlier successes unchanged.

For a multi-span fit, bisect the existing spans in the same order of
directions. Keep the total pole count within the initial search budget
of 100 per face. For a 7 × 7 net, try 9 × 7, 7 × 9 and 9 × 9. If
all three fail, trisect the original spans along one axis, first
11 × 7 then 7 × 11. An 8 × 8 net can grow to 11 × 8 or 8 × 11.
Trisection there would require 112 poles. Only insert the missing
knots so the original interior knots stay simple.

If the position fits all fail, retry those bisections with facet
normals. Count one height observation per vertex and one normal per
facet. Distribute the normal weight by triangle area so tiny facets
do not dominate the fit. As for single-span midpoints, normalize by
the original RMS errors and halve both data terms relative to jerk.
Shorten the step until mean vertex error and both peak and RMS normal
error also stay level or fall. A smaller vertex peak in curvature
rate can hide a sharper ripple between rows. Check mean and maximum
squared section rates separately at edge midpoints on this retry.
Leave the triangle centres out of the section checks for independent
inspection. Stop at the first passing layout.

Project the new fit under the original face's measured vertex peak and
RMS. Insert the same knots in the old net and halve the move towards
the new net until the vertex errors and any normal limit pass. The
accepted fraction appears in `fit.fairFraction`. Quadratic fits stay
unchanged.

For trisection and the normal-guided midpoint retry, cap each fitted
vertex's displacement at the original face's measured RMS error.
Both nets use the same basis after insertion, so scale the first move
by the ratio of that budget to the largest displacement if necessary.
Check the resulting motion again. This limits local changes even
where the overall fit improves.
Apply the same mean distance, normal and reflection checks as for
direct refits.

For 9 × 9 and 10 × 10 nets, bisecting all spans along even one axis
exceeds the budget.
Try a single quintic span across the strip and use the remaining
budget along it, first 16 × 6 then 6 × 16. The new knots can displace
old ones, so accept only a complete refit in the original UV frame
(`fairFraction = 1`). Reject any increase in mean vertex distance or
in peak or area-weighted RMS normal error at triangle centres, even
when no normal cap is set. Require forward reflections at the vertices
in the principal view.

At grids 72 and 143, both `cvEnergy` and peak curvature rate must fall
at the original face size, without increasing significant turns or
inflections. At grid 72, energy normalized by each face's own size must
stay at or below the original value. When bounding triangle interiors,
the new upper bound must stay within the old one. Recheck the changed
faces on the nested grid after STEP import. These checks apply to each
open face separately.

On bisected, trisected and directly refitted trims, also check oblique
normal sections at the source vertices. The arclength derivative of normal
curvature is cubic in the unit tangent. Its square has only harmonics
0, 2, 4 and 6, so four equally spaced directions over a half turn give
the exact angular mean square. Reject a move if either the average or
the maximum of that quantity over the vertices rises. For direct
refits, trisection and the normal-guided midpoint retry, also require
its area-weighted mean to stay level or fall.
Average the three vertex values on each source triangle and weight by
that triangle's area, so a densely sampled rim cannot dominate this
check. Triangle centres remain available for independent curvature
measurements.

For the last two rows add `--max-deviation 2.5` or `--max-deviation 2` to the `--wraps` fit.
Compare the runs with `--regions --deviation --bands` on the renderer.
This writes `front-bands.png`, `rear-bands.png` and `side-bands.png`.
The thresholds are 0.5, 1, 2 and 4 times the vertex RMS budget in each
run, so both maps use the same colours when the peak changes. These
display intervals are independent of the acceptance tests.

`bands.json` records the fitted source area in each interval, including
occluded triangles, so changing cameras cannot change the result. Each
bin includes its upper bound. The final bin has no upper limit. The
shares sum to one over the fitted area. `peakFace` identifies the largest
sampled deviation, and each face gives its own peak's source node,
original triangle index and world-space centre in mm. Both the triangle
and face indices start at zero.

The 2 mm vertex cap changed the selected regions. The fitted source area
whose centre error exceeded 2 mm fell from 2,492 to 18 mm². The largest
centre error was still 2.024 mm. The vertex limit gives no bound between
vertices. All 34 capped faces and all 30 original faces passed A+ individually
on STEP readback. There are gaps
at the wheel arches and lower bumpers, and the polygonal cuts remain
visible in places. The area fraction refers to the selected paint and
glass. The STEP contains open faces.

### Smaller trims and source normal agreement

A short return can meet the height budget while its normal turns sharply
away from the fitted surface. To measure this on the same GLB, use the
following settings. Omit `--max-normal-deg 10` to prioritise area.

```sh
export OPENBLAS_NUM_THREADS=1
python -m loadpath.benchmarks.porsche_vertices porsche-911-carrera-4s.glb out --wraps --max-deviation 2 --detail-areas 25000 10000 4000 --max-normal-deg 10 --repeats 3
python -m loadpath.benchmarks.porsche_zebra porsche-911-carrera-4s.glb out --regions --spline-normals
python -m loadpath.benchmarks.porsche_zebra porsche-911-carrera-4s.glb out --regions --normal-error
```

Each entry in `detail_areas` sets a smaller minimum area in squared input
units. After the 100,000 mm² pass, exclude every triangle touching a
previously used vertex, including welded texture copies. Refit the
remaining sheets at each level. Without the angle limit, this preserved
all 34 original trims, their triangle IDs and error measurements.

`max_normal_deg` compares the actual facet normal with the analytical
spline normal at the projected triangle centre. Cut away samples beyond
the limit and point contacts in the new rim. Refit the largest remaining
connected sheet until every centre passes or the candidate fails. Check
the limit again after refinement and STEP readback. The normal samples
guide selection and therefore depend on the chosen trims. A coarse
source tessellation can disagree with an accurate curved surface.

| 2 mm vertex cap | Paint and glass | Centres | Position RMS / peak (mm) | Normal RMS / peak (°) | Passed comb at grid 143 |
|---|---:|---:|---:|---:|---:|
| Wraps | 70.12% | 52,372 | 0.475 / 2.024 | 1.709 / 62.944 | 33 / 34 |
| With details | 90.08% | 118,083 | 0.459 / 2.024 | 2.336 / 62.944 | 170 / 173 |
| Details and 10° limit | 88.78% | 100,723 | 0.447 / 1.964 | 1.590 / 9.999 | 163 / 163 |

Each open face passed the standard A+ check individually. The last
column repeats the curvature check on each reopened face at twice the
interval density of grid 72. Both directions must have measurable
sections, without a singularity or excess turns. The three detail faces
that failed this additional check were 6, 66 and 87 (zero-based).
The original mesh still separates some panels. Neither angle nor
distance at the centres establishes a continuous bound or grades a join.

On just the 93,967 triangles common to the two detail runs, area-weighted
normal RMS fell from 1.708° to 1.556° and position RMS from 0.458 to
0.447 mm. The position peak on that subset rose from 1.956 to 1.964 mm.
`normal-error.json` includes the area in each fixed angular band,
including hidden triangles. The images use thresholds of 0.5°, 1°, 2°
and 5°. The separate `normals.json` from `--spline-normals` measures
normal interpolation error on the fitted surface.

The examples above use the default peak backoff. With
`--peak-method project`, the scattered fit enforces individual height
constraints in the fairing metric. Holding the original 34 cuts and
pole counts fixed, the 12 fits limited by the 2 mm cap had a median
32% reduction in squared third-derivative energy and 23% lower
`cvEnergy` at grid 72. The other 22 nets stayed identical. Summed median
fit time across the 34 cuts increased from 166 to 179 ms over seven
warm trials, excluding selection, trimming and STEP. A fresh search can select
different cuts.

### Computing facet angles during the trim search

The centre check takes the cross products directly from the indexed
mesh vertices and the two spline tangents in one compiled loop. It
keeps the UV winding correction, NumPy dot product and angle calculation.
The same check runs on shortened fairing steps and after STEP import.
Check that both arguments of the angle calculation are finite and at
least one is nonzero. Overflow in the cross product or its length
could previously give a NaN or a spurious right angle.

On the disjoint, reselected Carrera run below with `--fair`, all
1,513,015 angles across 2,002 calls matched `2990b758` byte for byte,
including rejected trials. Replaying those calls with derivatives
ready and mesh triangles cached took 521 → 120 ms of CPU time
(median of 12 alternating warm pairs on one logical CPU). Peak
traced allocation on the largest call, 6,393 facets, fell from
953 to 501 KiB. This measures the angle check alone. The first
call in a fresh process with an empty compiler cache took 1.58 s
including Numba startup (median of three), so a short run can cost
more. With JIT disabled the check still uses NumPy.

### Auditing normal error across complete triangles

Add `--normal-precision-deg .001` to a `--wraps` run to measure the
worst normal error on each reopened face, including triangle edges and
corners. This optional audit leaves fitting and the centre limit alone.
Each fit's `normalPeak` in `trimmed.json` gives `lowerDeg`, `upperDeg`,
the UV attaining the lower value, the local `triangle` and its
`sourceTriangle` in the node. Triangle indices start at zero. Shared
vertices are checked against each incident facet's own normal.

`panelerror.triangle_normal_peak(face, points, triangles, uv, precision_deg)`
assumes the same affine correspondence as the distance check below and
a clamped C2 polynomial spline on the unit square. Bézier differences
through order three bound the second derivatives of the unnormalized
normal Su × Sv. On each triangle this bounds the distance from the
normal to its linear interpolant. A common positive projection gives a
lower bound on the interpolant's length, so the error ball gives an
angular bound. Subdivide until the peak interval meets the requested
precision and every cell excludes zero length. Unresolved or singular
cases raise an error. These are double-precision numerical bounds.

An acute peak angle already seen on the face can rule out further
subdivision. Centre a cone of that half-angle on each facet normal.
For barycentric weights wi, the linear interpolant in quadratic
Bernstein form gives each edge midpoint (Ni + Nj)/2 weight 2 wi wj.
The edge contributes at most wi wj Qij/2 to the Taylor error, where
Qij bounds the second directional derivative along the full UV edge.
So a ball of radius Qij/4 at the midpoint suffices. By convexity the
midpoint's clearance from the cone boundary is at least the mean of
the two corner clearances, each ‖Ni‖ sin(peak − angle_i).
If all three balls fit and the length check
excludes zero, the whole triangle stays within the observed peak.
Otherwise the original bound and subdivision rule still apply.

On the disjoint, reselected Carrera run below with `--fair`, the 100,107
triangle centres peaked at 9.99944°. Away from the centres, 97 of 163
faces exceeded 10°. On `boot.008_0` triangle 39514 the angle rose from
8.655° at the centre to 19.21791° at a corner. At 0.001° precision the
overall upper bound fell from 19.21881° to 19.21791° with the cone test.
All 1,902,033 fresh OpenCascade samples (16 random interiors and
one point per edge per triangle) stayed within their
respective face bounds. A coarse mesh can account for some of this
disagreement. The audit measures neither a join nor an A+ grade.

Against `05ab5d31`, the mean interval width at 0.001° fell from
0.000595° to 0.0000104°. 161 intervals narrowed, none widened and
all 163 witnesses matched. The audit alone took 0.523, 0.555 and
0.551 CPU seconds at 0.01°, 0.001° and 0.00001°, down from 0.657,
0.826 and 1.043 seconds. These are medians of six warm pairs alternating
the order on one logical CPU, excluding STEP import. The STEP data and
three zebra views were unchanged.

The audit now computes the corner dot products, cross product lengths,
axis projections and edge bounds in one compiled loop. NumPy still
evaluates the angles and the cone test. On the same 163 reopened faces,
median warm CPU time at 0.001° fell from 568 to 430 ms over 16 alternating
pairs against `7a213bd0`, excluding STEP import. The first call with an
empty cache spent 0.69 s compiling and running the new loop. At 0.01°,
0.001° and 0.00001° all four inputs to the angle check matched NumPy
bit for bit at every subdivision, with identical bounds and witnesses.

Allow for roundoff when comparing the numerical bounds to a different
evaluator. In a separate OpenCascade D1 sweep of 45 sites per triangle,
all centre, edge and interior samples stayed within the 0.001° bounds.
On 90 faces the angle at a vertex exceeded the reported upper bound
by at most 7.75 × 10⁻¹²° on both versions. The cone test can return
equal endpoints and does not round the interval outwards.

With both `--normal-precision-deg` and `--max-normal-deg`, the STEP audit
also locates individual source triangles over the centre limit. A larger
peak elsewhere on the face can no longer stop refinement of an ambiguous
triangle. Each fit's `normalPeak.overLimit` lists one UV witness per
triangle, its angle, node-local source index, centre angle and area.
`normalPeak.unresolved` lists intervals that still straddle the limit at
the requested precision. The `normalLimit` totals count each triangle
once and include its full area. The portion over the limit may be much
smaller. The fitting screen still applies only at centres.

At 10° and 0.001° precision, the face peaks identified 97 offending
triangles on 97 of the 163 open Carrera faces. The local audit identified
628 on those same faces, with none unresolved, covering 0.164% of the
fitted source area. Two independent OpenCascade D1 surveys of 45 sites
per triangle found the same set. Corners alone found 627. On
`boot.008_0` triangle 38933 the centre measured 6.579° and the worst
corner 9.942°, but an edge sample reached 10.170°.

Against `4e3cba6d`, the median warm audit cost rose from 509 to 600 ms
of CPU time over 12 alternating runs on one core, excluding STEP import.
Peak-only mode took 489 ms and returned identical intervals. The STEP
geometry, four zebra views and separate join grades were unchanged.

To measure how much of each triangle exceeds the limit, add
`--normal-area-precision .001` to `--wraps --max-normal-deg 10
--normal-precision-deg .001`. The area precision is an absolute fraction
of each source triangle. Both lists gain `lowerFraction` and
`upperFraction`. Weight these by source area to get the interval
`normalLimit.areaAboveMm2`. This uses the same affine correspondence
as the angle check. It measures source area, which can differ from
surface area on the spline. Fitting and the centre screen are unchanged.

For unit facet normal a, unnormalized spline normal N and limit L, the
angle exceeds L where ‖N × a‖ cos L − (N · a) sin L is positive.
This expression is 1-Lipschitz in N. For the linear interpolant of N,
bound the cross product length above by interpolating corner lengths and
below by projecting along the mean cross product. Account for the sign
of cos L and expand both bounds by the Taylor error above. Clip the
triangle against each affine bound and bisect until the two areas agree
to the requested precision. All active descendants of a source triangle
contribute to the same interval, so they must be checked together.

For area clipping, scale U and V by the square roots of the two
second derivative bounds on N. The three Qij are then squared edge
lengths. The Taylor sum above is half the weighted variance of the
scaled vertices. About any centre, that variance is the mean squared
distance to the centre minus the squared distance of the barycentre
to it. Hence half the squared radius of the smallest enclosing circle
bounds the error everywhere. The bound is sharp for the Taylor sum
since the centre is a convex combination of vertices on the circle.

Sort the squared lengths as x ≤ y ≤ z. If x + y ≤ z the longest
edge is a diameter, giving z/8 even for a collapsed triangle. Otherwise
the circumcircle gives z/(8 − 2(t/x)(t/y)) by the cosine rule, with
t = x − (z − y). Both ratios are at most one. The equilateral case
recovers z/6, the uniform bound still used for peak angles.

When a round of bisections would exceed the working set, continue with
as many whole source triangles as fit in input order. Save the remaining
splits if their parent cells, signed corner values, facet indices and
edge choices fit within a shared 2 MiB budget. Resume at the same depth
so each child keeps its area weight. If the batch does not fit, queue
only the facet indices and restart those facets with fresh area sums.
Repeated midpoint evaluations count toward `areaSamples`. A single
triangle can still exhaust the working set near a flat region at the
threshold.

On the six reopened `balancedRim` Carrera windows, a 0.5° diagnostic
limit and 0.001° peak precision exposed this issue on the windshield,
roof and +X door at 0.0001 area precision. At 0.00001 all six previously
stopped. All six now finish at both precisions. The fraction bounds
matched the previous calculation in groups of up to 32 source triangles
on all 3,396 facets. At 0.00001 the combined area above 0.5° was
854,229.55–854,244.02 mm² out of 2,413,525.31 mm². This comparison
includes the faceting of the source mesh. It does not grade joins.

On the same six windows at 0.00001, the circle bound reduced midpoint
evaluations from 2,035,162 to 1,821,809. Together with compiled clipping
and edge selection it gave a median 1.49× speedup over `938ecd20` in
24 alternating pairs of warm single-core audits, excluding STEP import.
Different subdivisions can shift either endpoint. The new total was
854,229.73–854,244.11 mm². Every facet interval overlapped both its
previous interval and a check using the previous bound with 1,722,833
OpenCascade D1 evaluations. Peak angles and the 2,686 flagged facets
were unchanged.

During bisection the signed angle test at an inherited corner depends
only on its normal, the original facet normal and the limit. Copy those
values along with the corners and evaluate the new midpoint once for
both children. Each child still needs its own projection and Taylor
bound. A restarted facet begins again with three fresh corner values.

At the same 0.00001 precision this reduced signed angle evaluations
from 10,942,188 to 1,833,143 on the six windows. All reported values,
including the 1,821,809 midpoint normal evaluations, matched `737fde46`.
With direct lookups of facet normals and curvature bounds, the median
paired speedup was 1.11× over 24 warm single-core audits per version,
excluding STEP import.

When both second derivative bounds on N vanish, N is affine on the
triangle. If the three corner vectors also match exactly, N is constant.
Use the measured angle in degrees directly for both peak and area.
Equality passes and a strictly larger angle covers the full triangle.
This avoids a second rounding in the projection that can otherwise
leave every subdivision ambiguous. Equal corner normals alone would
miss an interior turn, for example on a ruled cubic.

On the same 628 Carrera triangles the full facets totalled 18,643.52 mm².
At 0.001 precision, 2,178.32–2,190.62 mm² exceeded 10°. At 0.0001 the
interval narrowed to 2,183.57–2,184.89 mm², about 0.0192% of the fitted
source area. Independent OpenCascade D1 samples estimated 2,184.84 mm²
using two uniform draws in each of 72² equal-area subtriangles per
flagged facet. On triangle 38933 only 1.139–1.147% exceeded 10°.
Median warm CPU time for the 163-face normal audit was 0.55 s with area
measurement off and 1.36 and 1.80 s at the two precisions respectively
(six alternating runs on one core, excluding STEP import).

During area refinement the compiled cone loop now projects cross
products onto their mean direction. A second loop clips the affine
fields without sorting whole arrays. NumPy still evaluates the angles.
For sparse sets of flagged triangles, take Bézier differences only on
the complete span rectangles they touch. Use the full grid if gathering
would visit as many cells or exceed the existing index budget.

On the 97 affected Carrera faces this reduced the fine pass from 16,480
cells to 1,584 including repeats. At 0.0001 precision the projections
on all 386,068 area cells and both clipped fractions per cell matched
NumPy exactly. All intervals, witnesses and subdivision counts matched
`a50b2b75`. A fresh 6,511,104 OpenCascade samples estimated 2,184.27 mm²
above 10°.

Across ten alternating warm pairs on one core, median CPU time for
the 163-face audit fell from 1.57 to 0.95 s at 0.001 and from 1.87 to
1.25 s at 0.0001, excluding STEP import. With area measurement off,
the same runs took 0.63 and 0.72 s. Timing the two versions back to
back on each face gave 0.647 and 0.650 s over eight pairs with area
measurement off. The speed gain is specific to the area audit.

### Limiting error between vertices

To enforce the same peak limit on the interiors and edges of the source
triangles, add `--triangle-precision` in mm. It must be positive and below
`--max-deviation`. The search also supports `--fill` with these limits.

```sh
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_vertices porsche-911-carrera-4s.glb out --wraps --max-deviation 2 --triangle-precision .0001 --repeats 3
OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_zebra porsche-911-carrera-4s.glb out --regions --spline-normals
```

On the Carrera, the 2 mm vertex fit reached 2.142 mm on an edge of
triangle 48535 in `boot.008_0`. With the extra check, the largest upper
bound on STEP readback was 1.999946 mm. The same 34 faces passed A+
individually and covered the same 52,372 triangles. Their area-weighted
centre RMS fell from 0.475 to 0.473 mm.

In Python, pass `triangle_precision` and `max_deviation` to
`paneltrim.fit_panel_regions`. For `surfacing.fit_scattered_panel` also
pass `triangles=mesh.faces`. The fit adds peak constraints at the worst
points while keeping the original vertex RMS objective. The precision
is reserved inside the peak limit. A fit whose bound cannot be resolved
is rejected.

`panelerror.triangle_peak(face, points, triangles, uv, precision)` compares
each point on a source triangle with the spline at its linearly interpolated
UV. It bounds the distance using second derivatives on the intersected
knot spans and subdivides until the peak is bracketed to the requested
precision. The calculation uses double precision. It assumes the trim
matches the projection and measures corresponding points. Check trim
topology and panel joins separately.

The default `backoff` reduces smoothing across the panel. With
`--peak-method project`, each worst point supplies a linear constraint
on the pole heights. Project from the original fit every time the
constraint set grows. Only the original vertex residuals enter the RMS.

On the same 34 Carrera trims and pole counts with both methods enforcing
the 2 mm triangle limit, 12 fits changed. Projection reduced curvature
variation energy at grid 72 on all 12. The median reduction was 29.7%
and median centre RMS increased by 9.4% on those faces. The other 22
fits were unchanged. A fresh search with projection selected 30 trims
and covered 70.26% of the paint and glazing. All 30 passed the comb
check at grids 72 and 143 on STEP readback.

For broader coverage, add `--detail-areas 25000 10000 4000 --max-normal-deg 10`
to the triangle-limited command above, keeping the default backoff.
The Carrera yielded 162 trims covering 88.80% of the selected paint and
glass. All passed A+ individually and passed the comb at grid 143.
Across 100,479 triangles the largest position bound was 1.999948 mm.
At the centres, position RMS was 0.447 mm and the largest normal
difference was 9.999°. The angle limit applies at centres only.

In `trimmed.json`, each `trianglePeak` gives a measured `lower`, an
`upper` bound and the source point and UV attaining the lower value.
`triangle` indexes the patch and `sourceTriangle` indexes the original
node, both from zero. The `validation` fields and colour maps still
measure triangle centres.

### Catching ripples between curvature samples

Add `--nested-comb` to a `--wraps` run to check grid 143 during selection
and again after STEP readback. In Python use
`paneltrim.fit_panel_regions(..., nested_comb=True)`. Each direction
retains the 72 original stations and inserts a midpoint in each of the
71 gaps. A failed candidate leaves the other pole counts and trim
proposals available. A failed readback stops the benchmark.

In the 34-face triangle-limited run, one trim on `boot.008_0` had three
significant curvature extrema at grid 143. Grids 72 and 216 both saw
only two. The extra check kept 33 trims, replaced the remaining trim
and reduced coverage from 70.12% to 70.04%. All 34 reopened faces
passed at both 72 and 143. Sampling can still miss
features between the finer stations.

On STEP readback the grader gets the trim curves from the reopened
face. For a nonperiodic spline with closed UV wires, it bounds straight
segments by their endpoints and polynomial spline segments by their
control hulls. For curved trims it queries the stations in and around
these boxes, plus one station per uninterrupted run between them. A gap
between UV endpoints, an incomplete wire walk or an unsupported curve
falls back to pointwise classification. This keeps every derivative
sample and the same curvature thresholds.

A nested check shares one OpenCascade classifier across the grids
for one unchanged face. For a spline trim or straight unit-square
outline, a strict wire walk records the smallest grid budget that
would admit its trim boxes. The number of grid sites must exceed
both twice the total edge count and the largest pole count of any
one trim spline. This lets a smaller grid reuse a sizing walk
without relaxing either check. Extended curves used only for sizing
cannot supply grid boxes. Each grid still makes its own queries.

Sharing the classifier on 163 reopened Carrera faces at grids 12, 36,
72 and 143 reduced median CPU time from 19.40 to 16.69 seconds in
four warm pairs, excluding STEP I/O. All 908,300 query positions and
answers matched.

For a reopened face whose wires consist entirely of straight lines in
the unit UV square, the grader uses the same interval checks as
during fitting (below). It first reconstructs and checks the wires on
the STEP face. Curved trims retain the wider brackets. If a straight
loop is too small to resolve its orientation, OpenCascade can switch
classifiers for the entire face. Both paths then query every station,
even far from the loop. A tiny hole on a 10,000 mm sheet exposed a
missed station outside the hole's box during fitting.

On the 163 reopened disjoint Carrera faces, the initial row sweep
required 585,749 queries instead of 908,300 on `cd5530b1`. All
4,412,899 classifications matched pointwise OpenCascade. Median CPU
time for these checks fell from 19.56 to 14.29 seconds in four warm
pairs on one logical CPU, excluding STEP I/O. The STEP geometry and
all 652 comb reports were identical. These are individual open faces
with no graded joins between them.

The dimensional fairing comparison keeps separate evaluators and trim
classifiers for the original face and each trial. It repeats all queries
at grids 72 and 143 and at the trial's own size when required. Across
153 comparisons on the Carrera cuts, evaluator builds and trim box
walks each fell from 445 to 243. All 876,328 OpenCascade query points
and answers and all 445 curvature reports matched `4f23eca2`.

The comparisons took 31.52 vs 29.95 CPU seconds (medians of five
warm pairs on one logical CPU, alternating order by trial and pass).
In a separate replay, full fairing on all 163 fixed cuts took 24.41
vs 23.75 CPU seconds (means of two warm pairs, reversing the order
on every cut for the second pair). Compare times within each study
as CPU load varied. Both complete searches kept 73 improvements
and the same STEP data. The unpaired builds took 254.08 vs 306.66
CPU seconds, so the measurements establish no whole-build speedup.

During fitting, the straight trim segments are already known in the
unit UV square. At each U, group consecutive V stations linked by
clear intervals. Even a hole entirely between stations can break a
run. A diagonal edge can block both intervals into the first station
while a later station connects to the previous row along U. The whole
run can then share that station's classification. With no such link,
query OpenCascade at the first station. Isolated stations always get
their own query. This uses one temporary integer index per station
and a list of query sites, rebuilt for each grid.

Test each interval against the segment box and the signed distances
to the segment's line. If both endpoints lie strictly on the same
side beyond the tolerance band, the whole interval is clear of that
segment. Expand both tests by one extra UV tolerance to allow for
rounding when recovering a line endpoint from direction and length.
The classifier tolerance and independent STEP checks stay unchanged.

On a straight trim, first check whether every expanded segment box
misses the closed rectangle from the second through the penultimate
station on each axis. This includes the gaps between stations. If so,
query OpenCascade once inside that rectangle and at every perimeter
station. The interior can lie entirely in a hole. If even the full grid
rectangle misses all boxes, one query covers the grid. These cases
need neither interval barriers nor run labels. Spline combs also form
UV pairs on demand for the queries and one-sided knot limits.

Against `938ecd20`, 16 of the 20 reopened faces from the joined,
polished Carrera benchmark needed endpoint masks. At grid 769 the
median batch time fell from 632 to 544 ms on one core in 16 warm
alternating pairs. Peak traced allocation for one mask fell from
18.06 to 0.74 MiB. At grid 12 a full grade of all five prepared
shells took about 36 ms either way. All 60 detailed reports matched
apart from timing. On a separate 163-face Carrera export, all
4,412,899 sites at grids 12, 36, 72 and 143 agreed with pointwise
OpenCascade. Checking the entire perimeter can cost extra queries
when only part of it touches a trim. Grid 12 used 14,712 instead of
14,672, with no change in counts at the other three densities.

Against `f2632a2d`, the four grids on the 163 reopened Carrera faces
needed 102,681 queries instead of 585,749. This includes 68,114
unchanged queries on grids outside the shortcut. All 4,412,899
answers matched pointwise OpenCascade and all 652 curvature reports
matched. Median CPU time for the nested trim check fell from 3.54
to 1.71 seconds in six warm pairs in alternating order on one logical
CPU, excluding STEP loading. This measures grading only. The two
interval masks cost two temporary booleans per grid station.

During a separate full disjoint search, all 38,648,825 stations on
6,124 eligible grids matched both the row sweep and fresh pointwise
classification. This includes rejected trials. The selected triangles,
STEP data and three zebra views stayed identical. The body still has
163 open faces and no tested joins between them.

With the smaller detail areas and 10° limit above, the nested search
returned 163 faces. Two shared one source vertex. Adding
`--disjoint-vertices` kept all 163 by refitting one sill trim without a
6.16 mm² triangle. Removing that long, thin tip increased the minimum
distance between the two open STEP faces from 0.83 to 17.95 mm.
The refit's peak bound fell from 1.051 to 1.037 mm, while its centre
RMS rose from 0.277 to 0.282 mm and its
grid-72 curvature variation energy rose 16.8%. All faces passed A+
individually after STEP readback, covering 88.68% of the paint and glass.

The initial version of `--fair` tried only the first direction. On this
disjoint run it changed 34 faces and kept all 100,103 source triangles.
On the 34 changed faces, the median reduction in `cvEnergy` after STEP
import was 6.9% at grid 72 and 7.0%
at 143 and 216. All three grids showed lower peak curvature rates on
all 34. Across the full selection, triangle-centre RMS fell from 0.4480
to 0.4467 mm while normal RMS rose from 1.593° to 1.599°. Individual
centres can move farther from the mesh even when the bound improves.

With the same limits, adding `--reselect` changed two of those 163
trims and retained an extra 122.8 mm² across 100,107 triangles. On STEP
readback their grid-72 curvature variation energies fell by 9.9% and
21.5%. One trim's centre normal RMS rose from 2.884° to 2.997°.
The largest numerical triangle bound remained 1.999948 mm. All faces
passed A+ individually. An area-only trial also replaced a third trim
on which the stripes bunched and `cvEnergy` rose from 0.46 to 6,346.
The energy check kept the original trim there.

Before measuring every alternative, bound the area of a disjoint set
using the same welded vertices and the exact binary values of the final
trim areas. If the best set cannot add area, keep the staged trims.
Otherwise a failed grid-72 energy check can rule out an alternative
and tighten the bound. Possible gains, including tied winners, and
inconclusive searches still go through the full selection.

On the seven Carrera meshes this reduced grid-72 measurements during
reselection from 144 to 40. Median reselection time fell from 2.512 to
0.756 CPU seconds over seven warm pairs in alternating order on one
logical CPU. This measures only reselection. Both builds kept the same
two replacements. With fairing enabled, the same 79 fits changed and
the STEP data matched byte for byte. All 163 body faces are open and
individually A+. This export tests no joins.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m loadpath.benchmarks.porsche_vertices porsche-911-carrera-4s.glb out --wraps --max-deviation 2 --triangle-precision .0001 --detail-areas 25000 10000 4000 --max-normal-deg 10 --nested-comb --disjoint-vertices --reselect --repeats 1
```

Add `--fair` to this **reselected** run. Of 79 single-span trims, 35
passed with the first direction alone, another 16 with the second and
two with both. The first 35 fits were unchanged from `920e1d0`. On the
18 additional trims, both energy and peak curvature rate fell after
STEP import at grids 216, 285 and 427, which took no part in choosing
the fits. At grid 427 the median energy reduction at the original scale
was 0.28% and the largest was 75.2%. All 163 faces passed A+ separately.

The extra single-span trials lowered triangle-centre RMS from 0.4467
to 0.4441 mm on the same 100,107 triangles. Normal RMS rose from 1.599°
to 1.602°. The peak normal error stayed at 9.99944° and the numerical
triangle bound at 1.999948 mm. Fairing alone cost 9.22 vs 12.10 CPU
seconds for the 79 fixed cuts (medians of three alternating warm runs
per version, single-threaded BLAS).

Bisecting multi-span fits changed eight more trims (1.072 m²), keeping
the other 155 faces and all 100,107 triangles. Across those eight faces
the median reductions after STEP import were 14.2% in `cvEnergy` and
11.8% in peak curvature rate on grid 427 at the original face sizes.
Both fell on every changed face at grids 216, 285 and 427. An independent
check at each source triangle centre measured the RMS curvature rate
over tangent directions. Its area-weighted RMS and its sampled maximum
both fell on all eight.
Across the full selection centre RMS fell from 0.4441 to 0.4426 mm and
normal RMS rose from 1.602° to 1.606°. The maximum normal error and
triangle bound were unchanged. All 163 open faces passed A+ separately.

The two comb directions share the surface normal at regular samples.
At a collapsed pole, only the meridian uses its limiting normal.
Computing each XYZ dot product in component order preserves the
rounding of the original row sum. During fairing, check each trial
directly on its polynomial control net before building the trimmed face.

Compared with `87ad4c7`, time for grid-143 curvature metrics on all 163
reopened faces fell from 4.21 to 3.26 CPU seconds (four alternating warm
runs per version, median, single-threaded BLAS, sizes precomputed). Every
metric matched. Both searches kept the same 61 improvements on 91
eligible cuts. The STEP data sections and all three fitted zebra views
were identical.

When none of the three full extensions passes on a single span, try
one midpoint knot along U, V or both. Use the same directional check
as for multi-span bisection. Also require the reflected ray to stay
in the viewer's hemisphere at every source vertex when looking along
the principal-plane normal. A grazing ray can line up with a strip
light, making stripe spacing unstable even as curvature improves.
This check samples one view and does not bound the whole trim.

Compared with `71ca1e78`, the fallback kept all 61 earlier improvements
and changed six more trims covering 2,751 triangles (0.339 m²). All six
had lower energy and peak curvature rate after STEP import on grids
216, 285 and 427 at the original face sizes. Median reductions on grid
427 were 2.86% and 1.57%. The independent directional RMS and sampled
peak at triangle centres also fell on each of the six.

Across those six faces, the area-weighted RMS of the reflected phase
Hessian at triangle centres fell 3.21% over 180 strip angles (0° to
179° in the principal view). The spacing term fell on all six. The
direction term rose 0.14% on the upper door. For the entire selection,
centre RMS stayed near 0.4426 mm and normal RMS rose from 1.60565° to
1.60622°. All 163 open faces passed A+ individually on the same cuts.
No joins were graded. Fairing the 79 fixed single spans took 25.42 vs
29.61 CPU seconds (medians of three alternating warm runs per version
on one logical CPU, excluding selection, export and verification).

Against `3aa5639b`, the facet normal term kept all 72 earlier
improvements and changed one more trim, the lower rear bumper
(353 triangles on STEP face 64). The same 8 × 8 layout fitted to
positions alone failed the checks. After STEP import, curvature
variation energy fell 66.7% and peak rate fell 45.1% on grid 427.
Centre RMS fell from 0.3933 to 0.3668 mm, peak normal error from
9.91° to 9.02° and the triangle bound from 1.99990 to 1.97608 mm.
Of the 353 centres, 236 moved closer and 117 moved farther from
the source, with a largest increase of 0.1574 mm.

Across 180 light angles the bumper's reflected phase Hessian RMS
fell 28.8% at centres and 28.9% at three interior sites per triangle.
Spacing variation improved at every angle. Direction variation fell
9.4% overall but rose at 58 angles. The 163 disjoint open faces kept
the same coverage and individual A+ grades, with no joins graded.
Fairing the six cuts that reached this trial took 3.83 vs 4.41 CPU
seconds. All 163 took 48.15 vs 47.39 seconds, within run variation
(medians of three warm pairs on one CPU, alternating order by cut).

The normal-guided midpoint retry kept all 73 earlier improvements
from `5c216d51` and changed one rear deck strip (STEP face 47). A
7 × 6 net passed where both the position-only midpoint fit and
trisection failed. After STEP import, curvature variation energy
fell 24.85% and peak rate fell 14.66% on grid 427. Over 180 light
angles, RMS reflection variation fell 8.55% at triangle centres
and 8.55% at three interior sites per triangle. Both direction
and spacing RMS fell at every angle in the principal view.

On this strip, centre RMS fell from 0.3797 to 0.3648 mm and the
triangle bound from 1.6534 to 1.6316 mm. Of 948 centres, 574 moved
closer and 374 farther from the source. The count over 0.5 mm rose
from 219 to 236. All 163 disjoint open faces kept their individual
A+ grades, with no joins graded. Fairing the five cuts that reached
the retry took 4.86 vs 6.49 CPU seconds. All 163 took 60.64 vs
61.49 seconds (medians of three warm pairs on one logical CPU,
alternating order by cut and pass).

On the same disjoint run against `26184443`, the multi-span retry
kept all 74 previous improvements and changed only the rear glass
(STEP face 33). A quarter step from 7 × 7 to 9 × 7 poles reduced
curvature variation energy by 15.14% and peak rate by 26.11% on
grid 427 after STEP import. At three interior sites per triangle,
RMS reflection variation fell 8.03% and the sampled peak fell
25.43% over 180 light angles. Direction and spacing RMS both fell
at every angle in the principal view.

On this face, centre RMS fell from 0.4058 to 0.4035 mm and the
triangle bound from 1.9999 to 1.9721 mm. Of 640 centres, 376 moved
closer and 264 farther from the mesh, with a largest increase of
0.0594 mm. The same 162 remained over 0.5 mm. The 163 open faces
still cover 88.68% of the selected paint and glass by area. Each
passed A+ separately, with no joins graded.

Fairing the two cuts eligible for the retry took 0.591 vs 0.915
CPU seconds (medians of six warm pairs on one logical CPU). All
163 fixed cuts took 84.81 vs 83.89 seconds across two warm pairs.
The difference on the full set is within run-to-run variation.

On a fixed cut the original triangle bound is the same for every
trial. Compute it once if needed. Check oblique sections and each
trial's own triangle bound before sampling the combs. On the same
163 cuts against `31f4dc65`, this reduced comb evaluations from
1,107 to 894 and exact size calculations from 179 to 155. It
increased section measurements from 56 to 100 and triangle bound
evaluations from 166 to 228.

Fairing alone took 92.33 vs 85.01 CPU seconds (medians of four warm
pairs on one logical CPU, alternating order by cut and pass). These
times exclude the search, STEP export and readback. Both searches
kept the same 75 improvements. The STEP data and three zebra views
matched exactly.

When bisection exceeds the pole budget and the alternative grids
fail, retry the original square grid with facet normals. Set the
jerk weight with the position fit on the rectangle and trim. Blend
the slope fit in the original basis and keep the same motion,
normal, section, comb and distance checks. Also reject an increase
in RMS or peak reflection variation at vertices under either axial
or diagonal light in the principal view.
Two curved strips passed the other checks but raised interior RMS
reflection variation by 1.67% and 0.51%. This screen rejected both.

On the disjoint Carrera run against `6ff2f423`, 35 cuts reached
the retry. Only the strip below the rear grille changed (STEP face
57). It kept its 10 × 10 poles, UV trim and C4 continuity at
the internal knots. At grid 427 after STEP import, curvature
variation energy fell 38.28% and peak rate fell 23.18%. At three
interior sites per triangle over 180 lights, RMS reflection
variation fell 18.86% and the sampled peak fell 22.76% in the
principal view. Both fell for every light across four additional
15° camera tilts, though direction RMS rose in 19 of 720 cases.

Centre RMS fell from 0.4303 to 0.4215 mm and the triangle bound
from 1.2908 to 1.2491 mm. Of 700 centres, 413 moved closer to
the mesh and 287 farther, with a largest increase of 0.1185 mm.
The count over 0.5 mm rose from 198 to 218. That limit applies
to vertex RMS, which fell from 0.5000 to 0.4992 mm. The 163 open
faces still cover 88.68% of the selected paint and glass by area.
They passed A+ individually, with no joins graded.

Across three warm pairs on one logical CPU, fairing the 163 fixed
cuts took 84.48 vs 93.36 CPU seconds (medians, +10.5%). The 35
eligible cuts took 8.44 vs 17.34 seconds. These times exclude
search, STEP export and readback.

Five candidate grids can cycle through twenty jerk products, evicting
each other from a sixteen-entry cache. Keep the unscaled products by
total size instead, up to 32 MiB and 112 entries. Each fit still
applies its own physical lengths and weights.

Against `c09324f1`, replaying all 416 dense energy matrices in cut
order took 71.9 vs 12.6 ms of CPU time (medians of 16 warm pairs).
The first pass built 72 products instead of 1,100. A repeat built
none. Peak retained matrix data rose from 1.18 to 3.27 MiB. On
three larger grids that already fit, 30 assemblies took 3.79 vs
4.00 ms. All matrices matched exactly.

Fairing the 163 fixed cuts took 13.86 vs 13.29 CPU seconds on this
machine (six warm pairs, faster in four). The 35 dense retries took
2.91 vs 2.69 seconds, faster in all six. Both full searches kept
the same 76 improvements. The STEP files matched except for the
export time, with identical zebra views and derivatives through
third order at 300,321 interior sites.

### Sparse measurements on dense trims

A dense quintic grid can have more poles than measured vertices.
If every earlier layout and the slope retry fail, try a direction
that reduces position, tangent and height jerk objectives together.
Use the position fit's jerk weight to regularize the unmeasured
directions. Stop at the vertex RMS minimum along that line or
earlier. The actual section, comb and stripe checks still apply.
Also reject any increase in peak or area-weighted RMS distance at
edge midpoints. The fit keeps the trim, grid and knot vectors.

Against `ec3e11b6`, three disjoint Carrera cuts reached this step.
Only the 52 cm² strip above a rear light changed (STEP face 138).
All 76 earlier improvements survived. After STEP readback the
10 × 10 strip remained C4 at the interior knots. On the 427 grid,
curvature variation energy fell from 1.507 to 1.416 and peak rate
from 1.826 to 1.769. At three interior points per triangle, the
reflected phase Hessian RMS fell 2.70% and its peak 3.06% across
180 light angles. A separate 15° camera tilt increased direction
RMS at 26 angles, by up to 1.55%.

The deviation bound fell from 1.4575 to 1.4550 mm. Vertex p95
rose from 0.8382 to 0.8498 mm. Of 2,856 independent interior sites,
1,248 moved farther from the mesh by at most 0.0192 mm. RMS
over all 2,856 sites fell from 0.4978 to 0.4958 mm.
A separate 94-vertex tapered strip reduced its STEP deviation
bound from 1.9999 to 1.8676 mm.

The 163 individual open faces still cover 88.68% of the selected
paint and glass. They have no graded joins. The 24 Carrera and
eight synthetic joins graded A+ on separate four-face fixtures.

On `e85fcdad` the full STEP comparison matched the first run.
The three eligible cuts took 0.144 vs 0.401 CPU seconds (medians
of four warm pairs). Across all 163 cuts, fairing took 15.01 vs
14.84 seconds. Each version was faster twice, so the full sweep
showed no consistent speed change.

### Evaluating open quintic panels

For each parameter, at most six quintic basis functions contribute.
The compiled evaluator fills those columns of the dense row directly,
using the same span at knots and the same arithmetic as the full
recurrence. The full recurrence remains available without Numba.

Against `b982d3e7`, replaying all 8,254 open quintic requests from
the disjoint Carrera search took 3.702 → 0.737 CPU seconds. All
returned matrices matched byte for byte. Fitting the 163 selected
cuts at fixed grid sizes took 0.947 → 0.834 seconds. These are
medians of six alternating warm pairs. The fit timing excludes
layout search, trimming, fairing and STEP export. With an empty
compiler cache, the first 794-point request took 1.075 seconds,
up from 0.001 seconds.

The STEP data and all 77 faired fits were unchanged. The 163 open
faces have no graded joins. The 24 Carrera and eight synthetic
joins on separate fixtures retained A+.

### Evaluating quintics at repeated seams

Use the same six active columns for explicit clamped knot vectors,
including the first three derivatives used to refine reflections.
Take the span to the right of an interior knot and the last span at
the endpoint. Keep the full recurrence for nonzero spans shorter
than one ulp at 1, where even an inactive reciprocal can overflow,
and when NumPy must report underflow.

Against `19d56f52`, replay the explicit quintic calls to `_axis_basis`
and `highlight._axes` from the [joined polish](RESURFACE.md#constraining-the-polish-on-individual-rays)
and [projected network](#checking-curvature-across-short-knot-spans)
fits, including rejected trials. All 1,081 returned tables matched
byte for byte. Times are medians of 48 alternating warm pairs on one
logical CPU with one BLAS thread. The 95% bootstrap intervals resample
adjacent opposite-order pairs together.

| Carrera benchmark | Calls | CPU time, ms | CPU saved (95% interval) |
|---|---:|---:|---:|
| Five joined windows | 58 | 7.03 → 1.15 | 83.7% (82.1–84.6%) |
| Six windows, 45,735 probes | 81 | 20.85 → 4.66 | 77.6% (76.0–79.2%) |
| Six windows, 438,951 probes | 74 | 21.28 → 5.01 | 76.5% (74.9–78.7%) |

One GLB decode, five joined exports and inspection took 675.8 →
680.2 ms wall time over 48 pairs (95% interval −4.0% to +5.3%).
Over 12 warm pairs, six network fits including patch extraction took
1,648 → 1,669 ms CPU on 45,735 probes and 2,925 → 3,093 ms on
438,951. Neither full-fit change was conclusive (95% intervals
−7.7% to +7.2% and −7.7% to +20.2%).

With Numba initialized and the quintic kernel uncached, evaluating
the second derivative at 49 parameters for the first time took
0.27 → 230 ms CPU over six pairs. A uniform quintic call can warm
the same kernel.

The STEP data and zebra images matched before and after. All 16
internal joins on the four clean windows retained A+ through 389
stations. The highest passing p99 on 768² independent cell centres
was 0.444 mm on the windshield. The hood still peaked at 3.030 mm
and the wiper control failed with 14.855 mm p99.

### Balancing a single span after a failed slope fit

When the earlier fits fail, reuse the position fit on the 7 × 7
grid. Insert a simple midpoint knot on each axis of the original
quintic and take one common descent step in that basis. The new
knots are C4 inside the face. Check the edge midpoints as well as
the vertices. Test eight strip directions because a tapered crown
improved both axes and diagonals but sharpened a peak between them.

Against `795bc2dd`, only the upper door panel on the +X side of
the Carrera changed (557 triangles, STEP face 7). This brings the
faired count from 77 to 78. On readback, grid 427 curvature variation
energy fell 2.03% and peak rate fell 4.98%. The triangle deviation
bound fell from 1.743 to 1.653 mm and the worst normal error from
8.841° to 8.714°.

At three interior sites per triangle across 180 strip directions,
direction RMS fell 11.94% and peak field variation fell 11.07%.
Spacing RMS rose for four directions. One of three valid views
tilted 15° had 2.28% higher field RMS. Interior distance RMS fell
from 0.549 to 0.535 mm, but p95 rose from 0.973 to 0.988 mm.

The 163 disjoint open faces cover 88.68% of the selected paint and
glass. They have no graded joins. Four unchanged STEP faces still
exceed 0.5 mm vertex RMS by at most 5.88e-12 mm after serialization.
The 24 Carrera and eight synthetic joins on separate four-face
fixtures retained A+ at six sampling densities.

Median fairing CPU rose from 0.810 to 0.998 s for the four eligible
cuts and from 14.33 to 15.51 s across all 163. These are four warm
alternating pairs on one logical CPU with one BLAS thread. The new
version took longer in three of the four full sweeps.

### Reusing spline rows while shortening a fairing step

Each layout uses the target's open quintic basis at fixed vertices
and facet centres. Share the basis rows within that attempt, subject
to the existing byte limit. Recompute the local origin, positions
and derivatives from the rounded poles at every fraction. Build the
OpenCascade surface only for steps that reach the trimming checks.

Against `072ee302`, the 163 disjoint Carrera cuts took 1,430 trial
steps across 362 layout attempts. All 560,186 vertex evaluations and
626,923 facet angles matched byte for byte. Trial surface builds fell
from 1,430 to 189. The STEP geometry and all 78 faired fits matched.
These open faces have no graded joins. On separate fixtures all 24
Carrera and eight synthetic joins retained A+ at six densities.

Replaying the step search between the goal solve and trimming took
1.305 → 0.843 CPU seconds. The full fairing sweep took 13.70 → 13.16 s,
faster in four of six pairs. Both figures are medians of six alternating
warm pairs on one logical CPU with one BLAS thread. Single runs from
GLB through STEP validation took 92.22 and 92.30 CPU seconds.

### Fairing sparse trims with normal sections

When there are fewer measured heights than poles and the height
jerk step fails, try the angular mean of squared curvature rate in
normal sections. Differentiate the moving tangent frame as well as
the height derivatives at vertices and edge midpoints. Keep the same
fit and motion limits, independent section and comb checks, and test
the new step against eight light directions.

Against `d53b1dd4`, one more Carrera strip passed (78 → 79 faired).
STEP face 145 took a quarter step in its original 10 × 10 quintic
basis. After readback, curvature variation energy fell 14.9% on five
grids from 72 to 427. Across 180 light directions at 408 interior
sites, reflection field RMS fell 5.9% and peak fell 7.1%. The full
triangle deviation bound fell from 1.466 to 1.442 mm, though interior
distance p95 rose from 0.825 to 0.852 mm. Some tilted lights also
showed small increases in direction or spacing variation.

All 163 disjoint open faces retained A+ and 88.68% area coverage of
the seven source nodes. They test no joins. Separate windows retained
A+ on 24 Carrera and eight synthetic joins at six densities. Median
fairing time rose from 13.32 to 13.50 CPU seconds in four alternating
warm pairs on one logical CPU with one BLAS thread.

### Using reflection gradients on dense trims

If the grid cannot be bisected within the pole budget and has at
least as many measured vertices as poles, a local peak can stop the
fit with RMS budget left. When checking whole triangles, try one
last step in the original basis. Differentiate both the integrated
and worst squared phase Hessian at vertices for 32 light directions.
Seek a descent direction shared with the fit and normal sections.
Skip undefined reflections and steps whose largest vertex motion
is below the requested deviation resolution. The actual surface must
still pass the eight-light screen and all existing geometry checks.

Against `bef0fdce`, six more disjoint Carrera trims passed (79 → 85
faired). They cover 0.755 m² with the same trims and knot vectors.
On reopened STEP faces 6, 10, 35, 36, 48 and 74, curvature variation
energy and peak rate fell at all five grids from 72 to 427. At 427
the median reductions were 3.99% and 4.06%.

Across 13,014 interior sites and 180 lights per principal view, field
RMS fell from 254.68 to 200.06 µrad/mm². Near-grazing reflections on
face 10 dominated the area-weighted result. The median face improved
2.25%. Interior peaks rose for 17 of 1,080 face and light pairs and
rim RMS rose for 17. On a separate 91,098-point lattice, distance RMS
fell from 0.28802 to 0.28372 mm and peak from 1.92562 to 1.86024 mm.
Some points moved farther from the mesh by up to 0.279 mm.

All 163 open faces retained A+ individually and covered 88.68% of
seven source nodes. No joins were tested between them. The separate
24 Carrera and eight synthetic joins retained A+ at six densities.
Median CPU time for fairing the 163 fixed cuts rose from 14.70 to
17.67 seconds in four alternating warm pairs on one logical CPU.

Batching the 32 lights keeps each ray dot product in the same order.
On the same 14 dense retries against `fe05f62a`, the stripe energies
and all nine partials matched bit for bit. Six steps were accepted and
eight declined. Median CPU time for the gradients fell from 1.026 to
0.543 seconds and for all 14 retries from 3.93 to 3.34 seconds in ten
alternating warm pairs on one logical CPU. Peak traced memory for
differentiation rose from 2.54 to 5.36 MiB. These timings exclude search
and export. All 163 STEP faces and the three zebra views were unchanged.

The vertex RMS minimum can sharpen a section or increase peak
midpoint deviation. The dense stripe retry now halves the motion in
that case, stopping at the existing resolution. The surviving trim
still goes through every local, whole-triangle, comb and stripe check.

Against `65fa341a`, this raised accepted fairings from 85 to 90 on
the same 163 open Carrera faces. On the five changed STEP faces,
curvature variation energy and peak rate fell at all five grids from
72 to 427. Median reductions at 427 were 5.81% and 2.45%. Interior
reflection RMS fell from 10.163 to 10.113 µrad/mm² across 7,494 sites
and 180 lights. Rim RMS rose 2.39% on face 51. On a separate 52,458
interior sites, distance RMS fell from 0.38680 to 0.38567 mm, though
some points moved up to 0.08614 mm farther from the mesh.

Coverage stayed at 88.68% of the seven selected nodes. All faces
retained A+ individually, with no joins tested between them. The
separate 24 Carrera and eight synthetic joins retained A+ at six
densities. Median CPU time for fairing the 163 fixed cuts rose from
16.03 to 18.00 seconds in four alternating warm pairs on one logical
CPU, excluding search and export.

The four normal sections at each site now share reciprocal tangents.
Against `b734bcd3`, all 501,292 directional rates in 232 checks on
the Carrera cuts matched bit for bit. Replaying those checks from
the same derivatives took 0.442 vs 0.323 CPU seconds (medians of ten
alternating warm pairs on one logical CPU). This isolates the section
calculation. Peak traced memory rose from 1.16 to 2.14 MiB on the
largest call (2,765 sites). Blocking limited it to 2.56 MiB vs the
previous 19.81 MiB on 49,770 repeated sites. All 163 STEP faces,
90 accepted fairings and 93 historical comb measurements matched.

An active vertex RMS limit can still leave room to improve the
reflections. The common descent step requires a negative directional
derivative of squared vertex error and stops at its minimum along
the ray. Dense fits now try that step even at the RMS limit, with
the same checks on the actual rounded poles and trimmed face.

Against `550dc2ae`, this faired one more Carrera cut (90 → 91).
On reopened face 54 the whole-triangle deviation bound fell from
1.952 to 1.921 mm. Curvature variation energy and peak rate fell on
all five grids from 72 to 427, by 5.22% and 3.46% at 427. Across
180 lights, interior field RMS fell 1.28% and rim RMS fell 2.38%.
Spacing improved, though direction RMS rose 0.41% and 0.66%
respectively. The 99th percentile facet angle rose 7.16° → 7.21°.
Of 8,946 interior samples, 4,242 moved farther from the source by
up to 0.120 mm, though distance RMS fell from 0.512 to 0.508 mm.
On a tapered crown at the same RMS limit, energy fell 58.9% at 216.

All 163 disjoint open faces retained A+ individually, covering 88.68%
of the seven selected nodes. They test no joins. The separate 24
Carrera and eight synthetic joins retained A+ at six densities.
Median CPU time for fairing the 163 fixed cuts rose from 16.49 to
17.81 seconds in four alternating warm pairs on one logical CPU,
excluding search and export.

A small displacement at the vertices can still tilt the surface
between them. If the curvature combs reject a dense stripe step,
try one more direction from the original poles. Penalize the change
in both tangents projected onto each facet normal, with the same
area and error scaling as the normal fit. Reuse the gradients and
repeat the same checks on the new direction.

Against `b31ce152`, eight Carrera cuts tried that direction and two
passed (91 → 93 fairings). On reopened faces 28 and 59, the bounds
over whole triangles fell from 1.536 to 1.510 mm and from 1.283 to
1.276 mm. Both kept their 10×10 nets. Comb energy and peak rate
fell on all five grids from 72 to 427. At 427 the reductions were
28.08% and 2.76% on face 28, and 0.52% and 5.12% on face 59.
Across 39,354 interior samples, RMS distance fell from 0.472 to
0.461 mm, though 19,710 moved farther away by up to 0.095 mm.

Peak interior stripe variation fell at all 180 lights in the
principal view, by 2.73% and 5.11% over the sweep. On face 28
rim RMS rose 2.05% and one tilted view raised the peak at triangle
centres by 8.47%. On face 59 interior direction RMS rose 0.24%.
Fourteen synthetic sheets reproduced their previous STEP geometry.
All 163 open faces retained A+ individually at 88.68% coverage of
the seven selected nodes. Only the separate fixtures tested joins,
with 24 Carrera and eight synthetic joins retaining A+.

Median CPU time for the 163 fixed cuts rose from 17.53 to 17.96
seconds in four alternating warm pairs on one logical CPU. The
eight cuts that tried a second direction took 1.49 vs 2.02 seconds
within that comparison. Both timings exclude search and export.

When the combs reject both stripe directions, a third solve also
targets the four independent components of the curvature-rate
tensor in the moving tangent frame. Seek descent in the sum and
peak of each squared component at vertices and edge midpoints.
Reuse the slope penalty and all earlier objectives. This is a
first-order condition. Individual components can rise on a finite
step, so the same geometry, section and reflection checks still
decide acceptance.

Against `7bd449cd`, six Carrera trims reached this solve. Three
passed (93 → 96 fairings) without changing their 10×10 grids.
On reopened faces 30, 37 and 52, comb energy and peak rate fell
at all five densities from 72 to 427. At 427 the reductions were
20.29% and 2.95%, 6.92% and 7.47%, and 1.69% and 5.60% respectively.
Across these trims, centre RMS fell from 0.4851 to 0.4748 mm and
the whole-triangle bound from 1.9999 to 1.9363 mm. At 24,010 of
48,909 interior sites the distance rose by up to 0.091 mm.

Interior stripe peaks fell for 532 of 540 face and light pairs
in the principal view. Rim RMS rose 2.04% on face 30 and 4.79%
on face 37. One tilted view raised the centre peak by 9.02%.
Two synthetic tapered crowns also passed the new retry. All 163
open faces retained A+ individually at 88.68% coverage of seven
paint and glass nodes. Only separate fixtures tested joins, with
24 Carrera and eight synthetic joins retaining A+.

Median fairing CPU time rose from 14.77 to 14.97 seconds for all
163 fixed cuts and from 1.32 to 1.75 seconds for the six retries
in four alternating warm pairs on one logical CPU. These timings
exclude search and export. Repeating both exports on `76f29b43`
reproduced the respective STEP geometry and non-timing reports.

The four-direction fairing screen now computes the tangent frame
and second-derivative terms together at each site. It keeps NumPy's
cubes because a different rounding of the cubic term can change a
close decision. On the Carrera cuts, all 848,368 signed rates matched
separate `classa.local` calls bit for bit, including rejected trials.

Against `d529554a`, replaying the 355 calls from saved derivatives
took 0.512 vs 0.248 CPU seconds. Fairing the 163 fixed cuts took
14.28 vs 13.90 seconds, excluding search and export. These are
medians of 12 and four alternating warm pairs on one logical CPU.
While other checks ran, median fairing wall time rose from 14.49
to 15.55 seconds. Four more pairs without those checks took
14.60 vs 14.08 CPU seconds and 14.61 vs 14.11 wall seconds.
With an empty compiler cache the first replay took 1.53 vs 1.78
seconds. The full builds took 91.08 vs 89.75 seconds in one run
each. Both reproduced the 96 fairings and the same STEP geometry.

A dense step can improve both combs yet sharpen a reflection. When
the eight lights reject it, try the remaining stripe directions from
the original poles. Each direction must pass the full set of checks.
On Carrera face 75 the first two steps raised a vertex stripe peak by
3.72% and 4.61%. The third lowered the peak at all eight lights.

Against `6eef1aa5`, three cuts tried additional directions and only
face 75 changed (96 → 97 fairings). It kept its 10×10 poles and knot
layout. On STEP readback the whole-triangle bound fell from 1.819 to
1.745 mm. Comb energy and peak rate fell on all five grids from 72
to 427, by 2.10% and 3.07% at 427. One mixed curvature-rate component
rose 1.56% at its edge-midpoint peak. Of 8,883 interior samples,
3,662 moved farther from the source by up to 0.1323 mm, though RMS
fell from 0.4735 to 0.4571 mm. Vertex p95 rose from 1.076 to 1.172 mm.

In the principal view, interior stripe RMS fell at all 180 lights.
The sweep peak fell 6.96%, with two individual increases up to 0.50%.
Three of four tilted views crossed the reflection horizon on both
exports. In the remaining view, 62 lights showed higher interior
peaks, with a maximum increase of 8.33%.
Two synthetic sheets also passed the retry. On the locally lifted
strip the whole-triangle bound fell 1.695 → 1.680 mm but the maximum
at triangle centres rose 1.221 → 1.235 mm.

All 163 open faces retained A+ individually at 88.68% coverage of the
seven selected nodes. Four unchanged faces still exceed 0.5 mm vertex
RMS by at most 0.000000000006 mm after STEP serialization. Only the
separate fixtures tested joins, with 24 Carrera and eight synthetic
joins retaining A+.

The three affected cuts took 0.78 vs 1.06 CPU seconds in eight
alternating warm pairs. Fairing all 163 fixed cuts took 18.54 vs
18.38 CPU seconds in four pairs. After the main readback checks
finished, repeating the comparisons gave 0.68 vs 1.24 seconds on
the three cuts and 17.66 vs 19.09 seconds overall. Only the cost
on the three cuts was consistent across pairs. These are medians
on one logical CPU, excluding search and export.

The step that minimizes vertex RMS can overshoot a curvature minimum.
If the last stripe direction fails the comb comparison on a regular
trim, retry half the tested motion from the original poles. Repeat
all checks, including the eight lights. On the Carrera rear quarter
beside the side window, the longer step raised grid-72 comb energy
2.58%. The shorter step lowered it 0.99%.

Against `c501d6e7`, only face 53 changed (97 → 98 fairings). Its
10×10 net retained the same knots. On STEP readback, peak curvature
rate fell 3.19–5.32% across the five grids from 72 to 427. The triangle
bound fell 1.519 → 1.482 mm. Of 4,074 interior samples, 1,889 moved
farther by up to 0.130 mm. The overall p99 there rose 0.906 → 0.911 mm.
The principal interior stripe peak fell 3.91%, with all 180 angles
lower. One tilted sweep peaked 0.48% higher. All 18 fixed synthetic
STEP exports were unchanged. On a separately selected taper the
interior stripe peak fell 8.64%, though the worst individual section
rate sampled at vertices rose 6.87%.

The 163 open faces retained individual A+ grades over 88.68% of the
seven selected nodes. After STEP rounding, three still exceed 0.5 mm
vertex RMS by at most 0.000000000006 mm. Only the separate fixtures
tested joins (24 Carrera and eight synthetic, all A+). On one logical
CPU the two cuts that tried a half step took 0.696 vs 0.771 seconds
in eight alternating warm pairs. Fairing all 163 fixed cuts took
16.20 vs 15.22 seconds in four pairs. The overall difference varied
in sign. These medians exclude search and export.

The reflection gradient follows the original worst vertex. A different
vertex can overtake it even when RMS falls for all eight lights. If
this is the only failure on the final stripe direction, halve the
tested motion from the original net. Repeat only while every higher
peak has moved and all other checks pass. The same motion floor,
triangle bound, combs and eight lights still apply at each step.

Against `ea2c86d6`, the Carrera rear deck and wheel arch (STEP faces
58 and 109) passed at 1/16 and 1/32 of their respective directions.
These were the only changed nets (98 → 100 fairings). After STEP
readback both reduced comb energy and peak curvature rate on all five
grids from 72 to 427. At 427 the rates fell 1.51% and 0.32%. Triangle
bounds fell 1.4187 → 1.4156 and 1.4386 → 1.4352 mm. Of 21,000 interior
samples, 9,112 moved farther by up to 0.0056 mm. The arch's p99 normal
error rose 7.907 → 7.915°.

In the principal view, interior stripe peaks fell at all 180 angles
on both faces. The sweep maxima fell 1.59% and 0.33%. With tilts
included, 28 of 30 sweep maxima fell. The other two rose up to 0.73%
on the arch, with a 3.07% rise at one light. On 32 synthetic sheets,
fairings rose from 15 to 19 and all retained A+ individually. The two
locally lifted strips gained up to 0.011 mm in peak centre error.
On a curved strip the vertex stripe peak at 151° rose 14.40%.

All 163 open faces retained A+ individually over 88.68% of the seven
selected nodes. Two unchanged faces exceed 0.5 mm vertex RMS by less
than 0.000000000001 mm after STEP rounding. Only the separate fixtures
tested joins (24 Carrera and eight synthetic, all A+). Median CPU time
for the two changed cuts rose 0.569 → 0.829 seconds in eight alternating
warm pairs. All 163 fixed cuts took 14.12 vs 14.08 seconds in four
pairs, with differences in both directions. These times exclude search
and export.

### Evaluating deviations at new edge midpoints

For the triangle and trim bounds, fill only the active entries of
each dense spline row at vertices and new edge midpoints. Keep the
two products with the control net in the same order so rounding
cannot change which edge splits next. Use SciPy when JIT is disabled
or the recurrence encounters a nonfinite term.

Against `3bb4610b`, all 3,545 bound calls in the disjoint Carrera
search and readback took 5.86 → 5.29 CPU seconds in median warm
replay. Alternate order every 64 calls on one CPU and reverse the
starting order each pass. All six pairs improved. This excludes
fitting and STEP I/O. Separate full builds took 89.5 and 105.6 CPU
seconds under varying load, so an overall speedup is unproven.

All 4,760,392 adaptive midpoint probes matched, including distances
and triangle owners. Both searches rejected the same proposal at
the working set limit. The STEP geometry, four zebra views and
individual grades on all 163 open faces were unchanged.

### Splitting cells for the peak deviation check

Copy the retained corners directly into the next set of triangles
or segments. Average only the source coordinates and parameters.
Evaluate the spline error at that midpoint in the left child and
share the result with the right child. Keeping all left halves first
preserves which triangle supplies the witness when distances tie.

Against `d7dd5ee9`, the disjoint Carrera search and STEP readback
made 3,561 bound calls, including rejected trials. All 20,344 batches
of splits matched through 4,760,653 midpoint probes. Both searches
hit the working set limit on the same trial. The 163 open faces kept
the same geometry and peak intervals. Face 123 illustrates why these
checks matter. Its worst vertex was 1.180 mm away, but subdivision
found a deviation of 1.840 mm on a source triangle.

Replaying each call six times in alternating order on one CPU took
4.07 → 3.26 seconds per pass in median warm CPU time. The 635 calls
without splits took 185 → 187 ms in total. Compiling the new kernel
once cost 0.39 CPU seconds on that core with Numba already active.
The timings exclude fitting and STEP I/O.

### Quintic weights for adaptive deviation checks

For quintic axes, fixing the degree at five and derivative order
at zero lets the compiler specialize the same knot recurrence
for the six active weights. Keeping the dense products in pole
order preserves the choice of edge when two errors nearly tie.
Other degrees use the general evaluator. Batches with a nonfinite
site or weight still go to SciPy.

Against `9f6628c8`, all 47,572 basis matrices from the disjoint
Carrera search and STEP validation matched SciPy byte for byte.
The two implementations agreed on all 4,760,655 midpoint probes
and rejected the same trial at the working set limit. The 163 open
faces kept the same geometry and peak witnesses. All four zebra
views matched pixel for pixel. Separate checks reproduced 24 sheet
fits and subdivision traces on polynomial and rational crowns.

Across six warm pairs with alternating order, median CPU time for
all 3,569 bounds fell from 4.251 to 3.710 seconds. For the bounds
on just the 163 reopened faces, the median across 24 pairs fell
from 119.02 to 108.42 ms. Compiling the extra kernel with Numba
already active cost 0.43 CPU seconds, so a short cold run can take
longer. These timings exclude fitting and STEP I/O.

### Finding peak deviations while copying cells

Find the first farthest referenced vertex while gathering the corners.
When copying an evaluated midpoint to the other child, compare distances
after taking the square root. Different squared errors can round to the
same length. The first witness must still win. Callers collecting every
midpoint distance keep the full NumPy calculation.

Against `7e7242ba`, the disjoint Carrera search and STEP validation
matched on all 3,584 calls, including 4,762,513 midpoint probes and
the same rejected trial at the working set limit. The 163 open faces
retained identical STEP geometry, peak intervals and witnesses. Eight
polynomial and rational STEP examples also retained their bounds.

In six alternating warm pairs on one CPU, median time for all bounds
fell from 3.675 to 3.192 seconds. For just the 163 reopened faces it
fell from 107.42 to 94.08 ms across 24 pairs. The two extra kernels
cost 0.45 CPU seconds to compile with Numba already active. Single
fresh builds took 105.25 and 105.75 CPU seconds under varying load,
so the measured speedup applies only to the deviation checks.

### Scanning span bounds on each triangle

Both the distance and normal checks need the largest bound in each
parameter direction across a triangle's entire span rectangle. The
two maxima can occur in different cells, including cells without a
source vertex. The compiled scan visits every cell directly. A new
control net can reuse the two starts and extents, never the maxima.

Against `98a720f6`, checking distances on the 163 reopened Carrera
faces took 84.80 → 70.61 ms median CPU time in 24 alternating warm
pairs on one core. The whole-triangle normal audit at 0.001° took
1.211 → 1.131 s in eight pairs. Repeating against `729c882c` gave
100.95 → 82.51 ms for distances and 832 → 838 ms for normals.
Only four of eight normal pairs improved in that run. All intervals
and witnesses matched. Timings exclude STEP import.

Compiling the scan with Numba
already active took 0.66 CPU seconds, so short cold runs may cost more.
For the largest reusable lookup the indices grew from 96 to 167 kB.
Peak traced allocations for a one-use lookup fell from 463 to 84 kB.

### Fairing dense trims in blocks

When the vertex basis fits but a facet, edge or light derivative
matrix would exceed 2 MiB, compute that matrix in blocks. Sum over
all sites with the original weights and keep the first global peak
of each field. On the Carrera hood the largest basis and light
derivative matrices took 1.66 and 1.13 MiB respectively. These are
per-matrix sizes. Total memory is higher.

Against `aba90275`, four more cuts reached the stripe gradients. Only
the hood (STEP face 8) accepted a step, at one quarter of the proposed
motion, for 100 → 101 fairings. It kept the 10×10 net layout. After
STEP readback, comb energy and peak curvature rate fell on all five
grids from 72 to 427. At 427 the rate fell 15.3623 → 15.2498. The
triangle bound fell 1.68295 → 1.66248 mm. Across 85,554 interior sites,
RMS fell 0.5266 → 0.5242 mm but p95 rose 1.0463 → 1.0525 mm.

Interior peak stripe variation in the principal 180-light sweep fell
9.522 → 9.408 µrad/mm². All 15 sweep maxima fell, though 127 of 2,268
individual peaks rose by up to 3.00% at the rim or in tilted views.
On 12 synthetic sheets, fairings rose from three to eight and all
retained A+ individually.

All 163 open faces retained A+ individually over 88.68% of the seven
selected nodes. The two existing STEP vertex RMS excesses below
10⁻¹² mm were unchanged. Only separate fixtures tested joins (24
Carrera and eight synthetic, all A+). Median CPU time for fairing the
163 fixed cuts rose 17.31 → 19.14 seconds in four alternating warm
pairs, slower in three. The four newly eligible cuts took 0.61 → 3.15
seconds, slower in every pair. Both measurements exclude search and
export.

### Forming dense rows for quintic panels

Multiply the two spline weights directly into each row and divide
by the physical derivative scale in the same pass. A reciprocal or
a rescaled axis can change rounding in the descent calculation.
Keep NumPy for disabled compilation, underflow diagnostics and
nonfinite products. On the hood the largest median peak allocation
traced by Python across the nine derivative matrices fell from
3.33 to 1.66 MiB in six warm pairs. This measures one matrix at a time.

Against `0d11105f`, alternate the two fitters at every fixed cut
and reverse the starting order each pass. Use one logical CPU, one
BLAS thread and four warm pairs. Fairing all 163 Carrera cuts took
18.02 → 17.39 median CPU seconds, faster in every pair. The 28 cuts
that reached stripe gradients took 9.01 → 8.42 seconds. The four
that first qualified with blocked gradients took 3.12 → 2.73 seconds.
These timings exclude compilation, search and STEP export.

With `e56ec8b4` included, all 325,492,128 tensor coefficients matched
NumPy byte for byte. Repeating the 6,201 row batches alone took
0.925 → 0.487 median CPU seconds across eight warm pairs.
The 101 fairings, 163 individually A+ open
faces, 88.68% disjoint coverage of the selected nodes and four
zebra views were unchanged. Only the separate fixtures tested
joins (24 Carrera and eight synthetic). All 12 synthetic sheets
also retained the same STEP geometry.

### Protecting a triangle during reflection fairing

A large single edge error can occur on a different triangle from
the largest cluster of midpoint errors. When the curvature component
step passes both combs and all eight reflection peaks but raises
stripe RMS, try one more direction. Add the gradient of the mean
squared height error at the three edge midpoints of the worst
triangle by that measure. Retain the earlier objectives and repeat
every acceptance check. Triangle centres and interior probes stay
outside the solve.

Against `5cc61fd2`, this changed only STEP face 45 on the Carrera
rear strip. Accepted fairings rose from 101 to 102. After readback,
comb energy and peak curvature rate fell on all five grids from
72 to 427. At 427 the peak rate fell from 0.52479 to 0.51799.
The continuous deviation bound fell from 1.58856 to 1.58639 mm
and the worst triangle centre from 1.35839 to 1.35667 mm. On 15,750
interior probes the peak fell from 1.46825 to 1.46677 mm, though
the 99th percentile rose from 1.05714 to 1.05839 mm.

All 828 principal-view reflection peaks fell. Field RMS fell over
each of 15 light sweeps, but four tilted-view maxima rose by up to
2.21%. Median fairing CPU time over four warm alternating pairs on
one core rose from 17.57 to 17.85 seconds for all 163 fixed cuts.
The changed cut alone took 0.316 to 0.386 seconds in eight pairs.
These measurements exclude search, compilation and export.

The 163 individually A+ open faces still cover 88.68% of the seven
selected nodes by disjoint source area. Only the separate windows
tested joins. All 24 Carrera and eight synthetic joins retained
zero maximum relative G2 discrepancy at six resolutions. Twelve
additional synthetic sheets retained identical STEP geometry.

### Recovering a stripe direction after two comb rejections

A step can improve both curvature combs and all eight reflection
RMS values while moving the worst reflection to a different vertex.
Keep the last direction rejected only for such a peak. If the final
direction fails the comb comparison at both its proposed length and
half that length, try shortening the saved step. Each trial starts
at the original poles and repeats every check. Stop shortening if
anything besides a moving peak fails.

Against `6649bb29`, the Carrera fit accepted 103 fairings, up from
102. Only STEP face 31 on the front side glass changed. A 1/64 step
along the slope-weighted direction passed without another solve or
extra poles. After readback, comb energy and peak curvature rate
fell on all five grids. At 427 the peak rate fell from 0.32140 to
0.32035. The continuous triangle bound fell from 1.08028 to 1.07907 mm.
On 47,082 interior probes, RMS fell from 0.46032 to 0.45986 mm,
though 36.46% of the sampled area moved farther from the source
by up to 0.00289 mm.

All 15 reflection sweeps had lower maxima and lower field RMS.
Of 2,268 individual peaks, 251 rose by up to 0.592%. Median CPU time
for the changed cut rose from 0.571 to 0.797 seconds in eight warm
pairs. For all 163 fixed cuts, four alternating pairs took 19.12
and 18.85 median CPU seconds, with each version faster twice.
These timings exclude compilation, search and export.

The 163 individually A+ open faces still cover 88.68% of seven
selected nodes by disjoint source area. Only the separate windows
tested joins. All 24 Carrera and eight synthetic joins retained zero
relative G2 discrepancy at six resolutions. Twelve other synthetic
sheets retained identical STEP geometry.

### Fairing sparse paint strips across their width

When a quintic has more poles than measured vertices and no room
to bisect, try reflection descent after the jerk and section steps
fail. Give each occupied transverse knot span its own area-weighted
section objective at vertices and another at edge midpoints. This
keeps a broad improvement from dominating the search direction.
The finite step still needs the usual checks and a triangle bound.

Against `7a708071`, only Carrera STEP face 97 changed. All ten band
energies fell after readback. On 1,890 interior probes, section RMS
fell 1.48% and peak fell 1.73%. The triangle bound fell from 1.56641
to 1.55131 mm. Interior RMS fell from 0.33360 to 0.33274 mm, though
the sampled area beyond 0.5 mm rose from 14.67% to 14.92%.

Field RMS fell on all 15 reflection sweeps. The worst peak fell
4.29%, though three sweep maxima rose by up to 0.79% and 393 of
2,268 individual peaks rose by up to 14.40%. In ten warm pairs,
fairing the three eligible sparse cuts took 0.336 → 0.459 median
CPU seconds, including 0.052 → 0.204 for the changed strip.

Accepted fairings rose from 103 to 104 on the same 163 individually
A+ open faces covering 88.68% of seven selected nodes by disjoint
source area. Only the separate windows tested joins. All 24 Carrera
and eight synthetic joins retained zero relative G2 discrepancy at
six resolutions. Seven of 24 synthetic sheets changed, with lower
section RMS and peak across all five probe groups on each.

### Fairing a single span with edge reflections

If the bisected grid fails to improve the geometry, try reflection
descent on the original 6×6 quintic net. Give each light separate
area and peak objectives at vertices and at edge midpoints. Keep
triangle interiors out of these objectives. This retry requires a
triangle bound. If a geometrically fairer bisected span failed its
reflection check, that rejection still stands.

Against `2deb4c20`, only Carrera STEP face 81 changed. On the lower
front bumper trim, grid 427 comb energy fell 0.74% and peak curvature
rate fell 4.56%. The triangle bound fell from 1.26728 to 1.25411 mm.
Across 2,730 interior samples, distance RMS fell from 0.48537 to
0.48156 mm, though 33.05% of sampled area moved farther from the
source by up to 0.02677 mm.

Reflection field RMS fell on all 15 sweeps. The overall peak fell
1.60%, but one tilted sweep maximum rose 0.44%. Of 2,268 individual
peaks, 408 rose by up to 7.61%. In ten warm pairs, median CPU time
for the three stalled single spans rose from 0.389 to 0.591 seconds.
On a separate twisted crown, interior RMS and peak fell for all
32 lights after STEP readback.

Accepted fairings rose from 104 to 105 across the same 163 open
faces covering 88.68% of the selected paint and glazing. Face 81
now reads back below 0.5 mm vertex RMS. Face 92 still exceeds that
value by less than 10⁻¹² mm. Only separate fixtures tested joins.

### Compacting the full-precision STEP export

The STEP writer now reuses one list of entities when merging duplicate
points and resolving references. At full precision it joins the original
numeric tokens directly. On the Carrera export from `7f4bf927`, median
peak process memory for compaction fell from 229.7 to 109.1 MiB across
three fresh processes per writer. Median CPU time fell from 1.236 to
0.674 seconds in eight alternating pairs. Including import and validity
checks, the medians were 6.981 and 6.946 seconds, with enough variation
to leave the combined speed change inconclusive.

The 17,376,644-byte exports matched apart from the header timestamp.
All four zebra views and all 163 open faces retained their previous
results. The 24 Carrera and eight synthetic joins on separate four-patch
fixtures kept zero relative G2 discrepancy after re-export at all six
sampling densities.

### Fairing a dense trim with competing error peaks

On a nearly symmetric crown, improving the worst vertex and facet can
make their counterparts worse. If the first stripe step shrinks below
the requested motion resolution, check the full proposal for a change
in both maxima. When both move and exceed their original values, add
the two competing gradients at the original poles. Retry with the slope
penalty and the separate curvature-rate components. Keep the original
knots, trim, motion floor and all acceptance checks.

Against `1478c15f`, only Carrera STEP face 32 changed. On the windshield,
the continuous triangle bound fell from 1.36709 to 1.36117 mm and
vertex RMS from 0.50000 to 0.49944 mm. At grid 427, comb energy fell
0.17% and peak curvature rate fell 0.29%, though peak curvature rose
0.18%. Of 6,533 local samples, 3,013 moved farther from the source
by up to 0.01145 mm. Reflection field RMS and peak fell in all seven
principal sweeps. Across 2,268 matched lights including tilted views,
RMS fell 0.013% and the peak rose 0.459%. In ten alternating warm pairs,
median CPU time for the ten stalled trims rose from 2.19 to 2.32 seconds.

On a separate nearly symmetric crown, the reopened triangle bound
fell from 1.84439 to 1.75920 mm. Interior reflection RMS fell for all
16 lights, but the peak at 146.25° rose 4.21%. The Carrera export kept
163 individually graded A+ open faces and 88.68% coverage of selected
paint and glazing. Accepted fairings rose from 105 to 106. Face 92
still reads 0.5000000000000441 mm against the 0.5 mm vertex RMS
budget. Only separate four-patch fixtures tested joins.

### Retrying a multi-span trim with reflections at edge midpoints

A direction can improve both combs and still fail the vertex reflection
check. When the component solve stalls there and neither the RMS-only
nor the moving-peak retry applies, add the integrated and peak reflection
gradients at unique edge midpoints for each light. Each triangle contributes
a third of its area to each edge. Reuse the midpoint derivatives at the
original poles, keeping the slope penalty and the existing objectives.
The slope fit still samples facet normals at triangle centres. Centre
distances and centre reflections stay out of the solve. The acceptance
checks are unchanged.

Against `1593c207`, only Carrera STEP face 49 changed. The 10 × 10 net
kept both holes and the same trim. The continuous triangle bound fell
from 1.99990 to 1.94300 mm and the worst centre normal error from
9.825° to 9.797°. At grid 427 the reopened comb energy fell 7.21%
and peak curvature rate fell 3.86%. Of 2,735 triangle centres, 976
moved farther from the source by up to 0.02190 mm.

Reflection field RMS and peak fell at all 180 principal lights at centres,
interiors, vertices and edge midpoints. On a separate rim sweep, RMS
rose 1.34% and the largest single-light peak increase was 6.43%. Across
2,268 comparisons including tilted views, field RMS fell 0.45% and
the highest peak rose 0.22%. In ten alternating warm pairs, the nine
stalled active trims took 2.20 → 2.80 median CPU seconds.

Two synthetic tapered crowns also accepted a step. Their reopened
triangle bounds fell from 1.99990 mm to 1.97905 and 1.96472 mm.
Two curved strips kept their original surfaces.

Accepted Carrera fairings rose from 106 to 107 across 163 individually
graded A+ open faces covering 88.68% of selected paint and glazing.
Face 92 still reads 0.5000000000000441 mm against the 0.5 mm vertex RMS
budget. The maximum normal error over three interior sites per triangle
stayed at 13.676° across the body, above the 10° limit applied at centres.
The 24 Carrera joins tested belong to six separate sewn windows.

### Evaluating reflection gradients on a real graph frame

With real slopes and second derivatives, a complex step in a third
derivative changes only the curvature gradient. The phase Hessian
numerator is affine in that gradient. A compiled loop now shares the
view projection across the lights in each block. The dot products and
phase normalization keep their NumPy order. Steps in slopes and second
derivatives still use NumPy throughout. Singular or nonfinite blocks
go back through the original checks.

Against `9c43d4e2`, five alternating warm Carrera replays on one CPU
gave median times of 1.731 → 1.267 s for reflection energy and
1.945 → 1.464 s for the full stripe gradients. All five pairs improved
on the 30 cuts using these gradients. Fairing all 163 cuts took
20.618 → 19.598 s, faster in four pairs. This excludes initial fitting
and export. The first real and complex calls together took 2.33 s
with an empty kernel cache and 0.032 s with a populated cache.
Full builds with empty caches used more CPU time in all three
comparisons, including 113.15 → 121.02 s against `21a08edb`.

All 6,100,480 light energies and 32 pairs of integrated and peak
gradients matched exactly. Both runs accepted the same 107 fairings
and produced identical STEP geometry and four pixel-identical zebra
views. Two tapered crowns and two curved strips also matched after
STEP import. The 163 body faces remain individually graded and open.
The separate sewn fixtures still test 24 Carrera and 8 synthetic joins.

### Following the curvature combs on a stalled trim

A curve at constant U or V can turn in the tangent plane. Its normal
curvature can vary faster even as the normal sections improve. When
both the component step and its half step fail the comb comparison,
the fairer can now retry from the original poles. It adds the peak
and area integral of the squared curvature rate along each graph axis
at the source vertices. The slope penalty, earlier objectives and
acceptance tests stay in place. The comb grids remain independent.

On the pinned Carrera, only the 10 × 10 paint face 29 changed. Fairings
rose from 107 to 108. After STEP import, peak comb rate fell 0.43–0.44%
and variation energy fell 0.16% on grids 72, 143, 216, 285 and 427.
Peak absolute curvature rose 0.04–0.06%. Centre RMS distance fell from
0.45242 to 0.45126 mm and the triangle bound from 1.02842 to 1.02750 mm.
Of 60,025 local samples, 28,664 moved farther away by up to 0.00532 mm.

Across 2,268 matched light and view samples the reflection field RMS
fell 0.061% and the maximum fell 0.364%. Individual peaks rose for
254 lights, by up to 0.619%. The same 163 individually graded A+ open
faces cover 88.68% of selected paint and glass. The 24 Carrera and
eight synthetic joins checked separately still read zero G2rel.

On the eight active cuts left unchanged by `3d23c78a`, median warm
fairing time rose from 1.698 to 2.154 CPU seconds. Nine of ten
alternating pairs were slower. This excludes search, fitting and export.

### Local section peaks after a comb rejection

If the iso-curve step also fails the comb comparison, give each occupied
knot rectangle a separate objective for its largest sampled mean square
curvature rate over normal sections. Find the peaks at vertices and at
edge midpoints separately. Keep the original slope metric and all earlier
objectives. Start from the original poles at half the rejected fraction
of the new direction's vertex RMS minimum. Both comb grids, reflections
and the whole-triangle bound still decide acceptance.

Against `bb8108e6`, three of 16 synthetic sheets changed. The tapered
crowns retained their 10 × 10 or 9 × 9 nets and exact reopened UV trims.
At grid 216 their comb energies fell 11.80%, 15.21% and 21.89%. Peak
comb rates fell 3.56%, 6.98% and 0.23%. Both measures fell at grids
72, 143, 285 and 427 too. All 15 sample groups improved in distance
and section rate, both RMS and maximum. Of 25,231 sampled sites,
10,671 moved farther from the source by up to 0.0828 mm.

Over 180 light directions at vertices and triangle centres, reflection
field RMS fell 5.01–7.08% across the six sweeps. Eight of 1,080
individual peaks rose by up to 2.03%. The pinned Carrera STEP data
and rear-quarter zebra image matched exactly. All 163 open faces
retained A+ individually. Only the separate sewn fixtures tested
joins, 24 on Carrera windows and eight on synthetic windows.

The same results held after integrating `56533160`. On that base,
median CPU time for fairing the three changed crowns together rose
from 0.794 to 1.000 s and for three rejected crowns from 0.719 to
0.831 s (ten alternating warm pairs). Fairing Carrera cuts 4, 35, 103,
107, 140, 142 and 146 took 0.796 and 0.814 s. The earlier run
on `bb8108e6` had those cuts slightly faster, so there is no clear
Carrera speed change.

### Checking trim vertices under several lights

Use the same batched area reports as stripe inspection on both sides
of each fairing comparison. Each source triangle contributes a third
of its area to each vertex for RMS. The peak uses the unweighted
maximum and the first vertex in case of a tie. A masked phase still
gets a separate NumPy evaluation. Any excluded area still vetoes
the trial.

Against `33d79d02`, 35 of the 163 pinned Carrera cuts reached this
check. All 968 light reports matched exactly, including 912 with
peak coordinates. The same 34 trials passed and 28 failed. All
16 synthetic sheets kept their STEP geometry and all 352 light
reports matched. The Carrera STEP data also matched exactly.
The 163 A+ faces are open. Only the separate windows tested joins
(24 Carrera and eight synthetic).

Replaying the 62 Carrera comparisons on one CPU took 338 → 170 ms
(medians of 16 alternating warm pairs, including derivatives).
The first instrumented replay took 386 → 1,042 ms with compilation
on the new path. Whole-cut fairing on cuts 4, 35, 103, 107, 140,
142 and 146 took 1.023 → 0.986 s over ten warm pairs. The gain
in the reflection check is small relative to a full search.

### Computing curvature rates during fairing

The section and component objectives use the unweighted curvature
tensor. They can skip the lighting frame and second fundamental
form. The stripe objective still needs both. All three skip the
area-weighted variation residual, which remains available to the
full graph fit.

Replaying 1,608 Carrera objective calls against `35192e65` took
1.490 → 1.298 CPU seconds in total (medians of 12 alternating warm
pairs on one core). Section rates took 262 → 134 ms, component
squares 135 → 57 ms and stripes 1,120 → 1,108 ms. Peak traced
allocations on the largest real batches fell from 772,424 to
334,504 bytes for sections and 1,385,312 to 642,760 for components,
excluding inputs. Whole-cut timings varied. In an earlier comparison
on `56a51860`, seven Carrera cuts took 3.125 → 2.945 s while three
synthetic crowns took 3.634 → 3.868 s (ten warm pairs).

All objective values including complex steps, 75 descent systems,
163 fits, STEP data and four reopened zebra views matched exactly.
The 163 A+ faces remain open with zero graded body joins. The
24 Carrera and eight synthetic joins were checked in separate
windows. All 16 synthetic sheet readbacks also matched.

### Reflection descent on bisected spans

The 7 × 7 and 8 × 8 quintic fits have room to bisect each span along
the first principal axis within the 100-pole budget. If all position
and slope trials fail and a triangle bound was requested, retry the
reflection solve on that first bisected layout. Exact knot insertion
puts the starting surface in the same basis. The step changes heights
only. The vertex, midpoint, normal, section, comb, stripe and
whole-triangle checks still decide whether to keep the result.

On the pinned Carrera, only paint face 106 changed. Three simple U knots
took the net from 8 × 8 to 11 × 8 with C4 continuity inside the face.
After STEP readback the centre RMS distance fell from 0.33732 to
0.33661 mm and the triangle bound from 1.58371 to 1.57982 mm.
On grids 72, 143, 216, 285 and 427, peak comb rate fell 0.17–0.20%
and variation energy fell 0.146–0.153%. Of 14,113 local samples,
3,942 moved farther from the mesh by up to 0.00569 mm.

Across 2,268 matched lights and views, reflection field RMS fell 0.103%
and peak fell 0.083%. Both fell in all 828 principal-view readings.
At 15° tilt, 20 RMS readings rose by up to 0.646% and 16 peaks rose
by up to 0.440%. Accepted fairings rose from 108 to 109. The 163
individually A+ open faces still cover 88.68% of selected paint and
glass. Only the separate fixtures test joins.

Across the seven active cuts left unchanged by `71d471fe`, median warm
fairing time rose from 0.900 to 1.200 CPU seconds in ten alternating
pairs. Cut 142 alone took 0.071 → 0.349 seconds. These measurements
exclude search, fitting and export.

### Reusing the position fit for a slope retry

When a slope trial revisits a bisected grid, its position fit uses
the same points, RMS and peak budgets as the earlier trial. Keep the
fitted net and the original net with knots inserted, even if the
position step itself fails a check. At most three such pairs live
within one cut and share its UV samples. The slope solve and all
acceptance checks still run on the new poles.

Against `0589007d`, seven cuts in the disjoint Carrera `--fair` run
revisited a grid, including the rear glass. Their position solves
fell from 58 to 42. Median CPU time for these solves and knot insertion
fell from 184 to 139 ms and total fairing on these cuts from 1.231 to
1.175 s over 24 alternating warm pairs on one logical CPU.
Across all 163 fixed cuts the difference was small. Medians over six
pairs were 12.99 → 12.93 CPU seconds and 13.03 → 13.06 wall seconds,
excluding search and export. All 1,647 trial nets matched in order,
as did the 109 accepted fairings, STEP data and three zebra views.

### Projecting third derivatives during fairing

The four-direction section check now projects each cubic onto the
normal and accumulates the squared rates in one pass. This avoids
building scaled XYZ arrays for each direction. NumPy still computes
the cubes. The check keeps the original multiplication and summation
order and repeats nonfinite results through the array calculation.

Against `00309ed3`, all 1,733,728 signed rates on the disjoint Carrera
cuts matched separate `classa.local` calls bit for bit. Replaying the
500 checks from the same derivatives took 0.502 → 0.385 median CPU
seconds across 12 warm pairs. Peak traced allocation on the largest
call (6,257 sites) fell from 996 to 661 KiB. Compiling the new kernel
on first use took an extra 0.24 CPU seconds.

Fairing all 163 fixed cuts took 16.35 → 16.10 median CPU seconds
across four warm pairs on one logical CPU. The revision was faster in
three pairs. This excludes search and export. The 103 fairings, STEP
geometry, four zebra views and 88.68% coverage of the seven selected
nodes were unchanged. The 163 open faces passed A+ individually.
Only the separate fixtures tested joins.

### Curvature checks on trimmed faces

A cut can end an iso-curve at a knot **inside** the face's UV box.
For example, remove the upper right quarter of a square patch. The
upper horizontal sections end at the middle knot even though the lower
ones continue. At an exact knot hit the comb now checks the local trim
before taking a derivative that could jump. Both the fitting screen
and the report choose the same side. If multiple quadrants remain,
the check keeps as many of the usual right limits as possible. This
does not add samples or resolve cuts below the classifier tolerance.

Compared with `6ca7987f`, six modified Carrera panels exposed six false
A+ grades. Take the central span on each balanced rim fit, normalize
its parameters, and remove the quadrant u > ½, v > ½. Add a displacement
along the central normal of W f(u) max(2v−1, 0)³, with W the central U
chord length. Start f and f′ at zero and linearly interpolate f″ through
0, 1, −1, 1, 0 at eighths up to ½. Continue f″ as either 0 or 2 past
the cut. Both extensions give identical retained geometry. On a 9 × 9
grid the second extension used to hide the third turn in all six
reopened faces. Both extensions now fail on all six, and all twelve
smooth controls (zero f″ up to the cut) still pass. The worst absolute
peak curvature error against OpenCascade D2 on the retained spans
fell from 0.03339 to below 3 × 10⁻¹⁵ mm⁻¹. Use a common size for this
comparison of rates and energies. Automatic box sizes differed by up
to 5.85% between extensions.

The 24 controls took 42.6 vs 77.2 ms for dimensional combs, with
sizes and evaluators prepared. Across the 163 unmodified disjoint
faired cuts at grid 36, the same check took 159.6 vs 140.3 ms with
no clear timing change (24 alternating warm pairs, median CPU time
on one logical CPU). All 163 passed individually and all three
zebra views matched. A fresh uniform interior point per triangle
(seed 790138, weighted by triangle area) gave 0.4341 mm RMS and
1.9894 mm peak on both exports. The 10° limit applies at triangle
centres. At these separate points 83 of 100,107 exceeded 10°, with
a peak of 13.53°.

Automatic stripe scale now uses the retained knot rectangles when the
UV box spans the whole clamped polynomial panel and all trim curves
follow knot lines. The endpoint and control hull boxes must agree with
the boundary of the retained cells, including holes. A derivative bound
charges any rounding to the existing spatial tolerance.
A mixed shell can keep a resolved cut while
using OpenCascade for a small neighbour.

This matters even at an unchanged join. In the two-panel bicubic test,
raising one pole by 10 mm entirely outside the trim used to inflate the
diagonal from 2.236 to 10.253 mm and the stripe jump from 0.569 to 2.610
pitches. Both versions of that shell now pass A+ after STEP readback.

Against `3088af6e`, 16 of the 24 modified Carrera controls above
qualified. The worst diagonal difference against separately segmented
rectangles fell from 8.423 mm to below 0.000000006 mm. The extended
rippled hood measured 144.019 mm instead of 152.442 mm. The eight
glass controls exceeded the UV allowance and kept their original sizes.
All 12 smooth controls passed and all 12 rippled controls failed as
before. Sizing the 16 qualifying faces took 4,424 vs 34 ms (median
CPU time, six alternating warm pairs). The unmodified 163-face export
took 58.8 vs 59.5 seconds in one warm run each. Its STEP data and
three zebra views matched exactly.

Even two spans can hide a peak from the kernel box. On full rectangular
clamped polynomial panels of degree 3–5 with at least C1 continuity,
use the same Bézier hull subdivision below 16 knot cells
as on larger rectangles.

For a full single-span polynomial rectangle the poles already form
one Bézier net. Subdivide it directly, allocating the diagonal
tolerance across both ends of all three axes. A long ridge can
otherwise duplicate the same peak on each split. For each unresolved
signed coordinate, try a direction along the ridge. Normalize it so
its largest component is one. From any interior point at least one
of the two opposite edges on that axis is reachable along this line.
Bound the possible change by the largest absolute control value of
the directional derivative. If this fits the budget, use the remaining
allowance to bound the two edge curves. Otherwise keep the full patch
search. The rectangle check and kernel fallback still apply.

On a degree-11 STEP graph with competing peaks, the measured diagonal
went from 194.190660 to 199.747125 mm. The latter agrees with the
stationary points to within 0.000000034 mm. Across 86 analytic STEP
checks on recognized rectangles, 19 diagonal errors exceeded the
0.0000001 mm tolerance before the change and none did after it.
A separate degree-12 example reopened with four cubic trim curves.
It failed the rectangle check and retained a 0.414 mm error in the
fallback.

The 24 Carrera joins kept identical reports. All 1,440 pairs derived
from the six windows for the interior speed check kept their grades,
curvature measurements and sample sites. On the 240 full pairs without
extra knots the largest diagonal difference from an independent
OpenCascade derivative search rose from 3.58e-9 to 1.10e-8 mm.
For 24 of these pairs with a speed ratio of 128 and a positive edit
5% above the stripe limit, median grading CPU time after STEP import
fell from 665 to 172 ms in a repeat of 24 alternating warm rounds.
The six original networks showed no consistent speedup.

In the bicubic STEP test a 10 mm crown occupies four short knot spans
away from the join. Missing it shortened the diagonal from 130.432 to
130.001 mm. With the crown included the same curvature jump measures
1.0018 stripes instead of 0.9985 and fails the one-stripe limit.
On 12 separate stress cases, take the central span of the first patch
in each Carrera window, cluster seven inserted U knots and move two
middle poles along the normal in either direction. Against a separate
search using OpenCascade first derivatives on each reopened knot cell,
the largest diagonal error fell from 1.155 mm to below 0.000000006 mm.

Against `f4d4605b`, all 24 original Carrera joins retained A+ at six
densities. The largest diagonal change was below 0.000000006 mm.
Default grading of the six loaded windows took 94.3 vs 82.4 ms.
Sizing alone took 19.4 vs 19.6 ms, within timing noise (median CPU
times from 24 alternating warm pairs on one logical CPU). All 163
open body faces kept identical individual reports, excluding time.

A long ridge can defeat the same calculation. Splitting both ways
duplicates the unresolved peak along the ridge until the next set of
children exceeds the memory budget. For full rectangles and knot-aligned
cuts, retry from the retained spans with the best values already attained.
Bisect each signed coordinate patch along the direction with the more
negative second-derivative bound. This only chooses where to split. The
corner and control hull bounds must still agree to the original tolerance.
If the retry also runs out of space or depth, the kernel fallback remains.

In the bicubic STEP test a 10 mm ridge used to pass at 0.9985 stripes
until inserting a knot at its peak, which leaves the surface unchanged.
Both representations now fail at 1.0018 stripes. For a separate test,
extrude one section per Carrera window and raise or lower two pole rows
over clustered knots. Six of the 12 diagonals differed from the independent
OpenCascade search by more than 0.0000001 mm. The largest error fell from
4.6793 mm to below 0.000000012 mm. Sizing those 12 faces took 880.0 vs
52.5 ms against `ecb84a0c` (median CPU times over 24 alternating warm
pairs). Grading the six unedited windows took 82.7 vs 77.1 ms at default
density and 56.7 vs 56.3 ms at 36. All 24 joins retained identical
reports at six densities. The 163 open body faces have no shared edges.

A repeated knot can leave the surface unchanged while allowing different
second derivatives on either side. For quartics and quintics with a C1
knot, extract Bézier spans by knot insertion. During one shell inspection,
axes with the same degree and knot vector can share that matrix. Each
face still uses its own poles and local origin.

Raising the ridge to degree four or five and repeating a knot previously
gave 16 false A+ grades across two knot spacings, two directions and both
face orders. All 16 now fail the stripe test and all 16 flat controls
pass. Repeating a knot on each of the 12 raised and lowered Carrera test
faces restored the same 4.6793 mm error in the previous checker. With
insertion the worst error stayed below 0.000000012 mm.

Against `737fde46`, the six original Carrera windows needed six extraction
matrices instead of 48. All 24 joins kept identical reports at six
densities. In two runs of 24 alternating warm pairs, median CPU time to
size the six loaded shells fell from 29.9 to 19.7 ms and from 20.1 to
16.2 ms. Default grading took 84.0 vs 73.4 ms and 49.1 vs 45.1 ms.
At density 36 the results were mixed, 53.4 vs 59.2 ms and 51.9 vs 48.6 ms.

On a mixed shell, a full polynomial B-spline rectangle outside the
subdivision budget can use a kernel box alongside a resolved ridge.
Group these neighbours so `booleans.box` can skip those whose
pole hulls fit inside the bounds already found. OpenCascade can still
miss a peak on a neighbour that needs a kernel box.
An unresolved crop still prevents this shortcut on an otherwise
rectangular shell.

With a C0 knot or degree six on the neighbouring parabola, the 10 mm
STEP ridge used to pass at 0.9985 stripes. All 32 raised cases now
fail at 1.0018 stripes and all 32 flat controls still pass. Splitting
each of the 12 raised and lowered Carrera test sections in half and
changing only the far half's basis gave 24 mixed shells. Eight exceeded
0.0000001 mm diagonal error against an independent OpenCascade search.
The worst error fell from 4.6793 mm to below 0.000000012 mm. All 24
joins on the six original windows kept identical reports at six densities.

Against `c8e5136e`, sizing the 24 loaded test shells took 2,286 vs 240 ms
(median CPU times over 24 alternating warm pairs). In a separate replay,
default grading of the six original windows took 50.7 vs 51.1 ms.
The extra rectangle checks cost more than they saved on a flat strip
with 99 degree-six neighbours.

Putting the C0 knot or degree six on the ridge itself exposed a second
missed peak. On a shell, sizing needs positions on both sides of a knot
even when the tangents differ. For full multispan polynomial rectangles,
the checker computes the active basis functions in Bernstein form on
each span when tangents can differ or the degree is outside 3–5.
STEP can also store a reversed side as a linear spline. Its full
span must match the exact UV side.
Standalone C0 rectangles still defer to OpenCascade. Triangle deviation
checks still require continuous first derivatives.

After STEP readback all 32 raised cases went from a false A+ at about
0.9985 stripes to a failure at 1.0018. The measured G2 jump stayed the
same. All 32 flat controls passed. With the basis change on the short
spans of the 24 split Carrera test sections, the worst diagonal error
against the independent search fell from 4.6793 mm to below 0.000000012 mm.
The 24 joins on the original six windows kept identical reports at all
six densities.

Against `b7dab4c7`, sizing the 24 loaded test sections took 2,263 vs
147 ms (median CPU times over 24 alternating warm pairs). A separate
replay of default grading on the six original windows took 45.7 vs
44.7 ms, within timing noise. A flat degree-six strip with 193 poles
along its length cost 7.2 vs 9.0 ms over eight pairs.

On a ruled patch the maximum of each coordinate along a ruling lies
at one of its ends. Bisect only across the rulings. On patches with
a quadratic axis and no linear axis, start with directional bisection
to avoid duplicating a ridge along its length.

Testing 11 analytic STEP examples in both axis orientations and both
face orders exposed 44 false A+ grades. All 44 now fail at the expected
1.0018 stripes.
OpenCascade confirmed the peak positions and the same normal curvature
jump at the distant join. The check makes no claim about continuity
inside a face at a C0 knot.

Representing the same transverse section of each raised and lowered
Carrera test panel as linear or quadratic gave identical diagonals
after the change. Against an independent search, the largest error
on the 12 quadratic versions fell from 4.6793 mm to 1.14e-8 mm.
On the 12 linear versions it rose from 3.13e-13 mm to 1.14e-8 mm,
within the existing 1e-7 mm tolerance.
Against `e62c27ee`, sizing the 24 loaded sections took 948.6 vs
72.7 ms (median CPU time over 24 alternating warm pairs). Default
grading of the original six windows took 75.5 vs 74.1 ms. All 24
joins kept identical reports at six densities.

On a rectangular cut through a clamped polynomial B-spline, restrict
each Bernstein extraction to the retained interval. A refitted STEP
edge can leave a narrow strip between a confirmed interior
rectangle and the enclosing box. Bound the coordinate change across
each strip using the derivative poles. Deduct it from the subdivision
budget of `Confusion / sqrt(12)` per signed extremum, since each of
three lengths uses two extrema. For a small excursion outside the knot
domain, intersect the interior rectangle with the support. At distance
`d` beyond an end span, measured in widths of that span, the absolute
Bernstein weights sum to `(1 + 2d)^p` for degree `p`. Multiply the
derivative bound by both axes' factors, including at corners. Check the
whole trim hull even if the reported UV bounds match the knots. Excursions
beyond the classifier tolerance or half an end span, holes and cuts that
exhaust the budget remain outside this shortcut. The grid still uses
the exact trim.

Against `08cfb901`, a 10 mm crown on a cubic with interior knots
`0.25 + arange(5)/1024` and a quadratic upper trim bowed out by
`2^-39` in V changed the reported diagonal from 130.0014 to 130.4317 mm.
The same curvature break at the opposite end went from 0.998475 to
1.001780 stripes. Across 128 reopened analytic STEP joins with both
parameter orders and signs, all 64 false passes became kink failures.
The other 64 retained A+.

For a separate stress test, take the widest knot span in each direction
on each of the 20 reopened Carrera `--joined --polish` faces. Normalize
that patch, insert `p+2` U knots starting at 5/16 with spacing 1/1024
and move the interior poles of the one fully localized row in Y by
±1/8 of the smaller X or Z extent. Bow the top quadratic trim's middle
pole out by `2^-42` in V. Against an independent search on each reopened
span, five of these 40 edited patches exceeded 1e-7 mm diagonal error
before and none after. Worst error fell from 0.8372 to 3.26e-9 mm.
Sizing the 40 loaded faces took 571 vs 67 ms (median wall time over
24 alternating warm pairs). On the five original shells the largest
diagonal difference from the search rose from 2.03e-10 to 5.80e-9 mm.
All seam grades, G0 through G3 measurements and zebra images stayed
the same. The fitted surfaces did not change.

On 30 analytic STEP crops, the worst diagonal error fell from 0.484 mm
to below 7e-10 mm. A missed 10 mm crown had shortened the stripe scale
at a distant join. All 16 crowned variants went from a false A+ at
0.9978 stripes to a failure at 1.0014, with identical G2. All 16 flat
controls retained A+.

Against `d9ad3e31`, the 480 trimmed Carrera pairs above retained their
grades, probe sites and G0 through G3. The largest diagonal discrepancy
against an independent spline search rose from 5.44e-9 to 1.85e-8 mm,
within the 1e-7 mm tolerance. The original 24 joins retained identical
reports at six densities. On 24 positive edits with a 32-fold speed
change, grading the loaded STEP shells took 738 vs 198 ms and 3,185 vs
257 ms with extra knots (median CPU time over 24 alternating warm pairs).
On 24 simple bilinear crops, grading took 22.8 vs 27.0 ms.

On full clamped rational B-spline rectangles, split the weighted
coordinates and weights together. Positive weights keep the surface
in the hull of the projected controls. Compare that hull with attained
corners in millimetres. A single span already supplies the homogeneous
Bézier net. Uneven weights can concentrate a peak near the boundary
even without internal knots. Periodic surfaces and unresolved bounds
still use OpenCascade.

On 16 single-span designs with both height signs, axis orientations
and face orders, 64 of 128 sewn STEP cases incorrectly passed A+.
All 128 now fail at the expected 1.0018 stripes with unchanged G2.
Worst diagonal error fell from 0.3747 mm to 4.78e-9 mm. Another 36
flat or lower ridges kept A+ across three common weight scales.

Splitting the six Carrera windows at their knots and reparameterizing
each cell with weights `2^(i-j)` preserved the shape within 1.65e-12 mm
at 95,256 readback sites. All 360 joins on these 216 rational patches
kept A+ at densities 12 and 36. Against an independent search on the
original surfaces, worst diagonal error rose from 5.28e-11 to 6.49e-9 mm.
Default grading took 1,337 vs 1,129 ms against `b856b982` (median CPU
time over 12 alternating warm pairs on loaded shells). On the original
six windows it took 91.4 vs 91.6 ms over 24 pairs. All 24 original
joins kept identical reports at six densities.

For multiple spans, 11 analytic STEP ridges in both height directions,
axis orientations and face orders exposed 88 false A+ grades. All 88
now fail at 1.0018 stripes with unchanged G2. All 18 flat controls
passed across three weight ratios, three scales and both face orders.

Representing the raised and lowered Carrera sections with transverse
weights `r^j` for `r = 0.5` and `2` preserved their geometry. Against
an independent search in every knot cell, the worst diagonal error
fell from 4.6793 mm to 1.14e-8 mm. Eight of 24 sections exceeded
1e-7 mm before the change and none did afterwards. Sizing those 24
loaded shells took 3,305 vs 75 ms against `dbfa52c6` (median CPU
time over 24 alternating warm pairs).

Reparameterizing both axes of the six intact windows as rational
splines kept all 24 joins at A+ on readback. Sizing took 432 vs
32 ms. The largest diagonal error rose from 4.21e-12 to 3.73e-9 mm.
On the original polynomial windows, default grading took 73.8 vs
74.8 ms and all reports matched at six densities.

For rectangular crops on clamped rational faces, keep just the spans
that overlap the trim. Evaluate the linear factors of the Bernstein
recurrence at the two retained endpoints using the original knots.
This works even when both cuts lie inside one span. Include the trim
interval in the cache key so adjacent pieces can share the same knots
without sharing the wrong control rows.

STEP readback can leave small gaps at UV corners. For a single wire,
assume each gap closes inside the box of its two endpoints, including
the last edge back to the first. When every edge has a spline hull,
combine each chord with its own hull in wire order. Keep the boxes
separate on mixed wires. Write both the edge and gap bounds directly
into arrays grouped by axis. Assign each box to every tied nearest
side in UV. Inset each side independently just past its deepest
assigned box. This covers diagonal gaps and counts a gap already
inside a trim strip only once. Confirm the inner rectangle's centre
is inside. For strips within classifier tolerance, use the conservative
inset test below.

Against `caab8f0b`, computing the inner and outer rectangles with hulls
on the 16 trimmed faces of the five reopened Carrera `--joined --polish`
windows took 5.49 → 4.05 ms of median CPU time per batch (24 alternating
warm pairs, three batches per timing, fresh wire walks). On the 40 edited
patches above, request the same rectangles and then classify grids of
12, 36 and 72 per side on each unchanged face. The number of wire
walks fell from 80 to 40. All 40,800 query sites matched and all
264,960 grid decisions agreed with pointwise OpenCascade.

Timing the entire sizing call on the five loaded shells gave a smaller
gain. The first 24 pairs were inconclusive. A second block of 48 warm
pairs took 29.87 → 27.14 ms of median CPU time per batch. Sizing the 40
edited patches showed no clear change in either block.

Subdivide both rectangles to half the spatial tolerance. On the inner
rectangle use the six attained maxima. On the outer rectangle retain
the projected control hull maximum of each patch when it leaves the
search. These maxima bound the face even when a patch was discarded
before the last split. For each box dimension, add the uncertainties
at its two ends. The Euclidean length of those three sums bounds the
change in the diagonal by the triangle inequality. Defer to OpenCascade
if it exceeds the spatial tolerance. If it exceeds half the tolerance,
tighten the accepted result at pcurve midpoints and at vertices where
both adjacent curves give the same UV position. These samples cannot
turn a failed bound into a pass.

On 24 reopened analytic crops, seven diagonal errors exceeded 1e-7 mm
before the change and none did afterwards. A 16 mm peak at u = 1/97
previously measured 4.137 mm. In both face orders the corrected scale
changed a false A pass at 0.9962 stripes to a failure at 1.0082,
with unchanged curvature.

Split one quintic cell from each of the four passing joined Carrera
windows. Use weights `2^i`, `2^-i`, `2^j` or `2^-j`, crop across
the other axis and repeat with and without knot insertion. One of
32 test shells was invalid after STEP readback and excluded. All 31
valid shells kept A+. The new bounds resolved both faces on 25 shells.
The remaining six used the kernel and set the worst diagonal error
of 6.81e-8 mm against a separate search on the original surfaces.

Against `28e4239b`, sizing all 31 loaded shells took 642 vs 424 ms
and full A+ grading took 840 vs 606 ms (median wall times over 16
alternating warm pairs on one CPU). Grading the five original shells
took 65.3 vs 66.9 ms over 24 pairs, within timing noise. All 60
original grade comparisons matched.

Against `910950be`, bounding each corner locally resolved both faces
on all 31 valid crops, up from 25. All kept A+. The worst diagonal
error fell from 6.81e-8 to 6.92e-9 mm, though two individual errors
rose. On the same loaded shells, sizing took 466 vs 134 ms and full
A+ grading took 658 vs 318 ms (16 alternating warm pairs, one CPU).
The five original shells took 56.9 vs 58.3 ms to grade over 24 pairs,
within timing noise. All 60 grade reports and four zebra renders matched.

For a wider check, give one quintic cell from each of the four passing
windows a rising, falling, bowed or arched top trim. Use depths
`2^-33`, `2^-31`, `2^-30` and `2^-29` in both parameter orientations,
with and without knot insertion. Against `564a76ec` the hull bounds
resolved 112 of 256 trims in memory, up from 84. Diagonal errors above
1e-7 mm fell from 40 to 36 against an independent search on the original
polynomial sheets.

After STEP transfer the same test resolved 82 faces, up from 62.
All 42 errors above tolerance remained on kernel fallbacks, with the
worst at 1.31e-6 mm. The 20 newly resolved faces were already accurate
to 2.65e-12 mm. Sizing all 256 reopened faces took 6.74 vs 5.62 s
(median wall times over eight alternating warm pairs on one CPU).
Grading the five original windows took 83.6 vs 84.0 ms over 24 pairs.
All 60 original reports and four zebra renders matched.
On the 31 earlier crops, sizing took 140 vs 161 ms and grading took
416 vs 418 ms. Both paired 95% bootstrap intervals included zero
change (16 pairs).

For a grade check, slope the left edge of the 16 mm analytic peak by
`2^-24/(72*32)` in U. After STEP transfer the previous box missed the
peak and gave a 131.671321 mm diagonal. The hull check recovered
132.618455 mm, moving the jump from 0.9975 to 1.0047 stripes at the
same curvature difference. Across four weight progressions, two trim
depths, three peak heights and both face orders, 46 of 48 reopened
shells retained the join. False passes fell from ten to zero on those
46. Sloping the top edge instead gave a wider UV hull after transfer
and left 12 false passes on fallbacks. The wider trim check below
addresses these.

On a reversed STEP side the edge can extend beyond the knots of its
2D spline. For a single nonrational linear span the actual endpoints
still enclose the whole segment. Include them in the outer UV box for
sizing even when OpenCascade's bounds omit the extension. Reject any
expansion beyond the classifier tolerance or the surface domain.
Keep the same corner checks, diagonal uncertainty bound and comb
classification rules.

Against `80c801d2`, the worst diagonal error on the 640 analytic
joins fell from 1.03e−6 to 1.47e−9 mm. Two further tests placed the
diagonal four spatial tolerances either side of the one-stripe cutoff.
The corrected scale removed one false rejection and retained the
failure above the limit. Sampled curvature stayed unchanged.

Split a quintic cell from each of six Carrera windows at mid-V. Apply
weights `2^i` or `4^i`, optionally insert a midpoint knot and trim U to
[0.0625, 0.9375], [0.075, 0.95] or [0.2, 0.9]. Reverse U and exchange
axes on the second half. Reopen both face orders. Both faces resolved
on 38 of 144 joins before the change and all 144 afterwards. Against
independent subdivision of the original polynomial cells, six diagonal
errors exceeded 1e−7 mm before and none afterwards. Peak error fell
from 2.36e−7 to 1.18e−9 mm. Errors rose on 19 joins by at most
1.18e−9 mm. All 144 kept A+.

Sizing the 144 loaded shells took 1,431 vs 651 ms and full A+ grading
took 2,132 vs 1,632 ms (median CPU times over 16 alternating warm pairs
on one CPU). Grading the six original windows took 78.9 vs 79.0 ms over
24 pairs, within timing noise. Their 24 joins retained identical reports
at six densities.

**Wider rational trims.** STEP can refit a sloped line as a cubic
with small oscillations. When the inset exceeds classifier tolerance,
require a retained inner rectangle and a classifier that excludes the
point at infinity. On an all-spline wire, group each endpoint pair
with its control hull so the chord and bow cannot exclude opposite
sides. Keep the existing gap and support checks.

Extract Bézier spans on the actual pcurve interval. Split spans whose
control hulls can still enlarge the UV box of attained points. Retain
the last hull even when a split rounds back to an endpoint. Use this
enclosure for the outer rectangle and evaluate the surface at the
attained UV extrema and edge midpoints. At a corner credit only the
signed height reached by both incident edges. The same 1e-7 mm
diagonal uncertainty test must still pass. A tilted surface can have
its largest height at a discarded UV corner, in which case even the
tight UV box may require a fallback.

Against `46d1e21e`, all 48 reopened sloped-top joins resolved, up from
12. Solving the V derivative on every imported pcurve span independently
gave a worst diagonal error of 5.54e-10 mm, down from 1.026 mm. All
12 false passes became failures with unchanged G2 and no false
rejections. On 1,056 synthetic trims, 454 resolved, up from 403.

On the 256 asymmetric Carrera trims above, coverage rose from 112 to
173 before export and from 82 to 176 on readback. Before export,
the count of diagonal errors above tolerance fell from 36 to 20.
For the reopened faces, verify that every Cartesian coordinate is
monotone in at least one parameter using the rational derivative
numerator on every Bézier patch. Then search each imported boundary
with OpenCascade derivatives, bracketing roots separately on each knot
span. Doubling the search density changed extrema by at most 1.37e-12 mm.
Against this reference, errors above tolerance fell from 74 to 35,
all remaining on fallbacks. The largest remained 1.31e-6 mm.

The original polynomial trim is a different reference. STEP transfer
itself moved 48 diagonals by more than tolerance. Against the original
design the count above tolerance rose from 42 to 45. Inspection follows
the imported surface and does not change the export.

Sizing all 256 reopened trims took 6.12 vs 3.85 s (median wall times
over eight alternating warm pairs on one CPU, excluding STEP loading).
All eight pairs were faster. The median paired reduction was 37.7%.
The 60 grade reports and four zebra renders on the original windows
matched exactly.

**A corner outside the trim.** The largest U and V can occur at
different places on the rim. The outer rectangle combines them and
can put its highest point outside the face. For a wide trim that
fails the diagonal test, check each signed coordinate separately.
Let `b` be the attained height and `Q = N − b W` the homogeneous
excess for the signed coordinate `N/W`. Proceed only when exactly
one Bézier coefficient of Q across all spans is positive and it is
at an outer corner.

Measure x and y from that corner into its span, scaled to [0,1].
Divide both Q and W by the corner basis `(1−x)^p (1−y)^q`. The
denominator is at least `W00`. Dropping nonpositive terms beyond
the two nearest neighbours and using `x/(1−x) ≥ x` gives the bound

    max(0, N/W − b) ≤ max(0, Q00 + p Q10 x + q Q01 y) / W00.

The bound extends to the opposite edges by continuity. Other spans
cannot exceed b. Maximize the affine expression over the whole
trim boundary using paired UV poles, line endpoints and every corner
of each gap box. This also bounds the interior, even if some boundary
points are outside the corner span. Tighten only the corresponding
signed gap and repeat the same diagonal test. Narrow cuts keep the
classifier tolerance safeguards.

Against `1aee3df8`, the 256 asymmetric Carrera trims above went from
173 to 176 resolved before export and from 176 to 195 after STEP
readback. Using the independent imported boundary search, diagonal
errors over 1e-7 mm fell from 35 to 19. The 16 corrections were on
the hood. The largest remaining error was still 1.31e-6 mm on a
kernel fallback. Against the original design, misses rose from 45 to
61 as the checker followed the refitted curves. The 48 transfer
shifts over tolerance were unchanged. On the 1,056 synthetic trims,
the number resolved rose from 454 to 547, all within tolerance.

Median sizing time for the 256 reopened faces fell from 3.61 to
2.75 s over eight alternating warm pairs on one CPU, excluding STEP
loading. All eight improved, with a median paired reduction of 20.9%.
The original windows' 60 grade reports and four zebra images matched.

**Constraining the kernel fallback.** One uncertain side can force a
kernel estimate for the whole crop. On some reopened roof trims the
uncertainty was mostly in Z, yet OpenCascade placed the minimum Y
outside even the enclosing rectangle's surface bounds.

When the diagonal test fails but the two enclosures are available,
keep the kernel call. Check that the infinite point is outside the
wire. Remove the kernel padding in the local face frame and clamp
each of the six signed heights to its own interval. The lower end is
attained on the retained face. The upper end comes from the outer
hull, tightened where possible by the corner bound. The first version
used attained rim points on a narrow strip only when a kernel estimate
fell more than 1e-7 mm below its upper bound. This step cannot turn
a failed narrow inset test into a certified result.
Combine faces before restoring the padding once per side.

Against `0b868555`, the same 61 of 256 reopened Carrera trims needed
the kernel. The independent boundary search found 22 signed heights
over tolerance before clamping and none afterwards. Diagonal errors
above 1e-7 mm fell from 19 to zero, with the worst falling from
1.31e-6 to 4.31e-8 mm. Before export the count fell from 20 to zero.
Comparing the reopened measurements to the original design instead
gave 61 to 48 misses. STEP transfer itself still moved 48 diagonals
over tolerance. On the 1,056 synthetic trims, 42 fallback diagonals
remained over tolerance. Errors on different sides can cancel, so
improving individual bounds does not guarantee a better diagonal.

Median warm wall time for all 256 reopened trims was 2.62 vs 2.77 s
over eight alternating pairs on one CPU, excluding STEP loading.
Repeating after other test jobs finished gave 2.61 vs 2.64 s. Median
paired changes were +4.2% and +3.2%, with three faster pairs in each
run. The original 60 grade reports and four zebra renders matched.

**Narrow cuts on tilted surfaces.** A kernel estimate at the top of
its interval can still include a corner outside the trim. For example,
on a tilted plane with `Z = X/2 + Y`, a sloping top edge can put the
largest X and Y at opposite ends. Combining them overstates Z.

When the narrow inset fails, keep the kernel call and use the attained
rim heights regardless of the estimate. Apply the isolated corner
bound above to the original outer rectangle and its Bézier nets.
Preserve the full box of each UV gap. A plausible estimate inside the
remaining interval stays unchanged.

Against `07d7caa4`, the 1,056 synthetic trims still had 547 resolved
diagonals. Errors over 1e-7 mm fell from 42 to eight, with the worst
falling from 3.46e-6 to 7.82e-7 mm. Five remaining cases assume a
straight closure across a diagonal gap and three have arched edges.
No new misses appeared.

On the 256 reopened Carrera trims the same 61 needed the kernel.
Against the independent imported boundary search, the largest diagonal
error fell from 4.31e-8 to 2.92e-8 mm. One hood trim accounted for the
meaningful change. Its refitted top edge reached an X maximum between
knots. Following that peak moved the diagonal 4.31e-8 mm farther from
the original design. Both versions had zero misses against readback
and 48 against the design. The original 60 grade reports and four
zebra images matched.

Median warm wall time for the 256 faces rose from 2.79 to 2.85 s
over eight alternating pairs on one CPU, excluding STEP loading.
The median paired increase was 1.7% overall and 0.8% on the 61
fallbacks timed separately.

**Enclosed cuts in a shell.** A trim can need a kernel estimate in
isolation yet have no effect on the shell diagonal. Keep its six
intervals in the local face frame until the other panels have been
measured. Translate the upper bounds into the first panel's frame.
For each signed axis, visit the remaining candidates in descending
order of that bound. Stop on that axis when even the largest remaining
bound cannot extend the box. A single kernel call supplies all six
coordinates, clipped in the original local frame. This gives the same
maxima as querying every cut, including when the highest control hull
belongs to a face that falls short of a neighbour.

Against `3458c7c4`, split each of the four reparameterized Carrera
cells above into eight strips of equal U width from 1/8 to 7/8.
Keep V ≥ 1/4 and alternate the top endpoints between 3/4 and
3/4 − 2⁻³⁰. Sew at 1e-6 mm and reopen full-precision STEP. Both axis
orders and both knot and weight layouts give 16 connected shells with
112 joins. Individual crop box calls fell from 96 to 37 before export
and 82 to 32 after readback. All shell sizes and all 16 reopened A+
reports matched exactly apart from timing. Searching each imported
boundary independently gave a worst diagonal error of 2.92e-8 mm.

Over eight alternating warm pairs on one CPU excluding STEP loading,
median sizing time for the 16 reopened shells fell from 1.274 to
0.681 s. Grading at 12 samples with comb refinement to 36 fell from
2.928 to 2.520 s. Median paired reductions were 45.7% and 17.9%.
The benefit depends on having redundant kernel calls. A single face
still uses its original fallback, and a shell whose cuts all set
limits pays the ordering cost without saving a call.

**Rational rims outside the knot range.** A refitted STEP edge can
have UV poles just beyond the surface even when the reported bounds
match the knots. For a single near-rectangular wire, bound the rim
with its control hulls and extract a rectangle known to lie inside.
Measure the uncovered strips in widths of the retained end spans.
For distance `d`, degree `p` and adjacent weight ratio at most `r`
going inwards, the sum of absolute Bernstein contributions relative
to the end term is at most `(1 + d r)^p`. Multiply the bounds for
both axes and subtract one to get the tail `T`. When `T < 1`, expand
each side by at most `T/(1−T)` times the pole range on that axis.
Charge both sides to the diagonal budget. If the bound is too wide,
constrain the kernel estimate to the resulting interval.

Against `0d0f1297`, repeat the transverse speed test on six Carrera
cells with endpoints 1/8 and R/8 in both orders for R = 32 and 128.
On 240 reopened pairs, a separate homogeneous spline search along
the trims and across the faces found 93 → 10 diagonal differences
above 1e−7 mm. The largest fell from 0.02594 to 0.00000855 mm.
All ten remaining misses used kernel estimates. The earlier OpenCascade
D1 search still disagreed in 134 → 129 cases, including one new
disagreement where the nominal corner and pole boxes both supported
the new size. On 32 planes and parabolic panels with known extrema,
misses fell from 12 to zero.

All 96 manufactured breaks and 144 control grades stayed unchanged.
For 24 smooth pairs without extra knots, default inspection took
378 → 166 ms (median CPU time over 24 alternating warm pairs after
STEP import). On the six original networks the median paired change
was +0.4%, inconclusive. All 24 original joins retained A+.

**Tighter bounds for overhanging rims.** A small extension in V can
leave the X range unchanged even on a very wide panel. If the pole
range estimate above exhausts the budget, extend the homogeneous end
spans to cover the outer rectangle. For a left extension of `d` span
widths keep the right child of a de Casteljau split at `−d`. Reverse
for the other end, dividing its extension by `1+d` if both ends share
a span. Use positive-weight hulls to tighten each of the six upper
bounds. Only the inner rectangle supplies attained values. Skip the
kernel estimate if the norm of the three remaining width uncertainties
is at most 1e−7 mm. The original bound still applies if subdivision
exceeds its work limit or the extended weights lose positivity.

Against `5d636059`, use the four passing `--joined --polish` Carrera
windows. Split the widest cell on the first face halfway across V.
On the second half vary transverse speed linearly from 1/8 to R/8 or
the reverse, R = 32 or 128. Include smooth pairs and the ±0.95 and
±1.05 stripe edits two rows in, with and without U knots at 1/4 and
3/4. After STEP transfer, 11 of 12 uncertain panels resolved. Across
all 160 pairs the largest diagonal error against a separate homogeneous
spline search fell from 3.34e−5 to 7.97e−8 mm. Five errors exceeded
1e−7 mm before and none after. All 64 breaks and 96 control grades
stayed unchanged.

The search refined extrema along the imported pcurves and in the
interior. Doubling the grid density left the measured bounds unchanged.
The separate OpenCascade D1 search still disagreed on 80 pairs, down
from 81. At the largest sampled position discrepancy per pair, 70-digit
de Boor evaluation agreed with the homogeneous sums and OpenCascade
`Value` within 1.2e−12 mm. D1 positions differed by up to 0.0251 mm.
On 72 additional planes and parabolic cylinders with both opposite
rims bowed out, 32 resolved without the kernel. Both versions still
underestimated 12 knot-split, 1,000 mm tall cases by up to 0.0001811 mm.

Over 24 alternating warm pairs on one CPU, detailed inspection of 16
smooth pairs without inserted knots took 355 → 216 ms median CPU time
after import. Changes for the split set and the original five networks
were inconclusive. The four original zebra images matched byte for byte.

**Peaks between rim vertices.** On a split rational sheet the kernel
box can stop at the last knot even if the pcurve bows past it. When
the pole range bound runs out of budget, refine the pcurve extrema.
Use the tighter UV rectangle only when it encloses the retained region
and lies inside the original hull. Measure each corner distance from
the extended span endpoint. The corner test can then exclude a high
corner of the rectangle that the curve never reaches.

For unresolved sides, evaluate the rim on the homogeneous surface,
including the midpoint and the UV extrema. Where the kernel covers
the inner rectangle to within its precision, raise its estimate to at
least the attained rim height, subject to the upper bound. On a side
where even that rectangle contradicts the kernel, keep the original
clamp. The new samples do not certify the remaining interval.

Against `e4bf116a`, the 12 diagonal misses above on the 72 analytic
cases fell to zero. The largest error fell from 1.81e−4 to 1.43e−10 mm.
For a separate test use the full widest cell on the first face of each
of the four passing reopened networks. In memory, reparameterize one
axis with geometric weight ratios 2, 8 and 16 in both directions and
the other with ratio 2. Bow the fast rim or both opposite rims outward
by moving the middle UV pole of a quadratic by 2⁻³¹. Try both axes
with and without U knots at 1/4, 1/2 and 3/4 and V knots at 1/8 and 3/4.

An independent homogeneous search along the pcurves checked the
extrema on all 192 faces. The original charts agreed with the mapped
positions within 4.7e−13 mm at 105,408 sites. Diagonal errors above
1e−7 mm fell from 152 to zero, with a maximum of 4.67e−8 mm after
the change. Boxes with an individual side outside tolerance fell from
172 to two. Both remaining errors were on the rear panel's maximum Y,
by up to 2.01e−7 mm. At ratio 16, sizing the 16 faces with the fast
end at zero and both rims bowed took 1.52 → 1.44 s median CPU time
over 12 alternating warm pairs. The paired timing change was inconclusive.

On the 160 reopened pairs above, the largest diagonal difference
against the homogeneous search fell from 7.97e−8 to 3.30e−8 mm. All
grades held. Rim refinement costs extra work when the pole bound is
loose. Over 24 alternating warm pairs, median CPU time on 16 smooth
pairs rose from 346 to 412 ms without inserted knots and from 254 to
340 ms with knots. The five original networks took 81 to 80 ms. All
three paired timing intervals included zero change.

**Straight trim loops beyond the knots.** If a wire consists of lines
or two-pole splines and every pair of adjacent UV endpoints coincides,
its corners and segment midpoints lie on the rim. Compare their signed
heights and the inner rectangle with the same outer bounds. Count any
numerical overshoot in the remaining diagonal uncertainty. Skip the
kernel only when that uncertainty fits the existing budget. Bowed
trims and gaps keep the preceding checks.

Against `894ec72d`, this saved one of two kernel box calls on three
of the 240 reopened Carrera pairs. Grading those three pairs took
256 → 69 ms median CPU time over 24 alternating warm pairs after STEP
import, then 152 → 32 ms on repeat. Sizing all 240 pairs took
746 → 662 ms in the repeat. The six original networks showed no
consistent speed change. The door size held. The two roof diagonal
errors against the independent spline search rose from at most
2.58e−10 to below 4.17e−9 mm.
The maximum over all 240 stayed at 5.52e−8 mm. The separate OpenCascade
D1 search still disagreed on 121 cases. All grades held, including
the 96 over-limit failures and 24 A+ joins on the original networks.

All 80 analytic saddle diagonals stayed within 1e−7 mm. On 64 saddles
with unequal extensions, all 64 kernel estimates became unnecessary.
All 16 controls with adjacent bowed edges retained the kernel.

**Peaks inside a trim edge.** A bowed rim can miss the peak of the
outer rectangle between two corners. When just one outer edge pole
exceeds the attained height, test a ceiling one signed allowance
(`tol / sqrt(12)`) above it. In local coordinates with x pointing
inward, find a line `x >= c - m*y` supporting the trim poles and UV
gap boxes. For homogeneous excess Q over the ceiling, only row zero
can be positive. Divide by `(1-x)^p` and drop the nonpositive terms
beyond row one. Since `x/(1-x) >= x`, it suffices to prove
`Q0(y) + p*(c-m*y)*Q1(y) <= 0` across the span. At x = 1 the last
row suffices. Keep the previous bound if neither end gives a proof.

Against `11c7177b`, the two remaining side errors above 1e−7 mm on
the 192 quadratic trims fell to zero. Repeat with ratios 16 across
the rim and 2 along it and cubic control offsets in units of 2⁻³⁰.
Use interior (position, offset) pairs (1/4, 1) and (5/8, 1/8),
their reflection along the rim, or (1/4, 1/4) and (3/4, 1/2) on
both rims. For split variants insert U knots at 1/8, 3/8 and 7/8
and V knots at 1/4 and 5/8. Three of these 96 faces exceeded the
side tolerance before and none after. Across all 288 in-memory
variants the worst side error fell from 2.02e−7 to 3.21e−8 mm.
All diagonals already passed.

Export the five affected rear variants and their knot-inserted
counterparts at full precision and measure the reopened trims again.
Side misses fell from six to five. Four faces still used the kernel
and missed the diagonal tolerance. On the five affected faces before
this second transfer, median sizing CPU time rose from 167 to 174 ms
over 24 alternating warm pairs. An isolated 32-pair repeat measured
165 to 193 ms, with a paired change of +5.6% and an interval spanning
zero. The five original networks retained their grades and zebras.

**Refitted rims outside the knots.** A STEP spline can leave the
support and return between endpoints even when the reported UV bounds
match the knots. For a nearly full rational face, keep the endpoint
and gap checks but include the whole spline hull in the denominator
test. A wider strip must cross a support boundary on that axis. Require
the inner rectangle to retain both end spans and the refined rim box
to enclose it. On a closed loop with a measured excursion beyond UV
tolerance, skip the kernel only if the remaining width uncertainties
fit the diagonal budget. Otherwise keep the constrained estimate.

Against `ba42abb9`, repeat the ten rear transfers above. Across all
four windows also transfer straight rims, one or two quadratic bows
and the paired cubic bows, at ratios 16 across and 2 along. Use both
axes, both fast ends and both knot choices, counting the six shared
rear cases once. Search the reopened surfaces and trims independently
of the sizing code. On the 122 additional cases, direct composition
with the original charts agreed within 1.62e−11 mm. Transfer itself
moved some extrema by up to 1.96e−6 mm.

Across 132 faces, diagonal errors above 1e−7 mm fell from 16 to zero
and boxes with any side above tolerance from 19 to one. The largest
diagonal error fell from 6.55e−7 to 5.06e−8 mm. A rear maximum Y
still missed by 1.37e−7 mm. Of 26 previously unconstrained cases, six
skipped the kernel and 20 kept a bounded estimate. Median paired CPU
time for sizing the four affected rear cases rose 24% over 24 warm
pairs. For the other 22 it fell 26% over 16 pairs. A repeat measured
+18% and −16% respectively. Grading the five original networks showed
no clear timing change. Their grades and zebra images matched.

**Edge peaks above the inset rectangle.** The rim can genuinely rise
above the trial height even when the outer rectangle overstates the
peak. For the isolated edge pole above, the scaled homogeneous
denominator is at least the positive edge weight polynomial W0(y).
Bound the excess above the trial height by the positive part of
`(Q0(y) + p*(c-m*y)*Q1(y)) / W0(y)`. Elevate W0 to degree q+1 and
bisect both polynomials together. Follow the higher child and keep
the other child's upper bound. Only the upper limit of the signed
interval changes. A maximum of the auxiliary curve need not occur
on the trim.

Against `5d7209ea`, complete the 132 transfers above with both
single cubic bows on the other combinations of window, axis and
fast end, with and without knots. Across all 192 reopened faces the
last rear maximum Y error fell from 1.37e−7 to 4.07e−9 mm. Five
diagonals improved. No side or diagonal error increased. The largest
side error was 5.98e−8 mm or less. Composing the imported trim pieces
with the original charts agreed with the independent spline search
within 1.69e−11 mm. On the 59 faces reaching the edge test, replaying
just the peak bounds took 24.5 → 26.8 ms median CPU time over 96
alternating warm pairs, a median paired increase of 8.1%.

For a separate check, use the oscillating cubic in the regression
test with transverse ratios 2, 4 and 16, along-edge ratios 1/4, 1,
2 and 4, and peak parameters 1/1024, 1/4, 3/4 and 1−1/1024.
Try both signs of Z, both axes and both knot choices. Of 384 bounds,
136 tightened. The estimated boxes still missed 144 side and 112
diagonal tolerances, all at the two interior quarter positions.
The supporting line can be loose there, and a tighter ceiling alone
cannot recover an underestimated peak.

**Local bounds on oscillating rims.** When every pole above the trial
height belongs to one outer row, bisect that row along the edge and
the clipped Bézier spans of the trim in their own parameters. For
each interval in the edge coordinate, take the smallest inward x
over all overlapping trim hulls, straight edge boxes and UV gap boxes.
An outward ray from any retained point must meet one of those boxes
or hulls. Use that lower bound for x in the row inequality above.
This works even if the curve doubles back along the edge.

Measure actual trim midpoints in space. Discard an interval only when
its upper bound lies within the signed allowance of the best attained
height. Once all intervals are covered, the height can constrain even
a kernel estimate that missed the inset rectangle. The corner bound
can certify a height the same way. Keep the previous estimate inside
the resulting interval. Mixed trim degrees in the span, an unresolved
bound or the workspace limit leave the local refinement unused.

Against `0047b625`, the 384 cases above had zero side or diagonal
misses at 1e−7 mm. Across the 192 second STEP transfers, seven side
and seven diagonal errors decreased and none increased. The largest
side error fell from 5.97e−8 to 5.82e−8 mm.

For an independent check, take the same four reopened Carrera cells
with transverse speed ratio 16 and tangent ratio 2. Offset the cubic
controls at 1/4 and 3/4 by opposite amounts of 2⁻³¹ in the transverse
coordinate. Vary both orders, axes, fast ends and knot choices. Draw
one uniform parameter per case with Python `Random(3141592653)`.
Rotate the cell so a local maximum in the first coordinate occurs at
that parameter. Keep cases where another point wins globally. Check
the rim search against direct homogeneous composition before scoring.
These rotations and trims are in memory. One of 64 placements failed
OpenCascade validity. On the other 63, side misses fell from 40 to
zero and diagonal misses from 24 to zero. One windshield upper bound
still exceeded the measured peak by 1.36e−7 mm.

On eight oblique cells from a separate fixed-parameter run, computing
the bounds cost 51% more CPU time over 32 alternating warm pairs.
Public sizing including the kernel took 1285 → 1301 ms median per
batch over 16 pairs, with a paired change of −3% and a 95% interval
from −21% to +12%. The five original joined windows did not enter
the refinement and kept identical grades and zebra images.

**Peaks across knot spans.** Inserting a knot at a stationary point
can put both copies of the same high pole above the trial height.
Other contenders can lie several spans away. Group the outer row
across the whole edge and check that it accounts for every pole
above the trial. Each active span has its own tangent interval but
the same inward coordinate. Keep trim hulls that touch either end
of any active interval. Subdivide all contenders against one attained
height. If even one remains unresolved, keep the previous bounds.
The support line shortcut still applies to a single active span.

Against `d28e54ee`, the windshield case above tightened from
1.36e−7 to 2.89e−8 mm of slack with no change to its size estimate.
For an independent check, repeat the four-cell experiment with
`Random(1414213562)`. In roof, hood, windshield, rear order, vary
U then V, low then high, unsplit then split in the normal direction,
outward first then inward first. After each uniform trim parameter
t, sample five distinct integers from 1 through 127 excluding 64
and divide by 128. Insert the first two knots into the cubic trim,
the third and its stationary site's tangent coordinate
`3t(1−t)²/4 + 9t²(1−t)/4 + t³` into the surface and, if split,
the last two into the normal direction.

All 64 placements were valid. At 1e−7 mm, faces missing a box side
fell from 41 to zero and diagonal misses from 31 to zero. Worst side
error fell from 9.44e−7 to 2.89e−8 mm. A separate 64 placements with
two random tangent knots kept identical errors, as did the 192 STEP
transfers. Only the original cells passed through STEP in the two
rotation experiments.

On the 64 cells with a knot at the stationary point, computing the
bounds took 719 → 887 ms median CPU time over 12 alternating warm
pairs. On eight of them, sizing including the kernel took
1296 → 1311 ms over 16 pairs. The median paired change was +3.8%
with a 95% bootstrap interval of −9.7% to +14.0%. The five original
joined windows bypassed this calculation.

**Searching active trim intervals.** Bisection and removal preserve
the order of the strips along the edge. A trim hull meets a contiguous
range of those strips, even when gaps separate them. Search the right
ends for the first one at or beyond the hull minimum, and the left
ends for the first one strictly past the hull maximum. This counts a
shared endpoint on both sides. Update inward distances only in that
range. After testing the caps, a prefix count tells whether any strip
in the range survived. Keep the dense comparison without JIT or when
trapping floating point errors. Both paths enforce the same workspace
limit and evaluate the same trim midpoints.

Against `d01ee232`, replay the 80 peak searches from the 64 stationary
knot cases above. Median CPU time fell from 360 to 180 ms over 24
alternating warm pairs. All 62 bounded heights and 18 fallbacks
matched exactly. The 81 searches with random tangent knots took
491 → 239 ms. These timings isolate peak refinement from the rest of
the box calculation and the kernel estimate.

For a separate set of 64 rotations use `Random(1732050807)` and the
same knot draws. Replace the normal split loop with a loop over
tangential control pairs (3/16, 10/16) and (6/16, 13/16). Place the
stationary knot at the cubic's tangent coordinate. Split in the normal
direction when an odd number of V, high end, second pair and inward
first apply. The 83 searches took 265 → 154 ms, a median paired
reduction of 41%. Every peak decision and size matched. Compiling
the new helper with an empty cache took 2.95 CPU seconds in one
fresh process after Numba startup. Loading it from cache in another
took 7 ms. The original joined fits and grades bypass it.

**Choosing the axis of subdivision.** For each active Bézier patch,
scan the projected controls once for the minimum second difference
in each direction. Subtract consecutive first differences before
scaling each minimum by its degree times one less than its degree.
This preserves the U tie break even when expanding the difference
would change the rounding. With floating point traps, nonfinite
differences or JIT disabled, use the original NumPy reductions.
When all patches split the same way, multiply the whole batch by
the subdivision matrix directly. For rational patches the numerator
and weight still share one decision.

Against `14c0b3bf`, repeat the preceding rotation experiment with
`Random(2236067977)` and control pairs (5/32, 21/32) and (11/32, 27/32).
Replay both calls to `_rational_extrema` per cell, one for attained
values and one for enclosing bounds. All 128 results matched exactly.
Median CPU time over 24 alternating warm pairs was 562 → 324 ms.
The median paired reduction was 24%. The 64 stationary-knot cases
and 64 random-knot cases above took 250 → 127 and 819 → 436 ms
respectively, again with identical results. These times exclude trim
refinement, kernel sizing and fitting.

Including trim refinement, the 64 new cells took 1738 → 1505 ms
before kernel sizing. Time both versions back to back on each face,
alternating the order by face and sweep. Over 12 warm sweep pairs
the median paired reduction was 15.6%. After Numba startup, the
first direction scan took 2.20 CPU seconds with an empty cache and
9 ms in a separate process with the populated cache.

**Pruning rational children.** A corner on the last child can rule
out the first child on the same box side. Scan all child corners
before comparing projected hull heights with the attained maxima.
In a second pass, keep the cap of each discarded hull when enclosing
the surface. Move surviving children forward in order, keeping their
numerators, weights and projected controls together. The next split
uses only the retained rows for its workspace check. NumPy still
handles pruning with JIT disabled or floating point traps enabled.

Against `609968bb`, repeat the rotation experiment above with
`Random(2645751311)` and tangential controls (7/32, 19/32) and
(13/32, 25/32). Replay both rational extrema calls on each of the
64 cells for 24 alternating warm pairs. Median CPU time fell from
108 to 66 ms per batch. The median paired reduction was 36.8%.
The stationary-knot and random-knot batches took 136 → 74 and
208 → 137 ms respectively. All 384 results matched exactly.
These times exclude trim refinement and kernel sizing. In a fresh
process after Numba startup, compiling the contiguous and strided
paths took 1.50 and 0.97 CPU seconds. Loading both from cache took
9 ms in another process.

On the 192 second STEP transfers above, 248 of 336 extrema calls
entered subdivision. Replaying all 336 calls took 727 → 393 ms
over 24 warm pairs. The full face bounds, including trim refinement,
took 2521 → 2424 ms over 12 pairs. That difference was inconclusive
under variable CPU load. All measured bounds and sizes matched.

**Pruning trim strips and arcs.** After sampling the trim midpoints,
keep each strip whose cap strictly exceeds the attained excess. Count
survivors at every boundary in the original strip order. Keep an arc
only when the counts at the two ends of its strip range differ. Both
passes move survivors forward in the fresh subdivision buffers. This
preserves gaps and shared endpoints without copying whole arrays at
each split. A shorter view can retain the allocation until the next
split. The workspace checks and dense NumPy fallback are unchanged.

Against `b264a59b`, repeat the rotation study with `Random(3316624790)`
and tangential control pairs (11/32, 17/32) and (15/32, 21/32).
The cubic's tangential speed reaches its minimum at 5/14 or 9/14
before the rational map. On 64 cells, replay the 82 calls to
`_rim_peak` over 24 alternating warm pairs. Median CPU time fell
from 230 to 157 ms per batch. The median paired reduction was 29%.
The stationary-knot and random-knot sets above took 278 → 193 and
465 → 318 ms for 80 and 81 calls respectively. All 193 certified
heights and 50 deferrals matched. After Numba startup, the first
call cost 1.24 CPU seconds with an empty cache and 9 ms in another
process with a populated cache. The five original joined windows
bypass this search.

Export and reopen the 64 new cells at full precision. Compute fresh
references on their actual trim curves. Composing the reopened UV
traces with the rotated polynomial chart agreed with direct spline
evaluation within 1.80e−11 mm. OpenCascade D1 gave side differences
above 1e−7 mm on 20 faces. Putting the steep edge first on a copy
reduced the largest sampled D1 position discrepancy from 2.79e−6
to 1.83e−12 mm. Both revisions kept all side errors below 8.27e−8 mm
against the spline reference.

Whole-batch timings on these readbacks were noisy. With the other
benchmarks idle, pair calls on each input and alternate the order by
input and sweep. The 82 peak searches took 125 → 101 ms over 24
warm pairs, with identical heights and fallback decisions. Including
the other face bounds calculations, the 64 faces took 597 → 566 ms
over 12 pairs. The median paired reduction was 6.0% before kernel
sizing.

**Sizing panels inside STEP compounds.** A detached panel inside a
shell's box can change how STEP groups the faces. On two reopened
compounds the generic box missed a crown, shrinking the diagonal
used to grade reflections. Walking nested shells and compounds with
their accumulated placements and orientations restores the rational
stripe jump from 0.996204 to 1.008247 and the polynomial one from
0.998475 to 1.001357. Both joins now fail as they do on the shells
alone. The measured G2 jumps are unchanged. Any leaf other than a
face defers the whole shape to OpenCascade.

For a rational crop with a locally certified peak, raise the inset
lower bound on that side. Ordinary rim samples cannot do this.
Try the midpoint of each remaining interval, capped at its upper
bound. Skip the kernel only if the rounded estimates lie within
`tol / sqrt(12)` of both endpoints on all six sides. Even when six
different faces set the extrema, each length can then change by at
most twice that allowance, bounding the diagonal change by `tol`.

Against `65939ee0`, repeat the rotation study with `Random(3605551275)`
and tangential control pairs (9/32, 13/32) and (19/32, 23/32). Export
and reopen the 64 cells. Wrap each readback in a nested compound
with a flat panel spanning the middle third of its reference box
in X and Y, one third up in Z. Against independent extrema on the
reopened trims, diagonal errors above 1e−7 mm fell from 44 to one.
The worst error fell from 3.50e−6 to 1.78e−7 mm. The remaining
windshield case still uses the kernel. Every grouped size matched
the corresponding standalone face after the change.

Over six warm pairs alternating order by input and sweep, median CPU
time for `part_size` fell from 10.79 to 2.72 s for the 64 compounds
and from 8.69 to 1.83 s for the faces alone. Kernel calls fell from
64 to nine in both batches. Sizing the five original joined windows
wrapped as compounds cost more, 23.9 to 42.5 ms over 12 warm pairs.
These timings exclude STEP reads and compound construction.

**Edges that extend past their trim knots.** On the remaining
windshield case above, the edge ends at 0.9999999976389046. Its
cubic UV curve ends at 0.9999999976389045. Even that one-float
difference put the edge outside the guarantee of the pole hull.
Adding just the endpoint can still miss a peak on the extension.

For rational overhang sizing, extract the overlapping Bézier spans
and extend the terminal polynomials by de Casteljau. Use these spans
for both the outer box and the refined rim search. At distance `d`
in retained span widths the absolute Bernstein weights sum to
`(1+2d)^p`. Limit amplification of pole errors to one bit. Defer
if the sum exceeds two or there is no overlap. The UV closure,
surface weight and spatial uncertainty checks still apply. Grid
classification never reuses this extended box.

Against `9bc45237`, repeating the 64 transfers above reduced the
windshield diagonal error from 1.78e−7 to 4.81e−9 mm and its worst
side error from 4.18e−7 to 7.80e−9 mm. The other 63 sizes matched.
Median CPU time for that face fell from 519 to 11 ms over 24 warm
pairs. For all 64 faces, alternating order by face and sweep over
eight pairs gave 1.78 → 1.59 s excluding STEP reads.

Repeat with `Random(4123105625)` and tangential control pairs
(21/64, 31/64) and (33/64, 43/64). All 64 reopened sizes matched
and timing showed no clear change. On separate copies advance the
upper parameter of each curved edge one float toward infinity.
This put 59 ends outside the knots. Recompute reference extrema
on the altered curves. Composition with the original polynomial
charts agreed within 1.81e−11 mm. Of 64 valid copies, side misses
above 1e−7 mm fell from 40 to zero and diagonal misses from 28 to
zero. Seven diagonal errors increased by at most 7.47e−9 mm.

**Spline rows on rational trims.** Clamping a cut for the inward
derivative and extracting Bernstein coefficients for the box both
use short de Boor recurrences. With JIT, clamping overwrites rows
from the top down, keeping the next row intact until it is read.
Extraction walks the coefficient square in reverse so each old entry
can feed four destinations in the original summation order. Neither
path subtracts a blend factor from one near a knot. Without JIT or
with floating-point traps enabled, NumPy still computes the rows.

Against `0b8405ae`, time the 16 reopened shells above on one warm
core. With topology and evaluators already built, sampling the 112
joins at 12 regular sites each plus the span probes took 147.5 → 105.8
ms (32 alternating pairs, median paired reduction 27.0%). All 2,634
sites and their pcurve data matched exactly. Full A+ checks took
3.254 → 2.544 s (eight pairs, median paired reduction 11.2%).
All 16 detailed reports matched apart from timing.

On the 195 of 256 individual Carrera trims resolved without a kernel
estimate after STEP transfer, sizing took 914 → 570 ms (24 pairs,
median paired reduction 34.7%). The 61 kernel fallbacks made the
full-set change inconclusive. The five original windows showed no
clear grading speedup. These wall medians exclude import and JIT
compilation. With an empty cache, compiling extraction and both cut
directions after Numba startup took another 1.26 s in one trial.

For oblique cuts, a coordinate can reach its extreme along a trim edge
or inside a partly retained knot span. On clamped C1 polynomial panels
of degree 3–5 with straight UV edges spanning the unit square in both
directions, sizing now bounds the error of linear interpolation along
each edge using second derivatives. In the interior it subdivides
Bézier cells where both partial derivatives can vanish. The classifier
decides a whole cell only when every wire clears it, including holes.
Unresolved trims, excessive UV drift and exhausted subdivision budgets
still defer to OpenCascade.

Against `56a51860`, 161 of the 163 reopened disjoint Carrera faces
qualified. An independent search using OpenCascade derivatives found
902 vertex, 55 edge-interior and nine face-interior extrema. The worst
diagonal error fell from 172.447 mm to below 0.000000025 mm. Face 10
had a missed Y maximum. Face 18 included a discarded extension, which
inflated its grid-143 `cvEnergy` from 681 to 1,349 through the fourth
power of the diagonal. The underlying curvature rates and all individual
grades stayed the same.

Sizing all 163 faces took 2.84 vs 0.72 CPU seconds (six alternating
warm pairs on one logical CPU). The full disjoint search took 66.1 vs
53.3 seconds in one warm run each, with identical STEP data and three
matching zebra views. These separate face grades exclude joins.

On one unchanged face, sizing and both comb grids now share the spline
evaluator, trim geometry and OpenCascade classifier. Each grid still
checks its own sample budget and classifies its own sites. A trial trim
gets its own geometry. On the same 163 reopened faces, running
`check(face, target="A+", grid=36, refine_grid=72, detail=True)` on
each built 163 classifiers vs 492 at `f8724244`. Median CPU time fell
from 1.842 to 1.240 seconds in six alternating warm pairs on one logical
CPU. All reports matched apart from timing. On three fresh nonuniform
grids per face, all 1,620,709 trim decisions agreed with pointwise
OpenCascade queries. The full disjoint search took 65.8 vs 63.6 seconds
in one warm run each, with identical STEP data and three zebra views.

For a shell, `check` shares one evaluator per face across sizing, join
measurements and both comb grids. Sizing still visits every shell child
in order. It reuses an indexed face only if OpenCascade confirms that
the face, placement and orientation all match. The geometry lives for
one inspection. Each grid still classifies and samples its own sites.

Against `e0637934`, reopen the five Carrera `--joined --polish` shells
and run `check(shell, target="A+", crease_deg=180., detail=True)`.
With `refine_grid=36`, spline reads fell from 67 to 20 across the batch.
The five edge samplings and ten comb grids were unchanged. Median wall
time for the five shells fell from 111.2 to 88.6 ms at the default grid
and from 149.4 to 126.8 ms with refinement (32 alternating warm pairs
on one logical CPU, excluding STEP input). At `grid=samples=72`, time
fell from 157.3 to 138.5 ms and peak traced allocations rose from
1,773 to 1,793 KiB. The panel workflow already prepared evaluators
for its two grades and map setup, with no clear timing gain there.
All detailed reports matched apart from timing at grids 12, 36, 72,
101, 211, 256, 307 and 389. The wiper crop still failed on distance.

On regular spline grids, both combs now share one pass over the
derivatives, including curvature rates for dimensional reports. The
trim mask still splits each section at gaps. Uncertain grids use the
directional calculation, including its limits at collapsed edges.

Against `ba840f2b`, screening all 163 reopened faces on grid 143 took
7.41 vs 6.45 CPU seconds and dimensional comb reports with precomputed
sizes took 8.32 vs 6.22. Fairing the same 79 fixed single spans took
21.88 vs 18.98. These are medians of four alternating warm pairs on
one logical CPU. Compiling with an empty cache raised the first grid
143 report on the four-face hood from 3.49 to 6.26 CPU seconds (three
runs per version). The disjoint search reproduced the STEP data and
all three zebra views exactly. Its 163 individual A+ grades exclude
joins. Separately, the six saved four-patch regions retained A+ on
all 24 internal joins.

Compared with `21c2ef43`, the straight trim screen made fewer OpenCascade
queries on every candidate grid, from 5,367,224 to 3,192,309 in total.
All 27,968,265 decisions matched across 4,759 grids. Screening the 163
fixed cuts at grids 12, 36, 72 and 143 took 9.87 vs 7.15 CPU seconds.
Fairing the same cuts took 32.59 vs 30.07 (medians of four warm pairs
on one logical CPU, alternating order by cut and pass). The two full
searches including STEP export and readback took 341.89 vs 372.18 CPU
seconds on different cores under variable load. The STEP data sections
and all three zebra views matched exactly.

Against `2a942232`, sharing a query across a clear V run reduced
OpenCascade probes from 413,388 to 166,263 over 6,422 Carrera grids,
including rejected trials and 206 pointwise fallbacks. All 39,543,673
stations matched fresh pointwise classification. Separately, on the
163 reopened STEP faces, probes fell from 102,681 to 76,321 with
4,412,899 identical decisions. The STEP geometry and four zebra views
were unchanged. The 163 open faces have no graded joins between them.

With the height solver from `1bed8d2b`, screening the 163 fixed cuts
at grids 12, 36, 72 and 143 took 1.963 vs 1.737 CPU seconds (medians
of four warm pairs on one logical CPU, alternating by cut and pass).
Within fairing, straight trim classification fell from 1.018 to 0.674
CPU seconds. Total fairing took 16.491 vs 16.349 with one pair slower.
Single full builds went in opposite directions under varying load
(90.14 vs 87.04 CPU seconds on the original base and 90.52 vs 110.93
with the updated solver). This establishes a screening improvement
only.

For open combs on regular trimmed splines, batch the walks between gaps.
Keep the first stretch with the most turns and count inflections on
each stretch separately. The angular range test can only remove turns,
so it suffices to check the winner with the original NumPy sum. If it
fails, or a stretch exceeds the turn limit before checking for flat
rests, walk the sections individually.

Against `5e74f353`, all 6,345 comb reports matched during the disjoint
search and STEP readback, including rejected candidates. All 163 open
faces retained A+ individually. The exported STEP data and three zebra
views were identical. Reopening eight notched panels with and without
ripples gave the same 112 checks, including the reported turn locations.

Screening the 163 fixed cuts on grids 12, 36, 72 and 143 took 16.58 vs
14.89 CPU seconds. Grid 143 reports on the reopened faces with sizes
precomputed took 7.96 vs 7.44 CPU seconds. Fairing all 163 fixed cuts
took 25.07 vs 23.31 CPU seconds. These are medians of four, six and
four warm pairs respectively, alternating order by face and pass on
one logical CPU. With an empty compiler cache, the first roof screen
took 5.07 vs 6.71 CPU seconds (four fresh processes per version).
The separate full searches took 208.68 vs 352.22 CPU seconds under
different processor loads. Those runs do not establish an end-to-end
speedup.

### Keeping the requested density on each reference comb

With `reference` and no explicit `grid`, `check` applies the
`refine_grid` minimum to each face. Previously the reference noise
allowance in mm replaced the station count after the first face. On two
110 mm planes, 12 stations missed a 10 mm reference wave on the
second plane entirely. At the requested 89 stations the offset test
read 3.28° and failed the unchanged 1° limit.

Against `c6beafa2`, checking six reopened four-face Carrera windows
against their source meshes at minima 12, 33, 65 and 129 matched
separate face readings in 96 of 96 cases, up from 42. At 65, each
window went from 67, 16, 16, 16 stations per axis to 67 on all four
faces. Both windshield ripple readings above 1° fell below the
limit. The other five windows still failed against the mesh.

Median wall time for all six rose from 196 to 384 ms and from 189 to
365 ms on repeat. With a fixed `grid=65`, reports matched and timings
varied (447 to 419 ms, then 365 to 384 ms). Each run used ten alternating
warm pairs on one logical CPU, excluding STEP input and mesh setup.
Releasing each face's grids before sampling the next reduced peak
traced allocations from 24.74 to 19.46 MB for the four-face windshield
at `grid=513` without a reference.

### Skipping exterior samples in curvature combs

The regular spline calculation now skips normals, curvatures and rates
outside a trim. Only retained samples enter the speed bounds, including
the comparison across strips. A retained tangent above kernel resolution
rules out collapse of its entire boundary. Uncertain speeds still use
the directional pole and median checks. Closure still uses the original
endpoints and tangents. Form and reference callbacks keep their full grids.

Against `226b11e4`, eight reopened Carrera faces avoided the directional
fallback at grid 143. On face 124 the largest V tangent was 7,597 mm
per unit parameter on the support and 137 on the retained grid. All
6,691 comb calls in a disjoint `--reselect --fair` search and readback
matched, including rejected trials. On the eight faces, sample each axis
at (i + (3 − √5)/2)/211 for i from 0 to 210. Pointwise OpenCascade
classification agreed at all 356,168 sites. Across the 71,846 retained
sites, the maximum differences against OpenCascade third derivatives
were below 8 × 10⁻¹⁵ mm⁻¹ in curvature and 5 × 10⁻¹⁵ mm⁻² in its rate.

With sizes and evaluators prepared, dimensional reports on all 163
reopened faces took 669 vs 515 ms at grid 143 and 2.35 vs 1.78 s at
grid 285 (median CPU time over 12 and six alternating warm pairs
respectively, one logical CPU, single-threaded BLAS). For the eight
faces alone at grid 143, time fell from 74.1 to 18.5 ms. The extra
compiled variants cost startup time. With empty Numba caches a
grid-72 screen and report on face 124 followed by the same checks
on the first joined roof patch took 4.67 vs 6.20 CPU seconds (four
pairs). The full export took 55.7 vs 55.1 seconds in one warm run
each, too close to claim a speedup. STEP data and all three zebra
views matched. The open faces have no graded joins between them.

### Third derivatives on rational faces

Class A inspection uses the surface grid kernel to divide out the
weights for all ten derivatives through order three. Paired samples
and grids both write separate contiguous XYZ arrays. This keeps
the homogeneous inputs available to repeat the calculation in NumPy
if any result is non-finite. Lower orders, strict floating-point
settings and runs without JIT keep the NumPy recurrence.

Against `81cf3641`, split one cell from each of six Carrera windows
into two rational faces, elevate to degree seven along the join and
reopen the STEP. Grade each smooth pair and a copy with a 1.015-stripe
curvature jump. Detailed A+ checks of those 12 joins took 795 vs 543 ms
at 129 samples and grid 129, and 3.00 vs 2.03 s at 257 for both
(median CPU time over 12 and six alternating warm pairs respectively,
one logical CPU, STEP already loaded). A repeat without concurrent
checks took 462 vs 333 ms and 1.90 vs 1.32 s. With the shared basis
rows from `a521a84a`, the same batches took 446 vs 339 ms and 2.62 vs
1.83 s. Reports matched apart from time. With an empty compiler cache
the first hood check against `81cf3641` took 5.08 vs 5.85 s over four
pairs. Default-density timings varied with processor load.

All 96 over-limit edits in the wider 240-case STEP check still failed
A. All 24 original joins and 360 joins after resegmentation retained
A+. The two hood views matched at every pixel. Separately, the 163
disjoint faces had unchanged reports and no shared edges to grade.
On 800 analytic STEP joins all 48,268 sample sites and grades matched.

### Memory use in dense curvature reports

On a regular polynomial spline, differentiating normal curvature
along a parameter line needs the pure third derivative in that
direction and the first and second derivatives in the two directions.
Defer the two mixed third derivatives until a speed or normal check
requires the general calculation, which handles collapsed boundaries.
Reuse the same tensor factors and one-sided knot limits in either case.
On success, release the higher derivatives before evaluating positions
for closure and marker locations. Rational surfaces keep the full
quotient calculation.

Compare with `3bb4610b` on the five Carrera `--joined --polish`
windows in [RESURFACE.md](RESURFACE.md), including the wiper control.
Build one `classa._Inspection` per reopened STEP, then time all five
calls to `classa.check(item, grid=n, samples=n, target="A+",
detail=True, crease_deg=180.)` together. At n = 389, median CPU time
fell from 700.5 to 503.4 ms over 16 warm pairs alternating order on
one logical CPU with single-threaded BLAS. Median peak allocations
measured separately with `tracemalloc` fell from 78.3 to 45.9 MiB
over four pairs. These figures exclude import and setup, and the
peak excludes untracked native memory.

All 40 detailed reports matched apart from timing at grids 12, 36,
72, 101, 211, 256, 307 and 389. The STEP data and zebra views were
identical. The disjoint trim search with `--reselect --fair` and
readback also matched on all 913 dimensional curvature reports.
There was no clear timing gain at grids 12 or 72 on the windows,
or at grid 143 on the 163 separate trimmed faces. Building all five
windows with one mesh load, fitting, export and checks took 601.4 vs
596.3 ms wall time over 48 warm pairs. The 95% bootstrap interval for
the change (−5.3% to +1.4%) includes zero.

### Dense rational curvature reports

On a dense NURBS grid the checker now evaluates all ten homogeneous
derivatives through order three in strips of complete V rows. Divide
out the weights before applying one-sided trim derivatives. Keep the
scalar comb fields and section ends, then replay the V product and
division for each marker. The strip buffers share the existing 2 MiB
budget, with at least one row. The scalar fields still scale with area.

A change of parameters can give regular curves a large speed range.
For either type of spline, test speeds across the entire retained grid
in each direction. If the maximum gives too loose an upper bound,
use the actual median of retained speeds. Poles and slow sites still
trigger the full directional check. Inspect both outer strips first on
rational faces so a collapsed end can trigger it before the interior.

Against `dc813ab9`, use the four passing [joined polish windows](RESURFACE.md).
Reparameterize each face on the unit square with
`x = rt / (1 + (r−1)t)`, using r = 2 in U and 1/2 in V. Map the knots
by the inverse. For degree p, multiply the weight of pole i by the
product of `1 + (r−1)t` at transformed knots i+1 through i+p on each
axis. Sew at 1e-6 mm, write full-precision STEP and reopen. On 4,096
independent random sites per face the largest position difference
from the original was below 7e-12 mm. All 32 detailed A+ reports at
the eight grids above with 36 edge samples matched apart from time.
On a separate 97 × 89 grid on each face, shift the unit indices by
(√5−1)/2 and √2−1 respectively before dividing by each axis count.
Using OpenCascade D3 and the Weingarten equations gave differences
below 2e-15/mm in curvature and 1e-16/mm² in its arclength derivative.

Time `classa.face_metrics(shape, grid=n)` across all four reopened
shells, including sizing. These are median wall times over 24 warm
pairs alternating order on one logical CPU with single-threaded BLAS.
Peak allocations use one separate `tracemalloc` run per version and
exclude untracked native memory.

| n | Before → after, ms | Peak MiB |
|---:|---:|---:|
| 72 | 103 → 105 | 4.0 → 4.0 |
| 101 | 171 → 95 | 7.7 → 3.2 |
| 211 | 581 → 238 | 33.0 → 6.3 |
| 389 | 2,367 → 934 | 111.2 → 15.7 |

At grid 389 the paired wall time saving was 58.9% (95% interval
57.0–64.8%, resampling adjacent opposite-order pairs together).
At 72 the homogeneous products still fit the budget. Neither that
timing nor the original polynomial windows at 389 showed a clear
change. With milder ratios of 1.25 and 0.8 at grid 211, the four
rational windows took 385 → 225 ms. On a single 12 mm radius rational
sphere octant at 211, the extra checks before the pole fallback
raised median time from 47.8 to 50.0 ms (5.2% paired increase).

### Comparing curvature to a mesh

A single built-in `MeshForm` sees the same positions along both
families of curves. Resolve the triangles once per face grid and
interpolate their normals and curvature tensors once. Project each
unit tangent separately. For a reference, read the signed offsets
from the same triangles. Subclasses, custom offsets and mixed callbacks
keep separate calls. All paths can read each section's arclength
steps from one grid per direction, avoiding a grid product per row.

Against `8e777fc5`, reopen the four passing Carrera `--joined --polish`
windows in [RESURFACE.md](RESURFACE.md). For each window, extend each
side by 0.25 mm and take the first hits from +Y on 128 × 128 evenly
spaced sites including both ends. Split each cell along the diagonal
of increasing X and Z, wind towards +Y and construct `MeshForm(V, F)`.
These auxiliary meshes use separate sites and never enter the fit.

Time `classa.face_metrics(shape, grid=n, size=size, reference=mesh)`
or pass `form=mesh` instead. Supply the shell size and warm the index
before timing. These are median wall times over 16 alternating warm
pairs on one logical CPU with a single BLAS thread. Peak allocations
use a separate `tracemalloc` run and exclude untracked native memory.

| Comparison | Faces | n | Before → after, ms | Peak MiB |
|---|---:|---:|---:|---:|
| Reference | 16 | 12 | 168.3 → 142.3 | 0.17 → 0.17 |
| Form | 16 | 72 | 437.1 → 275.3 | 3.39 → 3.62 |
| Reference | 16 | 72 | 1082.2 → 790.1 | 3.44 → 3.72 |
| Reference, first hood face | 1 | 211 | 298.4 → 171.1 | 28.97 → 28.59 |

At n = 72, reference checks saved 28.1% in paired wall time
(95% interval 24.0–35.2%, resampling adjacent opposite-order pairs).
The field stays live through the second direction. This can raise
peak memory. The ordinary joined fit does not use this comparison.

All 384 face reports matched exactly across the original and rational
charts described above at grids 12, 36, 72 and 101, including a third
case passing just `mesh.__call__` for curvature-only integration.
The unsmoothed reference with no noise allowance still flags ripple
on all 16 faces at 101. The standard A+ grade uses no such reference.
Against a smooth mesh of the original roof cell, both versions passed
a 10 µm, five-cycle sine perturbation and flagged 100 µm after STEP
readback at grids 72, 101 and 143.

### Sharing the two sides of a mirror comparison

For a built-in `MirrorForm` over a built-in `MeshForm`, both curvature
combs visit the same positions on each side of the plane. Find the
closest triangles and interpolate the normals and curvature tensors
once per side. Project each tangent separately, reflecting the vector
about the origin and the position about the specified plane. A
reference also reads signed offsets from those same triangles.
This reduces grid searches per face from eight to two for a reference
and from four to two for a form. Subclasses, custom offsets and mixed
form and reference calls retain their separate evaluations.

Repeat the four-window comparison above against `f19ec51d` with
`mirror = classa.MirrorForm(mesh, [-15, 0, 0], [1, 0, 0])`. The
plane bisects each window, keeping the reflected points inside the
same reference mesh. The fit imposes no symmetry. Use 12 alternating
warm pairs on one logical CPU with one BLAS thread. Median wall
times for `reference=mirror` on 16 faces were 169.3 → 99.8 ms at
grid 12, 489.5 → 250.9 ms at 36 and 1123.6 → 503.9 ms at 72.
At 72 the median paired saving was 54.5% (95% interval 49.3–56.8%,
resampling adjacent opposite-order pairs). Keeping both fields live
raised peak traced memory from 2.27 to 2.82 MiB. Ordinary joined
export does not use the mirror comparison.

All 256 face reports matched exactly for both modes across the two
parameterizations and grids 12, 36, 72 and 101. With no noise
allowance, all 128 raw mirrored reference checks flagged ripple.
For a controlled check, compare the roof cell with the 100 µm wave
against two reflected copies of the smooth reference. At grid 101
the peak turn was 2.947°. Putting the same wave on just the far copy
gave 1.477° and on both copies gave 0.032°. Both revisions flagged
only the first two cases at the existing 1° limit.

### Constructing the reference mesh in batches

`MeshForm` fits curvature in batches by least squares, using six
equations per triangle.
It stores the six independent entries of the area-weighted symmetric
tensor and the area. At shared vertices it still adds all first corners
before all second and third corners to preserve rounding. The median
edge length still includes duplicate edges and spans the entire mesh.
The solve workspace is bounded. The per-face and vertex arrays still
grow with mesh size.

Against `54c618d3`, load the pinned GLB with
`trimesh.load_scene(path, process=False, skip_materials=True).to_mesh()`.
Time `MeshForm(V, F)` on all 652,660 triangles with vertex positions
already scaled to mm and normals inferred. Also construct the four
first-hit meshes above, keeping them all live. For the inspection
row construct each mesh and immediately run the grid 72 reference
check, including the first nearest-triangle lookup. The small mesh
uses the first 32 × 32 roof sites and their 1,922 triangles.

| Work | Pairs | Median wall ms | Peak traced MiB |
|---|---:|---:|---:|
| Full GLB mesh | 12 | 2378.3 → 2164.7 | 625.14 → 79.67 |
| Four reference meshes | 16 | 367.1 → 389.5 | 38.03 → 14.34 |
| Setup and inspection, 16 faces | 16 | 1094.0 → 1088.1 | 30.62 → 20.54 |
| Small roof mesh | 32 | 5.8 → 5.5 | 1.83 → 1.79 |

Use alternating warm pairs and separate allocation tracing as above.
For the full mesh, paired wall time fell by 11.7% (95% interval
6.0–18.5%, resampling adjacent opposite-order pairs together).
All three smaller workloads used less peak memory. Their paired
timing intervals included zero.
Whole-process peak resident memory including imports and input
arrays was 773 → 235 MiB (median of two fresh Linux processes per
version). All vertex normals, shape tensors, triangle centroids and
resolutions matched exactly, as did the 384 reopened face reports.
The ordinary joined fit skips reference mesh construction.

### Assembling the curvature fit from edge projections

In each triangle's tangent frame the shape operator has entries
`[[L, M], [M, N]]`. Write u and v for the three projections of
the edges onto the two frame axes. The six rows for L, M and N are
`[u, v, 0]` followed by `[0, u, v]`. Build the normal equations from
the three-edge products directly. Only the diagonal and right-hand
side for M need six terms. Add their last three products in edge order
because summing two rounded subtotals can change a fitted curvature.
The solver, diagonal penalty and batch size are unchanged.

For each corner, accumulate each component of the normals and
area-weighted tensors with a one-dimensional indexed add. Each
vertex still receives all first corners, then all second corners,
then all third corners. This preserves rounding at shared vertices.

Repeat the four construction measurements above against `d83f708d`.
Use one logical CPU, one BLAS thread and alternating warm pairs.
The paired change is the median of the within-pair time ratios minus
one. The 95% intervals resample adjacent opposite-order pairs.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB mesh | 12 | 1970.7 → 1436.0 | -23.9% | -27.9% to -19.5% |
| Four reference meshes | 16 | 437.8 → 286.5 | -29.2% | -31.6% to -21.3% |
| Setup and inspection, 16 faces | 16 | 941.6 → 832.0 | -11.4% | -13.3% to -9.3% |
| Small roof mesh | 32 | 7.0 → 5.3 | -27.7% | -39.5% to -16.4% |

Peak traced memory on the full mesh stayed at 79.67 MiB. Ordinary
joined export does not construct a reference. All 3,349,305 entries
of the full mesh's vertex tensors, the vertex normals, centroids and
median edge length matched exactly. So did 384 ordinary and 256
mirrored face reports across both STEP parameterizations.

As an independent check, sample 16,384 vertices without replacement
from the assembly using NumPy's default generator with seed 5212.
Use the same normals, solve each incident triangle by SVD with three
extra rows of 1e−6 times the identity, then sum area-weighted tensors
with a sparse incidence matrix. The largest Frobenius difference was
1.03e−10 per mm on the assembly sample and 7.00e−18 per mm over all
65,536 vertices on the four reference meshes.

### Indexing the reference triangles

On its first compiled lookup, `MeshForm` now samples triangles in
batches. Each batch keeps one entry per cell and global face index.
Face indices are disjoint across batches, so a final sort restores
the previous traversal order even at ties. The batch size budgets
for the four centroids of a subdivided triangle. Large triangles can
still require much larger lattices. The finished index is unchanged.

Against `f21b8766`, use the full assembly and four first-hit meshes
above. Construct the meshes before timing. Per mesh, use a fresh
`np.random.default_rng(7207)` to choose 4,096 facet centroids without
replacement and add independent Gaussian noise (σ = 0.1 mm per axis).
Time `mesh._nearest` on those sites. For inspection, run the grid 72
reference check on the 16 accepted faces instead. Clear only
`mesh._grid` before each first lookup or inspection. Keep all four
window meshes live. Alternate order on one CPU after warmup, with
separate allocation tracing as above.

| Work | Pairs | Median wall ms | Peak traced MiB |
|---|---:|---:|---:|
| Full GLB, first lookup | 12 | 4701.3 → 2942.0 | 843.56 → 113.96 |
| Four windows, first lookup | 20 | 281.0 → 245.0 | 30.02 → 20.41 |
| Four windows, first inspection | 16 | 641.8 → 632.2 | 30.34 → 21.77 |
| Four windows, cached lookup | 32 | 38.7 → 42.8 | 0.51 → 0.51 |

The full assembly saved 36.0% in paired wall time (95% interval
27.7–39.6%, resampling adjacent opposite-order pairs together).
First inspections saved 4.8% (0.6–10.2%). Cached queries measured
7.5% slower with an interval spanning zero (−6.3% to +14.6%).
All 1,566,570 entries matched in order. All 384 reference reports
matched, along with the triangle IDs and closest points at 16,384
fresh uniform UV sites per reopened face (seed 4207). The standard
joined fit does not build this index.

### Filling the reference grid in one batch buffer

Classify each triangle once by its radius about the centroid. The
first group needs just the centroid. The second uses the centroids
of four triangles made by joining the side midpoints. For larger
facets reserve room for the bounding lattice and the three sampled
edges, then write only the sites inside the triangle and on its sides.
A zero-length side still gets one point. Reject unrepresentable
sample counts before a negative loop bound can skip a facet.

The compiled loops write directly into the batch's coordinate and
owner arrays. Compute one integer cell and face key per site without
materializing three arrays of cell coordinates. Keep the original
sample order, batch sizes and final face order. In particular, the
first face visited at a tie can determine the offset plane.

Repeat the indexing measurements above against `121d3fc5`, including
4,096 sites per mesh (seed 7207) and the 16 reopened STEP faces at
grid 72. Warm the compiled kernels before timing. Clear only the grid
for first calls. Alternate order on one logical CPU and resample
adjacent pairs of opposite order together for the 95% intervals.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, first lookup | 12 | 2642.6 → 1487.8 | -43.4% | -48.4% to -39.6% |
| Four windows, first lookup | 20 | 314.6 → 244.1 | -20.8% | -30.0% to -12.1% |
| Four windows, first inspection | 16 | 542.6 → 579.0 | +3.6% | -4.5% to +16.9% |
| Full GLB, cached lookup | 32 | 96.0 → 93.5 | -2.3% | -9.2% to +7.8% |
| Four windows, cached lookup | 32 | 44.5 → 45.7 | +5.7% | -2.7% to +17.6% |
| Four windows, cached inspection | 24 | 381.9 → 370.2 | -2.0% | -7.6% to +6.9% |

The full GLB's first lookup peaked at 113.96 → 103.98 MiB traced.
The intervals for full inspections and cached queries span zero.

Compiling the extra loops costs time. For four alternating pairs
in fresh processes, each with its own empty Numba cache, the first
full-car lookup took 9.10 → 9.72 s including grid construction
and JIT compilation. A second build in the same processes took
2.68 → 1.54 s. Both exclude imports and mesh construction.
These small samples illustrate the startup cost. With JIT disabled,
Class A uses its separate NumPy search.

On the full GLB, all 5,636,299 sample coordinates, owners and keys
matched the previous array calculation. The 1,566,570 grid entries
matched in order. The 384 ordinary and 256 mirrored inspection
records were identical. At 16,384 independent uniform UV pairs per
face (seed 4214), both versions returned the same closest points
and face IDs.

### Clipping and sorting reference samples

At a large translation, averaging three identical coordinates can
round below the minimum corner. The grid's 1e−9 mm margin can also
round away. A negative cell coordinate can put the face in another
row or outside the searchable offsets. Clip each axis at both ends
before forming the integer key, as for queries.

To reproduce, take each nonzero-area Carrera triangle with centroid
radius at most half the assembly cell width (16.3783722 mm per
cell) as its own mesh. Shift all axes by 2²⁵ mm before computing
the radii. Of 297,238 eligible triangles, 771 had a centroid below
the padded minimum. At those centroids the previous grid missed
all 771 faces. All now match direct projection. No such cases
occurred at the original placement.

Within each batch, collapse adjacent repeats of a cell and face
before sorting. Remove duplicates again after sorting because
separate rows and edges can visit the same cell. Use NumPy's stable
integer sort both within and across batches. On the unshifted GLB
this sends 3,079,727 of 5,636,299 samples to the batch sorts and
preserves all 1,566,570 distinct entries in order.

Repeat the preceding paired benchmark against `b08247cf`, with
4,096 points per mesh and grid 72 for reference inspections. First
calls include building the grid. All calls exclude mesh construction
and JIT compilation.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, first lookup | 12 | 1461.3 → 1127.2 | -19.8% | -24.4% to -12.6% |
| Four windows, first lookup | 20 | 219.5 → 197.2 | -9.7% | -14.9% to -5.6% |
| Four windows, first inspection | 16 | 529.1 → 512.1 | -6.2% | -19.4% to +10.5% |
| Full GLB, cached lookup | 32 | 106.4 → 102.4 | -0.4% | -8.2% to +16.2% |
| Four windows, cached lookup | 32 | 31.5 → 30.4 | -3.5% | -12.1% to +1.9% |
| Four windows, cached inspection | 24 | 334.3 → 334.9 | -6.6% | -11.8% to +2.2% |

Peak traced allocation for the first full lookup stayed at
103.98 MiB. Sort workspace and speed depend on the NumPy build
and the distribution of repeated keys. The intervals for cached
queries and inspections span zero. The joined export does not
need this grid.

All 87,024 assembly probes and 4,096 probes outside the four
reference meshes preserved closest points and face IDs. All 384
ordinary and 256 mirrored reference reports matched. Across five
reopened joined windows, the shifted 768 × 768 lattice and 200,000
independent uniform rays per window (seed 217) showed no change
in position or normal. The four accepted windows retained their
A+ joins and identical zebra images. The wiper control still
failed the deviation gate.

### Reusing mesh extents for the reference grid

Both `MeshForm` and `brep._closest` used to measure the span of
the mesh to choose a cell size. The grid then measured the same
corners again. Compute the minimum and maximum of each coordinate
once, using separate one-dimensional reductions. Only triangle
corners count. An unreferenced vertex cannot enlarge the grid.

Use the unpadded spans for the volume estimate. As before, floor
each span at 1e−9 mm, divide their product by four million and
take the cube root. The largest of this value, the requested spacing
and 1e−6 mm gives the cell width. The origin margin applies only
after this calculation. Direct calls with explicit cell widths
keep their original spacing. Per-triangle bounds now process one
axis at a time, with the same outward padding before float32 storage.

Repeat the indexing benchmark above against `f4ba3ced`. Keep the
mesh objects and compiled code warm. Clear the grid for first
calls only. Use 4,096 noisy centroids per mesh (seed 7207) or
inspect the 16 reopened faces at grid 72. The changes and 95%
intervals use within-pair ratios on one logical CPU.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, first lookup | 12 | 1250.4 → 919.1 | -26.5% | -33.2% to -15.0% |
| Four windows, first lookup | 20 | 227.1 → 118.5 | -48.0% | -53.8% to -42.3% |
| Four windows, first inspection | 16 | 591.8 → 458.3 | -21.9% | -23.9% to -10.8% |
| Full GLB, cached lookup | 32 | 116.5 → 109.7 | -1.8% | -11.8% to +4.7% |
| Four windows, cached lookup | 32 | 42.1 → 42.0 | +6.9% | -5.1% to +22.5% |
| Four windows, cached inspection | 24 | 365.9 → 366.3 | +9.3% | -2.9% to +16.0% |

Peak traced memory on the first full lookup was 103.98 MiB
before and 102.91 MiB after. The speed benefit depends on the
NumPy build and the fraction of time spent constructing the grid.
The three cached intervals include zero. Neither cached traversal
nor ordinary joined export needs to build the grid.

In two isolated pairs with fresh interpreters and empty Numba
caches, the first full lookup took 12.48 → 13.54 s including
compilation. Rebuilding in those processes took 1.29 → 0.96 s.
Both exclude imports and mesh construction. The small sample
leaves the cold-start cost uncertain.

On the Carrera, all 652,660 triangle boxes, 5,636,299 sample
keys and 1,566,570 ordered entries matched at the original cell
width of 16.378372 mm. All 87,024 assembly probes and 4,096
exterior window probes kept their closest points and face IDs.
For the B-rep check, draw 4,096 triangles without replacement
on each mesh (seed 8218), sample uniform barycentric coordinates
and add 0.05 mm Gaussian noise per axis. Request the median
edge length and then 1.5 times the volume-based spacing. All
40,960 closest points and normals matched, even with a distant
unreferenced vertex. The 384 ordinary and 256 mirrored reference
reports also matched, as did the reopened STEP zebra images.

### Storage for cell offsets and face IDs

Sort the combined cell and face keys in signed 64-bit integers.
On the Carrera assembly the largest key is 2,610,287,495,459.
Divide once to recover the cell number and the remainder (the
face ID). Reuse the key buffer for cell numbers. Store the face
IDs and cumulative cell offsets in signed 32-bit integers only
when both the largest possible ID and the final offset fit.
All intermediate counts are nonnegative and bounded by that
offset. A partial set of representatives can still refer to the
last face. Larger grids use 64-bit storage for both arrays.
The returned face indices remain 64-bit.

For the full GLB, 4,023,097 offsets and 1,566,570 IDs take
42.65 → 21.32 MiB. Including triangle coordinates and bounds,
the grid arrays take 102.40 → 81.08 MiB. Across the four window
grids the corresponding totals are 22.55 → 17.18 MiB. These are
array sizes, excluding temporary buffers and Python objects.

Repeat the indexing comparison against `62b58827`. For the first
two rows, take the sorted distinct keys and time only the split,
count and cumulative sum. Copy inputs before timing and check
the offsets and face order afterwards. For the remaining rows,
run the first and cached calls above (seed 7207, 4,096 sites per
mesh or 16 faces at grid 72). Alternate order on one logical CPU
after JIT warmup. Report the median paired percentage change and
95% intervals from 10,000 bootstrap samples of opposite-order pairs.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, cell tables only | 48 | 19.55 → 15.19 | -25.7% | -28.6% to -20.5% |
| Four windows, cell tables only | 48 | 2.47 → 2.03 | -17.4% | -20.2% to -7.8% |
| Full GLB, first lookup | 12 | 841.42 → 825.32 | -1.7% | -5.4% to +3.6% |
| Four windows, first lookup | 20 | 102.54 → 92.22 | -10.2% | -14.0% to +5.2% |
| Four windows, first inspection | 16 | 379.15 → 409.34 | +2.6% | -13.8% to +13.6% |
| Full GLB, cached lookup | 32 | 95.86 → 92.93 | -5.0% | -8.5% to -4.0% |
| Four windows, cached lookup | 32 | 32.14 → 26.78 | -14.9% | -18.5% to -5.3% |
| Four windows, cached inspection | 24 | 323.57 → 312.21 | +1.2% | -5.4% to +10.0% |

Peak traced allocation on the first full lookup was
102.91 → 81.59 MiB. In two additional pairs with empty Numba
caches, the first lookup including compilation took
11.82 → 12.99 s, excluding imports and mesh construction.
This small sample is indicative. Ordinary joined export does
not construct a reference grid.

All ordered entries matched the baseline. An independent sort
by cell and face also reproduced the index on four synthetic
meshes. The 533 queries agreed at three ring limits, including
ties and a face ID above 65,535. On the Carrera, 87,024 assembly
and 4,096 exterior probes preserved positions and face IDs.
The 384 ordinary and 256 mirrored reference reports and the
reopened STEP zebra images matched. The shifted 768 × 768 grid
and 200,000 independent random rays per window (seed 219)
showed no change in position or normal.

### Computing the sampling radius

For each reference triangle, average the three corners and compute
the largest squared distance to that centroid in the same pass.
Taking the square root once gives the same radius as taking all
three roots and picking the largest. Keep the comparison in mm.
For example, the rounded square root of 3, squared again, is below
3. Comparing squared distances could give a triangle four samples
when the original test gave it one.

The compiled path uses contiguous, aligned float64 triangles. Keep
the NumPy calculation for other inputs, underflow checks and nonfinite
results. On the Carrera, 299,152 triangles needed a single centroid,
164,667 needed four and 188,841 needed a lattice. All 652,660 centroids
and radii matched NumPy byte for byte. All 5,636,299 sites, their owners
and the ordered cell entries matched `99d69a02`.

Repeat the indexing benchmark above on one logical CPU (AMD EPYC 9V74,
one BLAS thread). For the first two rows, time only the centroid and
radius calculations over the same batches of up to 4,096 triangles.
For lookup and inspection use 4,096 noisy sites per mesh (seed 7207)
or 16 reopened faces at grid 72. Alternate order after JIT warmup.
The paired change is the median of the time ratios minus one.
Resample adjacent opposite-order pairs 10,000 times for the intervals.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, centroids and radii | 24 | 163.09 → 8.91 | -95.0% | -95.3% to -94.4% |
| Four windows, centroids and radii | 24 | 42.32 → 2.44 | -93.6% | -95.1% to -92.0% |
| Full GLB, first lookup | 12 | 871.77 → 601.53 | -26.0% | -30.8% to -23.7% |
| Four windows, first lookup | 20 | 85.67 → 52.32 | -42.2% | -47.6% to -32.7% |
| Four windows, first inspection | 16 | 429.07 → 372.87 | -6.3% | -15.7% to -2.9% |
| Full GLB, cached lookup | 32 | 102.51 → 101.16 | +0.9% | -0.8% to +14.4% |
| Four windows, cached lookup | 32 | 29.92 → 31.15 | +9.5% | -2.1% to +12.8% |
| Four windows, cached inspection | 24 | 327.21 → 327.52 | +1.4% | -4.0% to +7.3% |

Peak traced allocation for the first 4,096 centroids and radii was
864.8 → 129.0 KiB including the outputs. The full first lookup peaked
at 81.59 → 81.59 MiB. In a separate comparison against `3e4750cf`
with empty Numba caches the first lookup
including compilation took 13.42 → 16.57 s across just two pairs,
excluding imports and mesh construction. Cached queries and ordinary
joined exports do not run the new loop.

All 87,024 assembly queries preserved closest points and face IDs.
The 384 ordinary and 256 mirrored inspection records matched. The
five reopened STEP windows preserved positions and normals on the
shifted 768 × 768 grid and 200,000 random rays per window (seed 220).
The four passing windows kept their A+ joins and identical zebra
images. The surface suite also graded all five networks A+ with
the finer curvature combs and eight expected open edges (two per
side of a 2 × 2 network). The wiper control still failed the mesh
deviation check with a lattice p99 of 14.85 mm.

### Building the triangle lattice frames

If a triangle’s centroid radius exceeds the cell width, the sampler
places a lattice along its longest side. Measure the three sides once and
build the frame in the same compiled pass on the float64 path above.
Choose the first longest **rounded length**. Unequal squared lengths
can tie after the square root, and switching the base moves the sites.
Keep the NumPy calculation for exceptional arithmetic.

The lattice reserves a rectangle plus the three sampled sides. Even
valid row and column counts can give a product or batch sum of 2⁶⁴.
If the largest dimensions could exceed addressable point storage,
count in Python integers before allocating. The widest and tallest
triangles need not be the same.

Against `6e8f89d1`, repeat the paired benchmark above. For the first
row take only triangles with radius above the cell size in each
4,096-triangle block of the full GLB. Time frame construction and
counts at half the cell spacing on the same 147 nonempty batches.
The first lookup interval crossed zero and the cached inspection
appeared slower, so repeat each comparison with 48 fresh pairs.
The four 128 × 128 meshes use four samples per triangle. In the
cached control, set both frame builders to raise on any call.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, lattice frames | 24 | 79.91 → 16.90 | -78.8% | -81.3% to -76.5% |
| Full GLB, first lookup | 12 | 621.01 → 546.41 | -15.9% | -25.9% to +12.1% |
| Full GLB, first lookup repeat | 48 | 834.31 → 735.52 | -12.7% | -21.1% to -4.2% |
| Full GLB, cached lookup | 32 | 100.72 → 96.85 | +1.5% | -3.3% to +8.4% |
| Four windows, first lookup | 20 | 89.99 → 101.00 | -5.1% | -14.4% to +22.1% |
| Four windows, first inspection | 16 | 556.74 → 482.94 | -11.5% | -19.4% to +31.9% |
| Four windows, cached lookup | 32 | 47.89 → 44.57 | -4.0% | -12.1% to +3.2% |
| Four windows, cached inspection | 24 | 482.86 → 503.22 | +8.2% | +1.9% to +19.3% |
| Four windows, cached inspection repeat | 48 | 452.14 → 423.98 | +1.0% | -16.8% to +10.1% |

Peak traced allocation for the largest frame batch (4,096 triangles)
was 1251.0 → 1026.8 KiB including results. The first lookup peaked at
81.59 → 81.58 MiB. With empty compiler caches, two pairs took
19.14 → 18.79 s including compilation, excluding imports and mesh
construction. Cached queries and joined export skip this calculation.
With only two cold pairs, the startup difference is inconclusive.

All 188,841 frames matched byte for byte, including 238 ties and
178 triangles with a zero-length edge. All 5,636,299 sites and owners,
87,024 closest points and face IDs and the reopened zebra images
matched. On five STEP windows the shifted 768 × 768 grid and 200,000
random rays per window (seed 221) gave identical positions and normals.
The wiper control still failed deviation at 14.85 mm p99.

### Compacting repeated keys while sampling the reference grid

Adjacent samples of one triangle often land in the same cell.
Keep the last packed cell and face key while computing the next.
A repeat rewrites the same slot. Sort the resulting prefix, then
compact again to catch repeats from different lattice rows and
edges. Copy only the distinct keys from each batch so the full
sample buffers can be released before the final sort.

Against `059c6216`, repeat the paired lookups above (seed 7207)
on one CPU with a warm JIT. For the first two rows, prepare
`brep._reps` once per block of up to 4,096 faces, then time
`Grid._keys` on those same arrays across all batches. Include
both reductions and the local stable sort. The first lookup also
includes sampling, merging batches and querying 4,096 points per
mesh. Inspect all four joined windows at grid 72, including the
windshield that failed the distance check. Report the median of
within-pair changes. For the intervals, resample adjacent pairs
of opposite order 10,000 times.

| Work | Pairs | Median wall ms | Paired change | 95% interval |
|---|---:|---:|---:|---:|
| Full GLB, batch keys | 24 | 203.76 → 172.20 | -19.7% | -29.3% to -8.6% |
| Four windows, batch keys | 24 | 11.45 → 10.31 | -9.5% | -18.7% to -6.9% |
| Full GLB, first lookup | 12 | 605.32 → 556.89 | -5.5% | -13.4% to -2.4% |
| Full GLB, first lookup repeat | 48 | 533.64 → 499.79 | -4.8% | -12.5% to +1.6% |
| Full GLB, cached lookup | 32 | 96.84 → 102.01 | +2.0% | -7.0% to +11.6% |
| Four windows, first lookup | 20 | 53.25 → 57.53 | -2.7% | -7.0% to +5.2% |
| Four windows, first inspection | 16 | 377.84 → 382.19 | +4.4% | -7.2% to +10.1% |
| Four windows, cached lookup | 32 | 32.43 → 37.74 | +14.2% | -2.3% to +23.0% |
| Four windows, cached inspection | 24 | 348.79 → 320.18 | -9.6% | -14.9% to +7.7% |
| Four windows, cached inspection repeat | 48 | 341.54 → 344.92 | -3.2% | -9.9% to +2.6% |

Both batch measurements improved. The 48-pair repeat of the
full lookup was 4.8% faster within pairs, but its interval includes
zero. The intervals for cached queries also include zero.
Peak traced allocation for the largest batch (344,263 samples)
was 4508.6 → 3347.6 KiB including the returned keys. The full first
lookup peaked at 81.58 → 81.58 MiB. With empty compiler caches,
two pairs took 16.12 → 15.52 s including compilation, excluding
imports and mesh construction. Two pairs give little evidence on
startup cost. Cached queries and joined export skip this step.

On the full GLB all 5,636,299 samples, 3,079,727 runs, 1,566,570
ordered entries and 87,024 closest points and face IDs matched.
Five reopened joined windows gave identical positions and normals
on the shifted 768 × 768 grid and 200,000 independent random rays
per window (seed 222). All four zebra images matched byte for byte.

Both `--joined --polish` runs exited 1. The roof, hood and rear
passed. The wiper control failed as expected. The windshield kept
its A+ grade on the four reopened faces but missed the 0.5 mm
accuracy gate at 0.6553 mm p99 on 7,008 staggered rays. On the
uncut 13 × 21 blend at fraction 1/32, the adaptive check measured
a 0.678° bump at 81 stations and 1.130° at 129. That exceeds 1°
before polishing. No candidate passed, leaving the 7 × 8 fit.
The later [quarter-cell refit](RESURFACE.md#refitting-a-rejected-band-at-quarter-cells)
recovers this window at 0.4756 mm p99 with the same bump limit.

### Skipping distant reference triangles

The compiled grid stores six float32 bounds per triangle (14.94 MiB
for the Carrera assembly). They expand outwards before conversion.
Skip a projection only when the distance to the whole triangle's box
already exceeds the best distance. A long triangle's first cell may
be far from the answer. Keeping that first visit preserves the face
chosen at ties. Projections and distance comparisons stay in float64.

Against `25ca846c`, repeat the first and cached lookups above on the
same sites (seed 7207). Also repeat the 16 grid 72 face inspections
with the four grids already built. For lookup alone, replay the 82,944
queries recorded from these inspections. Times are medians on one CPU.
Percentages are medians of within-pair changes, with the same paired
bootstrap as above.

| Work | Pairs | Before → after, ms | Paired change (95% interval) |
|---|---:|---:|---:|
| Full GLB, cached lookup | 32 | 189.7 → 107.0 | -45.0% (-51.6% to -41.0%) |
| Four windows, cached lookup | 48 | 50.6 → 39.0 | -19.6% (-31.5% to -9.7%) |
| Lookup only, 16 STEP faces | 32 | 90.2 → 56.6 | -35.5% (-40.1% to -31.5%) |
| Four windows, cached inspection | 24 | 402.0 → 398.1 | -2.6% (-8.7% to +10.0%) |
| Full GLB, first lookup | 12 | 2740.8 → 2785.6 | +0.3% (-1.5% to +3.8%) |
| Four windows, first lookup | 20 | 237.9 → 252.7 | -0.2% (-6.6% to +3.3%) |
| Four windows, first inspection | 16 | 639.2 → 593.7 | -5.1% (-17.6% to +3.9%) |

The timing intervals for complete inspections span zero. The bounds
raised peak traced allocation across the four first inspections from
21.77 to 24.79 MiB. Full GLB first lookup peaked at 113.96 MiB in
both versions, with retained allocations rising from 87.61 to
102.55 MiB.

In separate runs count calls to `closestjit._one` inside the grid
search. They fell from 2,977,940 to 108,531 on the full GLB and from
3,823,617 to 363,427 on the 16 face inspections. All 384 reference
reports matched. At 16,384 independent uniform UV sites per face
(seed 4208), closest points and triangle IDs matched exactly.

### Repeated corners and reference normals

A triangle with coincident first and second corners has no first
edge interior. Both dot products in that edge's projection fraction
are zero. Skip that division so the remaining segment and its
endpoints compete normally. A triangle collapsed to one point still
returns that point.

At exactly equal squared distance, prefer a facet with nonzero area
for its signed offset plane. Among facets of the same kind keep the
compiled grid's visit order, the candidate list's order or the NumPy
search's lowest face index. A strictly closer segment still wins.
The NumPy search ranks the facets at the minimum distance in each
batch and resets the rank whenever the distance drops. It uses one
extra boolean per triangle (0.62 MiB on the assembly).

Against `5863fc76`, use the unprocessed Carrera assembly in mm as
above. Select the 990 faces with A = B and A ≠ C in file order.
Using `np.random.default_rng(5213)`, draw eight uniform fractions
per face along B to C, then add independent Gaussian noise of
0.1 mm per axis. For each site, first give the compiled candidate
search just that face. Initialize its output index to −1 to count
unanswered queries. Compare with an extended-precision projection
clamped to the segment. Of 7,920 queries, 7,655 previously went
unanswered. All now returned the expected face with maximum point
error 2.28 × 10⁻¹³ mm or less.

On the complete assembly neighboring triangles already supplied the
same closest points. The compiled grid selected a zero-area face at
45 sites before and 4 after. The 41 recovered planes measured offsets
up to 0.192 mm where the previous result was zero. The four remaining
projections differed from the nearest noncollapsed surface by less
than 8 × 10⁻¹⁵ mm in position. No tolerance merges near ties. The
NumPy search selected 139 → 3 zero-area faces. On a separate sample
of 65,536 triangle centroids drawn without replacement with seed 6213
and the same noise, the compiled count fell from 3 to 0. All closest
points again matched. Distances agreed within 2 × 10⁻¹³ mm with a
libigl tree of the noncollapsed faces plus a separate segment search.

Repeat the cached lookup and inspection measurements above, including
the same 4,096 queries per mesh (seed 7207). Time the NumPy search
directly after the first call has built the centroid trees.

| Work | Pairs | Median wall ms | Paired change (95% interval) |
|---|---:|---:|---:|
| Full GLB, compiled | 32 | 121.0 → 107.0 | -11.8% (-19.0% to -5.4%) |
| Four windows, compiled | 48 | 38.6 → 35.4 | -11.9% (-18.3% to -1.1%) |
| Inspect 16 faces at grid 72 | 24 | 338.0 → 326.7 | -3.8% (-12.2% to +7.5%) |
| Four windows, NumPy | 16 | 211.8 → 203.5 | -0.3% (-9.8% to +20.9%) |

These timings were taken with other jobs stopped. A run with concurrent
tests gave +2.4% and +15.7% for the two compiled lookups, both intervals
including zero. Treat the speed change as uncertain. All 384 ordinary
and 256 mirrored reference reports on the four reopened windows matched.

### Collinear corners and thin reference facets

The dot product minors for a closest point can lose the squared
double area to cancellation. Even finite weights can then put the
foot partway along the wrong edge. For three distinct corners with
height / longest side ≤ ε^¼ (binary64), the squared ratio is at most
√ε. At that scale the subtraction can lose half the significand.
The compiled search and the MeshForm fallback switch formulas.
They retain every representable altitude with nonzero squared area.

With longest edge AB and n = AB × AC, the altitude fraction at P is
(AP · (n × AB)) / (n · n). Resolve the remaining weights along AB.
Outside the triangle project onto the relevant finite edges. At zero
area use the longest segment. The middle corner then has zero weight
when interpolating the reference field. MeshForm stores one additional
boolean per triangle (0.62 MiB for the Carrera). No tolerance merges
near ties.

Against `bd48f4cf`, use the unprocessed assembly in mm. In file order,
take the 72 collinear facets with distinct corners. Repeat each 128
times. With `np.random.default_rng(5215)` sample uniform fractions
along the longest directed edge in cyclic order, then add Gaussian
noise of 0.1 mm per coordinate. Also repeat each of the 34 nonzero
thin facets 128 times. With seed 7215 draw Dirichlet(2, 2, 2) weights,
then add Gaussian noise of 0.1 mm along each face normal. Generate
these interior probes in extended precision and cast to binary64.

First supply only the source triangle, comparing to extended precision
plane projection with oriented edge tests and finite segment minima.
In file order the largest point error fell from 2.658 mm to below
2.3 × 10⁻¹³ mm on the collinear group and from 2.254 × 10⁻⁵ mm to
below 4.6 × 10⁻¹³ mm on the thin interiors. Across all six orders
the number of errors over 1 nm fell from 600 and 1,388 respectively
to zero in each implementation.

With all neighbors present, the 9,216 collinear probes already had
identical feet. On the 4,352 thin interior probes the compiled grid's
maximum point error on its selected facet fell from 3.200 × 10⁻⁷ mm
to below 4.6 × 10⁻¹³ mm. All 37 changed selections (38 for NumPy)
were exact distance ties checked with rational arithmetic. Eleven
offsets reversed sign on overlapping coplanar faces with opposite
normals. The maximum change was 0.145 mm. Repeating the longest-edge
test on thin facets changed two more ties per route, with offset
changes up to 0.277 mm. A unique normal remains ambiguous there.

Repeat the warm measurements above with the same paired timing method.

| Work | Pairs | Median wall ms | Paired change (95% interval) |
|---|---:|---:|---:|
| Full GLB, compiled | 32 | 97.9 → 106.8 | +3.4% (−3.3% to +12.8%) |
| Four windows, compiled | 48 | 33.9 → 36.2 | +1.4% (−3.3% to +8.5%) |
| Inspect 16 faces at grid 72 | 24 | 371.2 → 361.0 | −0.6% (−11.8% to +11.9%) |
| Four windows, NumPy | 16 | 196.4 → 194.2 | +0.4% (−20.0% to +15.7%) |

All intervals include zero. The four accepted windows kept their
reopened STEP geometry, zebra images and all 640 ordinary and mirrored
reference reports. The window containing the wipers still failed
the deviation check.

### Completing a reference grid search

At a cell boundary rounding can put a query and a triangle's centroid
two cells apart even when their separation is just below one cell.
A triangle reaching half a cell from its centroid can then beat a
candidate at half a cell. The old ring test could also miss an exact
tie where only the unseen face supplies an offset normal.

Keep the filing radius and visit order. Expand only the search bound
for rounding at the grid and world scales. Require a strict distance
advantage before stopping. After the cheap ring test, consider each
axis on which unseen cells remain. Any unseen facet's closest point
has a representative beyond at least one such side. Subtract the
filing reach from the distance to that side. Combine this axial gap
with the minimum distances to the mesh box on the other two axes.
The smallest of these bounds covers all unseen facets. In particular,
a probe above a flat sheet need not search a lateral distance equal to
its height above the sheet.

Against `63c7e9f4`, repeat the rounded boundary fixture in
`tests/test_meshops.py` for all six axis permutations, scale the
geometry and cell by powers of two from −5 to 5, keep the grid origin
at −16 cells and vary the point's displacement from 0 to 5 machine
epsilons in cell units. The baseline declared 264 of 396 cases
complete with the wrong winner, including 66 exact ties. The updated
search requests another ring in all 396 and returns every expected
winner. The cases deliberately target the numerical boundary. They do
not estimate how often it occurs on a car.

On the four Carrera reference meshes above, reset
`np.random.default_rng(3216)` per window and draw 512 XYZ points
uniformly in its bounding box. Set the first half's Y to the minimum
minus eight cells, and the remainder's Y to the maximum plus eight
cells. Within twelve rings the search completed 278 → 544 of 2,048
queries. The closest points matched exhaustive projection within
7.2 × 10⁻¹⁵ mm. Repeat at one cell outside the box. All 4,096 final
points and triangle IDs matched the baseline. Distances agreed with
libigl within 5.7 × 10⁻¹⁴ mm. No grades or fitting samples changed.

Repeat the warm timing above. For the two extra workloads use the
same box sampling procedure with seed 2216 and 256 sites per window.

| Work | Pairs | Median wall ms | Paired change (95% interval) |
|---|---:|---:|---:|
| Full GLB | 32 | 105.8 → 104.5 | +4.3% (−0.9% to +17.1%) |
| Four windows | 48 | 39.0 → 40.4 | +6.2% (−2.7% to +18.9%) |
| Inspect 16 faces at grid 72 | 24 | 398.0 → 362.6 | −9.5% (−12.5% to −1.4%) |
| One cell outside | 24 | 148.6 → 153.4 | +6.8% (−4.4% to +26.3%) |
| Eight cells outside | 24 | 277.6 → 298.4 | +0.8% (−14.4% to +14.9%) |

Fewer rings did not consistently save wall time. Only the inspection
interval excludes zero. Two separate cold-start pairs including
compilation and grid construction took 13.0 → 16.0 s with other
checks running on the host. All 384 ordinary and 256 mirrored
reference reports still matched on the reopened windows.

### Reusing a reference triangle’s offset plane

The signed offset uses the plane of the closest triangle, oriented
by the sum of its three corner normals. When there are at least twice
as many sites as mesh triangles, compute that normal once for each
triangle hit in the call. This at least halves the number of plane
calculations. Every site still uses its own closest point. Skipping
unused triangles preserves floating-point diagnostics on sparse hits.

On six reopened four-face Carrera windows against their source meshes,
the automatic grids at minima 12, 33, 65 and 129 gave 547,224 offsets.
All matched byte for byte against `2eb02462`. At minimum 65, the 24
grids of 67 × 67 sites needed 3,665 normals instead of 107,736.

At minimum 129 the count fell from 405,600 to 3,710. The median time
to check all six windows against their meshes at A+ fell from 841 to
711 ms and from 1,226 to 1,027 ms on a repeat with the starting order
reversed. Each run used 12 alternating warm pairs on one logical CPU,
excluding setup. Peak traced allocation for the offset calculation
fell from 3.38 to 0.98 MB. Small batches still calculate per site.
At minimum 12, the full checks took 118 to 120 ms in the first run
and 172 to 173 ms in the second. The mesh checks still flagged five
windows at minimum 129. The separate sewn join grades stayed A+.

### Interpolating mesh references

`MeshForm` reads each triangle's three corners directly at all grid
sizes. It retains the interpolated tensor and unit normal for both
comb directions. Disabled JIT, floating-point traps and nonfinite
kernel results still use the array calculation.

Previously the loop ran only when estimated temporary storage exceeded
the 2 MiB basis cache entry limit. A 67 × 67 grid fell just below it.
Against `7887aef6`, replaying the closest points and facet IDs from six
reopened Carrera STEP windows (24 faces) at minimum grid 65 took
57.88 → 8.02 CPU ms for interpolation alone (48 warm pairs). Detailed
mesh-reference inspection took 323 → 267 ms wall time and 3.21 → 1.70 MB
peak traced allocation. Median paired time saved was 17.2% (95% bootstrap
interval 15.2–19.3%, resampling adjacent opposite-order pairs). These
72 warm pairs used one logical CPU and excluded STEP loading and mesh
construction. With the closest-point search initialized, the first
interpolation on one such grid took 2.5 → 1,749 ms with an empty JIT
cache and 2.4 → 6.1 ms with a primed disk cache (five fresh processes
each). A single small inspection can be slower.

All 96 face readings at minima 12, 33, 65 and 129 matched, including
76 failures at the same locations. All tensor and normal components
matched NumPy at 547,224 comb sites and 4,096 extra UV sites per face.

For each comb direction, keep NumPy's tangent-normal dot product
(the reduction order depends on strides). Reuse that temporary for
normal curvature. Project one tangent at a time and sum all nine
terms of the quadratic form in order. A single direction shared by
many sites still uses NumPy.

Against `929acd4a`, replaying both directions on those six STEP windows
at 130 stations per axis took 119.53 → 24.93 CPU ms with 1.083 → 0.137 MB
peak traced allocation (48 warm pairs, field already interpolated).
Detailed mesh-reference inspection took 1,108 → 988 ms wall time
(12.8% median paired saving, 95% bootstrap interval 9.3–15.5%, same
method as above). At 67 stations it took 483 → 438 ms. Each grid
had 72 warm pairs on one logical CPU. The first direction on one
67 × 67 saddle took 0.79 → 542.35 ms with an empty JIT cache and
0.72 → 3.02 ms with a primed disk cache after field construction
(five fresh processes each). Both directions matched NumPy bit for
bit at all 547,224 comb sites. The same 76 of 96 face readings failed
at the same locations.

The original dense-grid comparison against `adf2e788` used the four
reopened shells and first-hit meshes above. For interpolation alone, record
the closest points and triangle indices from each reference call, then
time `mesh._field(closest, t)` once per face, releasing the result before
the next face. Use 32 alternating warm pairs for interpolation and 16 for
complete checks, one logical CPU, one BLAS thread and separate allocation
tracing. The table gives median wall times and peak traced allocations.

| Work | Faces | Grid | Before → after, ms | Peak MiB |
|---|---:|---:|---:|---:|
| Interpolate | 16 | 36 | 16.77 → 16.42 | 0.63 → 0.63 |
| Interpolate | 16 | 72 | 52.80 → 6.45 | 2.50 → 0.48 |
| Interpolate, first hood face | 1 | 211 | 19.34 → 1.74 | 21.40 → 4.08 |
| Form | 16 | 72 | 334.17 → 289.98 | 3.62 → 1.87 |
| Reference with signed offsets | 16 | 72 | 467.42 → 419.92 | 3.72 → 2.18 |

The complete grid 72 reference check saved 11.7% in paired wall time
(95% interval 7.2–19.7%, resampling adjacent opposite-order pairs).
The first dense call with an empty Numba cache took 1.27 s on one roof
face, so a single inspection can be slower. All 384 face reports matched.
At 4,096 independent random UV sites per original face, every tensor
and normal component matched the array calculation exactly.

### Curvature at the edge of a reference triangle

The plane projection of a query can miss its triangle. Clipping the
barycentric weights of that projection can move the reading along
the edge, differently for different vertex orders. Interpolate the
normal and shape operator at the closest point on the triangle instead.
Both searches return this point. Signed offsets still measure distance
off the selected triangle's plane.

For example, take vertices (0,0,0), (2,0,0), (1,1,0) mm and normals
(−0.6,0,0.8), (0.6,0,0.8), (0,0,1). The nearest point to (0.5,−0.5,0.25)
is (0.5,0,0). Its weights are (0.75,0.25,0). Projecting the X tangent
gives curvature 0.6 × 0.8² / (0.3² + 0.8²) = 0.526027/mm in all three
cyclic orders. At `7599b6e4` the readings ranged from 0.384 to 0.600/mm.

On the four first-hit meshes above, draw 16,384 independent uniform UV
pairs per reopened polynomial face (NumPy PCG64 seed 4202, window and
STEP face order). Use OpenCascade D1 for positions and both tangents.
For an independent check, project onto candidate planes by SVD and
minimize over the three segments when outside. Include all centroids
within the nearest vertex distance plus the largest triangle radius
about its centroid. Compare both directional readings with the vertex
fields interpolated at this independently determined closest point.

Only 18 of 262,144 sites landed on edges. The maximum interpolation
error fell from 7.69 × 10⁻⁸ to 4.64 × 10⁻¹⁷/mm. The ordinary STEP
exports and zebra views were unchanged. These measurements check field
interpolation given the mesh normals.

The change targets accuracy. Over 16 alternating warm pairs as above,
the paired time change for reference checks at 72 was +3.9% (95%
interval −7.0% to +11.9%). On the first hood face, passing only the
curvature callback at 211 cost 8.8% more paired time. With Numba
unavailable the direct reference at 72 cost 8.4% more.

### Finding the closest reference facet without the compiled grid

With JIT disabled or the grid unavailable, `MeshForm` uses centroid
trees grouped by triangle size. The distance to the nearest centroid
is an upper bound on distance to the mesh. A facet that can improve
that bound has its centroid within the bound plus the greatest
centroid-to-corner distance in its group. Project onto all such
candidates in batches and keep the closest, breaking exact ties by
face index. The extra trees are built only on first use. The compiled
grid retains its existing cell order for ties.

Against `4c6068ab`, force `closestjit.available()` false and repeat the
independent projection check above with seed 4206. Across 262,144 sites
the maximum closest-point error fell from 1.199 mm to 4.69 × 10⁻¹³ mm.
Maximum directional curvature error fell from 3.47 × 10⁻⁴ to
4.97 × 10⁻¹⁷/mm. Three triangle IDs differed from the independent
calculation, all on shared roof edges. The largest signed plane offset
difference there was 1.26 × 10⁻⁵ mm.

Repeat the five-cycle roof check at grid 101 with amplitudes from
33 to 35 µm in 0.05 µm steps. At 33.90 µm the centroid shortcut
falsely flagged a 1.000413° turn. The new search read 0.998740°
and matched all 41 decisions from a separate libigl tree with plane
and segment projection. The 33.95 µm case still failed at 1.000213°.

Time warm reference checks on the first hood face at grid 72 with one
logical CPU and one BLAS thread. The table gives median wall times
across pairs with alternating execution order.

| Configuration | Pairs | Before → after, ms |
|---|---:|---:|
| Grid forced unavailable | 16 | 30.01 → 89.68 |
| `NUMBA_DISABLE_JIT=1` | 8 | 1086.84 → 106.93 |
| Normal compiled grid | 16 | 21.64 → 20.46 |

Checking every possible winner costs more than selecting a single
centroid. With JIT disabled the previous version interpreted the grid
loops in Python. The compiled timing interval included zero change.

### Checking a face with both a form and a reference

With both inputs, the reference sets the verdict. The form still
supplies `addedExtrema` on the reported curve. Previously, the checker
added an allowance for the turns explained by the form after applying
the reference tests. A form following the defect could therefore
cancel even a visible ripple.

Against `c99bfd78`, repeat the five-cycle Carrera roof control above.
Use a 173 × 173 mesh of the smooth cell as `reference` and another
of the reopened test cell itself as `form`, both with surface normals.
At grids 72, 101 and 143 the smooth and 10 µm cells still pass. The
100 µm cell now fails at all three grids. It previously passed all
three despite measured turns of 2.908°, 2.947° and 2.949°.

At grid 101 the 33.90 µm cell still passes at 0.998740° and the
33.95 µm cell now fails at 1.000213°. The 1° limit is unchanged.
All 384 single-input face reports on the four accepted windows
matched exactly.

### Counting turns between flat stretches

For open sections keep the turn list in the compiled walk until it
has selected the group with the most turns between straight rests.
Keep the first group on ties so the marker stays on the same ripple.
Subtract cumulative arclengths measured from the origin. Summing
each leg separately can move a dip across the strict rest threshold.
This applies to complete and trimmed open grids and to both walks
when replaying an excess during fitting.

Against `5f18743c`, repeat the warm `face_metrics` comparison above
on the 16 reopened faces with `reference=mesh`, one logical CPU and
one BLAS thread. Over 20 alternating pairs, median wall time fell
from 201.6 to 181.8 ms at grid 36 and from 376.8 to 341.6 ms at 72.
The median paired saving at 72 was 7.6% (95% interval 3.0–11.9%,
resampling adjacent opposite-order pairs). Replaying just the 64
grids passed to `_comb_sections` at 72, with 2,304 sections each
for faces and references, took 53.7 → 18.1 ms over 32 pairs.
All 384 reference, curvature and form reports matched exactly.

These timings exclude JIT compilation. In fresh processes with
empty Numba caches, the first such walk took 1.42 → 3.07 s after
imports (median of two processes per version). To repeat, use
a 72 × 72 grid with each row repeating [0, 1, −1, 1, 0, 1, −1, 1, 0],
unit steps and the usual 1° limit. The warm five-window joined
export and A+ regrade both had timing intervals spanning zero.

### Measuring ripple along a reference section

For each uninterrupted section, fit the same quadratic in arclength
to the signed offset or twice-integrated curvature difference. Scan
the residuals once, tracking the peak amplitude between crossings.
Interpolate a crossing only for adjacent samples of opposite sign.
An exact zero leaves the wave intact. Ties keep the first wave.
A trim gap restarts the fit.

Against `d0d2e6e1`, use the four STEP windows, first-hit meshes and
16 alternating warm pairs described above. At grid 72 the 16 faces
give 2,304 sections. Median wall times in ms exclude JIT startup.

| Reference supplied to `face_metrics` | Grid 12 | Grid 72 | Grid 211, first hood face only |
|---|---:|---:|---:|
| `reference=mesh` | 147.7 → 93.5 | 703.5 → 468.4 | 168.3 → 116.7 |
| `reference=mesh.__call__` | — | 959.4 → 614.9 | 205.4 → 164.2 |

At grid 72 the direct comparison saved 34.6% in paired wall time
(95% interval 29.8–40.5%, resampling adjacent opposite-order pairs).
Replaying just the 2,304 calls to `_ripple` from the direct comparison
took 390.4 → 95.2 ms. Peak traced allocation for the whole check
stayed near 3.72 MiB.

All 384 face reports across the original and rational charts matched
exactly. The roof controls still passed at 10 µm and failed at 100 µm.
The standard joined fit and grades without a reference made zero
calls to the scan. The five-window batch including one GLB decode
took 1.11 → 1.19 s (12 pairs, paired change +15.9%, 95% interval
−0.2% to +19.6%).

### Measuring distance on a reference comb

In a spline comparison with a reference, estimate each station interval
from both positions and both parameter derivatives. On a flat 100 × 40 mm
panel with quadratic X poles at 0, 6.25, 18.75 and 100 mm, the exact
offset from a tilted plane is just 0.004 X. Using only the speed at the
start of each interval gave a 1.093° ripple on the default grid. Reversing
the parameter gave 0.787°. Both now read below 10⁻¹⁰° after STEP readback.
Adding a 10 µm cosine of period 40 mm at grid 25 gave 1.119° before and
0.718° after, matching the reading from the exact station distances.

Interpolate the endpoints and tangents by a cubic Hermite curve on each
interval. Apply Simpson's rule to its speed. For step h, chord vector D
and endpoint derivatives A and B, the length estimate is
`h (|A| + |B|) / 6 + |D − h (A + B) / 6|`. Share it across the face,
form and reference walks and ripple fit. Gaps still break the section.
This uses the existing stations and assumes a smooth interval between
them. A coarse fixed grid can miss features between samples.

Compared with `ef65064a`, on six reopened Carrera windows at grid minima
12, 33, 65 and 129, the maximum distance error across 1,082,592 intervals
fell from 0.17225 to 0.00000483 mm or less. The largest error in the peak
ripple angle fell from 0.01468° to below 0.000000226°. The comparison
used 12-point Gauss integration of OpenCascade D1 speeds and a separate
quadratic fit and crossing search at the same stations. All 78 nonzero
peak readings moved closer. The same 76 of 96 face checks failed at
the same points. The reference extremum count on one door face changed
from zero to one, matching a replay with six-point Gauss lengths.

On one logical CPU, detailed reference grading at minimum grid 129
took a median 1.1% longer within 24 warm pairs against `ef65064a`.
Repeating 24 pairs after the station spacing change on `d80f02d8`
gave the same readings and a 6.9% median increase (537 → 562 ms
across the two runs). Peak traced memory rose from 5.98 to 6.45 MB.
The surfaces, joins and ordinary grades were unchanged.

The compiled walk now evaluates that same Hermite formula one interval
at a time, keeping the three chord components local. Both directions
traverse the original UV grid in storage order. Disabling JIT or asking
NumPy to raise floating-point exceptions selects the array calculation.
All 1,082,592 lengths matched it bit for bit on the six windows. All 96
mesh-reference face checks kept their readings and failure locations.

Against `8860d78f`, at minimum grid 129 (130 stations), the interval
calculation took 23.35 → 6.53 ms of CPU time across the six windows
(80 warm pairs). Its peak traced allocation fell from 1.276 to 0.137 MB.
Detailed reference grading took 524 → 501 ms wall time and 6.45 → 5.98 MB
on one logical CPU. Median paired time saved was 5.4% (95% bootstrap
interval 3.8% to 6.8%). At minimum 65 it was 0.7% (−1.9% to 2.4%).
Each grid had 72 warm pairs in alternating order, resampled in blocks
of two. These times exclude STEP loading, mesh construction and JIT
compilation. With the compiler initialized, the first uncached call
cost about 0.41 CPU seconds across five fresh processes (median).

### Fitting the trend on open reference sections

Complete open sections can share the setup for a quadratic fit. Each
row still uses its own cumulative arc lengths, offset samples and
singular value decomposition. For a curvature reference, integrate
twice along each row before fitting. The block size follows the basis
workspace budget. A gap, a closed section or a short row sends the
grid through the individual section walk.

For an open run of `n` samples, use the same relative singular value
cutoff as `numpy.linalg.lstsq(..., rcond=None)`, namely `n` times
double precision epsilon for these three-column systems with at least
five samples. The cache holds the LAPACK workspace sizes and rank cutoff
by row length. On 2,640 fits including rank-deficient controls, using LAPACK's
default cutoff changed 178 ranks. The explicit cutoff reproduced the
NumPy ranks and coefficients on the test machine.

On six sewn Carrera windows reopened from STEP (24 faces), the median
time for a detailed mesh-reference check at a minimum grid of 129 fell
from 1,006 to 792 ms over 24 warm pairs on one CPU. The two runs used
the same reference meshes as `e2b7b21d`. Peak traced memory stayed near
6 MB. At grid minima of 12, 33, 65 and 129, all 96 face reports matched,
including 76 failures. This measures inspection speed. The fit, the
joins and the grading limits are unchanged.

### Locating the crest of a reference ripple

A face can fail the 1° ripple check even with zero curvature extrema.
For a visible half-wave, `check` now reports its angle, limit, axis,
amplitude in µm and wavelength in mm. The point on the inspected
face is the first sample attaining the largest absolute detrended
offset in that half-wave. A trim or seam can change the order of
samples, so map the crest back to the original grid before reading
XYZ. The zebra sheet centres there. Among failing faces, list visible
ripples by decreasing angle, then count failures by excess over the
larger of the reference and ordinary extrema limits.

On six sewn Carrera windows at grid minima 12, 33, 65 and 129, all
76 failing faces across the 24 checks had reported zero or one
extremum against a limit of two. All 76 now give the failing angle
and crest. Compared with separate OpenCascade D1 sampling and a
separate quadratic fit to the same signed mesh offsets, the median
distance from each failure marker to its face's sampled crest fell
from 243.55 to 0.0049 mm. The maximum fell from 414.14 to 0.0069 mm
with XYZ rounded to 0.01 mm. All grades and ripple measurements
stayed the same. At minimum 129, checking all six windows took
1,078 → 1,102 ms (12 alternating warm pairs, one logical CPU).
The repeat shared the CPU with another job and took 2,152 → 2,184 ms.

### Curvature bumps across a trimmed STEP seam

A slot can leave one continuous open arc spanning both ends of a
periodic parameter range. Start the bump scan just after a missing
station, count the seam once and keep each interval's original
length. Stop at every real gap. When a bump alone fails the face,
`worst.wiggle` gives its turn in degrees, position and section type.
The extrema count can belong to a different section.

On `f97726aa` a slotted quintic tube with a dent between intact rims
passed A+ at grid 121 after STEP readback. The rims still have four
extrema, but the open arc now fails at 1.388° against the same 1°
limit. Run `python -m pytest tests/test_classa.py -k 'trimmed_ring_bump or trimmed_bump'`.
On a separate synthetic cubic tube scaled to the pinned Carrera's
rear tire, seven seam placements at 6° intervals gave 0° → 1.125°
at the default 241 stations. OpenCascade D2 samples taken in physical
arc order agreed within 0.000001° using the same bump score. The
cubic already failed the A+ curvature-rate check.

The six Carrera windows kept all grades across three fits and eleven
grid settings. In 18 failing windshield checks, the headline now
locates the recorded bump instead of a passing count of two extrema.
The two-axis windshield took 16.46 → 16.92 ms to inspect at default
settings (60 alternating warm pairs, one logical CPU, excluding I/O).

### Reference ripples on a complete loop

An intact closed section repeats one station at the STEP seam.
An open quadratic fit there can absorb a real crest or cut it in
two. For a loop, the only quadratic with periodic value and slope
is a constant. Subtract the mean offset weighted by arc length. For
curvature data, also remove the mean curvature difference and mean
slope before their respective trapezoidal integrations so each
primitive closes. Walk from crossing to crossing, keeping the last
leg back to the first site and counting each station once. Open
sections and runs separated by trims keep the open quadratic fit.

At unit millimetre pitch, the eight offsets
`[6, 1, −2, −1, −2, −1, −2, 1]` µm have a crest of 6 µm between
crossings at ±4/3 mm. The 1° check detected it at three of eight
seam placements on `ed4943d0`. It now reads 2.545° at all eight,
also from the corresponding sampled curvature. See
`python -m pytest tests/test_classa.py -k 'closed_ripple or closed_reference_ripple'`.

On the pinned Carrera, fit a circle to alternate sites on the 60-site
+X rear tire ring described below. Linearly interpolate the measured
radial offsets in angle and extend this profile along the axis of a
STEP cylinder of the fitted radius. Rotate the seam by 6° per run,
holding the physical stations fixed, and reopen at grid 61. With
one station pitch as reference resolution, the worst turn ranged
from 0.420° to 0.684° and found the correct circumferential crest
53/60 times. All 60 now read 0.485° at that crest. Each passed
before and after. At the initial seam, median inspection time was
30.7 → 29.9 ms over 30 alternating warm pairs on one logical CPU.
The six sewn body windows retained all 96 mesh-reference readings.
The ring check measures a single profile extended along the axis.
It gives no continuity grade for the tire or its joins.

### Following a trimmed reference section across a seam

On a closed iso-curve the last sample repeats the first. When a trim
leaves a strip across that seam, the two ends of the array belong to
one physical section. Use the curvature comb's run order starting
after a gap. Count the seam site once and take each outgoing step
from its original station. Both integrations and the quadratic fit
now continue across the seam and restart at gaps. Open sections and
complete loops keep their previous treatment.

To reproduce the seven-site case, run
`python -m pytest tests/test_classa.py -k 'wrapped_ripple or trimmed_cylinder_across'`.
The reopened cylinder has a crest of 6 µm over a 4.5 mm wavelength.
Cutting it at the parameter seam left two groups of four samples,
each below the five needed for a fit. Both reference methods now
recover the expected 3.016° turn.

For a larger control, fit a circle to alternate vertices of the
pinned Carrera's +X rear tire midplane ring (`Cylinder.000_2`).
Radius was 328.4633 mm, with 0.0358 mm radial RMS on the other 30
vertices. Use a cylinder of that radius and half-width w = 33.76 mm
with a slot leaving ±21° about +Y for |x| < 0.995w, measuring x from
the ring. The slot and reference signal are synthetic. Use offset
`A cos(10θ) (1 − (x/w)²)` with θ in radians from +Y, or its second
derivative in circumferential arclength for the curvature difference.
Reopen the STEP face at seven seam angles from −18° to +18° in 6°
steps on a 61 × 61 grid. At A = 0.30 mm, detections rose from 4/14
on `d2f44ec7` to 14/14 at the same 1° limit. The turns were 1.507°
from offsets and 1.239° from sampled curvature. All 28 checks at
A = 0 and 0.05 mm passed.

For the centered seam, median face inspection took 34.2 → 36.5 ms
from offsets and 35.0 → 37.8 ms from curvature (20 warm alternating
pairs on one CPU). The paired curvature cost rose 10.3% (95% interval
+1.9% to +33.7%). The interval for offsets included zero. All 384
ordinary panel reference reports above matched. Five-window joined
export took 1.098 → 1.026 s (12 pairs, paired change −2.2%, interval
−10.1% to +5.6%).

### Evaluating dense spline rows for curvature checks

On a tensor grid or a small batch of paired sites, find the knot
span once per coordinate and compute all requested basis derivatives
together. The coefficient matrix is the identity, so only the active
columns need writing. The side of a repeated knot is still chosen
before lookup. Empty outer spans, nonfinite sites or values and
runs without JIT compilation keep the SciPy evaluation.

Against `2711c218`, replaying 8,756 dense basis requests from the 163
fixed Carrera cuts took 0.761 → 0.335 CPU seconds. Evaluating positions
and all partials through order three at 358,052 sites on the reopened
faces took 2.666 → 2.148 seconds, excluding STEP import and setup.
Both comparisons use medians of ten alternating warm pairs on one
logical CPU. All returned values matched byte for byte.

With an empty compiler cache, the first 72 × 72 derivative grid took
0.0236 → 3.699 CPU seconds (four fresh processes per version).
Fairing all cuts took 18.27 → 19.15 seconds in separate workers
(six pairs) and 18.87 → 18.62 seconds alternating within each cut
(four pairs). Full builds took 90.37 → 110.91 CPU seconds on
`2711c218` and 102.08 → 91.97 after integrating `f0dd028e`. These
single runs under different loads give no reliable full-build trend.

The STEP geometry and four zebra views were identical. The same 97
fairings passed. All 163 open faces retained A+ individually, with
zero graded joins. The separate windows retained A+ on 24 Carrera
and eight synthetic joins at six sampling densities.

### Dense XYZ sums at paired sites

For dense polynomial batches, each v basis weight now feeds the three
coordinate sums together. Each sum visits all poles in the original
order, including zero weights. Grids, rational faces, large batches
using local support and runs without JIT keep their existing paths.

Against `162f3e16`, evaluate the vertices and three interior sites per
triangle on the 163 reopened Carrera faces, in two batches per face.
At order three, 125,766 of the 358,052 sites took the dense path.
All 3,580,520 position and derivative vectors and all section rates
matched byte for byte. These are median CPU milliseconds over ten
alternating warm pairs on one logical CPU with single-threaded BLAS,
excluding STEP import and setup.

| Evaluation | Before | Shared weights | Faster pairs |
| --- | ---: | ---: | ---: |
| Through first order | 163 | 124 | 10 |
| Through second order | 234 | 177 | 10 |
| Through third order | 304 | 222 | 10 |
| Through third order plus section rates | 727 | 688 | 7 |

Fairing cuts 4, 35, 103, 107, 140, 142 and 146 took 1.163 → 1.093 CPU
seconds (eight of ten pairs faster). With the basis kernel warm and
an empty XYZ compilation cache, the first call on cut 142 cost an extra
282 ms over the next call (median of three processes). The STEP data
and four zebra views matched. The 163 open faces have no graded joins.
The separate windows retained A+ on 24 Carrera and eight synthetic joins.

### Sharing pole reads in curvature checks

For scattered sites above the dense workspace budget, consecutive
u derivatives use the same active poles. Accumulate rows 0 and 1 in one
traversal, then 2 and 3 in a second. For order two, the last row runs
alone. Each v sum keeps its pole order. A quintic batch through order
two or three uses one extra row (144 bytes polynomial, 192 rational).

Against `6d05e975`, 21 interior sites per selected Carrera triangle
gave 2,102,247 sites on 163 reopened STEP faces. These are median CPU
seconds over eight alternating warm pairs on one logical CPU with one
BLAS thread. Each call includes all lower orders. Timings exclude STEP
import, site setup, compilation and hashing.

| Evaluation | Before | Paired rows |
| --- | ---: | ---: |
| Position | 0.465 | 0.454 |
| Through first order | 0.418 | 0.426 |
| Through second order | 0.826 | 0.784 |
| Through third order | 1.085 | 0.970 |
| Through third order plus section rates | 3.370 | 3.377 |

Second and third orders won seven and six pairs respectively. With
section rates included, each version won four pairs. In a separate
run at 458,159 vertex and interior sites, second order took 5.2%
longer and third order took 2.8% less time, each winning four pairs.
Repeating those sites on the first CPU and alternating within each
face gave 0.229 → 0.217 s through second order (16 of 16 pairs faster)
and 0.285 → 0.266 s through third order (15 of 16).

The first compact third-order call at 5,228 triangle centres took
1.55 → 2.78 CPU seconds with an empty compiler cache and 0.385 → 0.346
with a populated disk cache (four fresh processes per case). One full
build each took 109.15 → 110.54 seconds. The gain is in repeated
derivative evaluation.

All derivative arrays and section rates matched byte for byte. STEP
geometry and four zebra views also matched. The 163 open faces retained
A+ individually with zero graded body joins. At 4,097 samples per edge,
separate windows retained A+ on 24 Carrera and eight synthetic joins.
Both versions rejected a curvature jump and a pure curvature-rate jump
for A+.

### Redistributing poles on dense trims

Against `668394c2`, the directional refit kept all 67 earlier improvements
and changed two more rear trims (faces 60 and 86, 1,057 triangles).
On the reopened STEP, curvature variation energy fell 0.15% and 8.55%
respectively at grid 427. Peak curvature rate fell 2.87% and 4.41%.
Both measures also fell on grids 216 and 285. Across the two trims the
area-weighted RMS of the reflected phase Hessian at triangle centres
fell 4.37% over 180 strip angles. Most of the gain came from face 86.
The direction term on face 60 rose 0.04%.

Centre RMS on those trims fell from 0.3543 to 0.3535 mm and the
triangle bound from 1.9561 to 1.9251 mm. Two more centres exceeded
0.5 mm, with a maximum local error increase of 0.0101 mm across all
centres. All 163 open faces kept their individual A+ grades on the
same cuts. No joins were tested. Fairing the 163 fixed cuts took
35.69 vs 46.76 CPU seconds. Timing the 72 dense cuts separately gave
0.01 vs 2.71 seconds. Both comparisons use medians of three alternating
warm pairs on one logical CPU of a shared machine.

If neither strip fit passes, try 11 × 9 and 9 × 11 poles. Minimise
the integral of squared third derivatives on the support rectangle
plus a second integral over the projected trim. For the latter, average
the squared derivatives at each triangle's vertices and multiply by its
projected area. The rectangle still controls the unused corners.

Against `35105ff3`, the refits kept all 69 earlier improvements and
changed only the roof and rear wheel arch (STEP faces 3 and 62).
On the reopened STEP at grid 427, curvature variation energy fell
2.49% and 17.53% and peak rate fell 9.40% and 14.59%, respectively.
Both measures also fell at grids 216 and 285. Over 180 strip angles
at triangle centres, peak reflection variation fell 7.68% and 14.76%.
The direction component of RMS variation rose 1.08% and 3.30%.
On the roof rim, overall RMS reflection variation rose 1.83%.

Of the 3,213 centres on these two trims, 599 exceeded 0.5 mm, down
from 613. The largest local increase was 0.3215 mm. All 163 open
faces kept their individual A+ grades after STEP import. No joins
were graded on that compound. Fairing the same 163 cuts took 45.75
vs 52.44 CPU seconds (medians of three warm pairs, alternating order
by cut and pass on one logical CPU).

Trisection kept all 71 earlier fits from `bac55344` and improved one
more cut on the rear bumper (STEP face 24, 804 triangles). At grid
427 after STEP readback, curvature variation energy fell 25.83% and
peak curvature rate fell 39.12%. Both fell at grids 216 and 285 too.
Over 180 light angles at triangle centres, RMS reflection variation
fell 10.54% and the peak fell 46.02%. At the rim, sampling five
stations per edge, RMS reflection variation fell 21.97%.

Centre RMS error on this cut fell from 0.4735 to 0.4518 mm and 196
centres exceeded 0.5 mm, down from 222. The centre 99th percentile
rose from 1.314 to 1.360 mm. The largest local increases were 0.2153 mm
at a centre and 0.3841 mm at a vertex. All 163 open faces retained
individual A+ grades, with no joins graded. Fairing these fixed cuts
took 49.95 vs 50.28 CPU seconds (medians of three warm pairs on one
logical CPU, alternating order by cut and pass).

## Porsche panel comparison

The [Porsche 911 Carrera 4S GLB](https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb)
by Karol Miklas provides the triangulated reference. The zebra sheet
shows fitted surfaces derived from that model and is shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Each window has a 33 × 33 grid of ray hits for fitting and 1,024
additional hits at cell centres for testing. The three fits use 16 × 16
poles. The cubic baseline uses the default bending penalty. The two
quintic fits minimize squared third derivatives scaled by mean grid-line
lengths, using the baseline's training RMS as their budget. The third
also caps the worst training miss at 0.5 mm, an example limit for this
experiment.

![Porsche zebra reflections for cubic, RMS-only quintic and peak-limited quintic fits](images/benchmarks/porsche.png)

Both quintic variants grade A+ on all four interiors after STEP readback
at 65 × 65. The peak limit lowers the worst held-out error from 0.928 to
0.518 mm and leaves the roof unchanged. On the doors, the closer fit
increases curvature variation (`cvEnergy`) while retaining two significant
extrema. The cubic baseline has three and fails on both doors.

The table compares the RMS-only and peak-limited quintics. Test distances
are in mm. Lower `cvEnergy` means less variation along the sampled curves.

| Panel | Test RMS | Test maximum | cvEnergy | Warm fit (ms) |
|---|---|---|---|---|
| Hood | 0.115 → 0.098 | 0.421 → 0.336 | 1.49 → 1.71 | 1.66 → 3.18 |
| Roof | 0.138 → 0.138 | 0.357 → 0.357 | 0.14 → 0.14 | 2.95 → 2.74 |
| Door −X | 0.229 → 0.091 | 0.928 → 0.476 | 13.22 → 56.87 | 2.94 → 3.50 |
| Door +X | 0.229 → 0.113 | 0.903 → 0.518 | 11.09 → 42.36 | 1.84 → 3.19 |

On a Xeon Platinum 8573C the first peak-limited fit took 11.75–15.40 ms
per panel. Warm times are medians of seven repeats after that first
factorization. Fit timings exclude file loading, sampling, inspection
and rendering. Omit the flag for the two-column comparison.

```sh
pip install -e '.[step,render]' DracoPy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche.py porsche.glb zebra.png --max-deviation 0.5
```

A second check uses `fit_panel_grid` with the same budgets and peak
limit, seams at row and column 16 and 10 × 10 poles per patch.
All 16 internal joins across the four reopened shells passed A+ at 36
samples per edge. The four windows do not meet, so this test does
not grade the car's physical panel gaps.

### Extra measurements between fitting stations

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche.py porsche.glb peaks.png --max-deviation 0.5 --compare-peaks
```

![Porsche zebra comparison of global backoff, joint fairing and joint fairing with additional mesh samples](images/benchmarks/porsche-peaks.png)

All three quintics use the same 16 × 16 poles, original grid, RMS budget
and 0.5 mm limit. The last fit also limits distances at 41,144 additional
locations across the four windows. Six subdivisions of each projected
triangle edge put both midpoints and centroids on a barycentric lattice.
The benchmark also includes crossings of mesh edges with window boundaries.
At each location a ray picks the first visible sheet of that panel.

The two independent checks use the original 4,096 cell centres and 40,000
uniform random rays (seed 17329). Both measure 3D distances at corresponding
parameters in mm. The door columns give curvature variation energy on
the two windows. All 12 faces graded A+ after STEP readback.

| Fit | Centre max | Random max | Random above 0.5 mm | Door −X | Door +X | Warm fit range (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Global backoff | 0.51764 | 0.56256 | 3 | 56.87 | 42.36 | 1.68–3.01 |
| Joint, grid | 0.61934 | 0.63031 | 260 | 17.77 | 14.81 | 1.71–8.81 |
| Joint, grid and mesh | 0.49998 | 0.50134 | 3 | 19.76 | 16.74 | 12.64–37.29 |

The additional measurements keep most of the improvement in curvature
variation and reduce large misses. Global backoff still fits more closely
on average. On the −X door, centre RMS rose from 0.091 to 0.243 mm with
joint fairing and mesh samples. Three random rays on the +X door exceeded
the sample limit. None of the fits guarantees a continuous maximum.
Warm timings include assembling the constraints and exclude ray casting,
inspection and rendering. Each is the median of seven repeats on one
BLAS thread.

The same extra measurements on four 2 × 2 patch networks gave a 0.49971 mm
centre maximum and a 0.50138 mm random maximum after STEP export and
readback. All 16 internal joins passed A+.

## Six Porsche windows and reflection lines

```sh
OPENBLAS_NUM_THREADS=1 python bench/porsche_highlight.py porsche.glb --output nets.npz
OPENBLAS_NUM_THREADS=1 python bench/primitive_snap.py porsche.glb snaps
```

Use the [pinned PlayCanvas GLB](https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb).
The first command compares two fits on the hood, roof, doors and glass.
`highlight.fit(points, axis, band=.5)` assumes a uniformly sampled
height field in mm viewed along a coordinate axis. It adds reflection
line variation to fairfit's curvature variation. For a fair comparison,
`energy="fairfit"` uses the production curvature residual on the same
12 × 12 quintic control nets. This isolates the objective from the
closed Catmull–Clark cage and its topology decisions.

For each of two orthogonal stripe families the screen gradient of
reflection phase gives line direction via its perpendicular, and stripe
frequency via its magnitude. Penalize its change relative to frequency,
regularizing near a stationary reflection at one cycle per face diagonal.
The fit balances the terms by their energies at the initial least-squares
surface. Both methods penalize squared distance and additional squared
excess beyond 0.5 mm. Larger errors are possible.

![Six Porsche windows with matched zebra lighting](images/benchmarks/highlight-six.png)

On 1,024 unseen cell centres per face, the combined direction and spacing
metric fell 18% on the hood, 2% on the roof, 42% and 46% on the doors,
17% on the windshield and 17% on the rear glass. Pooled distance RMS
rose from 0.1405 to 0.1410 mm. The maximum rose from 0.648 to 0.695 mm,
and the number outside the band from 12 to 17 of 6,144. Curvature variation
energy rose on five windows. Ten of the twelve individual STEP faces read
back at A+. Both windshields fail on a bump of 1.5 to 1.7 degrees (all
twelve passed before 2026-12-31). The median of six warm fit medians (seven repeats
each, one BLAS thread on a shared CPU) was 170 ms for curvature alone and
243 ms with reflection lines. The image uses one oblique stripe family.
Geometry and image derived from the Porsche 911 Carrera 4S by Karol Miklas
via PlayCanvas, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

### Inspecting rotated lights on STEP

Use `highlight.fit(points, axis, energy="highlight4")` to add the two
diagonal stripe families to the two screen axes. Each family uses its
own frequency. Their combined weight at the initial fit stays fixed.
On a rectangular scan both fit modes factor the two spline bases
separately. They share the height graph form of fairfit's curvature
residual with the trimmed-panel fitter.

```sh
OPENBLAS_NUM_THREADS=1 python bench/porsche_highlight.py porsche.glb --inspect lights --output lights/nets.npz
```

This writes the 24 STEP models, a matched zebra sheet and scores.
Run `python bench/porsche_zebra.py lights` for an offline
`lights/zebra.html` with synchronized angle, pitch and phase controls. The
independent check uses finite differences of reflected ray angles on a
129 × 129 grid after STEP readback. It resolves direction and relative frequency
change over one panel diagonal, using a 5° pitch and a one-stripe floor.
The table shows pooled RMS over the six windows for three pairs of
perpendicular lights. The 22.5° pair is between the fixed light banks.

| Fit | 0° | 45° | 22.5° | Source RMS mm | Peak mm | Outside 0.5 mm |
|---|---:|---:|---:|---:|---:|---:|
| Fairfit variation | 6.203 | 4.704 | 5.255 | 0.1405 | 0.648 | 12 / 6144 |
| Two lights | 5.113 | 4.836 | 5.226 | 0.1410 | 0.695 | 17 / 6144 |
| Four lights | 5.396 | 4.585 | 5.164 | 0.1407 | 0.660 | 12 / 6144 |
| All angles | 5.774 | 4.546 | 5.049 | 0.1409 | 0.649 | 12 / 6144 |

Four lights helped at rotated angles in aggregate. The diagonal score
still rose by 0.65% and 1.41% on the two doors relative to fairfit.
Of the 24 single faces 21 grade A+. The windshield fails on a bump in
every fit but the four-light one. Choose the fit after checking
the viewing conditions and the actual source miss.

## Primitive replacement and G2 repair

`primitivefit.snap_panel(surface, tolerance=.5)` tries planes, circular
cylinders, cones, spheres, ring tori and ruled developables on open
untrimmed panels. The latter include extrusions, generalized cones and
polynomial tangent sweeps. Parameter lines should follow the generators.
The tolerance is a sampled movement limit from the input surface at
matching parameters. A rejection keeps the original. In the second
command above, the least sampled peak movement among the candidates
was 2.01 mm on the Porsche roof, 8.03 and 8.02 mm on the sides and
4.34 mm on the hood. All four stayed freeform.

The typical generated remote (seed 0, pitch 0.5 mm) lost its false
crown on the 120 × 30 mm top window. The plane moved at most 0.083 mm
on the check grid and reduced RMS against the clean signed distance
from 0.0566 to 0.0462 mm. It read back at A+. The sharp perimeter
remains a design crease.

Use `primitiveblend.reblend(snapped, neighbour)` on an adjoining smooth
edge with open ends. The opposite edge keeps its position and first
two derivatives. For two neighbours use
`primitivefit.snap_strip(left, centre, right, axis="u")` on a tangent
strip with common parameter directions. Check the returned strip after
export. In a separate split-top test, snapping half the top opened
a 0.0686 mm internal gap. Repair moved the neighbour by at most 0.0723 mm
by its control hull. The reopened STEP join measured below 1e-10 mm,
1e-9 degrees and 1e-10 per mm in G0, G1 and G2. The split top graded A.

### Shared controls on a closed remote

`primitiveblend.plane_support(cage, seed, tolerance)` proposes a plane
from a region of fitted controls, grows its support through adjacent
in-band controls and refits using that support. It holds marked crease
vertices fixed. The displacement bound covers subdivision controls and
their convex combinations. Check the final STEP independently, especially
extraordinary caps and transitions involving mixed support.

`python bench/remote_snap.py out` compares the generated seed-0 remote
at 1 mm pitch before and after a 0.5 mm edit, using the same fitted cage
and G2 builder. The central false crown fell from 0.00895 mm to numerical
zero. Control nets of 13 of 46 patches lay on the shared plane, with
maximum control movement 0.2832 mm. Both exports had one closed solid,
116 joins and grade A. After the edit the largest G2 jump was below
9e-9/mm. Central top RMS to the synthetic form fell from 0.0202 to
0.0183 mm. Whole-body RMS rose from 0.1365 to 0.1378 mm. The intended
sharp outer rim still comes out rounded. This edit is opt-in.

### Checking an exact patch inside an unchanged rim

`python -m loadpath.benchmarks.porsche_blends porsche.glb patches`
tests the full central roof and side windows, then successively smaller
regions. `meshprimitive.fit_primitive` screens samples against planes,
cylinders, cones, spheres, ring tori and cubic extrusions. For triangulated
input, `meshprimitive.snap_panel` also checks the projection and triangle
interiors. The window test uses samples. Every full window exceeded
0.5 mm. Local successes use new paint rays in the candidate's chart.

`snapblend.place_target` adjusts rigid pose to minimise the integrated
squared third derivatives of the edit. `snapblend.reblend` preserves the
outer two derivatives, matches the exact central quarter of each parameter
span and checks a control hull bound on movement from the original spline.
Export the centre and eight transition patches, then measure all 12 joins
and 1,024 withheld points on each readback.

| Local trial | Primitive | Peak miss mm | Worst G2 /mm | Reflection RMS ratio, after / before |
|---|---|---:|---:|---:|
| Roof | Sphere | 0.122 | 3.1e-15 | 582 |
| −X door | Cubic extrusion | 0.343 | 2.6e-15 | 10.5 |
| +X door | Cylinder | 0.215 | 2.1e-15 | 8.0 |

All three passed A locally. The curvature change concentrated in the
transitions to the fixed rim. On the roof the initial angular field was
particularly quiet (1.92e-8 rad/mm²). The additional reflection check
recommends retaining all three original surfaces.

### Flatten a whole end selected by direction

`python -m loadpath.benchmarks.remote_snap out --zebra` chooses the +Z deck
of the generated remote using the fitted control hulls. It needs no clean
plane samples or seed face. It rejects design creases and uses a common
Bernstein fade on the four neighbouring splines. On seed 0 at 0.5 mm pitch,
17 faces became one native plane. After STEP readback, height range fell
from 0.1599 mm to numerical zero, while deck RMS against the clean field
fell from 0.0299 to 0.0212 mm. All 12 affected joins measured below
5.4e-11/mm in G2. Four existing shoulder ripples remained. This closed
30-face solid still fails the whole-part curvature check.

### Fixed studio lights on a closed cage

`reflection.polish(cage, mesh, band=.5)` starts from `fair_fit`. It measures
angular reflection phase in world light frames, with squared excess
distance to fixed source correspondences. The 0.5 mm band is soft.
The default sums angular frequency and direction energies. Set
`balance=True` to give the two equal weight at the initial cage.
`reflection.measure_face` integrates inside the actual STEP trims.

Large spline grids reuse the basis derivatives of each occupied row
and column after classification. At fixed U, all retained sites in one
V span use the same U contractions, even across a hole. The evaluator
still sums in V in pole order with separate multiplies and adds.
Fusing those operations on a cubic test sheet left a tiny nonzero
tangent at a collapsed station and made an undefined field look flat.
Small batches keep the paired evaluator under the existing workspace
limit. Periodic faces still use pointwise OpenCascade classification.

On the five joined, polished Carrera windows at grids 7, 64, 97 and
128 and a separate 163-face Carrera export at grid 64, all nine
derivatives and reflection metrics matched `737fde46` exactly at
889,155 retained sites. The 128 grid used the six orthogonal view
and light-axis pairs from the closed-cage benchmark below. The other
grids used two oblique views. These are sampled field measurements
on reopened surfaces, independent of fitting.

For the 20 joined faces, median preparation time at grid 128 fell
from 261 to 135 ms in 18 alternating warm pairs on one core. This
includes classification, derivatives and area weights. The full
two-view measurement at the default grid 64 took 249 vs 220 ms
in 18 pairs. STEP loading and compilation are excluded. With empty
compilation caches, one first measurement of a windshield face at
grid 128 took 4.59 vs 5.14 seconds. Small grids can also cost more.

For multi-view STEP checks, `measure_face` now processes sites in
blocks and reuses normal projections along identical directions within
each block. All views keep their original weights and order. Only area
and three scalar integrands per site survive for the final reduction.
The 2 MiB basis budget sizes individual working arrays. At this stage
the full derivative grid still grew with the number of retained sites.

The same 889,155-site check matched `863800cb` exactly. For the first
windshield face at grid 256 with the six orthogonal pairs, median wall
time fell from 362 to 272 ms in 16 alternating warm pairs on one core.
Peak allocation measured separately with `tracemalloc` fell from 79.5
to 29.1 MiB. At grid 64 with six views the cache instead raised the
peak from 5.0 to 5.9 MiB. At grid 128 with 18 independent oblique pairs
(NumPy default RNG seed 153, standard normal vectors), peak allocation
fell from 39.9 to 8.6 MiB but median paired time rose 7% over 14 pairs.
These measurements include preparation and exclude STEP loading.

Reflection scoring began processing one component across contiguous sites
and retaining just total and turning energy for each site and view. Fitting
still uses both mixed Hessian entries and the full complex derivatives.
Against `e003a48c`, all 243 Carrera reflection reports above matched
exactly. The control-point Jacobians also matched byte for byte on the
first face of each window, with two, six and 18 views.

Repeating the 18-view windshield check at grid 128 took 301 vs 131 ms
on one core (14 alternating warm pairs, median paired change −56.9%).
A second set of directions from seed 154 took 278 vs 129 ms. For the
original directions peak traced allocation including preparation fell
from 8.59 to 7.31 MiB. With two oblique views at grid 64, the first
windshield face instead used 3.61 vs 3.86 MiB. Measuring all 20 joined
faces at that setting took 220 vs 139 ms in 18 pairs.

For large spline grids with local support, `measure_face` now evaluates
derivatives one reflection block at a time. It selects the evaluator
using the full retained count, then resumes in grid order even across
a cut or a partial row. Polynomial surfaces write nine XYZ derivatives
directly into each block. Rational surfaces also compute positions and
weights for the quotient rule. The trim mask, weights and scalar
reductions still grow with grid size.

Against `4ffc059c`, all 243 Carrera reports above matched exactly.
On the first windshield face with six orthogonal pairs, peak traced
allocation fell from 29.1 to 7.4 MiB at grid 256 and from 116.3 to
15.1 MiB at grid 512 (four alternating pairs measured separately).
Median wall time at grid 512 fell from 488 to 416 ms in 12 alternating
warm pairs on one core. At grid 64 with two oblique views, the same
face stayed at 3.86 MiB and measuring all 20 joined faces took 132 vs
120 ms in 18 pairs. These measurements include preparation and exclude
STEP loading and compilation.

For a resolved phase gradient with unit direction `d`, reflection
scoring now measures spacing energy as `|H d|²`, the same projection
used in balanced fitting. Subtracting turning energy from total energy
could erase a small signal or give a pure turn enough apparent spacing
variation to enable balancing. At an unresolved gradient the full
energy still counts as spacing. On horizontal graph jets with gradient
proportional to `(1, k)` and Hessian proportional to the outer product
of `(-k, 1)` with itself, 26 of 256 integer directions (k from 1 to 256)
exceeded the balance threshold on `c6f439e4`. None did with the projection.

On the 20 joined Carrera faces, compare the split against
`|H A|² / |A|²` in extended precision using the same double-precision
weighted Hessian H and gradient A. At 4,096 independent uniform UV
sites per face (PCG64 seed 1562) across the two oblique, six orthogonal
and 18 seed-153 views, p99 relative spacing energy error fell from
6.25e-15 to 5.06e-16. The worst fell from 2.12e-10 to 8.70e-14 while
the median rose from 1.12e-16 to 1.31e-16. All 243 reports above kept
their total and direction metrics. The extra spacing array raised
peak traced allocation at grid 512 with six views from 15.13 to
15.35 MiB on the first windshield face. Median paired wall time there
fell 8.5% (12 alternating warm pairs on one core). On all 163 irregular
faces at grid 64 with two views it rose 3.0% (10 pairs).

On STEP spline grids large enough for compiled local derivatives,
`measure_face` now evaluates the reflected ray, phase gradient, Hessian
and three energies together for each site. It keeps the original normal
projections, both mixed Hessian entries and the reduction across views.
Small grids and the complex fitting derivatives still use NumPy. Strict
floating-point diagnostics also use NumPy, and a nonfinite intermediate
in the energy split triggers a repeat of that light in NumPy.

All 243 reflection reports above matched `d5770470` byte for byte. The
compiled loop covered all 20 joined faces at grid 64 and 88 of the 163
irregular faces (224,311 of 290,395 retained sites). On the first
windshield face, peak traced allocation with six views fell from 5.64 to
4.67 MiB at grid 128 and from 15.35 to 14.38 MiB at grid 512. Compilation
costs extra on a cold start. With empty Numba caches, two first calls
at grid 128 took 4.1–4.9 seconds before and 5.0–6.3 seconds after.

In alternating warm pairs on one core, grid 64 with two oblique views
took 122 vs 101 ms across the 20 joined faces (18 pairs). Grid 256 on
the first windshield face with six views took 114 vs 74 ms (16 pairs).
The 18-view check there at grid 128 took 85 vs 50 ms (14 pairs).
All 163 irregular faces at grid 64 with two views took 1,241 vs
1,212 ms (10 pairs, median paired change −8.3%).
These medians include preparation and exclude STEP loading and compilation.

For STEP direction and spacing measurements, the phase resolution
test now uses the area derivative with respect to the normalized UV
box. Its local length is `sqrt(|Su × Sv| Δu Δv)`, where the widths
cover the face box, independent of the sampling grid. This cancels
independent affine changes of U and V units. Integration still uses
the original area derivative and cell weights. Fitting is unchanged.

On natural rectangular copies of the 20 reopened joined faces, use the
two oblique views at grids 7 and 64. Multiply both knot ranges by
powers of two with exponents −6, 6, 12, 18, 20, 22, 24, 26, 28 and
32, then try exponent pairs (−8, 8), (32, 16) and (16, 32). The
1,077,700 sampled positions matched exactly. Against `b856b982`,
reports differing from their unscaled copies fell from 241 to zero
out of 520. The old test lost all direction energy in 96 cases.
These extreme knot ranges stress the resolution test. The original
243 STEP reports matched byte for byte.

In the same comparison, measuring the 20 original faces at grid 64
with two views took 121 vs 128 ms (24 warm pairs). The first
windshield face at grid 512 with six views took 327 vs 347 ms
(16 pairs). Both paired 95% bootstrap intervals included zero change.

Run `python -m loadpath.benchmarks.concept_highlights CarConcept.glb out`
on [CarConcept](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept)
by Darmstadt Graphics Group and Eric Chadwick, CC BY 4.0. At one-tenth
scale this rebuild produced 324,444 envelope triangles, 111 lines and 32
quads. The six largest STEP faces are matched by position. Their pooled
field RMS fell 22% with standard polishing and 12% with balanced polishing.
Whole-body distance RMS was 2.459, 2.464 and 2.422 mm for fairfit, standard
and balanced fits. All retained the same four curvature failures at grid 36.
The cage missed the target band substantially. Keep this opt-in.

## Trimmed paint faces and bounded edits

Run these independent checks alongside the window study above, with the same pinned GLB.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m loadpath.benchmarks.highlightfit porsche.glb trims --repeats 3
python -m loadpath.benchmarks.primitive_snap porsche.glb bounded
```

The six largest paint regions on `boot.008_0` include the roof strips and
exclude glass. For these open sheets `highlightfit.fit_panel` minimizes
changes in angle and log spacing of angular reflection lines across the
trim. Four light orientations share a stationary-highlight regularizer.
The soft squared-distance term targets 0.5 mm vertex RMS. Compare with
`fairfit.variation_residual` on identical 10 × 10 quintic nets.
For closed cages use `fair_fit(cage, mesh, energy="highlight", rule="morozov", sigma=.5)`
to measure the same field relative to each local tangent plane. The cage
solver defaults are unchanged.

Reopen the 18 trimmed STEP files and measure at three interior points per
triangle, rotating the lights 22.5° from training. Rates and centre RMS
are area-weighted. Times are median CPU seconds for all six fits after
warmup with rotating order, excluding STEP I/O.

| Objective | Direction rad/m | Log spacing /m | Centre RMS mm | Peak centre mm | CPU s |
|---|---:|---:|---:|---:|---:|
| Scattered panel jerk | 2.448 | 4.083 | 0.455 | 1.956 | 0.018 |
| Fairfit variation | 2.400 | 4.179 | 0.473 | 1.924 | 0.715 |
| Angular highlight | 2.345 | 3.887 | 0.476 | 2.088 | 1.303 |

All individual faces graded A+. Direction improved on five faces and
worsened 0.04% on the roof. Spacing improved on six. Peak vertex error
rose from 2.365 to 2.578 mm. Keep the curvature default for now.

![Held-out stripes on six trimmed faces](images/benchmarks/highlight-trims.png)

Derived STEP faces and image from Karol Miklas's Porsche 911 Carrera 4S
via PlayCanvas, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

For a movement bound, `primitive_snap.snap(surface, .5, neighbours)`
shares the primitive candidates above and also fits circular sections
translated along a spline. It bounds the rational difference on each
common Bézier rectangle, including each edited neighbour. Supply full
smooth edges as (side, neighbour, neighbour side) triples. Orientation
and sewn G2 checks are sampled. Failure returns the original strip.
This budget limits the edit from the fitted patch. Source error is separate.

* The remote interior deck became planar within 0.066 mm of the fit.
  Best-plane RMS fell from 0.0247 mm to numerical zero and clean-shape
  RMS from 0.0565 to 0.0506 mm. The single face retained A+.
* The full roof and both door windows failed the 0.5 mm bound. Two of
  nine cells per door qualified independently, neither after blending.
* The roof's centre half accepted a circular sweep with a 0.4691 mm
  bound and neighbours below 0.457 mm. Test RMS rose from 0.238 to
  0.286 mm. The two artificial seams had worst G2 error below
  7.2e-9/mm after STEP readback. Both roof and remote split strips
  graded A. G2 alone does not guarantee A+ highlight flow.

## Rotating the stripe lights

`highlight.fit(points, axis, energy="isotropic")` minimizes the mean
relative reflection variation over every in-plane light direction. The
orthographic view is fixed. For phase gradient matrix G, let A be G Gᵀ
plus the original inverse squared diagonal regularizer. For a uniformly
rotated unit light direction l, the mean of l lᵀ / (lᵀ A l) is
(A + √det(A) I)⁻¹. This gives an exact two-dimensional weighting of the
two phase Hessians without adding sampled lights to the solver.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_highlight.py porsche.glb --output nets.npz --step-dir reopened
```

The same six windows use 33 × 33 input samples each. Measure the STEP
readback at the 32 × 32 cell centres, explicitly summing over 180 light
angles (0.5°, 1.5°, …, 179.5°). Report twice the angular mean to match
the existing two-light scale. The median of the six per-window changes
in that score is relative to fairfit. Timings are medians across the six
warm seven-repeat medians on a shared CPU, excluding export and checks.

| Fit | Median change | Pooled RMS mm | Max mm | Beyond 0.5 mm | ms/window |
|---|---:|---:|---:|---:|---:|
| Fairfit | — | 0.14049 | 0.6480 | 12 | 74.5 |
| Two directions | −5.7% | 0.14095 | 0.6946 | 17 | 115.2 |
| All directions | −8.7% | 0.14094 | 0.6492 | 12 | 115.5 |

The all-direction fit lowered the angular mean on all six windows.
Against fairfit, median direction and spacing energy fell 17.9% and
4.7%. Curvature variation increased on five windows. Against two lights,
the median score fell 3.2%, but the direction component rose on five and
the worst light angle got worse on four. All 18 faces graded A+ individually
at grid 65. The default remains the two-light fit.

## Replace a crowned cap on a solid

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/primitive_panels.py --out remote-cap
```

`primitivecap.snap_planar_cap` takes a seed face and XYZ samples of the
intended plane on a single-shell STEP solid. It replaces a connected
disk of shallow B-spline faces with one trimmed analytic plane. Each rim
edge must be a whole side of a separate smooth shoulder. It rejects design
creases, checks the cap control hull against the plane and bounds shoulder
pole moves. Project three rows for G2, fair the fourth with a common
correction around the rim and retain the far three rows. Check sampled
normals, adjacency, closure, all edited joins and the shoulder curvature
combs after export before accepting the edit.

On the typical generated remote (seed 0, 0.5 mm pitch), 17 faces became
one plane and all four shoulders stayed within 0.326 mm of the originals.
The solid went from 46 to 30 faces with no open edges. The worst G2 error
at the new rim was 7.1 × 10⁻¹³/mm or less. Shoulder curvature variation
fell 12–24% at grid 73. Sampling and editing added 2.35 s to a 31.23 s
reconstruction in one run.

On 3,072 separate cell centres covering 120 × 34 mm, clean signed-distance
RMS fell from 0.02972 to 0.02081 mm. Whole-part two-way RMS fell from
0.1652 to 0.1633 mm. Vertical p99 against the noisy scan rose from 0.998
to 1.017 mm. Twelve faces still failed the curvature-turn check, so the
whole solid remains below Class A.

## Fixed-view angular stripes and extra source probes

**Windshield grades from here to "Reducing peak error on the six trimmed
faces" were taken before 2026-12-31 and no longer hold.** Rerun that day,
the windshield from every fit in `bench/porsche_reflection.py` carries a
wave of 1.5 to 2.2 degrees (at 129 stations) near one end. It adds too few
extrema for the old limit but shows in the stripes, so the windshield now
grades none. Read "all six" as the other five windows, which kept A+ in
every variant rerun. The error and reflection measurements still hold.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/porsche_reflection.py porsche.glb angular
python bench/porsche_reflection.py porsche.glb guarded --guard
python bench/primitive_bounds.py porsche.glb strips
```

`highlight.fit(points, axis, energy="angular")` adds an orthographic
reflection field to fairfit's curvature variation. The Hessian of stripe
phase measures both the change of stripe frequency and the turn of
the lines weighted by frequency. This uses the surface metric. The fit
suppresses singular views along the strips. `stripefield.metrics` reports
unweighted area RMS at independent cell centres. For a cage use
`fairfit.fair_fit(cage, mesh, highlights=stripefield.Field())` to add the
same term in a fixed view. The existing local normal-view objective remains
available as `energy="highlight"` on the cage.

For several lights in one view, use
`stripefield.Field(angles=[35., 125., 80.]).metrics(surface, n=65)`.
This returns one unweighted report per angle in input order. Surface
derivatives and the reflected component along the view are shared.
Each angle has its own excluded area where the phase is singular.
The fit also shares view derivatives within each residual evaluation.

For repeated views of a fixed surface, build one inspection grid. Each
call supplies its own strip angles and camera frame.

```python
grid = stripefield.InspectionGrid(surface, n=65, boundary=True, boundary_factor=4)
for view in [(0., 0., 1.), (.25, 0., 1.)]:
    field = stripefield.Field(angles=[35., 125., 80.], view=view)
    reports = grid.metrics(field)
```

The grid stores centre and optional perimeter frames, including any
`boundary_span_samples`. It recomputes phase exclusions and peaks for
each light. Rebuild after editing the surface or changing the sampling.
Use `Field.metrics` for a single inspection or adaptive refinement.

Across the six reopened Carrera faces, 17,784 reports matched fresh
sampling on `05ab5d31` exactly. With the three lights and grid above,
median warm CPU time per face and view fell from 1.937 to 0.485 ms.
Each timing included one grid build for 13 views from −24° to 24°
about Y, with 14 alternating pairs per face on one logical CPU. The
grid retained a median 714 KiB per face. With 180 lights and centres
only, the saving was smaller at 11.700 to 10.973 ms per view.

To reuse extra interior probes between views, pass `inset_factor=4`
to `InspectionGrid` for lines near the edges, `span_samples=12` for
sites inside each knot cell, or both. Only the interior peak and its
UV can change. The grid retains the extra frames. For a native spline
the span sites alone cost `span_samples`² frames per knot cell.
Fresh sampling streams the tiles.

Adding both options to the example above gave the same reports as
fresh sampling on `46a0e779`. Over the same 13 views, median warm CPU
time per face and view fell from 6.483 to 1.597 ms including one grid
build per sweep (12 alternating pairs per face). The grid retained
a median of 1.82 MiB per face. The extra probes found higher interior
peaks than the centres alone in 200 of 234 reports. On the windshield
at +20° with a 35° light the peak rose from 148.38 to 170.50 µrad/mm².
A separate OpenCascade check with 129 × 129 centres, inset factor 8
and 24 samples per span found 173.01 µrad/mm². Even a fine grid can
miss a higher peak.

For a sequence of views, `grid.sweep(fields)` returns one list of
reports per field, preserving both camera and light order.

```python
import math

grid = stripefield.InspectionGrid(surface, n=65, boundary=True, boundary_factor=4,
                                  inset_factor=4, span_samples=12)
fields = [stripefield.Field(angles=[35.], view=(math.sin(t), 0., math.cos(t)))
          for t in map(math.radians, range(-24, 25, 4))]
reports = grid.sweep(fields)
```

With one to three lights per view, Numba can reuse the same packed
curvatures and reduction buffers for all views of one tile. The first
sweep may need to compile the kernel. Use `grid.metrics(field)` for a
single view. If any field has four or more lights, the sweep keeps
the usual per-view light batching.

On six reopened Carrera panels the example above took 0.933 ms per
face and view against 3.632 ms for separate calls on `2990b758`.
These are warm CPU medians including one grid build per sweep, with
14 alternating pairs per face on one logical CPU. With the grid
already built, time fell from 3.135 to 0.399 ms. With the three lights
above and setup included, it fell from 1.605 to 1.376 ms. All 1,944
reports across seven sampling and lighting configurations matched
the separate calls exactly.

For a peak near an edge, increase the perimeter density independently.

```python
field = stripefield.Field(angles=[35., 125., 80.])
reports = field.metrics(surface, n=65, boundary=True, boundary_factor=8)
```

This splits each gap between the original perimeter samples into eight
equal UV intervals, including the shorter gaps beside the corners.
It checks 2,112 perimeter sites instead of 264 before filtering. Compare
`boundaryPeak` at `boundaryPeakUV` with `fieldPeak` at `fieldPeakUV`.
The 65 × 65 interior samples and all RMS measurements stay fixed.
Use successive multiples such as 1, 2, 4 and 8 to retain the earlier
sites. Increase `n` to investigate interior peaks. These checks sample
the UV rectangle, including seams, and do not follow trim curves.

To check for an interior peak between samples, pass `peak_factor=8`
to the same call. For each light this subdivides the gaps from the
strongest centre to its neighbours along both axes. At the first and
last centres it subdivides the half-gap to the edge, excluding the edge
itself. Lights with the same winning centre share a grid of at most
17 × 17 sites. The reported `fieldPeak` and `fieldPeakUV` use the
strongest actual sample, keeping the original on a tie. This also works
without `boundary=True`. Area averages and perimeter reports stay fixed.
The search is local. Increase `n` to check for a peak in another region.

To follow competing peaks, add `interior_peaks=2` with `peak_factor>1`.
The default is one centre. Each extra centre must exceed all its valid
neighbours, including diagonals. Each light ranks its own candidates
by decreasing strength, keeping UV grid order on ties. Lights can share
a window without inheriting one another's candidates. Extra windows cost
more evaluations and can still miss a narrow peak or a flat ridge.

On six reopened Carrera `balancedRim` faces, compare 32 lights per face
from 2.8125° to 177.1875° in 5.625° steps. At `n=17`, `peak_factor=4`,
the reference checks all 71 × 71 interior sites on the subdivided grid.
Two centres reduced the number of missed maxima from 11 to 5 out of 192
and the largest underestimate from 12.62% to 1.20%. On the windshield
at 104.0625° the interior peak rose from 11.658 to 13.342 µrad/mm²,
matching that reference. The separate perimeter peak at
`boundary_factor=4` was higher still at 14.246 µrad/mm².

The NumPy search checks the two neighbours in the same column and the
three-site maximum in each adjacent column. Missing sites retain their
grid positions. Dense derivative grids expose their three axes directly
when computing the probe frames. On the six faces above, all peak
locations, area statistics and perimeter reports matched `fbf08f00`.

| Centres | Peaks per light | Lights | Median CPU per face, ms | Paired CPU saved |
|---:|---:|---:|---:|---:|
| 17 × 17 | 2 | 32 | 15.35 → 12.74 | 14.1% |
| 65 × 65 | 2 | 32 | 22.92 → 18.95 | 16.7% |
| 65 × 65 | 4 | 180 | 88.96 → 73.35 | 19.3% |

Both refinement factors were 4. Warm single-thread inspections excluded
fitting and STEP reads. The 32-light timings used 18 alternating trials
per face, averaging three sweeps per trial. The 180-light timings used
12 trials of one sweep from 0.5° to 179.5° in 1° steps. Savings are the
median of the paired fractional reductions.

For multi-light float64 sweeps with Numba, the search tests neighbours
in the same row first. Only surviving sites need the adjacent rows.
Each 2 × 2 block holds at most one strict peak, so a single index buffer
can serve all lights. A plateau still keeps its first global winner.
Single-light calls use the NumPy search.

Against `1c2b21f9`, a 180-light sweep on the six reopened faces took
28.40 → 22.51 ms per face (median warm CPU, 20 alternating pairs per
face, one thread). This used `n=17`, `interior_peaks=3`, `boundary=True`,
`peak_factor=4` and `boundary_factor=4`. All readings matched exactly.

Multi-light searches group the derivative projections in each local
window by normal and reciprocal tangent. The same 13 dot products take
three NumPy calls. On the six reopened faces, with `interior_peaks=3`,
`peak_factor=4` and 32 lights, median warm CPU per face fell from 8.32
to 7.66 ms at `n=9` and from 13.06 to 11.93 ms at `n=17` against
`e8c05963` (16 alternating pairs per face on one thread). Peak values,
locations and area readings matched exactly.

Set `peak_factor`, `inset_factor` and `boundary_factor` to 16 to check
finer windows and the first inset lines. On the hood at 1.5°,
the third window raises the two-window reading from 4.428785 to
4.429298 µrad/mm² and moves the peak from U = 0.8125 to U = 0.5037.
With 32, 64 and 180 evenly spaced half-step lights, three windows and
the inset lines matched the 287 × 287 scan at all 1,656 peak locations
and within 1e−9 relative in value. At `n=9` they still missed 8 of 192
interior peaks in the 32-light sweep, by up to 2.36%.

To check for peaks between centre lines, set `gap_factor` above 1.
Each light ranks the midpoints of the (n + 1)² rectangles between
successive centre lines and the edges. Refine the strongest rectangle
or set `gap_cells` to inspect several, including adjacent ones. The
perimeter stays separate. Odd factors retain the midpoint in addition
to the subdivision samples. The default `gap_factor=1` skips this pass.

```python
rows = field.metrics(surface, n=11, peak_factor=16, interior_peaks=3,
                     inset_factor=16, boundary=True, boundary_factor=16,
                     gap_factor=16, gap_cells=2)
```

On the Carrera windshield at 23.5°, the second rectangle raised the
sampled interior peak from 9.1723 to 9.9704 µrad/mm². Across the six
faces and 180 lights, this recovered all 17 misses against the 191 × 191
grid. Median warm CPU per face was 61.3 ms without the gap pass, 72.1 ms
with two rectangles and 337.9 ms for the full scan (five trials per
face in rotating order on one thread). At `n=9`, one rectangle sufficed
for all eight misses in the 32-light sweep above. The search changes
only `fieldPeak` and `fieldPeakUV`. A weak midpoint can still hide a
narrow peak.

For a short list of rectangles, each light takes successive maxima in
UV order, keeping the first site on ties. With 65 centres per axis,
this avoids sorting 4,356 midpoints per light. Against `205e51af`, the
example above with `n=65` took 194.86 → 155.68 ms per face. With only
`n=65`, `gap_factor=4` and `gap_cells=2`, it took 88.03 → 40.06 ms.
Both use 180 lights on the six reopened faces (median warm CPU, 12
alternating pairs per face, one thread). All readings matched exactly.

For a complete check of the subdivided interior grid, use
`field.metrics(surface, n=17, peak_factor=4, interior_peaks="all")`.
This visits all 71 × 71 interior sites, including the shortened gaps
next to the edges. It retains the original 17 × 17 area quadrature.
The original winner takes precedence on ties, then new U lines in UV
order. All lights share batches of at most 17 × 17 tangent frames.
Use `boundary=True` to check the perimeter separately. Sharper peaks
can still fall between samples.

On the six faces and 32 lights above, the full scan matched all 192
interior maxima from Open Cascade derivatives at each of `n=9`, `17`,
`33` and `65`. With both factors set to four, two local peaks and the
full scan took 11.39 and 15.95 ms per face at `n=17` (median warm CPU
over eight alternating pairs per face). The perimeter exceeded all five
missed interior peaks. At `n=9` the full scan also raised eight combined
peaks. On the windshield at 36.5625°, it found 10.124 µrad/mm² inside,
above both the local result of 9.928 and the perimeter peak of 9.977.

To check between the full grid's samples, set `local_peak_factor`.
For example, this scans 71 × 71 interior sites, then searches each
light's winning neighbourhood at the spacing of a 287 × 287 scan.

```python
rows = field.metrics(surface, n=17, interior_peaks="all", peak_factor=4,
                     local_peak_factor=4, boundary=True, boundary_factor=16)
```

The second pass splits both adjacent gaps on each axis, including
the shorter gaps at the edges. It adds at most 72 sites per light
here (9 × 9 minus the 3 × 3 already checked). It only updates
`fieldPeak` and `fieldPeakUV`. The default of 1 skips this pass.

Across the six reopened Carrera faces and 180 lights from 0.5° to
179.5°, the mean interior shortfall against the 287 × 287 scan fell
from 1.253% to 0.022%. On the windshield at 56.5°, the sampled peak
rose from 16.720 to 18.441 µrad/mm². Median warm CPU time per face
was 29.1 ms for the 71 × 71 scan, 40.3 ms with the local pass and
363.7 ms for the 287 × 287 scan (six runs per face in balanced order
on one logical CPU, all with the same perimeter). A stronger peak
can lie outside the winning neighbourhood. At 1.5° on the hood, the
local pass found 4.4288 µrad/mm² and the finer scan found 4.4293.
Neither search bounds the continuous maximum.

To look for peaks just inside an edge but outside the winning
neighbourhood, add `inset_factor=16` to the call above. This checks the
first and last rows and columns of the open 287 × 287 grid, 1/544 of
the UV range from each edge. All lights share the 1,144 sites. This
pass can also run alone. It leaves the perimeter and area statistics
unchanged and defaults to off (`inset_factor=1`).

In the same 1,080 face and light combinations, 33 interior peaks fell
short of the dense scan by more than one part per billion before the
inset pass. It recovered 32, leaving the hood miss above. On the
windshield at 83.5°, the interior peak rose from 11.465 to 11.924
µrad/mm², in agreement with Open Cascade derivatives. The perimeter
already exceeded all 32 recovered peaks. In six balanced trials per
face on one logical CPU, median warm inspection time for 180 lights
was 42.2 ms with local refinement, 44.2 ms with the inset pass added
and 386.3 ms for the full 287 × 287 scan.

Multi-light inspection groups the strip directions into blocks. Each
direction still occupies one column in its own matrix-vector product,
preserving the rounding of separate lights. Fewer than four lights or
less than four lights' worth of probe workspace use separate calls.

For area statistics, the compiled sweep finds each light's first
unweighted maximum, then reuses its three projection rows for the
weighted field, spacing and direction terms. NumPy sums each term
across sites for a block of lights, preserving the original site order.
Competing peak searches still need the full row of squared norms and
reduce one light at a time. Lights with a masked phase or a possible
sum overflow use separate NumPy reductions to preserve diagnostics.

On the six reopened Carrera faces, all 6,696 reports matched
`8e602629` exactly. For `field.metrics(surface, n=17)` with 180 lights
from 0.5° through 179.5°, median warm CPU time per face fell from
4.43 to 2.76 ms. At `n=65` it fell from 16.77 to 14.38 ms. These
measurements used 24 and 12 alternating pairs per face respectively
on one logical CPU. The smaller grid used three sweeps per timing.
At `n=17`, one and three lights showed no clear change. With the
local and inset passes above, the 180-light sweep took 46.03 and
43.22 ms (12 alternating pairs per face).

On those six faces at `n=17`, with both factors at four and
`interior_peaks="all"`, all 1,080 reports for lights from 0.5° through
179.5° matched `1478c15f` exactly. Median warm CPU time per face fell
from 59.86 to 43.95 ms for 180 lights and from 15.36 to 12.78 ms for
32 lights (12 and 16 alternating pairs per face respectively). With
32 lights, median peak traced allocation rose from 0.19 to 0.38 MiB.
The three-light and `n=65` full scans showed no clear speedup.

With area sums grouped by light block, all 7,776 reports across ten
inspection settings on the six reopened Carrera faces matched
`cfbda82d` exactly. For 180 lights from 0.5° through 179.5°, median
warm CPU time per face for the centre grid fell from 1.331 to 0.677 ms
at `n=9` and from 1.872 to 1.322 ms at `n=17` (24 alternating pairs
per face, three sweeps per timing, one logical CPU). The default
`n=65` grid still uses separate reductions and showed no clear speedup.
Open Cascade third derivatives independently reproduced the three
RMS values and sampled peak in all 4,536 centre reports to within
5 × 10⁻¹² relative error.

Peak-only probes now find the first maximum for each light in a block
in one compiled call, reusing a single row of squared norms. Only lights
with invalid samples need a NumPy replay. Each block releases its
projections before the next one. On the same six faces and settings,
all 1,080 reports matched both `231f3996` and NumPy exactly.

| Lights | Median warm CPU per face | Median peak traced allocation |
|---:|---:|---:|
| 32 | 12.81 → 10.80 ms | 0.379 → 0.215 MiB |
| 180 | 40.03 → 27.00 ms | 0.492 → 0.319 MiB |

These comparisons against `231f3996` used 16 and 12 alternating pairs
per face on one logical CPU. Tracing ran separately after warmup.
The extra kernel can cost time on first use. With 32 lights at `n=65`,
large tiles still use separate products and the CPU change was inconclusive.

With `boundary=True, boundary_peak_factor=2, boundary_peaks=3`, each
light bisects the gaps next to up to three perimeter peaks. At a corner
this adds just one midpoint on each incident edge. Lights that share
that midpoint now evaluate its phase derivatives together. Each light
still excludes its own singular reflections before computing the norm.

At `n=17` with 180 lights, median warm CPU time per reopened Carrera
face fell from 10.84 to 7.02 ms against `7e54a92b` (32 alternating
pairs per face on one logical CPU). Both doors and the windshield used
the new path. The other three panels had no shared midpoint blocks.
All 1,080 reports matched, including peak positions and sample counts.

For short lists of competing perimeter peaks, the compiled sweep
keeps the first global maximum and inserts strict local maxima in
descending order. Equal values retain their original sample order.
The same 180-light comparison against `d4c8fe68` took 6.85 → 5.76 ms
per face (median warm CPU, 32 alternating pairs per face). All 1,080
reports matched. Open Cascade third derivatives confirmed the order
of all 3,240 candidates. For 61 of the 1,080 readings, refining a
secondary candidate found a stronger sample than refining only the
winner. The first call may incur compilation time.

A narrow knot span can fall between perimeter samples. On native
splines, use `boundary=True, boundary_span_samples=12` to add 12
Chebyshev nodes per span along each edge. Each side keeps its original
sites, including any `boundary_factor` subdivisions. Coincident sites
count once. Local refinement uses the merged grid, so its probes can
move and a refined peak can decrease. Area and interior reports stay
fixed. These samples cover the UV perimeter only.

On the six reopened Carrera `balancedRim` faces, with `n=9`,
`boundary_peak_factor=4` and `boundary_peaks=3`, the worst shortfall
over 180 lights per face fell from 7.63% to 0.065% against Open Cascade
third derivatives sampled at 4,097 sites per edge. Uniform subdivision
(`boundary_factor=9`) reached 0.030% on those evenly spaced spans.
To test uneven spacing, we split the same splines into Bézier spans
and moved each parameter break from t to t³, keeping the control
points fixed. The worst shortfall there was 10.95% with uniform
subdivision and 0.062% with the span probes. Neither search bounds
the true peak.

Local refinement subdivides each selected gap once per edge, even
when different lights select opposite ends. The lights share curvature
frames but keep their own windows and phase masks. In the 180-light
span scan above, the six faces needed 313 distinct gap subdivisions
across 23 edges, down from 502 subdivisions across 257 peak windows.
All 1,080 reports matched `3d71bc34`. Median warm CPU time per face
fell from 7.66 to 6.31 ms over 24 alternating pairs per face on one
logical CPU. With the same local refinement at `n=17` and no extra
span probes, time fell from 5.90 to 5.12 ms.

For a native spline, pass `span_samples=12` to probe every nonempty
knot cell independently of the winning centre. This adds up to 12 × 12
Chebyshev nodes per cell, concentrated near the knots. The lights share
these probes. The strongest interior sample sets `fieldPeak` and
`fieldPeakUV`. RMS, excluded area and boundary reports stay fixed.
On the reopened Carrera windshield (`balancedRim`, 98.4375°), with
`n=65` and both refinement factors at 4, this raised the interior
reading from 11.354 to 11.904 µrad/mm². A 257 × 257 grid with the same
refinement gave 11.949 µrad/mm². Both searches can miss narrower peaks.

When both factors are equal and greater than one, the local axes are
slices of the perimeter grid. Native splines reuse the basis rows through
the third derivative. Each light still searches only its own neighbourhood.
At `n=65` with both factors set to 8, the 180-light sweep on 24 reopened
Carrera C3 patches requested 384 basis tables, down from 5,280 on the
standard fit and 5,256 on the dense fit. Counts include cache hits.

| Fit probes | Three lights, ms | 180 lights, ms | Sweep CPU saved (95% interval) |
|---|---:|---:|---:|
| 45,735 | 123.2 → 112.7 | 2,121 → 1,925 | 9.2% (5.4–14.4%) |
| 438,951 | 131.0 → 114.7 | 2,315 → 2,002 | 13.5% (10.5–16.7%) |

These are warm inspection CPU medians against `ba840f2b` on one logical
CPU, excluding fitting and STEP reads. The three angles above used 30
alternating pairs. The sweep from 0.5° through 179.5° used 12 pairs,
resampling adjacent pairs together. All derivatives, probe positions
and reports matched. Perimeter-only timing was inconclusive. Separately,
Open Cascade derivatives at 64 × 64 centres and 5× local refinement
confirmed all 144 sampled interior peak locations across the two fits
and three lights. Those sites were disjoint from the fitting samples.

Multi-light span probes can reuse the centre grid's compiled curvature
calculation when each coordinate is contiguous across the samples.
The search releases each tile's frames before building the next tile.
Single lights, incompatible layouts and strict floating-point
diagnostics keep the NumPy frame calculation.

For a dense inspection, call `field.metrics(surface, n=128, span_samples=64)`
with the three lights above on all 24 reopened C3 patches from each
six-window fit. Each face adds 36,864 probes across nine knot cells.

| Fit probes | Median CPU, ms | CPU saved (95% interval) | Peak traced MiB |
|---|---:|---:|---:|
| 45,735 | 582 → 448 | 23.1% (18.8–27.5%) | 10.79 → 7.03 |
| 438,951 | 409 → 364 | 10.9% (4.8–17.0%) | 10.79 → 7.03 |

Against `d7dd5ee9`, each row used 32 alternating warm pairs on one
logical CPU with one BLAS thread, bootstrapping adjacent pairs together.
The timings exclude fitting, STEP import and compilation. Peak allocation
figures are medians from six separate pairs with `tracemalloc`.

With `n=65`, `span_samples=12`, `boundary=True`, `boundary_factor=4`
and `peak_factor=4`, the same three lights took 229 → 228 ms and
201 → 199 ms over 48 pairs per fit. On the standard fit, a sweep from
0.5° through 179.5° in 1° steps took 816 → 827 ms in eight pairs
and 757 → 741 ms in a further 32. The 95% intervals for both
three-light checks and the pooled sweep (−7.9% to +3.9% for the
sweep) include no change.

The reports matched exactly. On the 45,735-probe fit, a separate
check at `n=64` and `span_samples=12` used Open Cascade derivatives at
129,408 sites disjoint from the fitting samples. All 72 peak locations
agreed, with a maximum relative magnitude error below 3.6 × 10⁻¹¹.
Span probes found 56 peaks. On one windshield face at 125° both
versions measured a peak 8.0% higher than the strongest centre.

For multi-light inspection with Numba, local and perimeter searches
keep the first maximum as they evaluate the phase Hessian. They skip
the direction and spacing split. At the centres, weight all three
squared norms in the same pass and share the area sum across lights.
NumPy still sums each row independently. If a phase is masked or a
product is nonfinite for one light, only that light needs a NumPy
retry. All retries share one frame. Successful lights keep their
original results, including the first peak on a tie.

For example, on each reopened Carrera panel choose a view 45° from
the centre normal in the plane of the normal and the U tangent. Align
the 0° strips with the reflected ray there. With 65 × 65 centres and
180 lights at 1° intervals, only the 0° light loses the centre sample.
Across six panels this reduced the centre samples repeated in NumPy
from 4,563,000 to 25,350. The reports matched the full NumPy sweep.

| Fit probes | Three lights, ms | 180 lights, ms | Sweep CPU saved (95% interval) |
|---|---:|---:|---:|
| 45,735 | 102.8 → 89.0 | 1,727 → 1,472 | 14.8% (10.3–19.1%) |
| 438,951 | 94.0 → 96.7 | 1,765 → 1,441 | 18.3% (11.5–23.5%) |

These repeat the warm protocol above against `21c2ef43`. All reports
matched. The dense three-light result was inconclusive. Compiling a
separate peak loop costs time on first use. With an empty Numba cache,
the standard three-light run took 2.64 → 2.87 s (four alternating pairs).
The centre buffer grows from two to three doubles per sample. Peak
searches no longer allocate either norm array.

On the standard windows, check 180 angles starting at 0.375° in 1°
steps with 64 × 64 centres and 5× local refinement. Independent Open
Cascade derivatives confirmed all 4,320 sampled interior peak locations.
On both fits, projecting the phase Hessian along and across the gradient
at nine angles starting at 7.375° in 20° steps confirmed all 1,296 RMS
values within 2.7 × 10⁻¹² relative error. These checks use positions
separate from fit probes and quadrature. The local peaks are estimates.

At a collapsed side the UV map loses a tangent. Roundoff can leave a
tiny positive area and a spurious peak when the metric is inverted.
For native splines the perimeter check also uses the control net to
exclude constant clamped sides, repeated rows with dependent tangents
and doubly clamped corners with collinear control legs. There is no
minimum angle or edge length cutoff. If all collapsed sides meet at
one point, perimeter derivatives use that point as their origin.
Other singularities can still be hard to detect numerically.

To exercise this on the Carrera, restrict the first Bézier span of the
low-X, low-Y patch in each reopened C3 window to `(u, (1-u)v)` in local
span coordinates. This makes `u=1` a single vertex. The original STEP
windows are rectangular. At the settings above each triangle retained
1,583 regular perimeter sites. Across six windows, two probe sets and
three lights the previous check selected the collapsed vertex 36 times.
The corrected peaks matched 35 of 36 sampled locations from independent
derivatives on the original STEP faces. The hood sites at 125° differed
by 0.100 mm and the peak magnitudes by 0.00144%. On the 24 standard
rectangular patches the same inspection took 75.3 → 78.6 ms CPU
(40 warm alternating pairs) with identical reports.

A fold inside the patch can corrupt the centre RMS, local peak and
perimeter peak. For native splines, `Field.metrics` screens small
Jacobians using the pole ranges, knot widths, degrees and weights.
It checks the tangent minors exactly on the active support using the
stored numbers. It drops singular samples. At flagged sites with full
rank it recomputes derivatives through order three before rounding.
A wholly degenerate centre grid still fails. The screen is an estimate
and ill-conditioned regular frames can still lose precision.

As a stress test, compose the same six reopened spans with
`(4u(1-u), v)`. Both halves trace the original geometry and the
u tangent vanishes at ½. Use 17 × 17 centres, 16 × 16 with 2× rim
refinement, then 2 × 2 with both refinements at 2×. Across both probe
sets at 35°, 80° and 125°, false peaks on the fold fell from 72 to zero
in the interior and 108 to zero on the rim. The 108 reports agreed
with independent Open Cascade derivatives on the original spans to
within 8.4 × 10⁻¹⁰ relative error in peaks and RMS.

Against `668394c2`, inspecting the 24 regular standard faces at 65 × 65
with both refinements at 8× took 112.8 → 115.6 ms CPU for three lights
(30 warm alternating pairs). Reports matched for both sets. On the six
folded standard spans with 2× rim refinement and three lights, the
same grid took 13.5 → 54.6 ms (24 pairs). Fitting is unchanged.

The six rectangular windows above use 33 × 33 fitting stations each.
The second run adds 43,630 mesh probes, disjoint from the 6,144 test
centres. Supply `peak_samples` as rows of (u, v, x, y, z) to project
heights into the band at the stations and probes in the last local
fairing metric. This optional step can increase RMS and ripple. Reopen
each STEP face and check at both 65 × 65 and 129 × 129. Timings sum
six warm per-face CPU medians over four repeats on a shared host.

| Fit | A+ at both grids | Test RMS mm | Peak mm | Above 0.5 mm | Six fits, ms |
|---|---:|---:|---:|---:|---:|
| Fairfit | 5 | 0.14049 | 0.64804 | 12 | 321 |
| Angular | 5 | 0.14043 | 0.65896 | 11 | 868 |
| Fairfit with probes | 5 | 0.14211 | 0.46549 | 0 | 345 |
| Angular with probes | 5 | 0.14272 | 0.46993 | 0 | 895 |

With probes, the equal-face RMS on the fitted 35° and 125° lights
fell from 8.1325 to 8.0080 µrad/mm². On unseen 80° lights it rose
from 9.9036 to 9.9230. The two-direction and isotropic screen fits
also had zero misses with probes. No windshield in the table or among these
two grades A+. Choose guarded curvature variation for this case. These checks cover
the sampled windows. Separate trims, seams and angles need their own tests.

The last command measures the actual packed bicubic top of a generated
remote and two open strip cases. Its 0.866 mm crown becomes planar with
a 0.433 mm displacement bound. Clean peak error drops from 0.570 to
0.137 mm while RMS to noisy probes rises from 0.292 to 0.339 mm.
On an internal split both neighbouring surfaces stay within 0.165 mm
and both joins meet G2. All three cases reopen at A+. The original
sharp rim lies outside these edits. Both complete door windows and the
network roof window exceed the same 0.5 mm movement budget.

### Repairing curvature turns after projection

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb repair --triangle-precision .0001 --refine 2 --repair --repeats 4
```

Projection can introduce an extra curvature turn even when every
distance is inside the band. In `highlight.fit`, pass `peak_samples`,
`refine_loss="repair"` and a positive `refine` count to check the projected
net with OpenCascade at 12, 36, 72 and 143 stations. If it already passes,
keep it exactly (`repairStatus="skipped"`). Otherwise spend one step on
curvature variation alone. Require a regular comb, the projected RMS
ceiling, all point limits and any requested triangle bound. Failure keeps
the original net and reports `"fallback"`. On success (`"accepted"`),
check for a visible bump if another step is available. If one remains,
look for excess curvature turns on the original projection at 143
stations. Spend one step retrying from that projection if there are
turns to penalize. The penalty guides the proposal only. Require the
same curvature and distance checks, a clean default comb and no new
or larger visible bump at 143 stations. Otherwise keep the first repair
and its triangle certificate. After a successful retry, if another
step is available, bracket turns that reverse again before confirmation.
Retry from the projection with these extra penalties only if they
expose excess turns on additional walks and all rows fit the pole
budget. A bracketed turn seen from only one end guides a local
correction. If both walks on the same section exceed the allowance
only with bracketing, count both toward directional smoothing as
well. Count each walk once regardless of the number of excess legs.

When bracketing increases that share, use six Gauss points per span
on each axis for this retry. On a biquintic span the third height
derivative along a walk is quadratic along it but quintic across it.
Its square has transverse degree ten, which the six-point rule
integrates exactly before area weighting. The full nonlinear loss
still needs numerical integration. Require curvature variation to
decrease under both the original three-point rule and the finer one.

On that finer retry, consider how far a bend extends across each
walk. Let A be the ratio of surface area to projected area, and
S the walk speed per unit projected length. The perpendicular
component of the other tangent has length W = A/S. A slope along
the walk alone leaves W at one. A transverse slope can make W larger.
For U walks, integrate `(A W h_uuu)²` over the projected scan and
use the V speed and derivative for V walks. This gives wider strips
extra weight in the proposal. The ordinary proposal uses `A (h_uuu)²`.
Freeze both factors at the projection so flattening the slope alone
earns no credit. Backtrack on the original curvature variation loss.

Weight each excess turn by the width of its surface strip at the
extremum. The angular excursion already includes arc length. Divide
the area element by the section speed to get the width perpendicular
to the walk. Use half the interval to each neighbouring section, so
the outer sections get half strips. Normalize by total area divided
by the projected walk span. Freeze these widths at the projection.
The smoothing share still counts walks.

Spend any remaining steps reducing the original combined loss while
keeping the comb regular and curvature variation below its pre-repair
value. After a successful retry, reject a further correction or polish
that increases its 143-station peak, even below the visibility limit.
Check the grade on the delivered surface separately.

Before the retry, only the windshield changed on the pinned Carrera.
For each screen fit, the repair removed the extra turns, but the bump
remained and the windshield still graded none (five of six windows A+
before and after). The turn count is the worst significant count at 257.
Shallow undulations remain. Peak variation is the largest angular stripe
Hessian norm over 32 lights on 512 × 512 midpoints on the windshield,
in µrad/mm². CPU sums six per-window medians over 14 alternating warm
runs with one BLAS thread, excluding input preparation, STEP and grading.

| Screen fit | Windshield turns | Windshield peak | Six fits CPU, ms |
|---|---:|---:|---:|
| Two axes | 5 → 1 | 34.353 → 23.748 | 325 → 505 |
| Four axes | 3 → 1 | 32.528 → 23.739 | 381 → 554 |
| All angles | 3 → 1 | 33.069 → 24.110 | 328 → 509 |
| Guarded fairfit reference | 2 | 22.918 | 201 |

The two-axis windshield's spacing RMS fell from 3.278 to 3.011 µrad/mm²
while direction RMS rose from 1.821 to 1.862. Its relative screen energy,
which divides by local stripe frequency, rose 16.6% but remained 14.8%
below guarded fairfit on 16-point Gauss quadrature per span. Across all
six windows, two-axis position RMS went from 0.142363 to 0.142309 mm on
221,184 independent rays. The maximum at the original 6,144 withheld
centres rose from 0.47525 to 0.47838 mm. Every repaired triangle bound
stayed below 0.499918 mm at 0.00001 mm precision. The windows are open
and separate. The largest reflection peaks across the car windows are
still on the doors.

With `--refine 4`, the last polish can pass the default check but grow
a visible bump at 143 stations. Check accepted steps in reverse order
at that density. Each step reduced the combined loss, so the first
passing one gives the lowest loss among those polishes. Restore its
triangle certificate with it. If all fail, keep the initial repair.

With polish rollback alone, the two-axis windshield matched the two-step
fit after STEP readback. Against `a1a0187f`, the worst turn count fell
from two to one at default density and at 65, 129, 143 and 257 stations. The default
bump fell from 2.009° to 1.674° and the 143-station bump from 1.968°
to 1.950°. At 65 it rose from 1.801° to 1.859°. The 1° limit still
fails. The combined loss fell 2.7% on 16-point Gauss quadrature per
span, but peak angular stripe variation over 32 lights starting at 0°
on 512 × 512 midpoints rose from 20.67 to 21.99 µrad/mm². The other
five two-axis nets were identical. Extra dense checks took the six
fits from 457 to 488 ms (median wall time over 12 alternating warm
pairs on one CPU, excluding STEP and grading).

With the retry and `--refine 4`, only the two-axis windshield changed
across the three screen fits and six windows. After STEP readback the
default bump fell from 1.674° to 0.322° and the turn count rose from
one to two, within the allowance. All six two-axis windows graded A+
at default density. The windshield still exceeded 1° at 129, 143, 193
and 257 stations (1.950° → 1.777° at 143 and 1.846° → 1.028° at 257).
Its maximum error at the 1,024 withheld centres fell from 0.479 to
0.462 mm. The triangle upper bound rose from 0.499913 to 0.499926 mm
(rounded up). Peak angular stripe variation in the same 32-light check
rose from 21.99 to 23.69 µrad/mm². Median wall time for six two-axis
fits rose from 444 to 661 ms in 16 alternating warm pairs on one CPU
with one BLAS thread, excluding STEP and grading.

The retry now smooths the whole span along a direction with excess
turns. Weight the squared third height derivative by the fraction of
affected sections, summed over the two walks. Count a section once
per walk even if it has several excess turns. This changes the proposed
step only. Backtracking and the independent checks stay the same.

Against `b5b90f37`, again with four steps, only the two-axis windshield
changed. All six open faces graded A+ after STEP readback at default,
129, 143, 193 and 257 stations. The windshield bump at 143 fell from
1.777° to 0.672°. Across every integer grid size from 33 through 257,
142 of 225 flagged a wiggle before and zero after. At 1,025 stations
the bump still exceeded 1° (1.885° → 1.043°). Peak variation over
the same 32 lights fell from 23.69 to 18.41 µrad/mm² while RMS rose
from 3.6923 to 3.6926. Relative screen energy rose 7.6% on 16-point
Gauss quadrature per span. Withheld maximum error fell from 0.46221
to 0.46204 mm and the triangle upper bound rose from 0.499926 to
0.499929 mm (rounded up). Median wall time for the six two-axis fits
fell from 1,250 to 1,141 ms over 16 alternating warm pairs on one CPU
with one BLAS thread, excluding STEP and grading.

After a polish loses to a clean default comb on bump angle, a later
trial can stop at the first confirmed violation. A finer grid counts
only if each coarser grid has a positive bump. Otherwise the grader
might never reach it. Passing trials still need the full report and
all four fixed grids.

Against `115dc01b`, the two-axis windshield needed 11 full face
reports instead of 16 with four steps and 15 instead of 36 with six.
Windshield median wall time fell from 361 to 340 ms at four steps
and from 588 to 484 ms at six. Reversing the starting order gave
354 → 335 and 582 → 490 ms respectively (16 alternating warm pairs
each on one CPU with one BLAS thread, excluding STEP and grading).
Across six windows at four steps the saving was smaller and noisier
(560 → 544 and 553 → 544 ms). The STEP data sections, comb grades
and zebra pixels matched at each budget. The 1,025-station bump
on the two-axis windshield remains 1.043°.

A tilted patch has more surface area per screen cell. Integrate the
directional smoothing term over the surface too, freezing the area
factor at the projected net for this one retry. The loss used for
acceptance and the independent comb and triangle checks stay unchanged.

Against `b6a06925`, at four steps only the two-axis windshield changed.
All six reopened faces still graded A+ at default. On the windshield,
7 of 24 additional square grids (256 to 2,049 stations) failed before
and 3 after. At 1,025 the peak bump fell from 1.043° to 0.724° and
at 2,049 from 1.041° to 0.723°. The default rose from 0.320° to 0.348°.
Sampling still matters. At 1,023, 1,024 and 1,217 the bump still
exceeded 1°. On ten selected crosswise sections at 65,537 stations,
four exceeded 1° before and two after, but the worst rose from 1.474°
to 1.928°. These are open faces with no graded joins.

Peak variation over 32 lights fell from 18.41 to 17.86 µrad/mm² while
RMS rose from 3.6926 to 3.6951. The triangle upper bound fell from
0.499929 to 0.499925 mm (rounded up). Median wall time for six fits
rose from 1,167 to 1,242 ms over 16 alternating warm pairs on one CPU
with one BLAS thread, excluding STEP and grading.

### Bracketing after a successful retry

Against `f72bae27`, on the pinned Carrera with four steps and triangle
guards, only the two-axis windshield changed across six windows and
three energies. All six two-axis STEP faces still graded A+ at default.
On the reopened windshield, 4 of 308 distinct square grids from 33 to
2,049 stations per axis exceeded 1° before and none after. The worst
peak fell from 1.366° to 0.978°. The default rose from 0.348° to 0.351°
and the 99-station peak rose from 0.608° to 0.978°. On 65 evenly spaced
crosswise sections at 65,537 stations, three still exceeded 1° in each
fit, with the worst down from 1.856° to 1.246°. These samples cannot
certify the entire face or joins.

The triangle upper bound fell from 0.499925 to 0.499923 mm (rounded
up). Peak variation over 32 lights rose from 17.86 to 17.91 µrad/mm².
In two runs of 16 alternating warm pairs on one CPU with one BLAS
thread, median paired wall time increased by 7.7% and 10.8% for the
two-axis windshield, and 0.3% and 1.9% for all six two-axis fits
together. Timings exclude STEP and grading.

Keep the accepted retry's measured peaks for comparison with the
next trial. The adaptive default and the fixed 143-station comb have
separate entries. A rejected retry cannot replace either reading.

Against `aef714f9`, the four-step two-axis windshield fit made 9 full
comb reports instead of 12. All 9 distinct readings, 17 regularity
checks and 31 triangle checks matched. Median wall time fell from
1,064 to 958 ms for the windshield and from 1,639 to 1,538 ms for
the six fits together (24 alternating warm pairs on one CPU with one
BLAS thread, excluding STEP and grading). The poles, reopened grades
and triangle bounds matched for all 18 fits. The 35° and 80° zebra
pixels matched too. Three of the 65 crosswise windshield sections
still exceeded 1° at 65,537 stations, with a peak of 1.246°.

Both retries use the same projected surface. Keep the first retry's
ordinary gradients by axis, walk direction and section until the second
retry finishes. Assemble the full matrix before changing basis to keep
the same rounding. On the pinned windshield the second retry needed
four new gradients alongside 122 saved ones. Against `7e2ab5ad`, building
both penalties took 10.20 ms instead of 16.56 ms (medians of 64 warm
alternating pairs on one CPU with one BLAS thread). Both matrices,
angles and section weights matched exactly. Two runs of 16 pairs each
showed no clear change in total fit time for the windshield or all six
windows. All 18 reopened fits retained the same poles and grades.

On the pinned Carrera, both walks revealed hidden excess turns on
two crosswise sections. Counting those walks raised the smoothing
weight from 72/143 to 76/143 with the same 126 penalty rows. Against
`bf35c019`, only the four-step two-axis windshield changed. All six
reopened two-axis faces still graded A+ with no joins. Across 534
square grids from 33 to 2,049 stations, including every size through
513, the worst bump fell from 0.978° at 99 to 0.772° at 2,000.
The default rose from 0.351° to 0.362°. Peak variation
over 32 lights fell from 17.91 to 17.73 µrad/mm² while RMS rose from
3.7000 to 3.7013. The triangle upper bound stayed below 0.499923 mm.

On 65 evenly spaced crosswise sections at 65,537 stations, three
exceeded 1° before and one after. The peak fell from 1.246° to 1.120°.
On 65 sections between v = 0.5 and 0.75 at 131,073 stations, nine
exceeded 1° before and six after. One newly exceeded it at v = 153/256
(0.727° to 1.070°). Median wall time for six fits showed no clear
change (746 to 748 ms over 32 alternating warm pairs on one CPU
with one BLAS thread, excluding STEP and grading).

Against `57b986cc`, weighting the same 126 turns by perpendicular
width changed only the four-step two-axis windshield across 18 Carrera
fits. All six reopened two-axis faces still graded A+ with no joins.
Across the same 534 square grids the largest bump fell from
0.772° to 0.761°. The default fell from 0.362° to 0.357° while the
257-station peak rose from 0.662° to 0.667°. Peak stripe variation
over 32 lights fell from 17.73 to 17.70 µrad/mm² and RMS from 3.7013
to 3.6974. Withheld RMS rose from 0.20288 to 0.20294 mm. The triangle
upper bound stayed below 0.499923 mm.

Of 65 evenly spaced crosswise sections at 65,537 stations, one still
exceeded 1°. The peak fell from 1.120° to 1.028°. Sampling 257 sections
between v = 0.5 and 0.75 at 131,073 stations, the forward count above
1° fell from 24 to 14 (peak 1.127° to 1.042°). The reverse count fell
from 24 to 15 (peak 1.139° to 1.053°). At 65,537 stations in that band
the counts stayed at 14 and 16. Five forward and six reverse sections
newly exceeded 1° and as many cleared it. Doubling the finest density
to 262,145 stations on 65 sections in that band gave six above 1°
before and five after in both directions.

Six fits took 1,171 to 1,169 ms (median of 32 alternating warm pairs
on one CPU with one BLAS thread, excluding STEP and grading). Only 15
pairs ran faster, so there was no clear speed gain.

Against `d33ab762`, the finer retry changed only the four-step two-axis
windshield among 18 Carrera fits. On 257 full-width sections between
v = 0.5 and 0.75 at 131,073 stations the counts above 1° fell from
14 forward and 15 reverse to zero in both directions. The peak over
both directions fell from 1.053° to 0.876°. On 129 cuts at the centres
of 129 equal intervals in that band at 524,289 stations, the peak fell
from 1.095° to 0.902°. Independent OpenCascade D2 evaluation at 65,537
stations on 65 cuts spread over the whole face gave 1.028° to 0.856°.
Checking the three peak locations from the 129 cuts with OpenCascade
D2 at 1,048,577 stations gave 1.098° to 0.915° over both directions.
These are section samples on the reopened face, with no joins.

The largest bump on the 534 square grids fell from 0.761° to 0.733°,
though the default reading rose from 0.357° to 0.372°. Peak stripe
variation over 32 lights fell from 17.70 to 17.62 µrad/mm² while RMS
rose from 3.6974 to 3.6978. Withheld RMS rose from 0.202937 to
0.202941 mm and the triangle upper bound from 0.499923 to 0.499950 mm.
Six fits took 792 to 759 ms (median of 40 alternating warm pairs on
one CPU with one BLAS thread, excluding STEP and grading). The finer
retry used 1,764 integration sites instead of 441 but needed only one
triangle check instead of four. Timing varied, with 26 faster pairs.

Against `6249473c`, weighting the bending per projected cell changed
only the four-step two-axis windshield among the 18 Carrera fits.
On the reopened STEP face the peak across the same 257 sections
and both directions fell from 0.876° to 0.713°. On the 129 offset
cuts the peak fell from 0.902° to 0.716°. Taking the worse direction
per cut, 84 readings fell and 45 rose. OpenCascade D2 at 1,048,577
stations on the three earlier peak cuts and the new worst cut gave
0.915° to 0.717°.

The largest bump on 534 square grids fell from 0.733° to 0.728°,
though the default rose from 0.372° to 0.377°. Across 32 lights, peak
stripe variation fell from 17.62 to 17.07 µrad/mm² and RMS rose from
3.6978 to 3.7018.
Withheld RMS rose from 0.202941 to 0.202964 mm and the triangle
upper bound fell from 0.499950 to 0.499931 mm. Resolving the bound
to 0.00000001 mm gave 0.49993045 and 0.49992967 mm, respectively.
Median time for six fits was 869 and 866 ms on one CPU, excluding
STEP and grading. Each version won 20 of 40 alternating warm pairs.

Against `a501d95e`, weighting by transverse strip width changed only
the two-axis windshield in the same 18 fits. On the reopened STEP
face the peak stripe variation across 32 lights fell from 17.07 to
16.23 µrad/mm². Across 180 lights on the perimeter it fell from
17.58 to 16.69, with both peaks on the right edge at 116°. Shifting
the lights by half a step gave 17.58 to 16.69 on the perimeter too.
The gain was local. Only 12 of 32 field peaks fell and overall RMS
rose from 3.7018 to 3.7111 µrad/mm².

The largest bump on 534 square grids fell from 0.728° to 0.723°
while the default rose from 0.377° to 0.386°. Checking both worst
offset cuts in both directions with OpenCascade D2 at 1,048,577
stations gave 0.717° to 0.716°. Withheld RMS rose from 0.202964 to
0.203021 mm. The triangle upper bound at 0.00000001 mm precision
fell from 0.49992967 to 0.49991070 mm. These are open faces.
Across 40 alternating warm pairs with one BLAS thread, median fit
time went from 494 to 510 ms for the windshield and 776 to 773 ms
for all six, excluding STEP and grading. Only 18 of 40 sets ran faster.

## Refining the guarded angular fit

`OPENBLAS_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --guard --refine 1 --repeats 3`
adds a fifth fit and pairs the guarded angular zebras before and after
refinement. In `highlight.fit`, positive `refine` requests further local
solves with the projected training RMS as a ceiling. Each trial projects
against the grid and probes. Backtracking accepts a step only when the
nonlinear combined energy falls. The default remains zero.

All three fits below graded A+ on all six reopened faces at both grids.
None exceeded 0.5 mm at the 43,630 probes or 6,144 withheld centres.
Field columns are equal-face RMS in µrad/mm². Time is the median across
six per-face warm wall medians on the same shared host, excluding STEP
and grading.

| Guarded fit | Centre RMS mm | Peak mm | Field 35° and 125° | Field 80° | ms/face |
|---|---:|---:|---:|---:|---:|
| Fairfit | 0.14211 | 0.46549 | 8.1325 | 9.9036 | 41 |
| Angular | 0.14272 | 0.46993 | 8.0080 | 9.9230 | 103 |
| Angular, one refinement | 0.14284 | 0.47626 | 8.0029 | 9.9245 | 139 |

The small fitted-angle gain cost 35% more time than guarded angular.
The unseen light and windshield peak both worsened slightly. Guarded
fairfit remains the preferred fit for these independent windows.

## Cost of dense height scans

`highlight.fit` applies the two thin QR factors separately for the
scan projection and its adjoint. The last accepted derivative samples
and residual carry over to the next round. Angular fitting uses the
height graph's unit normal, tangent frame and second form directly.
The stripe objective, sampling, weights and optional peak checks stay
the same.

For the guarded six-window command above, alternate the old and new
solvers on each input after warmup, with a single BLAS thread. The
sums of the six median CPU times over eight repeats were 573 and
474 ms for angular fitting and 190 and 182 ms for curvature alone
against `b007949`. Reopened angular fits kept A+ at both grids, 0.14272 mm
centre RMS and a 0.46993 mm maximum. Both zebra sheets were pixel-identical.
This measures fitting separately from STEP and grading.

For a denser test use the windshield from
`loadpath.benchmarks.porsche.panels(path, n=513)`, train on even rows
and columns and score on odd rows and columns. With 12 × 12 poles,
`axis=2`, `energy="angular"` and no probes, median CPU time fell from
213 to 82 ms. Peak traced allocations in one separate warm fit fell
from 89.6 to 16.5 MiB. A dense scan projection alone would occupy
257² × 144 doubles. The soft band allowed the same 352 misses above
0.5 mm among 65,536 withheld points, with a 0.674 mm maximum.

## Bounding the six scan windows between probes

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/porsche_reflection.py porsche.glb probes --guard
python bench/porsche_reflection.py porsche.glb bounded --triangle-precision .0001
```

For a single sheet, `highlight.fit` accepts `peak_triangles` indexing
`peak_samples` and a `triangle_precision` in model units. Each triangle
maps affinely from source XYZ to the scan UV. Bound the 3D deviation
at corresponding points using `panelerror.triangle_peak`. Add the worst
miss as a height constraint and project again from the soft fit. Reserve
one precision interval inside the band for subdivision and STEP checks.
With `refine`, check each energy-decreasing step over the full mesh.
If the worst miss moves, add its location and solve the same local
quadratic again, keeping the original training RMS ceiling. A failed
retry leaves the last certified net and its bound intact. The default
soft fit and probe-only option remain available.

The second command includes the probes, checks that 3,396 clipped source
triangles tile the six rectangles, then checks each reopened STEP face
at a quarter of the requested precision. The first command already
passed all 6,144 cell centres. A tighter audit at 0.00001 mm located
a 0.51464 mm angular miss along a windshield triangle edge. Eight
added constraints brought the peak below 0.49993 mm across the windows.
Fairfit went from 0.51267 mm to below 0.49993 mm. Both methods kept
A+ on all six faces at both grids. Angular centre RMS fell from 0.14272
to 0.14264 mm, but the centre maximum rose from 0.46993 to 0.47166 mm.
The 80° field RMS rose from 9.9230 to 9.9255 µrad/mm².

These numerical bounds use the supplied triangles at fixed UV.
The check locations are separate samples of the same mesh. Grades
apply to individual rectangular faces, with no trims or joins.

### Rendering several stripe angles

`surfacequality.zebra_scan(surface, width, height, [35, 80], stripes=90)`
returns two grayscale images at 4° pitch. Use an untrimmed height scan
with affine XY coordinates, u increasing right and v increasing up.
For perspective or overlapping patches use `zebra_surfaces` with a camera.

Use `ZebraView.image` to change stripe density or light direction while
keeping the camera fixed. The first RGB still at a new density can reuse
the shading loop compiled by a previous scan. With a cold loop it uses
NumPy. Both paths align the lookup table to the phase and recompute
samples near gray-level transitions with the original RGB arithmetic.

On a reopened Carrera windshield at 960 × 540 with four samples per
pixel, 12 density changes took 21.54 ms with a warm loop (previously
34.56 ms) and 31.79 ms with NumPy (previously 34.40 ms). Twelve light
changes with a warm loop took 88.63 ms, down from 102.36 ms. These are
medians of 18 alternating pairs on a prepared view, excluding compilation.
Across six reopened panels and two additional windshield resolutions,
both paths matched direct RGB shading byte for byte on all 768 images.

When the light changes, `ZebraView` releases the previous angles and
phase index before projecting new angles. Changing only the stripe
density keeps the angles. A paused sweep holds its own shader until
it finishes or is discarded, so it can resume after either change.

On the same windshield at 1920 × 1080 with four samples per pixel,
rotating the light over six stills reduced peak allocations from
55.30 to 37.06 MB. Six two-frame sweeps fell from 62.15 to 43.91 MB.
These `tracemalloc` peaks include the lighting cache and exclude the
prepared visibility and rays. Median times over 16 alternating pairs
changed by at most 1% for both rotations. All 1,280 frames checked on
six reopened panels, including interleaved sweeps, matched direct shading.

For supersampled RGB sweeps with a fixed background color, the compiled
renderer groups pixels with equal visible counts in each sensor subrow.
Each span stores one missing-sample count. Empty spans copy the background.
Covered pixels need only one rounded average unless the background is
colored and coverage is partial. A dense reference with 64-bit sums
matched all 448 frames on the Carrera mesh and six reopened STEP panels.

At 1920 × 1080 with four rotated samples per pixel, a warm 12-frame
sweep took 44.51 → 38.55 ms on the full mesh and 46.29 → 40.74 ms on
the windshield. These are medians of 20 alternating pairs on prepared
views. Compiling the averaging loop costs more up front. On a 960 × 540
windshield the first call took 450 → 595 ms with an empty compiler
cache and 3.91 → 4.62 ms with cached code (six pairs each).

For a supersampled still on a colored background, NumPy blends the
missing samples one strip at a time. Empty strips copy the background
and fully covered strips average the packed shades directly. Repeated
NumPy sweeps cache the background sums for mixed strips. Both paths
matched dense 64-bit averages on 448 images of the Carrera mesh and
six reopened STEP panels.

At 1920 × 1080 with four rotated samples per pixel on RGB (14, 26, 38),
peak allocations for setting up and averaging one still fell from 20.24
to 8.08 MB on both the mesh and windshield. Median times over 20
alternating pairs fell from 12.22 to 8.97 ms on the mesh and 13.24 to
11.43 ms on the windshield. These timings and `tracemalloc` peaks include
the output image and exclude visibility and shading. Complete renders
at 640 × 360 (mesh) and 480 × 320 (windshield) changed by less than 1%
in median time, with unchanged peak memory to 0.01 MB.

Zebra renders store the visible triangle at each sample as a signed
32-bit index when the largest global triangle ID fits. Background stays
at −1. Repeated patches can share a triangle table, so the last ID in
draw order determines the width. Larger draws retain 64-bit indices.
Depth stays in double precision. The Carrera mesh and six reopened STEP
panels matched the 64-bit reference on all 38 visibility passes, including
six silhouette passes, and all 512 RGB frames.

With four rotated samples per pixel at 1920 × 1080, this saves 33.18 MB
during rasterization. For a complete still of the reopened windshield
with interpolated normals, peak allocations measured by `tracemalloc`
fell from 162.90 to 129.72 MB and median time from 208.21 to 198.51 ms
over 16 alternating warm pairs. The perspective mesh peak fell from
180.60 to 161.38 MB with little change in time. The orthographic mesh
still peaked at 160.57 MB in a later stage.

Large orthographic mesh views reflect one block of interpolated normals
at a time. A reusable view replaces each block with its reflected rays.
For a mesh still with either lens, the angles occupy the start of that
same private array. Each angle uses one slot per three consumed, so a
write cannot reach any normal still needed. Across four Carrera cameras,
16,753,118 angles matched the original view projections bit for bit.

On the full Carrera mesh at 1920 × 1080 with four rotated samples per
pixel, the orthographic still took 416.43 → 385.25 ms and preparing a
reusable view took 434.18 → 400.82 ms. Peak allocations fell from 160.57
to 117.80 MB in both cases. With nine samples per pixel the still took
853.31 → 742.71 ms and peaked at 361.25 → 242.24 MB. These are medians
of 12 alternating warm pairs with separate `tracemalloc` measurements.
At 960 × 540 with four samples the peak stayed at 43.14 MB. Perspective
stills at 1920 × 1080 with four samples fell from 161.37 to 147.42 MB
with little change in elapsed time.

For a large perspective mesh the compiled path visits the coverage
mask in row order. It recovers the sample position and reflects the
incident ray into each private normal slot, without storing a list of
visible indices. It checks the packed dot product against NumPy on
first use. If the rounding differs or compilation is disabled, the
blocked NumPy path still handles the view. All 704 sweep frames and
26,061,384 still angles matched on five Carrera mesh views and six
reopened STEP windows. The still angles cover the mesh views only.

At 1920 × 1080 with four rotated samples per pixel, projecting the
3,668,767 visible samples to angles took 120.74 → 63.61 ms. Its peak
temporary allocation fell from 35.64 to 1.05 MB. The whole still
took 601.51 → 555.42 ms and preparing a reusable view took 528.06 →
484.56 ms. Both still peaked at 147.42 MB during earlier work. For
a closer view of the nose the complete still peaked at 230.34 →
221.16 MB. These are 12 alternating warm pairs on one CPU with
separate `tracemalloc` measurements. Compiling and checking the
reflection loop once took another 300 ms with the rasterizer warm.

For a new mesh camera view, `zebra_image` and `ZebraView.from_mesh`
smooth the vertex normals again. When the packed normals exceed the
2 MiB workspace budget, a compiled loop sums the three components
and edge weights together in vertex order. Each pass reads the
previous pass and writes a separate buffer. Small meshes and runs
without Numba keep the sparse matrix product.

On the Carrera mesh (372,145 vertices), two smoothing passes took
23.18 → 11.28 ms with peak traced allocations of 38.77 → 17.86 MB
(24 alternating warm pairs on one CPU). The first call including
compilation took 405 ms with the compiler runtime already warm.
Over 36 camera positions at 960 × 540 with one sample per pixel,
complete stills took 2.78 → 2.35 s in total. Every image matched
byte for byte, as did all 704 frames of the separate stripe sweeps.
Changing only the lights on a prepared view already skips smoothing.

Dense mesh zebra views skip the barycentric test where the stored
depth already beats or ties a lower bound for the triangle. Using
the nearest vertex alone would lose samples just outside a corner.
The bound allows two slightly negative edge weights and rounding
in either lens. Single-layer spline grids keep the ordinary test.

On the Carrera front view at 1920 × 1080 with four rotated samples
per pixel, this skipped 12,007,301 of 23,502,161 candidate tests.
Complete stills took 537.82 → 427.78 ms in perspective and 405.70 →
318.42 ms in orthographic projection (medians of 12 alternating
warm pairs on one CPU). All 50 visibility passes matched in depth
and triangle ownership. All 704 sweep frames and 26,061,384 mesh
angles matched exactly.

Orthographic mesh zebras share one incident direction across all
visible samples. For large private buffers, the compiled loop walks
the packed normals directly and replaces each with its reflection.
Stills project one block at a time. A broadcast dot product can sum
the components in a different order from a perspective dot product,
so each lens checks its own rays against NumPy before using the loop.
A mismatch keeps the NumPy path to avoid shifting grazing stripes.

At 1920 × 1080 with four rotated samples per pixel, reflecting the
2,378,703 visible samples of the orthographic Carrera took 38.60 →
16.94 ms. Peak traced temporary allocations for this step fell from
2.62 MB to about 1 KB. Including stripe projection took 52.10 →
32.82 ms (medians of 16 alternating warm pairs on one CPU). Complete
stills took 348 → 309 ms over 12 warm pairs. The first compilation
and check added 184 ms with the compiler runtime warm. All 704 sweep
frames and 26,061,384 mesh angles matched byte for byte.

For a nearly vertical strip, projecting camera up by subtraction
can lose the small component that determines a grazing reflection.
Scans now form the perpendicular directly from sine and cosine for all
lights together. Projected views remove the residual along the strip
before normalizing and use extended precision for the light frame
where available. Both keep the switch to camera right when the length
of projected camera up falls below the square root of float64 epsilon.

On six reopened Carrera `balancedRim` windows, 335 of 2,654,208 scan
pixels differed by one gray level from a reference using Open CASCADE
tangents and extended-precision projection. All matched after the
change. This used six lights within 0.0000015° of vertical, 360 stripes
at 256 × 144, with top and 45° views. Eight control angles matched
before and after. Streaming 72 angles at 64 × 40 and 144 stripes
took 10.38 → 7.07 ms per face against `28e4239b` (median wall time,
16 alternating pairs per face on one logical CPU, including ray setup).

In a batch, every light uses one of two side axes in camera coordinates.
Each strip now projects its rays once per side and view. Keeping the
two dot products separate preserves signed zeros at grazing incidence.
Lights can alternate sides and still return images in the requested order.

On the reopened Carrera windshield, a 12-light scan (0° through 165°
in 15° steps, 145 stripes, 640 × 320, four rotated samples per pixel)
took 106.08 → 91.82 ms including ray setup. A tilted view with normals
already in `ZebraGrid` took 71.83 → 66.31 ms. These are median wall
times over 24 alternating warm pairs against `56286edc` on one logical
CPU. Across six reopened windows all 720 comparison images matched
byte for byte, including interleaved lights, crops and tilted views.
Streaming one image at a time does not share projections across lights.

Large analytic scans can round stripe phases, look up gray levels and
flag uncertain samples in one compiled pass. At a byte transition the
renderer still shades the original phase before averaging. Compilation
starts at 128 million samples if the quintic basis has already compiled
or 1.6 billion from cold, counting subpixels, lights and views together.
Smaller scans and streamed frames can reuse the compiled lookup.
Without Numba the same scans use NumPy.

On the reopened Carrera windshield, 12 lights at 1280 × 720 with
145 stripes and 16 rotated samples per pixel took 1.66 → 1.54 s on
first use and 1.62 → 1.39 s warm against `0b882111`. The first pair
includes lookup compilation after a small scan initialized the spline
basis. Warm times are medians of six alternating pairs on one logical
CPU. All 720 comparison images across the six windows matched byte
for byte, including tilted views and cropped scans.

For native polynomial patches, a compiled loop can take the cross
product of the two spline tangents and normalize it in one pass.
For the default top view it also reflects the camera ray. For explicit
cameras, `zebra_scan_views` and `ZebraGrid` it writes the three normal
components over the corresponding tangent planes and leaves the camera
transform to NumPy. Before first use it checks both outputs bit for bit
against NumPy on a grid of slopes. A different norm reduction order can
move a grazing reflection across a stripe, so a mismatch keeps the NumPy
path. Rational patches, custom tangents and padded singleton strips
keep the original path.

With the quintic basis warm, compilation starts at 40 million samples
for the default top view and 58 million for normal grids. From cold,
both start at 330 million. Lights and cameras share the same tangent
pairs. A smooth preview counts four corner grids. Subsequent scans with
at least 4,096 samples can reuse the compiled loop across both paths.

Against `20d758e1`, one light at 1280 × 720 on the reopened Carrera
windshield with 145 stripes and 64 rotated samples per pixel took
1.66 → 1.43 s including compilation after warming the basis. Warm
times were 1.78 → 1.33 s (median of six alternating pairs on one
logical CPU). Peak traced memory rose from 15.56 to 16.25 MB for
the separate ray buffer. Across six windows, 28,408,662 rays matched
bit for bit and all 720 comparison images matched byte for byte.

Against `d0dd788d`, the same windshield scan at 1280 × 720 with camera
direction (.24, −.37, −1) took 1.66 → 1.28 s warm (six alternating
pairs). First use with the spline basis warm took 1.73 → 1.75 s,
with each version faster in three of six fresh processes. At 640 × 320
with nine rotated samples per pixel, building a reusable grid took
31.37 → 30.05 ms (24 warm pairs). Rendering two views at 35° and
125° took 88.18 → 79.99 ms (16 warm pairs). These are medians on one
logical CPU. Across the six STEP windows, 28,408,662 normal vectors
and as many tilted rays matched bit for bit.

To see how the same part of the surface reflects light as you turn the
camera, store the analytic normals once. Each image keeps the same UV
samples, even at grazing incidence. Angles run from camera right toward
camera up in degrees.

```python
from loadpath.raster import Camera

grid = surfacequality.ZebraGrid(surface, 320, 160, supersample=2, sample_pattern="rotated")
top = grid.images([35, 125, 80], stripes=144)
camera = Camera(direction=(-.4, 0., -1.), up=(0., 1., 0.))
tilted = grid.images([35, 125, 80], stripes=144, camera=camera)
```

Only the orthographic camera orientation matters. These maps omit
foreshortening and occlusion. Rebuild after editing the surface. The
grid retains 24 bytes per subpixel for normals, about 4.69 MiB here.
Use `crop=(left, top, right, bottom)` to store just a detail.

On the six reopened Carrera panels, nine views from −24° to +24° about
Y with the settings above took a median 80 ms per panel, including the
grid build. Rotating the control net and calling `zebra_scan` at each
view took 167 ms. All 162 images matched byte for byte. Timings used ten
alternating pairs per panel on one logical CPU.

When you know the camera orientations in advance, batch them to avoid
keeping a full grid of normals. Each strip supplies every camera and
light before the next strip is sampled.

```python
views = surfacequality.zebra_scan_views(
    surface, 960, 544, [Camera(direction="top"), camera], [35, 80],
    stripes=144, supersample=3, sample_pattern="rotated")
tilted_35 = views[1][0]
```

The outer list follows camera order, the inner list follows light
order. Allow one byte per output pixel for each camera and light.
With supersampling, `zebra_scan_views`, `zebra_scan` and `ZebraGrid.images`
finish all offsets in one strip of columns before moving on. Each
image reuses a strip of wide integer sums. A narrow scan can keep
full-width sums when those cost less than a strip plus a separate byte
image. Both paths add the same shaded samples and round half up once.
For long sequences where you consume one image at a time, a single
`ZebraGrid` can use less memory.

On six reopened Carrera windows at 1920 × 1080, three views (−24°, 0°
and +24° about Y) and four light angles (0°, 35°, 80°, 125°) used
36.3 MiB of peak allocations traced by Python per panel, down from
62.0 MiB on `c8e5136e`. At 960 × 544 the peak fell from 26.6 to 18.6 MiB.
All 144 images matched byte for byte with 144 stripes, phase 0.31 radians
and four rotated samples per pixel. The scan still holds every output
image until the call returns.

Across the six reopened Carrera panels at 960 × 544, three views
(+23°, +24°, +25° about Y) with a 35° light and nine rotated samples
per pixel took 345 ms per panel, down from 395 ms with a fresh
`ZebraGrid` on `f09bc5d1`. Median peak allocations traced by Python
fell from 118.2 to 17.6 MiB. Timings used six warm alternating pairs
per panel on one logical CPU. All pixels matched, including a separate
4660 × 2193 scan of the windshield at the same settings.

For a long rotation, iterate over
`surfacequality.zebra_scan_frames(surface, width, height, range(141), stripes=90)`.
It caches three float64 ray components per sample and shades each complete
grayscale frame on demand. Resize or encode each frame as it arrives to
keep memory use down. For a few angles, `zebra_scan` uses less memory
because it only keeps a strip of rays alongside the output images.

To check a feature hidden inside a band, hold the light direction fixed
and slide the stripes across it. For example,
`surfacequality.zebra_scan_sweep(surface, width, height, 35, 36, stripes=90)`
yields 36 grayscale frames at a 35° light angle and stops just before
repeating the first image. It caches one phase per sample. On long
strips a sweep can also store a two-byte table index per sample, keeping
the original phase for exact shading near stripe transitions. To reproduce
frame i (counting from zero), pass `phase=2*np.pi*i/36` in radians to
`zebra_scan` or `zebra_scan_frames` with the same light and sampling.

If memory limits the resolution of a sweep, pass `compact=True` to
`zebra_scan_sweep` or `grid.sweep`. This adds work to find which samples
might change gray level within their table bin at any requested phase.
Only those samples need the original float64 phase on a packed strip.
Once the sweep reaches 65,536 indexed samples, all indexed strips
qualify for packing, including earlier subpixel offsets. Each group
of eight samples shares a one-byte mask and the starting index of
its exact phases. Counting the marked bits before a sample gives its
offset in that group. Frames that differ by a whole number of table
bins share the same fractional offset. For example, 240 frames give
16 repeats of just 15 offsets. Packing skips sweeps with 165 or more
distinct offsets (including 165 and 330 frames) or 65,536 or more
frames to bound setup work. Each strip keeps its original phases if
packing would take as much space. Grid normals stay intact. Consume
one frame at a time to avoid storing the output sequence.

On the reopened Carrera windshield, a 240-frame compact sweep at
1920 × 1080 with a 35° light, 145 stripes and four rotated samples
per pixel retained 54.70 MB of phase and index arrays, down from
82.94 MB at `60b724f3`. The memory saving cost playback time. Median
setup and playback together rose from 2.80 to 3.32 seconds in six
alternating warm pairs on one CPU with the compiled lookup. All 240
frames matched the earlier sweep byte for byte. Across six reopened
STEP windows, 6,006 smaller frames per mode matched direct shading.

On long compact sweeps, a separate compiled loop now finds the saved
phases just for samples near a gray transition and adds the frame
offset. NumPy still does the final shading. Each index width has its
own compilation cost, so only strips of the same width count toward
starting that loop. A short sweep can reuse an already compiled loop.

On the same 240-frame windshield case, the median time including
setup fell from 3.27 seconds at `be72489f` to 2.96 seconds in six
alternating warm pairs on one CPU. Both kept 54.70 MB of phases and
indices. Compiling the new loop delayed the first image (median
0.32 → 0.44 seconds across eight pairs with the main lookup warm).
The complete sweep finished sooner in five of those eight pairs.
Every frame matched. The compiled and NumPy paths also matched direct
shading on 6,006 frames per mode across the six STEP windows.

On the reopened Carrera windshield, a 24-frame sweep at 1920 × 1080
with a 35° light, 90.5 stripes and four rotated samples per pixel
retained 23.3 MiB of phase and index arrays, down from 36.2 MiB with
one offset per sample at `d4ae2f30`. The extra lookup cost time.
Median setup and playback together took 701 ms, up from 684 ms in
ten alternating warm pairs on one CPU with the NumPy lookup.
All 288 frames across that sweep and three smaller views of six STEP
windows matched the earlier compact sweeps and direct shading byte
for byte.

Compact setup now marks just the bins at gray transitions instead
of rotating a full table per frame. The mask depends only on the
frame count, so the last one is shared across panels at a cost of
64 KiB per process. On the same six STEP windows, 60 frames on an
existing 128 × 128 grid with four rotated samples and an oblique
camera took 13.09 ms including setup at `f954af59`, 12.11 ms with
a fresh mask and 11.69 ms with a reused mask. Setup alone took
2.16, 1.19 and 0.84 ms. These are medians over 12 rounds per panel
on one CPU with the NumPy lookup. The 1080p windshield showed no
clear timing change. All 570 frames in the grid, crop and top views
matched both the earlier renderer and direct shading byte for byte.

To follow a feature in a tilted view, keep the camera and light fixed
while a stripe edge passes over it. With the grid and camera above, use
`grid.sweep(35, 16, stripes=144, camera=camera)`. It projects the stored
normals once and yields 16 independent images. Without a grid, pass
`camera=camera` to `zebra_scan_sweep` to process the normals a strip at a
time. The same keyword works on `zebra_scan`, `zebra_scan_frames` and
`ZebraScan`. Angles still run from camera right toward up. The camera
changes the reflection at each UV, leaving the image coordinates fixed.

On the six reopened Carrera panels at +24° about Y, a 16-frame sweep
took a median 16.7 ms per panel on an existing grid, down from 55.7 ms
for repeated `grid.images` calls. Peak traced allocations beyond the
grid rose from 2.9 to 4.2 MiB. Starting from the spline, the direct
sweep took 24.2 ms against 62.4 ms for building a grid and repeating
the stills. All pixels matched at 320 × 160 with four rotated samples
per pixel, a 35° light and 144 stripes. Timings include phase setup
and use eight alternating pairs per panel on one logical CPU.

To switch between broad and fine bands or scrub to arbitrary phases
with the light fixed, compute the reflection angles once. For example,
inspect the same window at 4° and 1° pitch and slide the finer bands.

```python
scan = surfacequality.ZebraScan(surface, 960, 544, 35,
                                crop=(720, 256, 960, 392),
                                supersample=2, sample_pattern="rotated")
broad = scan.image(stripes=90)
fine = scan.image(stripes=360, phase=0.25)
frames = scan.sweep(36, stripes=360)
```

If you already have a `ZebraGrid`, select a view and light on that grid
to reuse its normals. The snapshot inherits the crop and subpixel
pattern. It projects the normals once and keeps only the resulting
angles, so you can release the grid or use it for another view.

```python
scan = surfacequality.ZebraScan.from_grid(grid, 35, camera=camera)
broad = scan.image(stripes=90)
fine = scan.image(stripes=360, phase=0.25)
```

On the six reopened Carrera panels with the 320 × 160 rotated grid
and tilted camera above, snapshot setup took 12.5 ms from existing
grids and 53.6 ms from the surfaces. Building grids first brought
the total to 53.4 ms, so use the surface constructor for a single
view from scratch. Times sum the per-panel medians of 12 interleaved
trials on one logical CPU.

The light angle is in degrees and the phase is in radians. Each still
and frame is an independent grayscale image. The snapshot keeps one
float64 angle per subpixel, about 1 MiB for this crop. Rebuild it after
changing the surface, camera, light, crop or sampling. All sweeps
share the snapshot's angles and allocate their own scratch space.

A multi-frame sweep or a second request at the same density builds a
phase index for eligible strips. Further stills and sweeps reuse it.
The snapshot retains just the latest density's index, at two bytes
per indexed subpixel. Changing density leaves earlier sweeps holding
their original index until they finish. Samples near a gray-level
transition still use the original angles. A still can use an already
compiled lookup without starting compilation.

On six reopened Carrera `balancedRim` panels at 640 × 384 with nine
rotated samples per pixel, two open sweeps at 35° and 144 stripes
held 43.70 → 5.72 MiB beyond the snapshot compared with `c5b1d24e`.
The index retained afterwards took 4.22 MiB. Restarting a sweep
through its first frame took 14.36 → 6.60 ms with a warm lookup
and 16.44 → 10.06 ms with NumPy (median wall time, 20 alternating
pairs per face on one logical CPU). All pixels matched. Complete
12-frame sweeps at 320 × 192 with four rotated samples per pixel
showed little change in elapsed time.

On six reopened Carrera `balancedRim` panels, 16 arbitrary phase
requests at 35° and 90 stripes took 15.40 → 8.79 ms per face with a
warm lookup and 15.58 → 11.69 ms with NumPy, compared with `7c71f112`.
These are median CPU times from 16 alternating pairs per face on one
logical CPU at 320 × 192 with four rotated samples per pixel. The
timings include building the 480 KiB index and exclude creating the
snapshot. All pixels matched. Alternating the density on every call
showed no clear speed change.

Scan sweeps share the RGB renderer's compiled loop for looking up
shades and finding uncertain samples. These samples still use
the scan's own rounding before averaging. One strip of scratch space
serves all offsets and frames. Without Numba, the lookup uses NumPy.

Both paths align the gray table and the bins that need exact shading
once per frame. Each strip can then read its original indices directly.
Scans with fewer than 65,536 indexed samples and RGB sweeps with
angles that need 64-bit indices before wrapping use a wider guard
around transitions. The renderer caches two adjacent turns of this
fixed table and takes a one-turn slice at the frame's phase. The
extra turn costs 64 KiB per process when first needed.

Against `9515d9b6`, a 240-frame sweep on the reopened Carrera
windshield at 1920 × 1080 took 2.878 → 2.775 s in regular mode and
3.004 → 2.775 s in compact mode. These are wall-time medians over
six alternating warm pairs per mode on one logical CPU, including
setup and playback with four rotated samples per pixel, a 35° light
and 145 stripes. A cached 48-frame RGB sweep at 640 × 320 with
72.5 stripes took 18.70 → 17.71 ms (12 pairs, playback only).
Across six reopened windows, all 6,006 grayscale frames per mode
and 468 RGB frames matched direct shading with NumPy and Numba.

When writing scan columns into image rows, power-of-two heights can
put many columns in the same CPU cache set. The renderer copies these
columns in small groups. For example, four samples per pixel at 2048
rows put consecutive columns of 16-bit sums 4096 bytes apart. On the
test CPU, groups of eight kept the active lines in that set.

Against `b0fa6993`, a 72-frame sweep on the reopened Carrera windshield
at 1024 × 1024 took 682 → 568 ms (12 alternating pairs). At 2048 × 2048,
36 frames took 1.837 → 1.475 s (10 pairs). These are warm wall-time
medians on one logical CPU including setup, with four rotated samples
per pixel, a 35° light and 145 stripes. At 1920 × 1080 the columns
already use one copy per strip. The 48-frame control took 756 → 788 ms
(12 pairs) and 806 → 818 ms on repeat (24 pairs), with no clear
direction across pairs. All 6,318 frames per scan mode matched direct
shading on the six reopened windows.

Against `33e594e2`, replaying a 24-frame sweep on a cached Carrera
windshield scan took 417 → 334 ms at 1280 × 720 (10 pairs) and
83.1 → 69.9 ms at 640 × 320 (16 pairs). With setup included, the
640 × 320 sweep took 129 → 120 ms, with little change in compact
mode (12 pairs each). These are alternating wall-time medians on one
logical CPU with NumPy lookup, nine rotated samples per pixel, a 35°
light and 145 stripes. Across six reopened STEP windows, regular,
compact and cached sweeps matched direct shading in all 336 frames
per mode.

For a warm comparison with `6649bb29`, run an indexed RGB sweep first,
then consume all 36 frames at 35° with 90 stripes at 160 × 96 pixels
per face on each set of 24 reopened Carrera C3 patches. The timings
include scan setup and shading, excluding STEP import and encoding.
These are CPU medians on one logical CPU with one BLAS thread, with
95% bootstrap intervals resampling adjacent pairs of opposite order.

| Fit probes | Samples per pixel | Pairs | CPU, ms | CPU saved |
|---|---|---:|---:|---:|
| 45,735 | Centre | 16 | 90.6 → 70.9 | 21.7% (17.8–27.7%) |
| 45,735 | 4 rotated | 20 | 366.7 → 271.4 | 26.0% (21.8–32.4%) |
| 438,951 | 4 rotated | 20 | 356.4 → 265.3 | 25.6% (18.4–29.0%) |
| 45,735 | 16 rotated, interpolated | 8 | 1,280 → 910 | 28.8% (19.0–31.3%) |

Starting the compiled loop can delay the first frame. A cold sweep
uses NumPy below 400 million indexed samples across all requested
frames. On one reopened windshield face at 960 × 544, 16 rotated
samples per pixel and 72 frames, median first-frame latency rose
from 0.50 to 1.08 s while total CPU time fell from 3.56 to 3.06 s
over six fresh-process pairs with empty Numba caches. At 160 × 96
with four rotated samples and 36 frames, CPU time was 15.6 → 17.1 ms.

To inspect a small area at higher resolution, give any of the three
scan functions the full pixel dimensions and `crop=(left, top, right, bottom)`.
For example, `zebra_scan(surface, 960, 544, [35], stripes=90, crop=(720, 256, 960, 392))`
samples the same positions as rows 256–391 and columns 720–959 of the
full image. The result is 240 × 136 pixels. Coordinates start at the
top left. The right and bottom edges are excluded. The renderer checks
normals and stores rays or phases only inside the crop, so inspect
the whole scan separately for problems elsewhere.

For dense stripes on a small preview, pass `supersample=2` and
`sample_pattern="rotated"` to any scan function. This evaluates four
spline normals per pixel at four distinct horizontal and vertical positions.
The regular `"grid"` pattern uses two positions on each axis. Each ray
is shaded separately before averaging the four grayscale bytes and
rounding half up. A factor of k costs k² rays per pixel, including in
the frame cache. The default still samples each pixel centre once.

For narrow stripes, try `supersample=4, sample_pattern="hammersley"`.
This places one ray in each cell of a 4 × 4 grid. Reversing the bits
of the row and column indices changes the offsets within the cells
while keeping one ray in each of the 16 fine rows and columns.
Use powers of two for `supersample` and, in projected views, for
`edge_supersample` if set. At factors 1 and 2 the pattern matches
`"rotated"`.

On the six reopened Carrera STEP windows, mean absolute error against
a 32 × 32 regular grid fell from 0.353 to 0.220 gray levels at 16 rays
and from 0.154 to 0.051 at 64 rays compared with `"rotated"`. Each of
the 36 views improved at both factors. These 320 × 160 UV scans used
direct normals, view direction (−0.4, 0, −1), 360 stripes, phase 0.25 rad
and lights at 0°, 35°, 45°, 90°, 125° and 135°. Median time per
six-light batch changed by less than 1% at each factor on one CPU.
With wider bands the gain was smaller. In a top view with 90 stripes,
16 rays and a 24 × 24 reference, 19 of 24 panel and light combinations
improved. Check a suspected break at higher density or with a different
pattern before attributing it to the surface.

For a faster preview of narrow bands on a smooth patch, try
`supersample=4, sample_pattern="rotated", interpolate_rays=True`.
All three scan functions support this option. At factors above two,
the renderer evaluates the spline at the four corners of each pixel's
subpixel lattice. It blends reflected directions within the pixel,
then computes the stripe angle and shade at each requested sample.
The 16 shades in this example still count separately for averaging
and caching. A long phase sweep may save less time than a single still.

The preview uses direct sampling on surfaces with full-multiplicity
interior knots and on pixels where any corner ray points horizontally
or downwards. Elsewhere, interpolation can miss a small ripple or a
singular normal. Confirm details with the default
`interpolate_rays=False` at the same sampling density or higher.

For smooth previews the spline basis initially covers just the two
extreme subpixel positions per axis. The renderer adds interior samples
over the columns spanning steep pixels in each strip. On the tilted
320 × 160 Carrera windshield above with 8 × 8 Hammersley sampling,
only 22 columns needed this pass. The preview evaluated 430,080 normals
instead of 3,481,600. Peak traced allocation for a 35° still fell from
17.6 to 10.0 MiB. All six previews matched the previous renderer byte
for byte. The saving depends on where the steep pixels lie.

For perspective views or overlapping patches, use
[`zebra_sweep`](FREEFORM.md#porsche-911-carrera-4s-zebra-comparison)
with a fixed camera. Pass `axes` as a sequence of world-space directions
to share the visibility pass and reflected rays. Each direction gets a
full phase cycle, or one still with `frames=1`.

The scan renderer evaluates both tangents at sample sites in strips
and shares the reflected rays across lights. The benchmark downsamples
each complete image so the filter crosses strip boundaries. Comparing
with `de9b024` on the bounded command with `--refine 1`, all 30,120,000
supersampled pixels and both finished sheets matched. Median CPU time
to render and write both PNGs fell from 4.45 to 2.49 s over six
alternating warm pairs with one BLAS thread, excluding fitting and STEP
import. In three fresh processes per version, median peak resident memory
including imports and STEP readback fell from 724 to 504 MiB.

### Repeated triangle checks

Add `--refine 1 --repeats 10` to the bounded command for five fits
per window. Trial nets reuse the polynomial bases in a local frame.
A compiled loop selects edges for subdivision in source order. Against
`3ae470f`, all 30 reopened control nets, fixed-UV peak intervals and
both zebra sheets matched exactly. Alternating the two implementations
over ten warm runs with one BLAS thread, the sum of six per-face CPU
medians fell from 279 to 247 ms for fairfit and from 551 to 520 ms for angular.
Rechecking all 30 imported faces at 0.00001 mm precision took 57.8 ms
median CPU time, down from 89.7 ms. These timings exclude file I/O.

Short runs pay for Numba startup. After a probe-only warmup, the first
bounded fairfit windshield took 720 ms with an empty compiler cache and
192 ms in a new process with the cache populated, versus 124 ms before.

The edge selection buffer is reused across subdivision levels.
Before the direct span scan, the lookup grouped the span maxima by
triangle when the gathered values fit the existing array budget.
NumPy still uses this method with compilation disabled, reverting
to the original traversal for larger gathers. Against `597f3aa`,
the first bounded fairfit windshield took 693 ms CPU with an empty
compiler cache, versus 739 ms. In fresh processes with populated caches
the medians were 224 and 232 ms respectively, with mixed results across
pairs. Each measurement used six processes per version after a probe-only
warmup. Across 50 alternating warm runs, rechecking 30 imported faces at
0.00001 mm precision took 55.3 ms median, versus 57.7 ms. Warm six-face
fitting changed little over ten alternating repeats. The sum of median
CPU times went from 273 to 268 ms for fairfit and 594 to 596 ms for
angular. The bounds, reopened control nets and zebra sheets matched exactly.

### Following a moving peak

With `--triangle-precision .0001 --refine 1`, the windshield was the
only refined STEP window that changed from `144fe49`. Three additional
constraints recovered a step that the final check used to discard.
On the reopened windshield, the combined curvature and angular energy
fell 0.48% using ten Gauss points per knot span in each direction.
All six refined faces kept A+ at both grids. The largest triangle upper
bound at 0.00001 mm precision went from 0.499927 to 0.499920 mm.

The change was small and depended on the light. Windshield field RMS
fell from 2.879 to 2.847 µrad/mm² at 35° and rose from 4.429 to 4.446
at 80°. Over the 6,144 withheld centres, distance RMS rose from 0.14266
to 0.14275 mm and the maximum rose from 0.47166 to 0.47586 mm. With one
BLAS thread and ten alternating warm fits per version, the sum of the
six median CPU times rose from 740 to 808 ms, excluding mesh preparation
and STEP. Refinement remains optional.

The RMS search now reuses the two most recent multiplier evaluations.
Each new triangle constraint or linearization starts a fresh search.
Against `fbd937d`, the same six refined fits needed 67 point projections
instead of 86. All 30 reopened STEP control nets, triangle bounds and
both zebra sheets matched exactly. With one BLAS thread and 20 alternating
warm pairs per window, the sum of median CPU times fell from 766 to
736 ms. The windshield fell from 222 to 198 ms and was faster in 19
pairs. Changes elsewhere were small and mixed, including a rise from
115 to 119 ms on the roof.

With the same bounded command, sharing stripe calculations across lights
reduced median CPU time for the 35°, 125° and 80° field checks on all
30 reopened faces from 246 to 138 ms against `d5a809a`. This measures
only the 65 × 65 field checks, excluding file I/O, grading and rendering.
With one BLAS thread and 16 alternating warm pairs, the sum of six
per-window median CPU times for refined fitting fell from 769 to 737 ms.
The hood rose from 107 to 108 ms. All 30 control nets, reported scores
and both zebra sheets matched exactly.

### Reducing local peaks in reflection variation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .0001 --refine 2 --quartic --repeats 1
```

Compare two refinement rounds from the same guarded angular net.
`highlight.fit(..., energy="angular", refine_loss="quartic")` requires
positive `refine` and `peak_samples`. It integrates the fourth power of
the local combined curvature and stripe variation norm, with one factor
of surface area. For `energy="fairfit"` the norm contains only curvature
variation. Six Gauss points per span in each direction resolve the
higher powers during refinement. The original soft fit, grid RMS ceiling,
point limits and optional triangle checks stay in place.

Spreading out a peak can introduce new curvature turns. The first
unscreened experiment added a third significant turn on the rear glass.
Quartic refinement now backtracks on steps that fail the existing
OpenCascade comb checks at 12, 36, 72 and 143 samples per axis. If no
step succeeds the incoming net remains, with no guarantee of a grade.
Recheck the delivered STEP. The two zebra sheets compare the sampled
peak (`fieldPeak`) at 35° and 80° on a 65 × 65 field grid.

For a separate check, call `stripefield.Field(angles=(np.arange(16) +
.5)*180/16).metrics(surface, n=256)` on each reopened face. These lights
omit the fitted 35° and 125° directions. Take the largest `fieldPeak`
and the root mean square of `fieldRms` over lights and windows. Both
measure the unweighted phase Hessian in µrad/mm² after multiplying by
10⁶. The sampled peaks are sensitive to angle and grid density.

| Two rounds | Worst of 16 lights | Field RMS | Withheld centre RMS mm | Centre max mm | A+ at 65 and 129 |
|---|---:|---:|---:|---:|---:|
| Quadratic | 68.76 | 7.69 | 0.14275 | 0.47586 | 6/6 |
| Quartic | 55.60 | 8.33 | 0.14417 | 0.47153 | 6/6 |

Each window's worst peak over the 16 lights fell. The −X door went
from 68.76 to 52.13 and the +X door from 66.10 to 55.60. Individual
lights can worsen, including 80° on the hood. All 6,144 withheld
centres and all 43,630 probes stayed within 0.5 mm. At 0.00001 mm
precision the largest fixed-UV triangle upper bound was below 0.49993 mm
for both fits. These are six open windows, with no join assessment.
Keep the default quadratic loss for lower RMS variation.

With one BLAS thread and eight warm runs in rotating order, the sum
of six median CPU fit times was 777 ms for quadratic and 1,832 ms for
quartic, excluding STEP, grading and mesh preparation. The latter
includes the extra quadrature and trial comb checks. Keeping derivative
components contiguous across samples reduced those times from 838 ms
on `0e9e982` and 1,898 ms on `0eea1b4`, respectively, with identical
control nets. Checking the 35°, 125° and 80° fields on all 36 reopened
faces at 65 × 65 took 109 ms median CPU, down from 151 ms, with
identical scores.

### Memory during guarded fitting

On the same `--refine 2 --quartic` command, the solver now writes the
tensor products and complex-step derivatives directly into their final
arrays. It releases each Jacobian after forming the local system. Against
`f6ce390`, all 36 reopened control nets, knots, numerical triangle bounds
and both PNGs matched exactly.

| Two rounds | Six fits CPU, before → after | Largest traced peak per fit, before → after |
|---|---:|---:|
| Quadratic | 812 → 787 ms | 21.3 → 11.3 MiB |
| Quartic | 2,016 → 1,920 ms | 65.6 → 40.5 MiB |

CPU sums the six per-window medians from ten alternating warm pairs
with one BLAS thread, excluding input preparation, STEP and grading.
The quadratic roof and rear glass each took about 1 ms longer. Memory
uses the largest of six median `tracemalloc` peaks from three separate
warm pairs per window. This measures traced allocations during a fit.
Across three fresh Linux processes per version, median peak resident
memory including imports, prepared inputs and all six quartic fits fell
from 556 to 513 MiB.

### Inspecting many lights on the reopened surfaces

For the 16-light sweep above, `stripefield.Field.metrics` now skips
copying the samples when every phase is defined. If a light is parallel
to a reflected ray, its valid rows and area weights are selected once
for the peak and all three RMS measures. A stationary phase still
contributes to spacing variation and can set the peak.

Against `2b71fe0`, median CPU time for the six quartic faces at 256 × 256
fell from 989 to 579 ms. The 35°, 125° and 80° check on all 36 faces
at 65 × 65 fell from 148 to 117 ms. These are ten alternating warm
pairs with one BLAS thread, including spline sampling and excluding
STEP import, fitting and rendering. All five reported values matched
exactly for every light and face. Peak traced memory for the dense
sweep stayed at about 43 MiB.

For repeated multi-light inspection, Numba can also build the tangent
frame and second fundamental form in the curvature loop. On the six
reopened angular fits at 513 × 513 with the perimeter and three lights
(35°, 80°, 125°), median peak allocation per face measured by
`tracemalloc` fell from 168.7 to 102.4 MiB against `d5f1f73`. Every
reported value and peak location matched. On a fresh installation
compiling the extra loop can outweigh the time saved on a short run.
Single-light checks still use NumPy for the curvature frame.

### Fixed-slope derivatives in the mixed reflection fit

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .001 --refine 2 --mixed --mark-deviations --repeats 1
```

The existing mixed option balances the quadratic and quartic terms
at the highest local variation on the projected net's Gauss grid.
The scale stays fixed during refinement. For each light the compiled
derivative now keeps six coefficients per sample, two from the phase
gradient and four from the phase Hessian times the second form.
Apply these to the seven fixed-slope columns in sample order. This
avoids writing 21 widely separated arrays at once on large grids.
The two slope steps still use complex arithmetic in NumPy.

Against `35105ff3`, all 1,555,848 fixed-slope stripe derivatives in
the six mixed fits agreed bit for bit. Their median CPU time fell from
23.1 to 8.8 ms over 16 alternating warm pairs. Timing all six fits
as a group during other tests was inconclusive over 32 pairs
(601 → 621 ms, 95% interval for savings −6.5% to 4.8%). With the
other jobs finished, 32 pairs of complete runs took 547.3 → 527.4 ms
(3.6% saved, 95% interval 0.5–7.3%). Timing each window back to back
over 64 alternating pairs gave a sum of medians of 524.4 → 510.2 ms
(2.7% saved, 95% interval 1.7–3.7%).

These timings use one logical CPU and one BLAS thread and exclude
input preparation, STEP, grading and rendering. The bootstrap intervals
resample adjacent pairs of opposite order together. With empty Numba
caches, median CPU for the first roof fit rose from 3.74 to 4.95 s
across six fresh processes per version.

All 42 STEP exports matched apart from timestamps and product
counters. All four zebra sheets matched byte for byte. The table
compares objectives on the reopened faces. For each use 256 × 256
cell centres and 1,024 midpoints per edge at 32 strip angles
`3.1875 + 5.625*i` degrees for i from 0 to 31. The sites exclude
fit samples, probes and added triangle constraints. Check the
reflection Hessian with OpenCascade third derivatives. Weight the
face RMS by area within each window and give each window and light
equal weight. All three reflection columns use µrad/mm².

| Fit | Face RMS | Interior peak | Rim peak | RMS to GLB (mm) |
|---|---:|---:|---:|---:|
| Fairfit | 7.767 | 69.00 | 69.29 | 0.14351 |
| Angular | 7.699 | 69.95 | 70.25 | 0.14406 |
| Angular, quadratic refinement | 7.695 | 68.98 | 69.27 | 0.14413 |
| Angular, mixed refinement | 7.773 | 61.48 | 61.96 | 0.14460 |
| Angular, quartic refinement | 8.335 | 55.78 | 56.29 | 0.14532 |

For each fit all 393,216 independent first-hit rays stayed within
0.5 mm. The six mixed windows retained A+ at grids 65 and 129.
Their largest triangle upper bound was 0.499298 mm rounded up.
The mixed fit's highest sampled variation was at the +X door rim
under 87.5625° strips. These are open windows with no shared joins.

### Quadratic face variation with a sixth-power rim penalty

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/porsche_reflection.py porsche.glb out --triangle-precision .001 \
    --refine 2 --mixed-rim --mark-deviations --repeats 1
```

Use `refine_loss="mixed_rim"` with angular or fairfit energy, positive
refinement rounds and peak samples. This option targets high variation
at open edges while keeping the quadratic cost across the face. Let
`s` be the squared local variation norm before area weighting and `M`
its maximum on the projected net. Integrate `M² s` over surface area
and `s³` along each edge, multiplying each line integral by one sixth
of its transverse span width, the integral of the clamped end basis.
The two densities agree at `s = M`. Use nine Gauss points per span
on each axis. Include corners when finding `M` and give them no point
mass. Freeze `M` across rounds. The projected RMS ceiling, comb check
and triangle limit still apply.

On the six reopened Carrera windows, use the same 32 independent
lights and samples as above. Both angular fits used 35° and 125°.
Reflection variation is in µrad/mm². Peaks are sampled maxima.

| Two rounds | Direction RMS | Spacing RMS | Face RMS | Interior peak | Rim peak | RMS to GLB (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 1.502 | 7.626 | 7.773 | 61.48 | 61.96 | 0.14460 |
| Mixed rim | 1.477 | 7.572 | 7.715 | 61.03 | 61.25 | 0.14405 |

Face RMS, worst rim peak and RMS distance fell on each window.
Rim peaks fell in 175 of 192 window and light pairs. The hood's
interior peak rose from 4.770 to 5.157 at 171.9375°. Overall RMS
normal error against the source triangles rose from 0.60055° to
0.60096°. The option leaves existing fits unchanged.

All six open faces retained A+ at grids 65, 129 and 257. All 393,216
independent rays stayed within 0.5 mm. The largest mixed rim triangle
upper bound after STEP readback was 0.499266 mm rounded up. Rechecking
the same geometry at 0.00001 mm precision tightened it to 0.499095 mm.
There are no shared edges in this comparison.

Over 24 alternating warm pairs on one logical CPU with one BLAS
thread, median CPU time for six fits rose from 614 to 737 ms (+20%).
That includes the triangle checks during fitting and excludes input
preparation, STEP, grading and rendering. The padded rule evaluates
4,225 sites per refinement round on a 12 × 12 net, up from 1,764.

### Adaptive perimeter weighting for the mixed fit

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out \
    --triangle-precision .001 --refine 2 --mixed --balance-rim --repeats 1
```

Use `refine_loss="mixed", balance_rim=True` to target peaks on open
edges while retaining the mixed loss across the face. The fitter
compares the projected net's largest local variation at interior Gauss
points with the maximum on the edges and corners. An interior win or
tie keeps the ordinary mixed solve. Otherwise integrate the same
quadratic plus quartic loss along the perimeter using arc length and
the width of each clamped end basis. Corners carry no point mass.
Each accepted step must lower both the area integral and the summed
edge integral relative to the last accepted net. The point, RMS,
comb and triangle checks still apply.

On six reopened Carrera windows, evaluate 32 offset lights at
`2.8125 + 5.625*i` degrees for i from 0 to 31. Use 129 × 129 cell
centres with fourfold local and perimeter refinement. The table
reports reflection variation in µrad/mm² and distance RMS at 1,024
held-out centres per window. All fits used two refinement rounds.

| Option | Face RMS | Largest sampled peak | RMS to GLB (mm) |
|---|---:|---:|---:|
| `--mixed` | 7.773 | 61.95 | 0.14333 |
| `--mixed-rim` | 7.715 | 61.24 | 0.14268 |
| `--mixed --balance-rim` | 7.810 | 60.07 | 0.14314 |

Relative to ordinary mixed fitting, the adaptive option lowered
the maximum on five windows and kept the hood unchanged. Peaks
fell on 150 window and light pairs, stayed equal on 32 and rose
on 10 by up to 0.94%. All six faces retained A+ at grids 65, 129
and 257. The largest triangle upper bound after STEP readback
was 0.499312 mm rounded up. These windows have no shared joins.

### Applying the mixed rim correction only on the perimeter

Repeat the six-window `--mixed-rim` command above. The initial peak
still uses all 4,225 sites. During refinement the multiplier on the
face is fixed. Only the 252 edge sites need the local squared norm
and its derivative. Keep the four corners in that calculation too,
so their zero weights retain the same signs. Gather the derivative
columns with samples contiguous to preserve the contraction order.

Against `bac55344`, the 4,563,000 local derivative entries in the
six mixed rim fits matched bit for bit. So did the real and complex
residuals, normal equations and poles. Across this command and
`--mixed --balance-rim` with deviation sheets, all 96 STEP exports
matched apart from timestamps and product counters. All eight
zebra sheets matched byte for byte.

On the reopened mixed rim faces, use 320 × 320 cell centres and
1,280 midpoints per edge under 32 lights at `1.78125 + 5.625*i`
degrees for i from 0 to 31. Exclude fitting and guard samples.
Face RMS stayed at 7.715 µrad/mm² and the sampled rim peak at
61.232 µrad/mm². All 614,400 independent rays stayed within
0.5 mm with RMS 0.14406 mm. The largest triangle upper bound was
0.499095 mm rounded up at 0.00001 mm precision. All six faces
retained A+ at grids 65, 129 and 257. They have no shared joins.

Time warm pairs on one logical CPU with one BLAS thread, alternating
the order. Replaying the 12 fixed-slope derivative calls took
27.75 → 22.61 ms median CPU over 32 pairs. The 49 real and complex
residual calls took 95.19 → 84.27 ms over 24 pairs. For all six
fits together, including guards and excluding input preparation,
export and inspection, the change was inconclusive over 48 pairs
(579 → 588 ms, 95% interval for savings −3.9% to 2.0%).
Timing each panel back to back over 64 alternating pairs gave
609 → 594 ms for the sum of the six CPU medians (2.6% saved,
95% interval 1.1% to 4.3%). Both bootstrap intervals resample
adjacent pairs of opposite order together.

### Reducing interior peaks alongside the rim

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/porsche_reflection.py porsche.glb out --triangle-precision .001 \
    --refine 2 --mixed-rim --balance-rim --mark-deviations --repeats 1
```

A quadratic face penalty can spread variation unevenly while a strong
edge penalty smooths the perimeter. Set `balance_rim=True` with
`refine_loss="mixed_rim"` to integrate `M² s + s³` over the face and
keep `s³` on the four edges. Here `s` is the squared local norm and
`M` is its frozen maximum on the projected net, including the rim and
corners. The two face terms have equal density at that peak. Backtrack
until the face and pooled edge integrals each decrease. Keep the last
certified net if a round fails. The RMS ceiling, comb checks, triangle
bounds and round count stay the same.

For a separate check on the six reopened Carrera windows, differentiate
the reflected ray using OpenCascade D3. Use 384 × 384 cell centres and
1,536 midpoints per edge under 32 lights at `0.84375 + 5.625*i` degrees
for i from 0 to 31. Exclude fitting and guard sites. The angular fits
use 35° and 125°. Weight windows and lights equally for RMS. Peaks
are sampled maxima, all reflection values in µrad/mm².

| Fit | Direction RMS | Spacing RMS | Face RMS | Interior peak | Rim peak | RMS to GLB (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Guarded fairfit | 1.481 | 7.624 | 7.767 | 69.09 | 69.28 | 0.14353 |
| Quartic | 1.710 | 8.158 | 8.335 | 55.97 | 56.31 | 0.14534 |
| Mixed rim | 1.477 | 7.572 | 7.715 | 61.11 | 61.26 | 0.14407 |
| Balanced mixed rim | 1.521 | 7.674 | 7.824 | 56.87 | 57.13 | 0.14465 |

Against mixed rim, both peaks fell on five windows. The hood interior
fell from 5.159 to 4.495. Rear glass rose from 2.178 to 2.235 inside
and 2.172 to 2.236 on the rim. Across 192 window and light pairs,
interior peaks fell on 140 and rim peaks on 118. Face RMS rose on
all six windows. Quartic still gave the lowest overall peaks of these
four fits, at higher RMS.

All six balanced fits retained A+ on grids 65, 129 and 257. The
largest triangle upper bound after STEP was 0.499131 mm rounded up
at 0.00001 mm precision. All 884,736 first-hit rays on the original
GLB stayed within 0.5 mm at matching scan coordinates. These are
separate windows without shared joins.

Across 32 warm runs per method in alternating order on one logical
CPU with one BLAS thread, median CPU time for all six fits was 162 ms
for guarded fairfit, 555 ms for mixed rim and 658 ms for balanced
mixed rim. The extra 18.6% over mixed rim includes all guards and
excludes input preparation, STEP export, grading and rendering.

### Writing the complex stripe derivatives by column

Repeat the balanced mixed rim command above. Each slope perturbation
needs the three independent entries of the stripe Hessian per light.
The phase gradient still enters the Hessian. Write the weighted
columns directly into the result so the fit can skip stacking the
gradient, Hessian and per-light outputs. Keep NumPy's complex products
and the original order of the view and light projections.

Against `3aa5639b`, both mixed rim fits matched bit for bit through
the 96 complex residual calls and all 5,991,840 local derivative
entries per method. The assembled systems, pole coordinates and
triangle certificates matched too. Across all nine methods the
54 STEP files matched apart from timestamps and product counters.
All four zebra sheets matched byte for byte.

Check the reopened surfaces at 448 × 448 cell centres and 1,792
midpoints per edge under 32 lights at `0.46875 + 5.625*i` degrees
for i from 0 to 31. The balanced mixed rim fit retained A+ on all
six faces at grids 65, 129 and 257. The independent OpenCascade D3
check gave face RMS 7.824, interior peak 56.91 and rim peak 57.12
µrad/mm². All 1,204,224 first-hit rays stayed within 0.5 mm with
RMS 0.14465 mm. The largest triangle upper bound was 0.499131 mm
rounded up at 0.00001 mm precision.

Replay the two slope steps on the six balanced fits by grid size.
With 35° and 125° lights, repeat each sequence four times per batch.
For the larger light counts, use the same dense input frames once
with angles at the midpoints of equal intervals over 180°. Measure
median CPU ms per batch on one logical CPU with one BLAS thread.
Alternate order over 48 warm pairs, or 32 pairs for 32 lights.
Measure peak traced allocation separately with `tracemalloc`.

| Sites | Lights | Calls per batch | CPU ms before → after | 95% interval for savings | Peak MiB before → after |
|---:|---:|---:|---:|---:|---:|
| 441 | 2 | 288 | 87.3 → 84.3 | −0.7% to 8.4% | 0.29 → 0.29 |
| 4,225 | 2 | 96 | 124.0 → 118.4 | −6.2% to 8.8% | 2.71 → 2.71 |
| 4,225 | 8 | 24 | 109.4 → 100.2 | 4.0% to 12.9% | 3.88 → 4.07 |
| 4,225 | 32 | 24 | 375.1 → 337.0 | 4.0% to 12.9% | 12.38 → 8.71 |

At eight lights the full result buffer overlaps the intermediate
arrays of later lights. At 32 lights the previous final copy cost
more memory. Replaying the 96 two-light calls in fit order over 48
pairs gave 51.3 → 49.1 ms (1.6% to 8.1% savings).
The complete six-window fit took 710.5 → 683.9 ms over 40 pairs
(0.8% to 8.7% savings). This includes all guards and excludes
input preparation, STEP, grading and rendering. Bootstrap intervals
resample adjacent opposite-order pairs together.
An earlier 40-pair run before adding the extended-precision weight
check was inconclusive on complete fits (721 → 739 ms, −6.7% to
2.9% savings). Expect more timing variability across whole fits.

### Fitting many strip lights with four directions

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/porsche_reflection.py porsche.glb out --triangle-precision .001 \
    --refine 2 --mixed-rim --balance-rim --light-sweep --mark-deviations --repeats 1
```

Use `compress_lights=True` in `highlight.fit` with `energy="angular"`
and a `stripefield.Field` containing more than four lights. The benchmark
keeps the two-light comparisons and repeats the last angular method on
32 directions at `(i + 0.5) * 180/32` degrees, with and without compression.
The sheets show the two reopened 32-light fits at the same scale.

The weighted phase Hessian used for fitting is cubic plus linear in
the screen direction across the strip. Only the first and third angular
harmonics occur. Four evaluations 45° apart interpolate every requested
direction using `(cos(d) + cos(3d))/2` for angular offset `d`. Factor this
interpolation matrix by QR once per fit and apply only the small R factor
to each Hessian component and its derivatives. Scale by `sqrt(4/N)` to
retain the original mean over N lights. The resulting inner products
preserve the local norm and Gauss-Newton equations even for uneven or
repeated angles. Higher powers act on that joint norm. For uniform
half-turn sweeps, four equally spaced axes alone also integrate the
weighted squared norm exactly. Inspect the actual lights separately
for unweighted direction, spacing and peak measurements.

Roundoff can change a step near a tie. If a damped soft solve risks
losing half the working digits, restart with all the lights. Custom
fields and camera axes that lose orthogonality use the full calculation.
When compression is requested, `lightsCompressed` in the fit report
records whether the solver used it. The distance band, triangle checks
and refinement rules are unchanged.

At `e05cbe31`, alternate the order on one logical CPU with one BLAS
thread over 12 warm pairs of six fits. Include field construction and all guards.
Exclude input preparation, STEP, grading and rendering. Median wall
time fell from 11.364 s to 4.716 s. Median CPU time fell from 11.335 s
to 4.709 s, a 58.5% saving (95% paired bootstrap interval 56.1–62.1%,
resampling adjacent opposite-order pairs together). The windshield
alone took 9.088 s and 4.032 s of CPU time. This lighting distribution
requires many more refinement trials there. The ordinary two-light
balanced fit still took only 0.734 s for all six in a separate control.

On the six reopened quintic faces, the largest control point displacement
between the two sweeps was 7.51 × 10⁻¹² mm rounded up. Both retained A+
on a 257 × 257 check and a worst triangle upper bound of 0.499096 mm
rounded up at 0.00001 mm precision. All 256,020,000 raw zebra pixels
matched at 35°, 80° and 32 offset lights at `2.15625 + 5.625*i` degrees.

Use the offset lights with OpenCascade D3 at 512 × 512 cell centres
and 2,048 midpoints per edge, disjoint from the fitting sites.
Weight lights and faces equally for RMS. Sampled peaks include the
rim. Across 1,572,864 first hits on the GLB, the compressed sweep had
a maximum miss of 0.498835 mm rounded up.

| Guarded fit | Reflection RMS (µrad/mm²) | Peak (µrad/mm²) | Windshield peak (µrad/mm²) | Distance RMS (mm) |
|---|---:|---:|---:|---:|
| Fairfit | 7.767 | 69.257 | 23.527 | 0.14354 |
| Balanced mixed rim, two lights | 7.824 | 57.148 | 20.853 | 0.14466 |
| Same refinement, 32 lights | 7.848 | 57.007 | 23.204 | 0.14478 |
| Same 32 lights, compressed | 7.848 | 57.007 | 23.204 | 0.14478 |

Changing the lighting objective from two to 32 directions lowered
the sampled peak on five windows but raised it on the windshield.
Compression speeds up the chosen objective. The two-light default stays
in place.

In a separate check, combine 16 half-turn midpoints with 16 lights
from 19° through 49° in 2° steps. The roof exceeded an extra 10⁻⁹ mm
pole comparison, reaching 1.53 × 10⁻⁹ mm after refinement. The first
RMS multiplier search stopped at slightly different feasible points.
One of 15,060,000 zebra pixels at 35° and 80° changed by one grey level.
All twelve STEP faces retained A+ and stayed inside the triangle limit.
Use the full calculation when reproducing individual rounding decisions.

### Keeping shorter steps inside new triangle constraints

Repeat the 32-light command above against `5c216d51`. A new peak
inside a triangle adds a limit on the spline height at that UV.
The last certified net can satisfy the triangle bound but lie outside
the tighter limit used for projection. Halving a step toward that net
can undo the latest correction. On a single-face retry, try the full
step first. Before halving it, project the old endpoint through the
updated point limits and check the RMS budget along the segment.
Recheck loss, curvature and the triangle bound as before. If the same
UV and target height fail again, retain the last certified net.
Overlapping triangles with distinct target heights keep separate limits.

The windshield had 153 recorded witnesses but only ten distinct
constraints. The revised fit needed ten and completed the second
refinement. Point projections fell from 468 to 44, curvature screens
from 728 to 18 and triangle checks from 155 to 13. Both the full and
compressed sweeps made the same number of calls.

Alternate parent and revised fits after warm-up on one logical CPU
with one BLAS thread. Include field setup and all fitting checks.
Exclude input preparation, STEP, grading and rendering. Times are
median elapsed seconds for the same six guarded windows. Intervals
bootstrap adjacent pairs of opposite order together.

| Balanced mixed rim | Pairs | Six before → after | Windshield before → after | 95% interval for six-window savings |
|---|---:|---:|---:|---:|
| 32 lights | 8 | 13.265 → 3.079 | 10.778 → 0.696 | 74.7–77.8% |
| 32 lights compressed | 10 | 5.725 → 1.124 | 4.821 → 0.271 | 78.9–81.5% |
| Two lights | 16 | 0.736 → 0.749 | 0.173 → 0.180 | −8.9–7.2% |

The speedup depends on repeated failures. The two-light control
had unchanged poles and no clear timing difference.

Inspect the reopened windshield with OpenCascade D3 at 640 × 640 cell
centres and 2,560 midpoints per edge, disjoint from the fitting sites.
Use 32 offset lights at `3.65625 + 5.625*i` degrees. Reflection values
are in µrad/mm². Compare distances against first hits on the pinned GLB.

| Windshield, 32-light fit | Before | After |
|---|---:|---:|
| Interior peak | 22.946 | 22.597 |
| Rim peak | 23.243 | 22.886 |
| Direction RMS | 1.91476 | 1.91542 |
| Spacing RMS | 2.99179 | 2.98979 |
| Combined RMS | 3.55206 | 3.55073 |
| Distance RMS (mm) | 0.205965 | 0.205973 |
| Triangle upper bound (mm, rounded up) | 0.499090 | 0.499078 |

Both sampled peaks fell under every offset light. Direction RMS rose
under 26 lights. The two-light balanced fit still gave a lower
windshield rim peak of 20.633. Across all six windows the worst peak
remained 57.005 on the +X door. All 2,457,600 rays per sweep stayed
within 0.5 mm. At 0.00001 mm triangle precision, all six windows
remained inside the limit and retained A+ at 257 × 257.

Of 66 STEP exports, 63 matched after removing timestamps and translator
counters. The quartic windshield also changed slightly. Its field RMS
rose from 3.606340 to 3.606343 and distance RMS changed by less than
0.000001 mm. The full and compressed 32-light fits matched each other
on 256,020,000 raw zebra pixels at the offset directions, 35° and 80°.

### Limiting temporary storage in a full light sweep

Repeat the 32-light `--light-sweep` command above against `cd5530b1`.
On the 4,225-site refinement grid the 100 residuals and nine derivatives
occupy 29.0 MiB. The tensor solver used to copy the entire array to put
each site's derivatives together. It now packs 238 sites at a time,
keeping each light sum intact. The block size follows the 2 MiB basis
budget, including the two residual vectors. Use a whole copy when it
costs less than keeping the blocks alongside the local matrices and
vectors. Both the two-light and compressed fits take that path.

Alternate warm runs on one logical CPU with one BLAS thread. Time all
six guarded fits including field setup, excluding scan preparation,
STEP and grading. Bootstrap adjacent opposite-order pairs together.
Measure peak allocation separately with `tracemalloc` and take the
largest per-face median over three runs. This excludes untraced native
allocations. The first measurements shared the host with geometry
checks on other CPUs. Repeat the full sweep after the checks finish.

| Balanced mixed rim | Pairs | Median CPU s | 95% interval for CPU savings | Peak MiB |
|---|---:|---:|---:|---:|
| 32 lights | 14 | 3.262 → 2.923 | 2.3–19.1% | 66.2 → 50.4 |
| 32 lights after checks | 12 | 2.463 → 2.280 | 4.6–15.1% | — |
| 32 lights compressed | 20 | 1.006 → 1.022 | −11.0–5.0% | 17.1 → 17.1 |
| Two lights | 24 | 0.847 → 0.843 | −8.2–3.6% | 10.8 → 10.8 |

Only the full sweep showed a clear timing change. The 144 matrices
and right-hand sides of the normal equations matched bit for bit
across the three configurations. All 66 STEP files matched
apart from timestamps and translator counters. On the reopened full
sweep, compare 704 × 704 cell centres and 2,816 midpoints per edge
under 32 offset lights at `4.21875 + 5.625*i` degrees. OpenCascade D3
gave reflection RMS 7.848 µrad/mm² and a sampled peak of 57.000 on
the +X door rim. All 2,973,696 independent GLB hits stayed within
0.5 mm, with RMS 0.14479 mm. All six faces retained A+ at 257 × 257
and the worst triangle upper bound was 0.499096 mm rounded up at
0.00001 mm precision. The 256,020,000 raw zebra pixels at the offset
lights, 35° and 80° matched across revisions.

### Checking the rim first on shortened steps

Balanced mixed fitting requires the reflection loss to decrease on
both the face and its rim. If the full step raises the rim integral,
check it first on subsequent halvings. Keep the full tensor grid for
the spline derivatives and evaluate the loss on the boundary rows in
their original order, including the zero-weight corners. At the first
potential improvement, resume full checks for the rest of the line
search. Every accepted step still passes the original energy, RMS,
curvature and distance checks.

Shorter matrix products can round differently. Use the full comparison
if the increase is within the square root of machine epsilon relative
to the trial energy. This margin guards against roundoff without
certifying a bound on it. Custom lighting and strict NumPy diagnostics
use the original evaluation throughout.

Repeat the `--light-sweep` command above against `453d0c13`. On the
−X door, 20 successive halvings still raised the rim energy. Each used
256 of the 4,225 sites for the loss. Across all six windows, replaying
the 26 rim checks for 32 lights confirmed 23 rejections and three
returns to full evaluation. On a line that recovers immediately, the
extra rim check costs time.

| Lights | Full mixed loss evaluations on −X door | Across all six windows |
|---|---:|---:|
| Two | 26 → 6 | 56 → 32 |
| 32 | 27 → 7 | 68 → 45 |
| 32 compressed | 26 → 6 | 62 → 39 |

Alternate 16 warm pairs on one CPU with one BLAS thread. Include all
fit guards and exclude input preparation, STEP, grading and rendering.
With other checks running on separate CPUs, median CPU time for 32
lights fell by 18.0% on the −X door. The six-window result was
inconclusive, as were the six-window two-light and compressed timings.
Repeating the 32-light run alone gave 504 → 392 ms on the −X door
and 2,115 → 1,963 ms across all six. The 95% bootstrap intervals for
CPU savings were 18.4–28.1% and 3.2–8.6% respectively, resampling
adjacent pairs with opposite run orders together.

The 66 STEP exports matched apart from timestamps and translator
counters. At 0.00001 mm precision, the 32-light triangle upper bound
was 0.499096 mm rounded up. All six windows retained A+ at 257 × 257.
Check the reopened surfaces with OpenCascade D3 at 768 × 768 cell
centres and 3,072 midpoints per edge under 32 independent lights at
`4.78125 + 5.625*i` degrees. Reflection RMS stayed at 7.841 µrad/mm²,
with a sampled peak of 56.991 on the +X door rim. All 3,538,944 GLB
first hits stayed within 0.5 mm, with RMS error 0.14476 mm. All
256,020,000 raw zebra pixels at those angles, 35° and 80° matched.

### A second pass for concentrated reflection peaks

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/porsche_reflection.py porsche.glb start --triangle-precision .0001 --refine 2 --quartic --repeats 1
python bench/porsche_reflection.py porsche.glb staged --triangle-precision .0001 --refine 4 --sextic --repeats 1
```

For a guarded angular or fairfit scan, `refine_loss="sextic"` spends
the first `refine // 2` rounds on quartic refinement. The remaining
rounds minimize the integral of the sixth power of local variation.
At least two rounds are required in total. Each stage inherits the
previous net's training RMS ceiling. The point limits, triangle bounds
when requested and curvature comb checks apply to both stages.

The higher power puts more weight on isolated peaks. Use nine Gauss
points per span in each direction and count surface area once. A smaller
integral can still hide a sharper peak at the rim. Also sample the edges
and corners with zero quadrature weight. Keep the quartic net and its
triangle bound unless the maximum local norm over this closed grid falls.
This guard measures the combined fit objective. It does not bound the
unweighted reflection variation at every light or between samples.

The second command renders four quartic rounds beside two quartic plus
two sextic rounds. The first command supplies the intermediate two-round
baseline. On each reopened STEP face, repeat the 16-light sweep above,
then use `Field(angles=(np.arange(32)+.5)*180/32).metrics(surface, n=512)`
for a separate check. Field values are in µrad/mm².

| Rounds | 16-light peak | 32-light peak | 32-light RMS | Withheld centre RMS mm | Six fits CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 2 quartic | 55.60 | 55.92 | 8.33 | 0.14417 | 1.74 | 40.5 |
| 4 quartic | 56.01 | 56.25 | 8.26 | 0.14410 | 2.69 | 41.7 |
| 2 quartic + 2 sextic | 52.10 | 52.33 | 8.73 | 0.14442 | 3.73 | 96.1 |

Against two quartic rounds, the worst of 32 lights fell on five windows.
The roof kept its two-round net. The +X door peak moved from 81.5625°
to 75.9375°. The −X door fell from 52.26 to 50.36. RMS variation rose
on every changed window, and some individual peaks rose, including the
hood at 80°. Use this option when the worst reflection matters more
than average variation. All six stayed A+ at 65, 129 and 257. No misses
exceeded 0.5 mm at 6,144 withheld centres or 43,630 probes. Rechecking
the staged fits against the clipped triangles at 0.00001 mm precision
gave a largest upper bound below 0.499918 mm. These windows have no joins.

CPU sums per-face medians of eight alternating warm runs on one BLAS
thread, including trial comb and triangle checks. Mesh preparation, STEP
and final grading are separate. Memory is the largest per-face median
peak traced allocation over three additional runs.

### Reducing the cost of high-order reflection fitting

Repeat the `--refine 4 --sextic` command above to measure both losses.
The quartic and sextic stages now keep the two spline axes separate.
Each quadrature sample contributes a 9 × 9 matrix of products of residual
derivatives. Summing those products along each axis gives the same
Gauss–Newton system without storing the full derivative basis or the
sample-by-control Jacobian. In this comparison the soft fit and ordinary
quadratic refinement used the dense basis.

Against `f14e50a`, using the same timing and allocation protocol as above,
all 48 paired CPU measurements per method were faster.

| Four rounds | Six fits CPU, before → after | Largest traced peak per fit, before → after |
|---|---:|---:|
| Quartic | 2.563 → 2.043 s | 41.7 → 9.8 MiB |
| Quartic then sextic | 3.741 → 2.453 s | 96.1 → 13.6 MiB |

Across three fresh Linux processes per revision, median peak resident
memory for the staged fit fell from 595 to 482 MiB, including imports,
prepared inputs and all six fits. The new summation order can change
roundoff. On the reopened STEP windows, no pole moved by more than
7 × 10⁻¹⁰ mm. Both methods retained six A+ grades at 65, 129 and 257
and a worst triangle upper bound below 0.499918 mm. The two zebra sheets
matched byte for byte. The staged 32-light peak stayed at 52.33 µrad/mm²
and the field RMS at 8.73 µrad/mm².

### Directional bending in comb repair

During each proposal the solver holds the area weights and affected
strip fractions fixed. Each bending residual then depends only on the
pure third height derivative along its own axis. This reduces the local
Gram matrix from 9 × 9 to a diagonal 2 × 2. The solver keeps the
complex-step rounding for the two slopes and the original weights for
the residual. Backtracking uses the same loss.

The two-axis Carrera windshield fit assembled two such systems with
`--triangle-precision .0001 --refine 4 --repair`. Replaying each on one
CPU with warm basis products gave these medians against `d0dd788d`
over 120 alternating pairs and eight separate allocation pairs.

| Quadrature sites | Wall time, before → after | Peak traced allocation, before → after |
|---:|---:|---:|
| 441 | 0.973 → 0.271 ms | 846 → 587 KiB |
| 1,764 | 2.049 → 0.378 ms | 1,725 → 690 KiB |

The other five windows skipped repair. Across 48 pairs the six full
fits including triangle checks took 675 → 687 ms. Switching just the
bending routine inside one fitter saved time on bending in all 64
pairs (3.67 → 0.95 ms), but the full fits took 675 → 705 ms. Neither
run showed a clear overall speedup.

All 18 paired STEP data sections matched across the three losses.
All six two-axis windows stayed A+ at 11 grid settings with a worst
triangle upper bound below 0.499931 mm. The 35° and 80° zebra images
matched exactly. These are open faces with no tested joins.

### Reusing active height constraints

When a projection has too many violations for one batch, selecting the
largest can interleave grid points and mesh probes. Sort the selected
indices to match the grid-first spline rows before applying their signs
and distances. A mismatch can produce a feasible net that moves farther
than necessary.

Before refinement, a failed triangle check appends a witness and
projects the same free net again. The grid, existing probe rows,
weights, modes and limit stay fixed. Reuse the first correction and
its binding rows only if the ordered first batch and its signed
errors at the free net match exactly. Keep one batch within the
existing basis cache entry budget. Scan every constraint again at
the corrected net. A new witness can pass at the free net and fail
after this correction. Discard the batch before refinement.

On the guarded Carrera windshield with 0.0001 mm triangle precision,
the two-axis fit needed 15 initial projections. Reusing the first
batch cut nonnegative least squares solves from 47 to 35. Four
axes went from 26 to 16 and isotropic from 34 to 24. A single
projection saves no solves.

Against `6f94624e`, replaying those 15 projections on one CPU with
one BLAS thread took 34.72 → 26.80 ms median wall time, faster in
all 60 alternating warm pairs. Complete two-axis fits on six panels
with `--triangle-precision .0001 --refine 4 --repair` took 764 → 754 ms
excluding setup, STEP and grading. Only 24 of 40 pairs were faster.
All 18 STEP data sections and triangle bounds matched across the three
modes. Two-axis zebra tiles matched at 35° and 80° on all six open
faces. The four-axis and isotropic windshields still failed the
default bump check.

Within a refinement round the RMS multiplier search often hits the same
limits repeatedly. After a multi-batch projection, try the previous
active rows and signs first. Recompute their multipliers with the current
weights and free net, then check **every** point, including new triangle
witnesses. Add violations as usual. If that solve fails, restart without
the prediction. A new eigensystem starts a fresh search.

Repeat the four-round `--sextic` benchmark above. Against `9343482`,
sum the per-window CPU medians of eight alternating warm pairs on one
BLAS thread. The three solve counts below are calls to nonnegative least
squares for one pass over all six windows. The middle count isolates
the row correction with reuse disabled.

| Four rounds | Six fits CPU, before → after | Before | Rows corrected | With reuse |
|---|---:|---:|---:|---:|
| Quartic | 2.088 → 1.721 s | 984 | 856 | 375 |
| Quartic then sextic | 2.530 → 2.119 s | 1,127 | 993 | 433 |

Most savings came from the windshield and doors. In the staged run
the hood and rear glass took 6.4% and 2.5% longer. The rear glass
needed no constraint solves in either revision.

Both methods kept six A+ grades at 65, 129 and 257 on STEP readback.
The largest triangle upper bound stayed below 0.499918 mm at 0.00001 mm
precision. At 128 × 128 fresh midpoint rays per window, no error exceeded
0.5 mm. The largest change in position was on the hood, 0.000102 mm
for quartic and 0.000067 mm for staged. Across 32 independent lights
on a 512 × 512 grid, no individual peak changed by more than 0.0006
µrad/mm². After correcting the rows, enabling reuse left both zebra
sheets byte-identical. These checks cover open windows without joins.

### Reducing reflection peaks at window edges

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb rim --triangle-precision .0001 --refine 4 --rim --repeats 8
```

Compare the staged sextic fit with `highlight.fit(..., energy="angular",
refine=4, refine_loss="rim")`. Both start with two quartic rounds.
Check the combined variation norm on the closed nine-point-per-span
grid. An interior maximum keeps the usual sextic objective. If the
maximum lies on the boundary, add the sixth-power integral along all
four edges to the surface integral. Use physical arc length and multiply
each line integral by the projected width of the clamped end basis in
the transverse direction. For a quintic with outer span width h that
width is h/6. This gives the edge term the same units as the area term,
and it shrinks as the net gets finer. Corners have no point mass.

Keep the quartic net and its certificate unless both the area integral
alone and the closed-grid maximum decrease from that net. The usual RMS,
point, triangle and comb checks still apply. The benchmark records
`rimStatus` as `interior`, `accepted` or `fallback`. On the Carrera both
doors accepted the perimeter term. The four other windows had interior
maxima and reproduced the staged STEP poles exactly.

| Reopened STEP, four rounds | Staged sextic | Adaptive rim |
|---|---:|---:|
| +X door edge peak, µrad/mm² | 52.551 | 51.880 |
| −X door edge peak, µrad/mm² | 50.456 | 50.236 |
| Six windows, 32-light peak, µrad/mm² | 52.330 | 51.734 |
| Six windows, 32-light RMS, µrad/mm² | 8.728 | 8.712 |
| Withheld centre RMS, mm | 0.144416 | 0.144368 |
| Six fits CPU, s | 2.062 | 2.179 |

CPU sums per-window medians over two blocks of eight alternating warm
pairs against `90e98ab`, excluding mesh preparation, STEP and grading.
The individual blocks measured 5.6% and 2.4% more CPU time respectively.

Use the 32-light sweep above for interiors. For edges, evaluate the
same field at 1,024 midpoints along each side, with the other parameter
fixed to 0 or 1, at angles `np.arange(180) + .25` degrees. Take the
largest peak over all four sides for each light. It fell for 180 of
180 lights on +X and 150 on −X. The other 30 on −X rose by up to
0.301 µrad/mm². These are sampled peaks. The guard compares the
combined fit objective with the intermediate quartic net, so individual
lights can increase relative to ordinary staged sextic. With separate
16-point Gauss quadrature per span, the area integral of the sixth
power increased 1.73% on +X and 0.24% on −X relative to staged sextic.

Both methods held six A+ grades at 65, 129 and 257. Across 192 × 192
fresh midpoint rays per window, the largest error fell from 0.499361
to 0.499333 mm. The worst triangle upper bound remained below 0.499918
mm at 0.00001 mm precision. Window edges here are rectangular scan
limits. These measurements do not establish continuity across joins.

### Differentiating reflection fits at fixed slopes

The `--rim` benchmark above also exercises the derivatives in
`highlight.fit`. A height graph has nine local derivatives through
third order. Use a complex step for each slope, including the change
in surface area and edge speed. With slopes fixed, the normal and
tangent frame stay fixed too. The second form is linear in the three
second derivatives. Its covariant gradient is quadratic in those
derivatives and linear in the four third derivatives.

For the angular term, evaluate the existing phase derivatives on the
unit sphere of normals. The derivative of the normal along the surface
is minus the shape operator. Applying the chain rule gives the seven
remaining columns without dividing by a vanishing phase denominator.
Custom `Field` subclasses retain all nine complex steps. The
quadrature, objectives and acceptance checks are unchanged.

Against `0f041e5`, sum the six per-window median CPU times of eight
alternating warm pairs, with a second eight pairs for adaptive rim.
Use one BLAS thread. Include trial comb and triangle checks and exclude
mesh preparation, STEP and grading.

| Guarded fit | Previous | Current |
|---|---:|---:|
| Fairfit | 0.246 s | 0.231 s |
| Angular | 0.497 s | 0.379 s |
| Four quadratic rounds | 0.812 s | 0.674 s |
| Four quartic rounds | 1.807 s | 1.562 s |
| Two quartic then two sextic | 2.179 s | 1.911 s |
| Adaptive rim | 2.241 s | 1.981 s |

Adaptive rim used 11.6% less CPU overall. The windshield ran 2.3%
slower in the first block but 1.9% faster over all 16 pairs. The
largest per-window median traced peak stayed at 13.6 MiB across three
separate warm pairs. Floating-point differences can change individual
solver steps. On the 192 × 192 midpoint checks, no position moved by
more than 0.00000022 mm across the six methods above.

For adaptive rim, all six reopened windows stayed A+ at 65, 129 and
257 and the largest triangle upper bound stayed below 0.499918 mm.
The 32-light peak remained 51.734 µrad/mm². The 80° zebra sheet matched
byte for byte. On the 35° sheet, two pixels out of 7,533,760 changed
by one intensity level.

### Batching the screen derivatives

For a screen phase F(p, q) of the two slopes, third derivatives of
height enter Hessian entry ij only through `F_p z_xij + F_q z_yij`.
The local frequency and the isotropic weighting depend on lower
derivatives alone. Perturb xxx and yyy together to read the two
coefficients from xx and yy, then place each pair in the corresponding
columns of xx, xy, yx and yy. This takes six stripe evaluations per
site. Curvature still uses nine independent steps. When the complex
step matrix exceeds the basis memory budget, take the original nine
steps one at a time for both terms.

Against `75a438c4`, time the six two-axis Carrera fits from
`bench/porsche_reflection.py` with `--guard --repair --refine 4`
and `--triangle-precision .0001`. On one CPU and one BLAS thread, the
median sum across 32 alternating warm pairs fell from 1.138 to
1.009 s, excluding preparation, STEP and grading. Peak traced
allocation on the initial windshield fit rose from 1.79 to 3.79 MiB.
The highest per-window median across the complete guarded fits stayed
at 5.93 MiB. All three screen losses gave identical poles and reopened
STEP grades on all six windows. The two-axis zebra pixels matched at
35° and 80°. The windshield still reads 1.028° on the full-width
section at V = 0.59375 with 65,537 stations.

### Focusing a final step on the largest rim variations

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb focus --triangle-precision .0001 --refine 4 --focus --repeats 8
```

The benchmark compares four adaptive rim rounds with the same four
rounds plus one optional step. In the fitter the count includes that
last step, so use `highlight.fit(..., energy="angular", refine=5,
refine_loss="focus")`. Try it only when the rim stage succeeded and
the combined variation still peaks on the perimeter. Read `focusStatus`
separately from `rimStatus`. A skipped step or a rejected trial keeps
the preceding result and its triangle certificate.

At each edge sample multiply the residual weight by the ratio of its
local variation norm to the closed-grid maximum. Freeze that ratio for
one solve. This emphasizes the largest edge variations while retaining
the usual sixth-power area term. Require a further decrease in both
the area term alone and the closed-grid maximum. Keep the usual RMS,
point, triangle and comb checks.

Neither integral gives the four endpoints any point mass. In a trial
with free corners a peak moved to the end of the −X door edge.
Hold the position and all derivatives through order three fixed at
each corner during this step. These determine the reflection Hessian.
On a clamped net it suffices to fix poles with i + j ≤ 3 counted from
each corner. Solve in the null space of those constraints in the QR
coordinates used for RMS. Both doors accepted the step. All 40 fixed
poles on each door matched exactly after STEP import. The other four
windows skipped the step and retained every pole.

| Reopened STEP | Adaptive rim | With focus |
|---|---:|---:|
| +X door edge peak, µrad/mm² | 51.881 | 51.675 |
| −X door edge peak, µrad/mm² | 50.236 | 49.939 |
| Six windows, 32-light peak, µrad/mm² | 51.734 | 51.540 |
| Six windows, 32-light RMS, µrad/mm² | 8.712 | 8.738 |
| Withheld centre RMS, mm | 0.144368 | 0.144375 |
| Six fits CPU, s | 1.817 | 1.881 |

For a separate edge check use 2,048 midpoints per side and angles
`np.arange(180) + 1/3` degrees. With five ordinary rim rounds the
two peaks were 51.832 and 50.214 µrad/mm². Compared with four rim
rounds, focus lowered the peak at 137 of 180 angles on +X and 132 on
−X. Individual increases reached 0.304 and 0.083 µrad/mm² respectively.
The combined area integral fell by 0.49% and 0.06% under 16-point
Gauss quadrature per span. The higher reflection RMS makes this
a tradeoff for cases where the largest variations matter.

All six windows kept A+ grades at 65, 129 and 257. Among 221,184
independent midpoint rays the distance RMS went from 0.145508 to
0.145514 mm with no misses outside 0.5 mm. The largest triangle upper
bound stayed below 0.499918 mm at 0.00001 mm precision. CPU sums
per-window medians of eight alternating warm pairs against `5eb6c94`
with one BLAS thread, excluding mesh preparation, STEP and grading.
The constraints preserve each window's own corners. Continuity between
windows remains untested.

### Assembling the reflection fit with fewer matrix products

Repeat the `--focus` command above. The fitting objective, quadrature
and guards are unchanged. The nine graph derivatives give 45 pairs
in one triangle of the local Gram matrix. Call the axis with fewer
poles u and group the pairs by their two v derivative orders. Sum the
u contractions in each group before multiplying by the common v
factor. There are ten such factors, one per unordered pair of orders
from zero to three. Form long factors in blocks to limit temporary
storage. The soft and quadratic rounds now use the same separable
system when their dense derivative basis would exceed the existing
2 MiB basis budget. Smaller grids retain the dense path.

For the built-in graph residuals, keep samples contiguous while filling
the seven fixed-slope derivative columns. These columns also recover
the residual needed by the fourth- and sixth-power product rules.
At fixed slopes, multiplying second derivatives by t and third
derivatives by t² scales the curvature gradient and the stripe Hessian
by t². Differentiate at t = 1 and divide by two to recover the residual
without evaluating the lights again. Custom fields keep their full
complex-step derivatives.

Against `21e829b`, sum the per-window median CPU times of eight alternating
warm pairs with one BLAS thread. Include the trial comb checks and
source triangle bounds. Exclude input preparation, STEP export, final
grading and rendering.

| Guarded fit | Before | After | CPU saved |
|---|---:|---:|---:|
| Fairfit | 0.225 s | 0.197 s | 12.4% |
| Angular | 0.380 s | 0.244 s | 35.6% |
| Screen stripes | 0.479 s | 0.318 s | 33.6% |
| Isotropic | 0.480 s | 0.321 s | 33.1% |
| Four quadratic rounds | 0.659 s | 0.446 s | 32.3% |
| Four quartic rounds | 1.523 s | 1.327 s | 12.9% |
| Focused rim | 1.978 s | 1.735 s | 12.3% |

In three separate warm pairs with tracemalloc, the largest per-window
median traced peak for angular fitting fell from 9.8 to 3.4 MiB.
For focused rim the peak stayed at 13.6 MiB to one decimal place.
These are Python allocation measurements. Native process memory
can differ.

All six focused windows stayed A+ at 65, 129 and 257 on STEP
readback. The worst triangle upper bound stayed below 0.499918 mm.
The 32-light peak and RMS were unchanged to three decimals at
51.540 and 8.738 µrad/mm². Both zebra sheets matched byte for byte.
Among 221,184 independent rays, the distance RMS remained 0.145514 mm.
Summation order can change solver steps. Across all nine fit modes the
largest measured position change was below 0.00000025 mm.

### Skipping redundant probe scans in height projection

Repeat the guarded `--focus` benchmark above. During the multiplier
search the free control net and weights can change while the grid,
existing probes and mode matrix stay fixed. Keep the signed active
rows multiplied by that matrix. Rebuild the weighted system on every
solve and discard the prediction when the modes change.

If even one grid point exceeds the limit, the free net needs correction.
For a predicted first batch we already know which rows to try. Evaluate
only the selected probes of the free net, including any rows added in
later batches. Check **all** probes on every corrected net and whenever
the free grid is inside the band. A failed prediction still retries
from scratch.

Across the six focused fits this cut full probe scans from 962 to 698.
Counting the 8,575 rows evaluated separately, probe evaluations fell
from 5,613,894 to 4,393,580. Both versions made 504 nonnegative
least-squares solves. Replaying all 458 projections in order took
274 → 242 ms CPU. The windshield and both doors accounted for the
savings. No scans were skipped on the roof, hood or rear glass.

For both replay and fitting, sum per-window CPU medians from 16
alternating warm pairs on one logical CPU and one BLAS thread.
Fitting includes constraints and trial checks but excludes input
preparation, STEP I/O, grading and rendering. Against `ad9de13`,
four quadratic rounds took 466 → 463 ms, four quartic rounds
1,342 → 1,302 ms and focused rim 1,869 → 1,835 ms. Resampling
the pairs within each window 20,000 times gave a 95% percentile
interval of 9.0% to 15.6% CPU saved for projection alone. All three
full-fit intervals included zero.

The 54 reopened STEP surfaces across nine methods matched `ad9de13`
pole for pole. Both zebra sheets matched byte for byte. All six focused
windows kept A+ at 65, 129 and 257, a worst triangle upper bound below
0.499918 mm and 0.145514 mm RMS over 221,184 independent rays. These
are separate open windows. Subset matrix products can round differently
on other problems or BLAS implementations.

### Repeating focused steps on a persistent edge peak

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .0001 --refine 4 --focus --focus-steps 3 --repeats 10
```

The benchmark keeps four rim rounds and compares one focused step
with up to three. The fitter counts both stages in `refine`, so the
second fit uses `energy="angular", refine=7, refine_loss="focus",
focus_steps=3`. Leave at least two rounds for the rim stage. The
default remains one focused step.

After each accepted step, multiply the current edge weights by the
new local-to-peak norm ratios. Stop if the maximum moves inside.
If the peak falls but the sixth-power area integral fails to fall,
restore the previous net and triangle bound. Retry from there with
half the edge penalty (multiply residual weights by √½), without
reapplying the ratios. Other rejections end the search. Every retry
uses one of the `focusAttempts`. Read `focusAccepted` for the number
kept. Each accepted step still has to improve both measures, preserve
the corner derivatives and pass the RMS, source and comb checks.

| Reopened STEP | One step | Up to three |
|---|---:|---:|
| +X door edge peak, µrad/mm² | 51.675 | 51.432 |
| −X door edge peak, µrad/mm² | 49.939 | 49.863 |
| Six windows, 32-light peak, µrad/mm² | 51.540 | 51.291 |
| Six windows, 32-light RMS, µrad/mm² | 8.7377 | 8.7371 |
| RMS over 221,184 independent rays, mm | 0.145514 | 0.145528 |
| Six fits CPU, s | 1.727 | 1.953 |

The +X door accepted three steps and −X accepted two including a
retry. The other four windows skipped focus. All 40 fixed poles per
door survived STEP exactly. The area integral fell 0.228% and 0.049%
on +X and −X under independent 16-point Gauss quadrature per span.
On the 180-light edge check above, peaks fell at 141 and 98 angles.
The largest increases were 0.263 and 0.109 µrad/mm². At the same
seven-round budget, six rim rounds plus one focused step gave edge
peaks of 51.643 and 49.826, slightly better on −X. These are sampled
peaks. The 32-light check uses 512 × 512 midpoints per window.

All six open windows kept A+ at 65, 129 and 257. The worst triangle
upper bound went from 0.499918 to 0.499924 mm at 0.00001 mm precision.
No independent ray exceeded 0.5 mm. CPU sums per-window medians of
ten alternating warm pairs on one logical CPU, excluding mesh setup,
STEP, grading and renders. All nine earlier methods matched `1f662a8`
pole for pole. This comparison measures no joins.

### Reusing face geometry across curvature checks

Repeat the `--focus-steps 3` benchmark above. A trial face stays fixed
while its comb is checked at 12, 36, 72 and 143 stations. Read its
evaluator, trim bounds and rectangle classification once per trial.
Recompute the trim mask, derivatives and turns at each density. On a
rectangular spline the two parameter axes suffice. If no pair of
section endpoints meets the distance limit, none can close, so skip
the tangent angles for that direction.

| Six windows, CPU ms | `51de156` | Reuse | Saved |
|---|---:|---:|---:|
| One focused step, comb checks | 557 | 411 | 26.2% |
| One focused step, full fits | 1,732 | 1,569 | 9.4% |
| Up to three steps, comb checks | 590 | 448 | 24.1% |
| Up to three steps, full fits | 1,916 | 1,773 | 7.5% |

Sum the six per-window medians over 12 alternating warm pairs on one
logical CPU with one BLAS thread. Full fits include the checks and
triangle bounds, excluding input preparation, STEP, final grading and
rendering. Resampling the pairs within each window 20,000 times gave
95% percentile intervals for full-fit CPU saved of 6.6–11.2% and
3.9–9.9% respectively.

With up to three steps, face reads fell from 314 to 85. All 314 grid
reports matched, including the 26 rejected trials. With one step,
reads fell from 294 to 80 with the same 294 reports. Across ten
methods the 60 STEP data sections and both zebra sheets matched
byte for byte. The repeated fit retained A+ on all six open windows
at 65, 129 and 257, a 32-light peak of 51.291 µrad/mm² and distance
RMS of 0.145528 mm on 221,184 independent rays.

### Sharing reflection samples between the solve and its checks

Repeat the `--focus-steps 3` comparison above. With fixed lighting and
quadrature, a trial solve, its area and peak checks, and the next
reweighted step can all use the same graph derivatives. Keep the
last evaluation within a fit, keyed by the bytes of the real QR
coordinates, subject to the 2 MiB entry limit. Reapply the line and area
weights on every use. A rejected trial can leave different coordinates
in the cache, so check the key even after a failed search. Custom
fields and complex derivative steps always evaluate afresh.

The built-in lighting calculation also takes the second fundamental
form and its gradient with each component contiguous across samples.
Construct those arrays in that order to avoid copying both per call.

| Six windows | `308bdca` | Reuse |
|---|---:|---:|
| One focus step, real sixth-power evaluations | 74 | 58 |
| Up to three steps, real sixth-power evaluations | 89 | 66 |
| One step, graph variation CPU, ms | 292.8 | 268.6 |
| Up to three steps, graph variation CPU, ms | 335.7 | 300.7 |

Time all calls to `fairfit.graph_variation` across the fit, including
complex derivatives. Sum per-window medians over 18 alternating warm
pairs on one logical CPU with one BLAS thread. Resampling the pairs
within each window 20,000 times gave 95% percentile intervals for CPU
saved of 6.5–10.6% with one step and 8.2–12.5% with up to three.
For the complete fits in that run, both intervals included zero.

Separately, time all six fits together without internal timers. Over
20 alternating warm pairs, median CPU fell from 1.761 to 1.686 s with
up to three steps (17 faster pairs). The one-step median went from
1.550 to 1.541 s (12 faster pairs). Resample adjacent pairs of opposite
orders together to keep the order balanced. The corresponding 95%
intervals for CPU saved were 0.8–6.4% and −1.4–4.6%. The one-step
change is within timing noise.

In three separate warm pairs with up to three steps, the largest
per-window median peak measured by tracemalloc went from 13.48 to
13.45 MiB. Native process memory can differ.

Across ten methods all 60 STEP data sections and both zebra sheets
matched byte for byte. With up to three focused steps the six open
windows retained A+ at 65, 129 and 257 stations, a 32-light peak of
51.291 µrad/mm² and a triangle upper bound below 0.499925 mm. None
of 221,184 independent rays exceeded 0.5 mm.

### Focusing on variation inside a window

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .0001 --refine 4 --focus --focus-steps 3 --focus-interior --repeats 1
```

Compare `continued` with `interior` in the same run. Both allow seven
refinement rounds, including up to three focused steps. In
`highlight.fit` set `refine_loss="focus", refine=7, focus_steps=3,
focus_interior=True` for the latter. Edge focus alone remains the default
in focus mode.

If the retained net peaks strictly inside, use the remaining attempts
there. This includes a quartic net kept after a rejected sextic trial.
Start with a factor of one per area sample. At each step multiply that
factor by the squared ratio of local variation to the closed-grid
maximum. Freeze it during the solve and **add** that fraction of the
local sixth-power cost to the original cost. This at most doubles the
penalty and concentrates it where high variation persists. Shorten a
trial until the original area integral and peak both fall. Keep the
corner, RMS, comb and distance checks. Stop on an interior rejection.
The original run below also stopped if the maximum returned to the
perimeter. See the roof comparison below for the effect of continuing.

| Reopened STEP | Combined peak before → after | Reflection peak before → after, µrad/mm² | Lights with lower peak |
|---|---:|---:|---:|
| Hood | 3.07783 → 3.06635 | 4.29628 → 4.27724 | 32/32 |
| Windshield | 4.70045 → 4.65524 | 16.29944 → 16.19611 | 25/32 |
| Rear glass | 0.98410 → 0.98199 | 2.22049 → 2.22063 | 14/32 |
| Roof | 1.00664 → 1.00662 | 1.52940 → 1.52945 | 13/32 |

For the combined peak, evaluate `fairfit.variation_residual` on the
3D STEP derivatives with `highlights=stripefield.Field()`. Divide the
row norm by the square root of the surface area density and multiply
by 10⁶. Use 768 × 768 midpoints plus 768 midpoints on each edge.
The separate reflection peak uses 512 × 512 midpoints and angles
`(np.arange(32)+.5)*180/32` degrees. The two peaks can occur at
different locations. All four sixth-power area integrals also fell
with 16-point Gauss quadrature per span. These are sampled checks.

The doors retained every pole, so the six-window reflection peak
stayed at 51.291 µrad/mm². Reflection RMS rose from 8.7371 to 8.7387.
All six open windows kept A+ at 65, 129 and 257 stations. No joins
were tested. Both fits measured 0.145528 mm RMS over 221,184 fresh
rays with no misses beyond 0.5 mm. The worst whole-triangle upper
bound stayed below 0.499925 mm at 0.00001 mm precision.

Time all six fits together with one BLAS thread on one logical CPU.
Across 16 alternating warm pairs against `0a7174a`, median CPU rose
from 1.741 to 2.229 s (+28.0%). With one focus step, omit
`--focus-steps 3` and compare `focus` with `interior`. Median CPU rose
from 1.571 to 1.808 s (+15.1%). The one-step interior option produced
the same hood, windshield and roof poles as the three-step option.
Only the rear glass accepted multiple interior steps. Timings exclude
mesh preparation, STEP, final grading and rendering.

### Screening both curvature directions together

Repeat the `--focus-interior` run above. For a full rectangular
B-spline grid the candidate screen can compute both tangent speeds
and normal curvatures together. Each direction has its own speed
scale. If the minimum speed clears the singularity threshold against
the maximum, it also clears it against the median. Check that the
physical spans rule out a collapsed end as well. Uncertain grids
use the original median and limiting normals. Trim masks, closure,
turn counts and full dimensional grading keep their existing checks.

| Six windows, warm CPU | `c05ded9` | Both directions together | Saved |
|---|---:|---:|---:|
| Edge focus, comb checks | 466.0 ms | 317.7 ms | 31.8% |
| Interior focus, comb checks | 585.5 ms | 396.9 ms | 32.2% |
| Edge focus, six fits | 1.735 s | 1.550 s | 10.7% |
| Interior focus, six fits | 2.188 s | 2.004 s | 8.4% |

Both options allow three focused steps. Comb times sum per-window
medians over 12 alternating pairs. Separately time the six fits
together over 16 alternating pairs on one logical CPU with one BLAS
thread, excluding mesh preparation, STEP, final grading and rendering.
Both options were faster in all 16 pairs. Resampling adjacent pairs
of opposite order together gave 95% intervals for full-fit CPU savings
of 8.0–12.3% and 5.2–12.4%, respectively.

Compilation costs time on first use. With an empty Numba cache, the
first four-grid roof check rose from 0.450 to 1.037 s across six fresh
processes per version. A stretched patch that needed the median took
5.71 → 6.17 ms over 60 warm pairs. All 360 reports on 120 additional
polynomial and rational patches agreed, including 299 fallback grids.

With interior focus, both directions matched the original calculation
at all 2,177,351 samples over 409 grids. The same 48 of 115 trials
were rejected. All 66 STEP data sections and both zebra sheets matched
byte for byte. The six open windows retained A+ at 65, 129 and 257,
with 0.145528 mm RMS on 221,184 independent rays and the same
51.291 µrad/mm² peak on the 32-light scan. No joins were measured.

### Computing the reflection residual one sample at a time

Repeat the `--focus-interior` run above. For each light the compiled
loop writes three weighted Hessian components directly from the real
height graph. It avoids arrays of intermediate phase derivatives.
Keep the original three NumPy dot products per axis. Batching axes
can change rounding in a constrained solve. Complex steps, strict
floating-point diagnostics and runs without JIT use the same formulas
on NumPy columns.

| Warm CPU, six windows | `7966eb9` | Compiled real residual |
|---|---:|---:|
| Edge focus, stripe residuals | 184.2 ms | 145.1 ms |
| Interior focus, stripe residuals | 277.8 ms | 194.3 ms |
| Edge focus, complete fits | 1.571 s | 1.572 s |
| Interior focus, complete fits | 2.036 s | 1.982 s |

Residual times sum six per-window medians over 12 alternating pairs,
including complex steps. The 95% bootstrap intervals for CPU savings
were 13.9–27.2% and 24.4–33.1%, resampling pairs within windows.
Separately time the six fits together over 20 alternating pairs on
one logical CPU with one BLAS thread. Exclude mesh preparation, STEP,
final grading and rendering. Both intervals for complete fits include
zero (−4.6 to 5.5% and −2.0 to 7.5%, resampling adjacent pairs of
opposite order together). Compilation raised the median time for the
first interior-focus roof fit from 2.763 to 3.314 s over six fresh
processes per version with empty Numba caches.

All 6,444,294 real and complex residual values in the interior-focus
run matched byte for byte. So did all 66 STEP data sections and both
zebra sheets. The six reopened windows retained A+ at 65, 129 and
257, with 0.145528 mm RMS over 221,184 independent rays and a worst
triangle upper bound below 0.499925 mm. The 32-light peak stayed at
51.291 µrad/mm² on the positive-X door. These windows have no shared
joins.

### Concentrating edge refinement on peak energy

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .0001 --refine 4 --focus --focus-steps 3 --focus-interior --focus-edge-energy --repeats 1
```

Compare `interior` with `edgeEnergy` at `d878fe2` to reproduce the
original run before the roof change below. Both spend four rounds on the
rim fit and allow three focused attempts. In `highlight.fit` use
`refine=7, refine_loss="focus", focus_steps=3, focus_interior=True`
and add `focus_edge_energy=True` for the latter.

Let r be the local combined variation norm divided by its maximum on
the closed fitting grid. The default multiplies each perimeter residual
by r. The option uses r⁶, the ratio of local sixth-power energy densities.
This multiplies its squared contribution by r¹² and gives less weight
to moderate peaks. Freeze the factors during each solve and accumulate
them only on accepted nets. A retry halves the penalty without applying
the ratio again. The original area integral and closed maximum must
still fall, with the same corner, distance, RMS and comb checks.

| Reopened STEP, µrad/mm² | Norm weights | Energy weights |
|---|---:|---:|
| −X door edge peak | 49.863 | 49.670 |
| +X door edge peak | 51.432 | 51.405 |
| Six windows, 32-light peak | 51.291 | 51.251 |
| Six windows, 32-light RMS | 8.7387 | 8.7465 |

On the 180-light edge scan (2,048 midpoints per side, angles
`np.arange(180) + 1/3` degrees), peaks fell at 123 angles on −X and
102 on +X. The largest increases were 0.069 and 0.163 µrad/mm².
The option trades some average smoothness for lower sampled peaks.
At 16 Gauss points per span the sixth-power area integral remained
below the rim fit on both doors, but exceeded the default focused
result by 0.093% and 0.111%. All 40 corner poles per door stayed
fixed. The other four windows matched the default pole for pole.

All six retained A+ at 65, 129 and 257. RMS on 221,184 independent
rays was 0.145528 → 0.145526 mm with no misses above 0.5 mm. Both
triangle upper bounds were below 0.499925 mm. These are separate
open windows. Median warm CPU for six fits was 2.041 → 1.980 s over
16 alternating pairs on one logical CPU, excluding mesh preparation,
STEP, final grading and rendering. The 95% bootstrap interval for
savings included zero (−5.7 to 8.5%, resampling adjacent pairs of
opposite order together).

### Batching curvature checks on open sections

Run the command above and compare `edgeEnergy` at `267991f` against `f3c5dea`.
On a complete grid of open sections the candidate check only needs
the largest turn count in each direction. Batch the existing walks,
keeping the same arclength sums and angular threshold. Recheck rows
over the limit individually because a flat between bumps can split
one curve into separate stretches. Of 46,372 rows, 41,075 needed a
turn walk and 125 needed that second check.

| CPU time | Before | Batched |
|---|---:|---:|
| Warm candidate checks, six windows | 405.3 ms | 341.7 ms |
| Warm fits, six windows | 1.885 s | 1.848 s |
| First roof check, empty compiler cache | 0.920 s | 1.330 s |

Check times sum per-window medians over 12 alternating pairs.
The 95% bootstrap interval for CPU savings was 11.5–20.3%, resampling
pairs within windows. For the six fits timed together over 20 pairs
on one logical CPU, the interval includes zero (−2.2 to 3.6%,
resampling adjacent pairs of opposite order together). Exclude mesh
preparation, STEP, final grading and rendering. Cold times are medians
over six fresh processes per version. Rows with many flat rests can
also cost more because they need both passes.

All 405 grid reports and 114 decisions matched, including 48 rejected
trials. All 72 STEP data sections and both zebra sheets were unchanged.
The six reopened windows retained A+ at 65, 129 and 257, with 0.145526 mm
RMS on 221,184 independent rays, a triangle upper bound below 0.499921 mm
and a 32-light peak of 51.251 µrad/mm². The windows have no shared joins.

### Following a reflection peak back to the edge

Compare `edgeEnergy` in the command above with `eed81c3`. On the roof
the first interior step moved the maximum on the fitting grid to an
edge. With `focus_interior=True`, spend the remaining attempts there,
keeping the accumulated area penalty. Drop the edge term while the
peak is inside. Every attempt still costs one round. Both remaining
roof steps passed the original peak, integral, comb and distance checks.

| Reopened roof STEP | Before | After |
|---|---:|---:|
| Maximum source deviation over 698 triangles, mm | 0.46678 | 0.45784 |
| Combined peak on the independent scan | 1.00662 | 1.00245 |
| 32-light peak, µrad/mm² | 1.52945 | 1.52781 |
| 32-light RMS, µrad/mm² | 0.80333 | 0.81034 |
| 180-light edge peak, µrad/mm² | 1.53137 | 1.52950 |

On the independent grids above the roof peak fell for 18 of 32 lights
and rose by up to 0.02051 µrad/mm² for the others. Direction and spacing
RMS rose for all 32. The sixth-power area integral fell 0.060% at both
16 and 24 Gauss points per span. All 40 corner poles stayed fixed.
Across the 12 methods, only one of 72 STEP data sections changed.
All six open windows retained A+ at 65, 129 and 257 with no shared
joins. RMS on 221,184 independent midpoint rays went from 0.145526
to 0.145527 mm. The worst triangle upper bound stayed below
0.499916 mm at 0.000001 mm precision.

The same STEP data and independent checks were obtained on `267991f`.
On that revision median warm CPU rose from 231 to 317 ms on the roof
and from 2.455 to 2.536 s for all six fits. The six-fit increase was
3.3% (95% bootstrap interval 2.2–4.3%, resampling consecutive pairs
of opposite order together). The 20 alternating pairs ran on one
logical CPU, excluding mesh preparation, STEP, final grading and
rendering.

### Reusing spline products during reflection fitting

Compare `edgeEnergy` against `19bee23` with the same command above.
The quadrature points and transformed spline axes are fixed across
iterations. For the 45 terms in a normal matrix, only 15 ordered
products on the shorter pole axis are distinct. Keep products on
both axes up to 2 MiB per basis, including any blocks. Recompute
the weights each round and preserve the order of the contractions.
For each new control net, reuse its four left products across all
nine derivatives.

Across the six windows, matrix assembly took 208.8 → 183.3 ms of
CPU (12.2% saved). Including the residual derivatives, the time
was 611.5 → 587.8 ms (3.9% saved). Sum per-window medians over
16 alternating warm pairs. Resampling pairs within windows gave
95% intervals of 10.3–13.4% and 1.9–5.5% savings respectively.

With one BLAS thread on one logical CPU, median CPU for all six fits
together went from 1.843 to 1.815 s over 20 alternating warm pairs.
The 95% interval for savings includes zero (−2.2 to 3.4%, resampling
adjacent pairs of opposite order together). This separate timing
excludes mesh preparation, STEP, final grading and rendering.

Store only two slope columns until the complex light evaluations
finish, then allocate all nine columns. The largest per-window
median peak measured with tracemalloc fell from 13.59 to 13.16 MiB
over four separate warm pairs. Native process memory can differ.

All 76 normal systems and 116 candidate decisions matched. All 72
STEP data sections and both zebra sheets matched byte for byte.
The six open windows retained A+ at 65, 129 and 257. RMS stayed
at 0.145527 mm over 221,184 independent rays and the worst triangle
upper bound was below 0.499921 mm at 0.00001 mm precision. The
32-light peak stayed at 51.251 µrad/mm². There are no shared joins.

### Reusing spline rows during curvature checks

Compare `edgeEnergy` against `be76616` with the command above. Only
the heights change between trials of one polynomial graph. Keep the
two spline axes and their basis rows through second order for the
12, 36, 72 and 143 point grids. Key the rows on the parameters after
choosing the side of each knot. Recenter the height net and check
the new OpenCascade face's bounds and trim on every trial. The
triangle check uses a separate evaluator.

The six fits needed 144 basis evaluations for curvature screening
across 413 grids, down from 2,478. The largest set of rows and keys
used 155,696 bytes, excluding object overhead, under a shared 2 MiB
limit per evaluator. All derivatives at 2,204,424 grid points matched
byte for byte, as did all 116 decisions, including 48 rejections on
the windshield and rear glass.

Replaying the 116 checks, including evaluator setup, fresh trial
faces and height updates, took 1.024 → 0.744 s of median CPU for
all six windows. That saved 27.4% (95% bootstrap interval 16.4–34.9%)
over 40 alternating warm pairs.

In a separate 20-pair run, median CPU inside `_regular_trim` fell
from 0.630 to 0.496 s. The six complete fits went from 4.363 to
3.935 s, but only 10 pairs were faster. The 95% interval for total
savings includes zero (−4.3 to 16.4%). Both runs used one logical
CPU and one BLAS thread, resampling adjacent pairs of opposite order
together. Timings exclude mesh preparation, STEP, final grading and
rendering.

All 72 STEP data sections and both zebra sheets matched. The six
open windows kept A+ at 65, 129 and 257, with no shared joins.
Midpoint RMS stayed at 0.145527 mm on 221,184 independent rays.
The worst triangle upper bound was below 0.499916 mm at 0.000001 mm
precision. The 32-light peak stayed at 51.251 µrad/mm².

### Retrying an edge penalty after an interior correction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .0001 --refine 4 --focus --focus-steps 6 --focus-interior --focus-edge-energy --repeats 1
```

Compare `edgeEnergy` with `24e9cff` at the same six-attempt budget.
When a peak returns to an edge, the line search can reject every
trial before the outer loop sees why. Remember if a smaller peak
failed the original area test. If no trial cleared both measures,
try half the edge penalty with the same interior weights. A retry
uses one remaining attempt. If the comb or triangle check blocked
a trial that cleared both measures, stop.

The roof went from three accepted steps in four attempts to five
in six. Only its `edgeEnergy` STEP data changed among 72 exports.
All 40 corner poles stayed fixed. With `--focus-steps 3` all 72
data sections and both zebra sheets matched.

| Reopened roof | Before | With retry |
|---|---:|---:|
| Maximum source triangle error, mm | 0.457842 | 0.457359 |
| RMS on 36,864 independent rays, mm | 0.138376 | 0.138382 |
| Combined peak on the 768-point scan | 1.002452 | 1.001837 |
| Reflection peak, 32 lights, µrad/mm² | 1.52781 | 1.52762 |
| Reflection RMS, 32 lights, µrad/mm² | 0.810336 | 0.810328 |

On the 180-light edge scan, 66 peaks fell and 114 rose, by up
to 0.00337 µrad/mm². The largest sampled edge peak fell from
1.52950 to 1.52929 µrad/mm². The sixth-power area integral fell
0.00089% with 16 Gauss points per span. All six open windows kept
A+ at 65, 129 and 257. No joins were tested. No independent ray
exceeded 0.5 mm and the worst triangle bound stayed below
0.499916 mm at 0.000001 mm precision.

Using the remaining attempts raised median warm CPU on the roof
from 265 to 332 ms. All six fits together took 1.962 → 2.053 s
(+4.6%, 95% bootstrap interval +1.5 to +7.8%). Time 20 alternating
pairs on one logical CPU with one BLAS thread. Resample adjacent
pairs of opposite order together. Exclude mesh preparation, STEP,
final grading and rendering.

### Balancing opposing edge trials

Compare `edgeEnergy` with `5e00588` using the command above with
`--focus-steps 3`. On the −X door the first edge trial lowered the
peak but raised the sixth-power area integral. The half-penalty
retry lowered both. The third trial lowered the integral but raised
the peak. These trials share the same corner poles.

Before any interior weighting, retain the first kind of rejected
trial. Its integral H remains above the accepted integral A even
after a successful retry. If a later trial has integral L below A
but misses the peak check, take one step from that trial towards
the saved one, by the fraction (A − L)/(H − L). This only predicts
where the area budget runs out. Measure both losses again and
require strict decreases in the original integral, current weighted
loss and peak. Also check the peak on a grid of midpoints between
quadrature nodes including the four edges. Recheck the current RMS
and point limits, curvature combs and triangle bound. This adds
no linear solve. A failed check restores the previous certificate.

| Reopened −X door | Before | After |
|---|---:|---:|
| Direction RMS, 32 lights, µrad/mm² | 2.56814 | 2.55696 |
| Spacing RMS, 32 lights, µrad/mm² | 14.92914 | 14.92163 |
| Reflection peak, 32 lights, µrad/mm² | 49.61463 | 49.60133 |
| Edge peak, 180 lights, µrad/mm² | 49.67019 | 49.66252 |
| RMS on 36,864 independent rays, mm | 0.128608 | 0.128599 |
| Triangle upper bound, mm | 0.4999025 | 0.4999032 |

Both RMS components fell under all 32 lights. Peaks fell under 22
and rose by up to 0.01593 µrad/mm² under the other ten. The area
integral fell 0.01056% at both 16 and 24 Gauss points per span.
Only one of the 72 STEP data sections changed. All six open windows
kept A+ at 65, 129 and 257. They have no shared joins. The +X door
still set the highest reflection peak at 51.251 µrad/mm². Six
attempts instead of three gave the same −X door and preserved the
roof improvement above.

On the shared host the interpolation and its checks cost 15 ms of
median CPU on the −X door over 20 warm runs. In a separate 20-pair
comparison the median for all six fits rose from 5.670 to 5.826 s.
The 95% bootstrap interval for the change included zero (−5.8 to
+10.1%, resampling adjacent pairs of opposite order together). Both
measurements used one logical CPU and one BLAS thread, excluding
mesh preparation, STEP, final grading and rendering.

### Reusing vertex weights in triangle checks

Compare `edgeEnergy` with `68e2374` using the same three focus steps.
Only the heights change during refinement. Read the original mesh
vertices' quintic weights from the probe rows and locate the knot
spans of each triangle once per fit. Gather the rows in mesh order
if other probes interrupt the vertices. Fall back to fresh calculations
when either allocation exceeds its 2 MiB limit. Recompute all 3D
errors, curvature bounds and adaptive samples on each trial.

Across the six windows, 83 checks needed six sets of span ranges.
All 57,354 adaptive samples remained. The largest set of ranges took
34,752 bytes. Median peak memory traced by Python rose by at most
0.034 MiB per window over four warm pairs. All 72 STEP data sections
and both zebra sheets matched. The six reopened windows kept A+
at 65, 129 and 257 stations. The triangle upper bound stayed at
0.499921 mm and RMS on 221,184 independent rays at 0.145526 mm.

Triangle checks including span setup took 134.1 → 123.6 ms CPU,
summing the six medians over 20 alternating warm pairs per window.
Resampling pairs within each window gave a 95% bootstrap interval
of 5.6–9.3% saved. All six medians fell.

In a separate 20-pair run, median CPU for all six fits went from
1.704 to 1.706 s. The 95% interval for savings included zero
(−1.6 to +2.9%, resampling adjacent pairs of opposite order together).
Both runs used one logical CPU and one BLAS thread, excluding mesh
preparation, STEP, final grading and rendering.

### Following peaks between quadrature samples

A focused step can move a peak off a quadrature node. Around each
local maximum of either net, sample both nets at the adjacent
midpoints and the vertex of a parabola through three stations per
axis. Include the original station and use one-sided triples at the
boundary. The parabola only selects sites. Recompute the spline
derivatives there and require the largest combined curvature and
reflection variation to fall. A failed trial can take a shorter step.
The blend above must pass this check too. This remains a sampled
comparison and can miss a peak.

On the same rear glass with `poles=(10, 12)`, compare the four-round
rim fit with one `edgeEnergy` step from `7e439da` and the new half
step. Reopen each STEP and search from every sampled local maximum
on a 401 × 401 grid augmented with knot lines, using full 3D derivatives.

| Rear glass | Rim | Old step | Half step |
|---|---:|---:|---:|
| Combined peak on fitting grid, 10⁻⁶/mm² | 0.990606 | 0.990558 | 0.990529 |
| Combined peak after search, 10⁻⁶/mm² | 0.990702 | 0.990730 | 0.990658 |
| Direction RMS, 32 lights, µrad/mm² | 0.29044 | 0.29266 | 0.29136 |
| Spacing RMS, 32 lights, µrad/mm² | 0.65850 | 0.65973 | 0.65902 |
| Triangle upper bound, mm | 0.472254 | 0.471943 | 0.472098 |

Both RMS components fell against the old step under all 32 lights
but stayed above the rim values in aggregate. Individual peaks rose
under 15 lights. The sixth-power integral rose 0.034% against the old
step and fell 0.160% against the rim. Across twelve decaying sine
scans, one focused step raised the independently estimated combined
peak on two scans before and none after. Eight improved and four
were unchanged.

Only the rear glass changed among the six 10 × 12 fits. The windshield
still missed A+ at that resolution. At the standard 12 × 12 all 72
STEP data sections matched. All six focused windows kept A+ at 65,
129 and 257 stations. These are separate open faces without joins.

Across 20 warm alternating pairs, the extra probes took a median
54 ms CPU in total for the six standard fits with three attempts.
Median fit CPU went from 3.791 to 3.784 s on a shared host. The 95%
bootstrap interval for savings spanned −9.4% to +8.7%, resampling
adjacent pairs together. The 10 × 12 rear glass with one attempt
went from 211 to 215 ms. Timings used one logical CPU and one BLAS
thread, excluding mesh preparation, STEP, final grading and rendering.

### Grouping reflection derivatives by component

Compare the three-step `edgeEnergy` run above with `94b0f9a`.
For the curvature and angular stripe losses, keep all samples of each
height derivative together. The sample order within each grid stays
the same. Write the fixed-slope curvature transform into the last
four columns of its derivative tensor, fill the first three from that
transform, then accumulate the light terms directly into their output
rows. The two slope derivatives still use complex steps.

Keep the original row layout for screen-space losses. Changing that
layout also changed the last digits of the windshield and both doors
in the `highlight` fit. With the row layout restored, all 72 STEP
data sections and both zebra sheets matched on this host.

Across the standard run, all 13,980,960 loss derivatives, 76 normal
equation systems and 83 triangle checks matched. Each reopened window
kept A+ at 65, 129 and 257 stations. The worst triangle upper bound
stayed at 0.499921 mm and RMS on 221,184 independent rays stayed at
0.145526 mm. These six open windows have no shared joins.

| Warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Seven fixed-slope derivatives | 187.2 ms | 161.3 ms | 10.0% to 19.4% |
| All nine loss derivatives | 527.3 ms | 502.9 ms | −0.4% to 8.5% |
| Six complete fits | 2.218 s | 2.107 s | 1.9% to 11.8% |

Derivative times sum per-window medians over 20 alternating pairs.
Resample pairs within windows for the 95% intervals. Time all six
fits separately over 20 alternating pairs, resampling adjacent pairs
of opposite order together. Use one logical CPU and one BLAS thread.
Exclude input preparation, STEP, grading and rendering.

On the 4,225-point rim grid for each reopened panel, peak scratch
space traced by Python for the fixed-slope calculation fell from
4.10 to 3.43 MiB. For complete fits the largest per-window median
fell from 13.345 to 13.316 MiB over four warm pairs.

### Computing section endpoints during curvature screening

Compare the same three-step `edgeEnergy` run with `8407966`.
On a complete rectangular polynomial spline the regular curvature
screen uses both tangents and both pure second derivatives at every
station. It needs positions only to test whether each section closes.
Keep the full V product at both U ends. Read the V ends from the
outer columns only when each end basis row selects one column exactly.
Shortening a general matrix product can round differently at the gap
threshold. Keep the full positions otherwise.

Compute the mixed derivative when the normal may need a pole limit.
Rational and wrapped splines, partial trims, comparisons with a form
or reference and dimensional reports keep their full grids.

All 417 grid reports matched. The 117 trials kept all 2,231,497
curvature samples and evaluated 95,900 endpoint positions for closure.
Both versions rejected the same 48 trials. All 72 STEP data sections
and both zebra sheets matched. The six reopened windows kept A+ at
65, 129 and 257 stations. The worst triangle bound stayed at 0.499921 mm
and RMS over 221,184 independent rays at 0.145526 mm. The windows
have no shared joins.

| Warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Curvature checks | 312.9 ms | 266.7 ms | 10.7% to 19.3% |
| Six complete fits | 2.184 s | 2.135 s | −5.5% to 8.3% |

Sum the per-window medians for screening and time the six fits
together separately. Use 20 alternating warm pairs on one logical
CPU with one BLAS thread, excluding input preparation, STEP, grading
and rendering. Bootstrap pairs within windows for the screen and
adjacent pairs of opposite order for complete fits.

Over four warm pairs the median peak traced by Python for one
143 × 143 screen fell from 3.93 to 3.01 MiB on each window.
For complete fits the largest per-window median rose from 13.31
to 13.52 MiB.

### Spacing adaptive comb stations

Both parameter axes need the same number of stations. A single span
can take all the spare steps at once. On several spans, clip the
sorted knot sequence to the trim and merge repeats and near neighbours.
Keep assigning steps wherever the pitch is at least half the widest.
Only sort when too few steps remain for a whole round. Equal pitches
still favour the earlier span. When step counts match, evaluate the
spans together, restarting at each knot to preserve rounding.

Compare with `a2228219` on the five STEP files from the
[joined Carrera benchmark](RESURFACE.md#playcanvas-carrera-4s) with
`--polish`. Across 20 reopened faces, 56,000 station coordinates on
240 grids matched bit for bit. The detailed A+ reports with automatic
grids and minimum counts of 12, 33, 65 and 129 matched apart from time.
The windshield still uses 41 stations per axis at the default minimum.
All five STEP data sections and nine images matched.

On one logical CPU with one BLAS thread, building the automatic grids
for all 20 faces took 3.54 → 1.04 ms over 96 alternating warm pairs.
With the shapes and evaluators already loaded, computing the adaptive
face reports took 67.38 → 63.64 ms over 72 pairs (median paired change
−8.3%, 95% bootstrap interval −14.2% to −2.8%, resampling adjacent
pairs of opposite order together). Full A+ checks including the joins
took 90.59 → 90.10 ms over 48 pairs. Their interval spanned −12.1%
to +0.2%, so the full check speed change is unresolved. The joined
polish batch with one GLB decode also showed no clear change over
24 pairs (1.426 → 1.388 s, interval −11.9% to +4.6%).

### Following a periodic trim across the seam

A STEP face can have a trim one period away from its spline knots.
The basis has a few extra end knots to evaluate the seam. These can
cover only part of the trim. Repeat the seam and interior knots in
every period the trim visits, as for a straight edge in UV. Then clip
and space the automatic grid as above. Fixed grids are unchanged.

In `test_adaptive_comb_catches_a_dent_beyond_the_periodic_seam` the
reopened cubic tube has a trim from −0.39 to 0.41. A single displaced
row affects only −0.227 to −0.223. At `802e11e1` the automatic grid
missed this interval and passed the dent. The corrected grid and
a uniform 801-station grid both reject it and pass the smooth tube.

For a separate check, take the first knot cell of the first reopened
face of each of the four passing joined polish windows. Append a
quintic return outside the trim and set the period origin at the
middle of the retained patch. In normalized patch coordinates insert
seven knots from 0.221 to 0.233 and six from 0.30 to 0.475, evenly
spaced in each group. Move the row supported on the six short spans
along the corner normal by ±0.1% of each column's chord length, or
leave it in place. Mirror the knot layout and repeat on both axes.

Of 32 deliberate defects on these periodic STEP copies, false A+
passes fell from 16 to zero. All 16 smooth controls passed. All 48
decisions and extrema counts matched a uniform 521 × 521 grid.
OpenCascade D1 at 12,288 separate sites per copy measured peak normal
changes of 12.91° to 13.12° on the edited patches. On the 24 copies
with missing spans the grid grew from 37 to 77 stations per axis.
Grading those 24 together took 22.83 → 56.40 ms over 24 alternating
warm pairs on one logical CPU with one BLAS thread and the STEP faces
already open. The other 24 took 68.45 → 68.07 ms.

The original Carrera windows are nonperiodic. All 56,000 station
coordinates on the 240 grids above, five STEP data sections and nine
images matched exactly. The wiper control still failed distance.
The five-window batch with one GLB decode took 1.114 → 1.135 s.
The 24 paired runs showed no clear change (+0.6%, 95% bootstrap
interval −8.7% to +7.4% using the resampling above).

### Choosing the inward derivative at a shifted knot

Two faces can reach the same knot at 1.1 and 0.1. Taking a remainder
first puts 1.1 just above 0.1, so both faces can report the right
derivative. Locate the span against the translated knots before
subtracting the shift. An exact hit keeps the choice of side. If
subtraction rounds an interior probe onto a knot, keep it one float
inside its span. This assumes the translated knots remain distinct.
Apply the same rule to partial combs ending at a cut inside the UV box.

In `test_periodic_join_keeps_the_inward_tangent_at_a_shifted_knot`
the control polygon gives a 0.428398° break after a 0.1 mm edit.
At `a478dd4c` the reopened STEP passed A+ with less than 10⁻¹²°
reported. It now fails the unchanged 0.05° limit and the smooth tube
still passes.

For a separate check use the same four Carrera cells and return arc
as above. In each direction insert 0.5 once and 2q five times in the
unit cell, with q = 0.30, 0.35 or 0.40. Move the last free pole before
2q in each column along the corner normal by ±0.4% of its distance to
the common pole, or leave it in place. Map the cell to [0, 0.5] with
period origin 0.25. Sew [0, q] to [q, 0.5] and reopen full-precision
STEP. The two trims now meet at 1 + q and q.

False A+ passes fell from 32 to zero on the 48 edited joins. All 24
smooth controls passed. The default and 257-sample edge checks agreed
on all decisions. OpenCascade `LocalD1` on the two explicit spans at
(i + √0.5) / 2048 for i = 0…2047 confirmed the default peak angles
within 0.0000012°. The original nonperiodic joined polish windows kept
identical STEP data and zebra renders. The wiper control still failed
distance validation.

Grading the 72 reopened controls together took 251 → 286 ms over 24
alternating warm pairs on one logical CPU with one BLAS thread. The
median paired change was +8.5% (95% block bootstrap interval −9.3%
to +25.4% as above). This leaves the size of any slowdown uncertain.

### Sampling open curvature combs in batches

For an open graph, `combs_only=True` rejects singular grids and skips
closure. Even a partial rectangle needs just the two tangents and two
pure second derivatives. Keep the inside limit at a trimmed knot and
the original matrix product shapes. Finish the V products for each
U derivative before starting the next U projection. Explicit trim
corrections, requested positions, wrapped and rational grids still
use the general evaluator.

Against `9fc5f6b4`, sample the reopened Carrera two-axis highlight
windshield at 65 equally spaced V stations in nine batches, each with
65,537 U stations. For comb generation alone the median fell from
575 to 426 ms over 16 alternating warm pairs on one CPU with one
BLAS thread. Peak traced allocations fell from 132.7 to 88.6 MB.
The cached 143 × 143 full grids showed no clear speed change.

All four derivative arrays and both combs matched bit for bit on
partial grids along both axes of the six windows. Across three fit
energies the 18 STEP data sections and 132 grading reports matched
apart from timing. The dense windshield scan still finds a 1.028°
bump at V = 0.59375 where 4,097 U stations give 0.704°.

### Shortening a repeated edge correction

Compare three `edgeEnergy` attempts with `221d539`. After a successful
edge step, another concentration of the sixth-power weights can lower
the peak while raising the area integral. Before any interior weighting,
fit a parabola through the integral at the start, midpoint and rejected
end of that step. Try its interior minimum once. Require the actual
quadratic and sixth-power integrals to fall, along with the peak and
current weighted loss. Reuse the opposing-trial checks on the shortened
net, including the staggered peak, combs and triangle certificate.

The +X door took 8.20% of the third step. This was the only change
in 72 STEP data sections. All six open windows kept A+ at 65, 129
and 257 stations. There are no shared joins.

| Reopened +X door | Before | After |
|---|---:|---:|
| Direction RMS, 32 lights, µrad/mm² | 2.80522 | 2.80482 |
| Spacing RMS, 32 lights, µrad/mm² | 14.20850 | 14.20831 |
| Reflection peak, 32 lights, µrad/mm² | 51.25137 | 51.25107 |
| Edge peak, 180 lights, µrad/mm² | 51.40498 | 51.40442 |
| RMS on 36,864 independent rays, mm | 0.1301411 | 0.1301410 |

Field RMS fell under all 32 lights. Seven individual peaks rose by
up to 0.00112 µrad/mm². Both triangle bounds rounded to 0.499915 mm
at 0.000001 mm precision. With six attempts the door's direction RMS
fell to 2.80063 but the 32-light peak rose to 51.25184.

The quadratic check rejected seven proposals that reduced the sixth
moment but spread variation on Gaussian crests. All 64 flat-base scans
kept their original nets. On two mirrored crests over a crowned base,
the shortened steps reduced field RMS by 0.077% and 0.079%.

Median CPU for the six fits went from 4.243 to 4.516 s over 20 warm
alternating pairs. The 95% interval for time saved spanned −13.5% to
+12.4% on the shared host, resampling adjacent pairs together. Use one
logical CPU and one BLAS thread, excluding preparation, STEP, grading
and rendering. In a separate 20-run sample on the +X door, the proposal
and validation helpers together took a median 20.9 ms CPU.

### Evaluating both nets at moving reflection peaks

Compare three `edgeEnergy` attempts with `e58ac7b`. At every local
maximum of either net, evaluate both nets on the same 4 × 4 grid.
With built-in lighting, process both together when the combined
sample count fits the existing quadrature budget. Larger batches
and custom lights keep separate evaluations. Equal pole counts
allow one basis recurrence for both axes, retaining each physical
length. Write the nine derivative grids directly into their columns
and release each complex slope residual before evaluating the next.

All 15 checks matched at all 11,248 sites per net, including the
derivatives and squared local variation. All 72 STEP data sections and
both zebra sheets matched. The six reopened windows kept A+ at 65,
129 and 257 stations. RMS stayed at 0.145526 mm on 221,184 independent
rays and the largest triangle bound was 0.499919 mm at 0.00001 mm
precision. These open windows have no shared joins.

| Warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Off-grid peak checks | 29.7 ms | 24.0 ms | 16.4% to 22.5% |
| Six complete fits | 1.923 s | 1.959 s | −5.7% to 4.0% |

Use 20 alternating warm pairs on one logical CPU with one BLAS thread.
Sum per-window medians for peak checks. Separately time all six fits
together, excluding preparation, STEP, grading and rendering. Bootstrap
pairs within windows for the checks and adjacent opposite-order pairs
for complete fits. The complete-fit interval includes zero.

A separate 20-pair run timed all three changed functions across the
six fits. The 347 tensor evaluations fell from 32.27 to 25.03 ms
median CPU (15.7% to 24.9% savings). The intervals for the residual
derivatives and the three functions together both included zero.

Across four warm pairs the largest median peak allocation traced by
Python rose from 1.41 to 2.06 MiB for an isolated peak check. For a
complete window fit the largest median fell from 13.52 to 13.21 MiB.

### Bounding projection workspace on dense height scans

Compare the same three `edgeEnergy` attempts with `fa095c6`. Evaluate
the probe residuals in blocks sized from the two basis widths and the
basis cache budget. Write them after the grid residuals in the original
order so the solver still selects active constraints globally. A lone
last row stays in the preceding block to avoid a matrix-vector product.

All 673 Porsche projections matched exactly. All 72 STEP data sections
and both zebra sheets matched. The six open windows kept A+ at 65, 129
and 257 stations, with no shared joins. The worst triangle upper bound
was 0.4999152 mm at 0.000001 mm precision. Blocked matrix products can
round differently. In 100 additional layout tests both versions rejected
the same four cases. Two results differed by up to 4.5 × 10⁻¹⁶ mm.

| Peak traced allocation during projection | Before | After |
|---|---:|---:|
| Hood | 2.06 MiB | 0.92 MiB |
| Roof | 1.15 MiB | 0.57 MiB |
| Four-patch cubic panel, 262,145 probes | 24.03 MiB | 6.28 MiB |

These are medians of four warm runs with the input arrays already
allocated. The cubic panel retained its 0.10 mm limit and all four
joins passed A+ after STEP readback at the same three densities.

Replaying the six projection sequences took 818 → 785 ms median CPU
(95% interval for savings 0.8–7.2%). Complete fits took 4.346 → 4.339 s
(−11.3% to +6.6%). Both comparisons used 20 alternating warm pairs
on one logical CPU with one BLAS thread, resampling adjacent pairs
together and excluding mesh preparation, STEP, grading and rendering.

### Assembling local Gram matrices for the reflection fit

Compare the three-step `edgeEnergy` command above with `a9e4f09`.
For each sample, NumPy can dispatch a symmetric rank-k update for
the small product PᵀP of residual derivatives. Fill the same matrix
with two rectangular products, one for the rows through the second
derivatives and one for the third derivatives. Both use every residual
component. Finish the right-hand side first so the two temporary
vectors are released before allocating the matrices.

All 12,582,864 local entries, 76 systems and 84 triangle checks matched
on this host. All 72 STEP data sections and both zebra sheets matched.
The six reopened windows kept A+ at 65, 129, 257 and 513 stations.
The largest triangle bound was 0.499919 mm at 0.00001 mm precision.
RMS on 221,184 independent rays stayed at 0.145526 mm. The windows
have no shared joins.

| Warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Normal equation assembly | 207.4 ms | 184.4 ms | 8.3% to 12.9% |
| Six complete fits | 1.778 s | 1.844 s | −6.8% to 6.7% |

Use 20 alternating warm pairs on one logical CPU with one BLAS
thread. Sum per-window medians for assembly, including tensor
contractions and excluding differentiation. Time the six fits
together separately, excluding preparation, STEP, grading and
rendering. Bootstrap pairs within windows for assembly and
adjacent pairs of opposite order for complete fits. The new version was faster in 13 of 20 pairs,
but the median increased and the interval includes zero.

Over four warm pairs the largest median peak allocation traced by
Python fell from 3.76 to 3.15 MiB for assembly and from 13.21 to
12.87 MiB for a complete window fit. Speed and rounding depend on
the BLAS implementation. The fitter supplies contiguous sample rows.
In 168 synthetic cases eight column-major inputs with 40 residuals
rounded differently. The maximum absolute change in a double-precision
local entry was 1.42 × 10⁻¹⁴.

### Reducing peak allocation during reflection fitting

Compare the same three-step `edgeEnergy` run with `483adb5`. Store
the unweighted curvature derivatives in the first four output rows
until every light has used them. Apply the higher-power correction
one residual at a time. Release the graph intermediates before the
light pass and the old eigenvectors before the next assembly.

| Largest median peak across six windows | Before | After |
|---|---:|---:|
| One complex slope evaluation | 5.10 MiB | 4.07 MiB |
| Seven fixed-slope columns | 3.43 MiB | 2.36 MiB |
| All nine columns including layout conversion | 6.33 MiB | 5.80 MiB |
| One complete window fit | 12.87 MiB | 11.39 MiB |

Measure each operation separately with `tracemalloc` over four
alternating warm pairs. For derivatives replay all 76 linearizations
and take the largest median. The inputs and the caller's buffer for
the seven columns are allocated before tracing. The complete fit
includes its own buffers. These peaks measure traced allocations
and exclude process overhead and untraced native memory.

| Warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Loss derivatives | 400.6 ms | 400.8 ms | −2.5% to 1.9% |
| Six complete fits | 1.778 s | 1.830 s | −6.2% to 3.5% |

Use 20 alternating warm pairs on one logical CPU with one BLAS
thread. Sum per-window medians for differentiation. Time all six
fits together separately, excluding preparation, STEP, grading and
rendering. Bootstrap pairs within windows for derivatives and
adjacent pairs of opposite order for complete fits.
Both intervals include zero. Each revision was faster in 10 of
20 complete fits.

All 13,980,960 loss derivatives, 76 systems, 72 STEP data sections
across the benchmark variants and both zebra sheets matched on this
host. The reopened windows retained 0.145526 mm RMS on 221,184
independent rays and a 0.499919 mm triangle bound at 0.00001 mm
precision. All six grade A+ at 65, 129, 257 and 513 stations. On
both revisions the rear glass grades `none` at 84, 172, 213, 368
and 464 stations with three curvature extrema. The grade depends
on sampling. The windows have no shared joins.

### Checking curvature reversals between fitting stations

Compare the three-step `edgeEnergy` command above with `7f1a8f0`.
The turn walk waits for curvature change times distance from the
last extreme to reach 1°. Distance can keep growing as curvature
starts to return. By the time the product reaches 1°, the walk can
have stepped past the dip and miss a subsequent turn.

During quartic and later refinement, keep the ordinary walk and run
a second one on the finest fitting grid (143 stations). At each
confirmed reversal the second walk starts the next leg at the more
extreme end of the interval that crossed the threshold. Use the
same flat-rest rule on each walk. Backtrack if either fails. A
coarse interval can span unrelated features, so the earlier grids
keep just the ordinary check. The public grade remains unchanged.

On reopened STEP the original grader passed the rear glass at A+
on 23 of 29 grids before and all 29 after. In addition to the four
usual and five problem grids above, check 31, 47, 59, 79, 101, 113,
131, 157, 179, 199, 229, 251, 283, 331, 379, 433, 491, 557, 641 and
727. The extra failure before was at 113. Along the single section
v = 0, sweeping every integer density from 31 to 2,048 reduced the
number with three significant turns from 18 to zero. This sampled
check can still miss turns elsewhere. All five other windows kept
identical STEP geometry. The six windows have no shared joins.

| Reopened rear glass | Before | After |
|---|---:|---:|
| RMS on 36,864 independent rays, mm | 0.128135 | 0.128092 |
| Maximum on those rays, mm | 0.456132 | 0.455818 |
| Reflection RMS, 32 lights, µrad/mm² | 0.78641 | 0.78298 |
| Reflection peak, 32 lights, µrad/mm² | 2.22063 | 2.23856 |
| Edge peak, 180 lights, µrad/mm² | 2.22175 | 2.23984 |

The sixth-power integral rose 2.36% on the glass at 16 Gauss points
per span. Across the six windows, RMS on 221,184 independent rays
fell from 0.145526 to 0.145520 mm. No ray exceeded 0.5 mm and the
triangle bound stayed at 0.499919 mm with 0.00001 mm precision.

| Median warm CPU | Before | After | 95% interval for change |
|---|---:|---:|---:|
| Rear glass | 275.8 ms | 324.1 ms | +10.5% to +23.4% |
| Six windows | 1912.0 ms | 1973.7 ms | +0.4% to +9.2% |

Time each workload separately over 20 alternating warm pairs on one
logical CPU with one BLAS thread. Bootstrap adjacent pairs of opposite
order together. Exclude source preparation, STEP, grading and rendering.

### Rechecking curvature after a shorter step

Compare the three-step `edgeEnergy` command above with `76683fd3`.
After a failed trial, check the same grid density first on the next
height net. Recompute all sampled curvature on the current face. A
pass clears the hint and still requires all four grids. Only the
finest grid checks both ends of a reversal, regardless of visit order.
If the next trial fails at a different density, this can cost an extra
grid evaluation.

The two walks find the same extrema until a reversal would choose
a different reference sample. Record that event in the ordinary walk
and run the second walk only on those rows. Apply the flat-rest rule
separately even when both walks count the same number of turns.

All 130 decisions matched. The 70 trials that passed curvature
screening still required 280 grid evaluations. The other 60 needed
128 instead of 200. On the rear glass alone the total fell from
179 to 109. Only 1,694 of 23,881 active rows on the finest grid
needed a second walk.

| Median warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Curvature checks | 337.7 ms | 264.5 ms | 11.2% to 25.1% |
| Rear-glass fit | 375.3 ms | 334.1 ms | 2.5% to 17.8% |
| Six complete fits | 2058.1 ms | 2139.3 ms | −8.9% to 2.3% |

Time 20 alternating warm pairs per workload on one logical CPU
with one BLAS thread. Bootstrap adjacent pairs of opposite order
together. Replay the same 130 faces and pole nets for the curvature
checks. Time the complete fits separately, excluding source
preparation, STEP, final grading and rendering.

The six fits took 3.9% longer at the median. In a separate 20-pair
check, alternating revisions on each panel before moving to the next
gave a 3.0% lower median total (95% interval for savings of −1.6%
to 6.9%). Neither run established a change in total fit time.

All 72 STEP data sections and both zebra sheets matched. On 221,184
fresh midpoint rays through the same mesh, RMS stayed at 0.145520 mm
with no errors over 0.5 mm. The triangle upper bound stayed at
0.499919 mm at 0.00001 mm precision. Both graders gave A+ on the 29
rear-glass grids above and nine grids per other window. An additional
4,608 sections at off-grid offsets had at most two significant turns
each. The six windows have no shared joins.

### Balancing average variation and perimeter peaks

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench/porsche_reflection.py porsche.glb out --triangle-precision .0001 --refine 4 --focus --focus-steps 3 --focus-interior --focus-edge-energy --balance-rim --repeats 1
```

Compare `edgeEnergy` at `c9d502ef` with `balancedRim` at the same
round budget. Set `balance_rim=True` in `highlight.fit` for rim or
focus refinement. On perimeter steps before any interior reweighting,
linearize the local variation vector and take the Hessian of its
sixth power. Include the quadratic face integral, scaled by the
fourth power of the current RMS variation so the two energy densities
match there. Only the proposed step changes. The original peak,
energy, RMS, comb and distance checks still decide acceptance.

On the reopened STEP windows, sample two Gauss points per axis in
each of 192 × 192 cells and 40 lights at `(i + .5) * 4.5 + .125`
degrees for i from 0 to 39. Average squared variation by surface area
within each window and give windows and lights equal weight. All
reflection values below are in µrad/mm².

| Six windows | Guarded fairfit | Original rim steps | Balanced rim steps |
|---|---:|---:|---:|
| Direction RMS | 1.477 | 1.884 | 1.787 |
| Spacing RMS | 7.622 | 8.538 | 8.419 |
| Field RMS | 7.764 | 8.744 | 8.606 |
| Field peak | 69.071 | 51.216 | 51.116 |
| RMS on 221,184 fresh midpoint rays, mm | 0.143467 | 0.145520 | 0.145494 |
| Median warm fit CPU, s | 0.201 | 1.967 | 2.057 |

Only the doors changed. Compared with the original rim steps,
direction RMS fell 8.75% on −X and 6.85% on +X. Spacing RMS fell
1.36% and 1.53%. Both measures improved under all 40 lights.
On a separate scan of 4,096 midpoints per edge at 180 lights
(`i + 0.61803398875` degrees), the worst peaks fell from 49.663 to
49.587 and 51.404 to 51.289. Individual peaks rose at 67 and 72
angles. The sixth-power face integrals at 16 Gauss points per span
rose 0.245% and 0.120%. On 16 synthetic crests and their transposes,
field RMS fell in 30 cases and tied in two, but the sampled peak
rose in 20 cases by up to 3.29%. The option is off by default.

All six balanced fits retained A+ on the grids above and stayed
within 0.5 mm over the clipped source triangles (largest upper bound
0.499917 mm at 0.00001 mm precision). The largest midpoint error
rose from 0.499284 to 0.499327 mm and RMS normal error against
triangle normals rose from 0.59752° to 0.59767°. These open windows
have no joins.

Time 20 alternating warm pairs per window on one logical CPU with
one BLAS thread, excluding mesh preparation, export, grading and
rendering. The median total rose 4.6% (95% bootstrap interval of
1.8% to 8.0%, resampling adjacent pairs of opposite order together).
Time guarded fairfit separately over 20 warm runs.

### Sharing the two slope derivatives during balanced rim fitting

Compare `balancedRim` in the preceding command with `f47314f6`.
Each complex slope step already evaluates the surface and lights.
Keep the two face derivatives before applying the local sixth power
and the edge weights. This preserves the area term even where the
powered residual or a rim weight vanishes. Compute the other seven
columns separately for each loss. Apply the radial correction one
residual at a time to make room for the saved columns. Custom fields
still differentiate both complete losses.

Only the doors took balanced rim steps. Across their nine systems,
complex graph evaluations fell from 36 to 18. All nine matrices and
right-hand sides matched exactly. The largest median peak allocation
traced by Python over four warm pairs stayed at 7.02 MiB per system
and 12.56 MiB per door fit.

| Median warm CPU | Before | After | 95% interval for savings |
|---|---:|---:|---:|
| Nine systems | 270.0 ms | 243.8 ms | 8.3% to 14.1% |
| Both doors | 732.6 ms | 674.8 ms | 5.6% to 11.0% |
| All six fits | 2036.9 ms | 1986.7 ms | −1.0% to 4.5% |

Replay the nine systems over 40 alternating pairs. Time complete fits
over 20 alternating pairs per window as above.
The door fits took 7.9% less CPU at the median and were faster in 18
of 20 pairs. The six-window median fell 2.5%, with an interval that
includes zero.

All 78 STEP data sections and both zebra sheets matched. The six
balanced windows retained A+ on 74 grading grids, with the same
0.499917 mm triangle upper bound. RMS stayed at 0.145494 mm on
221,184 midpoint rays and 0.145547 mm on another 884,736 disjoint
rays (384 × 384 per window). No ray missed by more than 0.5 mm.
The 40-light field RMS and peak stayed at 8.606 and 51.116 µrad/mm².
All 32 synthetic crest fits kept the same control points and decisions.

## Reducing peak error on the six trimmed faces

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m loadpath.benchmarks.highlightfit porsche.glb out --balanced --cubic --repeats 3
```

Use `highlightfit.fit_panel(points, triangles, band=.5, loss="cubic")`
to penalize large departures from the source. For distance d and band b
the loss is d² through b and (2d³/b + b²)/3 beyond b. Reweight each
Gauss–Newton step by max(1, d/b) while targeting the original unweighted
vertex RMS. This remains a soft penalty. If the first direction cannot
reduce the fairness objective, try an ordinary quadratic step. For
`energy="balanced"` the chosen loss sets the reference curvature fit,
then the angular pass preserves its RMS and peak vertex limits.

The angular fit now differentiates the mirror phase analytically on the
local quintic supports. Tests compare all nine derivative columns with
complex steps. The table uses the same four held-out lights as the
trimmed-face study. Times are median CPU seconds across three warm runs
for all six faces, excluding STEP. All 42 reopened faces graded A+.

| Fit | Direction rad/m | Log spacing /m | Centre RMS mm | Peak centre mm | Peak vertex mm | CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Scattered jerk | 2.448 | 4.083 | 0.455 | 1.956 | 2.542 | 0.022 |
| Fairfit variation | 2.400 | 4.179 | 0.473 | 1.924 | 2.365 | 0.396 |
| Angular | 2.345 | 3.887 | 0.476 | 2.088 | 2.578 | 0.415 |
| Balanced | 2.346 | 3.957 | 0.470 | 1.845 | 2.296 | 2.098 |
| Variation with cubic loss | 2.400 | 4.195 | 0.468 | 1.924 | 2.082 | 0.222 |
| Angular with cubic loss | 2.352 | 3.893 | 0.477 | 1.670 | 2.070 | 0.281 |
| Balanced with cubic loss | 2.335 | 3.952 | 0.470 | 1.843 | 2.082 | 2.544 |

Angular with cubic loss gave the lowest sampled peaks. Against the
quadratic variation baseline it reduced spacing variation on every face,
but the roof's direction variation rose 2.6% and the negative-X door's
peak centre error rose 2.1%. The balanced cubic fit gave the lowest
aggregate direction variation. These sampled errors leave the maximum
between samples unbounded. The default loss remains quadratic.

## Generated surfaces

Run `python -m loadpath.evals.surfaces.run` from the checkout with the surface
extra. Each JSON in `loadpath/evals/surfaces/cases` selects a generator or
names a STEP relative to the JSON file, e.g. `{"step": "housing.step"}`.
A case also says how many open edges its design has (`"openEdges": 6`,
default 0 for a closed solid). Any other count is class none.
The grader sees only the exported STEP. Peaks exclude designated creases.
A dash means no graded edge. Each column takes its own worst edge.

On 2026-12-31 the six-section handheld pod in `examples/freeform/pod.py`
gave the following readings (14.32 s together on four Xeon 8573C cores
with one BLAS thread and warm caches).

| Build | Graded | G0 mm | G1 deg | G2 /mm | Stripe kink deg | Stripe jump | Class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | 13/13 | 0.000393 | 0.04375 | 0.069574 | 180 | 27.364 | none |
| G2 | 13/13 | 0.000393 | 0.04375 | 0.000239 | 7.904 | 0.095 | none |

Both have zero open edges and six faces that fail the wiggle
row (four on the old 12-station comb).
The G2 build still exceeds the one-degree stripe kink limit.

### Blends

`python -m loadpath.evals.surfaces.run blends` rounds twelve parts with no original
two ways: the rolling ball (`softedge.soften`) and `vertexblend.round_edges`, which
draws edges and corners with matched curvature. "Smooth" counts shared edges inside
G1 0.05 degrees and the one-degree stripe limit, over every edge and with none set
aside as a crease. Read back from STEP on 2026-12-31:

| Part | Rolling ball, smooth edges | Class | Matched curvature, smooth edges | Class |
| --- | --- | --- | --- | --- |
| Box, every edge | 0/48 | none | 96/96 | A |
| Slanted wedge | 0/48 | none | 96/96 | A |
| Block with a pocket | 0/100 | none | 172/172 | A |
| Boss on a plate | 3/55 | none | 103/103 | A |
| Case, 5 mm uprights and 2 mm rims | 0/56 | none | 56/56 | A |
| Hole through a round bar, setback levelled | 6/14 | none | 14/14 | A |
| Spire, six faces at a point | 0/39 | none | 96/96 | A |
| Gable, two ridges and two valleys at a point | 8/95 | none | 145/145 | A |
| L of hipped roof on its walls | 12/133 | none | 209/209 | A |
| Round recess in a ball | 7/15 | none | 15/15 | A |
| Square recess in a ball | 4/60 | none | 84/84 | A |
| Groove across a ball | 4/46 | none | 84/84 | A |
| Together | 44/709 | | 1170/1170 | |

The worst matched edge is 0.00019 degrees off tangent and turns a stripe 0.55 degrees
(the groove). The round bar's hole needs `level=True`: at a constant setback its trim line
climbs and falls twice a turn, and the wall's curvature along such a line has eight extrema
whatever draws it. Levelled, the setback grows from 1.5 to at most 3.1 mm. No part reaches A+, which also asks for a
matched third derivative; the section does not try for one.

`recess.pocket` and `groove.groove` take `round_top` and `round_floor` for the same blend
at a rim and a floor. Their outlines are now smooth curves through the given points,
broken at corners over 30 degrees. A slot outline (arcs run into straights) passes on
every edge but eight of its faces have too many curvature extrema. A corner of more than
three faces needs all its edges blended in one call with one radius, and one direction that
sees every face. With a cylinder among four faces at a corner every edge passes, but one
face counts three extrema.
The groove has a long face trimmed short, which falls between 12 stations. `loadpath surface-check`
now reads such a face again with more.

Parts loadpath draws from fields use matched curvature too: where a boss, post or cut wall
meets the body in `loadpath build` (`sdf_kit.fillet_union`), exchanger hoods and wrapped
shells (`sdf_kit.smin`), and ribs, members and shroud bosses (`reconstruct._g2_union`). The
build fillet has the section above, sized so its tightest radius is the arc's it replaced: it
leaves each face at 1.24 radii instead of one and holds 13% more material. On a T-shaped rib
root (2D elastic, plane strain, three wall sizes, bending and pull) its peak stress is 2 to
6% under the arc's. Blends written in a field graph (`{"op": "union", "blend": ...}`) still
only match tangents.

### What the grader catches

`tests/test_surface_suite.py` checks the same path on two sewn patches.
The grader recovered both injected tilts (0.05 and 0.25 degrees) and
both curvature jumps (0.005 and 0.05 per mm) within 1e-9 in their units.
It flagged the larger tilt and the larger curvature jump (a stripe ending).
The flat control and both smaller changes passed. These examples check
the implementation of the limits. Human visibility still needs independent evidence.

The same test plants defects on a doubly curved sheet (100 x 80 mm, radii
80 and 120 mm). Two of them used to read A+:

- A 0.2 mm dent (5 mm sigma), a 0.05 mm dent (2 mm sigma) and a 0.1 mm wave
  (15 mm long) all bend the zebra plainly. The comb's fixed 12 stations
  stepped over them. `classa.check` and `loadpath surface-check` now take
  each face's stations from its own knots, at least four per span
  (`_comb_stations`), and up to four times that on a face where they find a
bump still under the limit. On 240 sheets with random local ripples, 222 over the
  limit, the fixed 12 missed 57 and four per span missed none, judged by 12
  per span. An explicit `grid` still means that many even stations.
- A raised bump of 0.1 mm (5 mm sigma) shows in zebra but stayed within one
  bump and one dip. A turn that cancels itself, in direction and place, is
  now read whole against the same 1 degree (`classa._bump`).
- A gap too wide to sew (0.002 mm and up) leaves no shared edge to grade.
  The suite compares the open edges with the declared count.

Known misses: a shallow wide raised bump (0.2 mm at 8 mm sigma passes, 0.3 mm
fails), and a bump on form that bends as much as the bump does. The rule
leaves those out because on tightly rounded skins it flagged lobes the
zebra did not show. Look at the zebra of any face that passes. The close-ups
from `--sheet` shade triangle normals, so their stripes are jagged on smooth
faces too. `surfacequality.zebra_scan` reads the spline.

### Scoring candidate bump windows

For each window, `classa._bump` subtracts the integrated cubic trend
at each station. Those residual turns are independent, so the compiler
can evaluate several at once. The smaller of the swings to either side
of zero, doubled, less the absolute net turn bounds the score from
above. The remaining penalty is twice the absolute offset divided by
the positive span. Skip the offset if the bound cannot beat the best
score. Only a possible new winner needs the curvature comparison with
the trend. This keeps the first marker on ties, even below one degree.

On the [joined Carrera polish run](RESURFACE.md#constraining-the-polish-on-individual-rays)
against `74f35e81`, all 132 grids (5,800 sections, including rejected
fits) gave identical scores and markers. In 20 alternating warm pairs
on one logical CPU, replaying those grids took 704 → 422 ms of median
CPU time. The extra scratch array costs eight bytes per station, at most
2,056 bytes here. With the JIT cache disabled, compiling and checking a
257 × 257 grid took longer, 2.42 → 2.87 s median CPU time in eight pairs.

#### Bounding shorter windows

For each left endpoint, visit the same right endpoints from far to
near. The centre stays fixed, so ties keep their marker. On the common
stations the measured turn cancels when comparing two residuals. The
integrated cubic trends agree in value and first two derivatives at the
left endpoint. Their difference on the shorter window therefore has
only cubic and quartic terms in the normalized distance `t`.

Let `w` be the shorter length, `W` the last fully measured length and
`c(w) = k[b] - k[a] - w (2 da + db) / 3`, with endpoint slopes `da, db`.
The change in residual turn has cubic coefficient
`d3 = w ((w/W)² c(W) - c(w))`. Its value at the new endpoint is the
new net turn less the stored residual there. The five degree-four
Bernstein coefficients are zero, zero, zero, `d3/4` and that endpoint
change. Their range bounds the change at every station. Widen the old
extrema by those bounds and a roundoff allowance for both trends. Only
skip a window if even this upper score cannot beat the current maximum
across the grid. Every survivor still uses the original station sums.

Against `f954af59` on the same 132 Carrera grids, this skipped 462,129
of 661,918 windows that passed the net-turn test, saving 35,909,951 of
52,819,466 residual evaluations. A separate instrumented replay evaluated
even the skipped stations and found none outside their bounds.

#### Sharing the maximum across directions

Each face reports one bump per grid. Start the V search with the best
U score, just as each row starts with the best from earlier rows. Only
a strict improvement moves the marker. Keep scores below one degree
because a small bump can trigger a finer grid. Start each new grid at
zero so a coarse result cannot mask a different peak on refinement.

Against `2cf9ac60`, the 66 pairs of directional grids from the joined
Carrera polish run kept every winning score, direction and station.
The same 661,918 windows passed the net-turn test. Residual evaluations
fell from 16,909,515 to 13,603,043 and offset sums from 10,840 to 2,902.
Replaying just the bump checks on one logical CPU took 18.9% less CPU
time by median paired change over 60 alternating warm pairs. The saving
depends on finding a competitive bump in U. The full five-window batch
with one decode showed no clear change over 40 pairs (95% bootstrap
interval from 7.6% faster to 11.0% slower).

#### Searching from both edges

Visit the first and last rows, then the next pair inwards. A strong
bump near either edge can rule out losing windows early. Keep the
original row order for ties. If a lower row index challenges the
current winner, pass the preceding floating-point value to the strict
comparison. This admits equality and nothing smaller. Recompute that
cutoff at each trim break so the first equal stretch on a row wins.

Against `070ff6eb`, capture the grids from the three screen fits with
four repair steps on the six triangle-bounded Carrera windows above.
Include STEP readback at 65 and 129 stations, default, 143 and 257.
On one CPU, replay of the 406 directional grids took 371 → 234 ms
(20 alternating warm pairs). The six two-axis fits took 526 → 478 ms
(16 pairs). The search order helps less when a strong score already
comes early. With rows reversed the replay took 234 → 243 ms, and the
132 joined polish grids took 78 → 79 ms in their original order.
All scores and markers matched in both orders. All 18 window and
five joined STEP data sections matched.

#### Screening the integrated cubic in Horner form

For a window still in contention, write the integrated trend as
`w t (k[a] + t (w da/2 + t (c(w) + t d)))`, where
`d = (k[a] - k[b])/2 + w (da + db)/4`. Compute the reciprocal of
`w` once. This gives the same quartic with fewer operations but can
round differently. Use it only to rule out losers. Double the roundoff
allowance above because a shorter window can depend on both the stored
extrema and a stored swing at its endpoint. Recompute every possible
winner in the original order, including cases within the allowance.

Against `54a41bb9`, this ruled out 176,121 of the 179,081 remaining
windows on the 132 joined Carrera grids. A separate replay checked
all 14,674,465 station estimates against the expanded integral. Every
score and marker matched. Median CPU time fell from 144 to 101 ms
(29.1% less by median paired change over 60 alternating warm pairs).
The full five-window batch showed no clear timing change. A second
pass costs time when many scores are close. On 2,000 synthetic grids
with uneven spacing, noise and cutoffs near the winning score, 63%
of screened windows needed both passes and CPU time rose 7.0%.

#### Bounding windows with a common right endpoint

Visit the same left endpoints in reverse order so a window can also
reuse a longer one ending at the same station. The centre stays fixed.
Measure distance back from the right endpoint and subtract each
window's net turn. Both residuals now start at zero. If `F(t)` is the
integrated trend divided by the span, `F(1) - F(1-t)` has cubic and
quartic coefficients `c(w) + 4d` and `-d`. The difference of the two
residuals on the shorter window is again a quartic with only those
two powers. Bound it with the same Bernstein controls, then add the
shorter window's net turn back. Store padded extrema and trend data
for each right endpoint in 1,920 bytes of scratch space per section.

Against `69fa2eb8` on the 132 joined Carrera polish grids, the number
of windows needing station scans fell from 179,081 to 98,380. All
23,680,593 station comparisons stayed inside the new bounds. Disabling
both earlier screens and evaluating the expanded integral gave the
same scores and markers. Warm scan CPU time fell from 96.1 to 82.5 ms
(15.0% less by median paired change over 60 alternating pairs on one
logical CPU, 95% bootstrap interval 12.1–18.1% less).
The full five-window batch with one decode showed no clear difference
over 20 pairs (interval from 14.5% faster to 2.0% slower).

On 2,000 uneven synthetic grids with noise and cutoffs near the winning
score, only 5.6% fewer windows needed scans. Maintaining the extra
bounds cost more than it saved there (10.9% more CPU over 40 pairs).

#### Finding the residual turn range

Both the Horner screen and the exact score need the minimum and
maximum residual turn, including zero at the left endpoint. Track
alternate stations independently and combine the two ranges at the
end. This halves the length of each chain of comparisons without
reordering the sums for turn or offset.

Against `7a6145e7`, all 132 Class A reports on six reopened Carrera
windows matched apart from elapsed time. The complete 513 × 513
windshield check took 126.7 → 119.4 ms and 140.3 → 133.6 ms in two
runs with opposite starting orders. Each time is a median over 24
warm pairs on one logical CPU. The median paired savings were 5.1%
and 4.8%. The default six-window check showed no clear timing change.
On 65 crosswise windshield sections at 65,537 stations, both versions
still found one section above 1°, peaking at 1.120°.

#### Bounding long bump windows with chords

On dense sections many windows survive the shared-endpoint bounds
but lose on offset. Divide the row into blocks of about √n stations
and measure the largest departure E of the accumulated turn from its
block chords. A window can cut a block short at either end. Its chord
then moves by at most E, giving a bound of 2E on the clipped block.
For the integrated trend add the linear interpolation error bound
max |T″| Δt² / 8 in normalized arc length, plus a rounding allowance.

This bounds both residual extrema and the mean residual turn. The
original trapezoids integrate a chord exactly and the normalized
weights sum to one. Each term counts twice, so add four times the
bound to the chord score before discarding a window. A possible
winner still gets the full station checks in the original order.

Compared with `14158b2c`, 65 crosswise sections of the reopened Carrera
windshield at 65,537 stations took 5.64 → 2.99 s for bump scoring alone
(12 warm pairs on one logical CPU). Complete 2,049 × 2,049 face checks
took 3.31 → 2.80 s (10 pairs). The 143 and 513 grids showed no speedup.
All 534 grid results matched. At 262,145 stations the same five of
65 sections in v = 0.5–0.75 exceeded 1° in each direction. The forward
peak remained 1.0801°.

#### Ruling out bumps on strongly changing form

The cubic trend interpolates both endpoints, so their absolute
curvature difference bounds its range from below. If even an upper
bound on the remaining curvature range is strictly smaller, the
final form test will reject the window. Check this after the chord
bound and before writing residual turns so a shorter window can still
read the previous trend. Ties go through the original calculation.

On a finite ordered section, group measured curvatures in blocks of
32 stations. Bound each power of the normalized distance by its values
at the ends of the part of the block inside the window. Keep the
station calculation's operation order and account for the sign of
each Hermite coefficient. Including the entire block for the measured
range can only widen the bound. Restrict this work to windows spanning
at least 2,048 intervals to amortize the extra scan.

Against `d1e5089e`, inspect 65 U sections at equally spaced V values
on the reopened Carrera highlight windshield. At 65,537 stations the
form bound rejected 1,009 of the 2,842 windows reaching it after the
chord check. A separate replay evaluated the form at every station
and confirmed each rejection. The peak stayed at 1.028° near
U = 0.50009, V = 0.59375. All 132 grading reports across the six
windows and three fit energies matched apart from elapsed time.

#### Catching a turn in the form

The cubic can start and end at the same curvature and still turn
sharply between them. Include its values at the centre and both
flanking extrema of the measured bump in the lower bound. All three
are stations the final comparison visits. Use its exact evaluation
order so their range cannot exceed the full sampled range, even on
uneven sections. The block bound on added curvature stays the same.

On the reopened two-axis Carrera windshield, walk 17 U sections at
equally spaced V values from 0.5 to 0.75 in both directions. At
65,537, 131,073 and 262,145 stations per section, 2,929 windows
reached this comparison. On those same windows the endpoints alone
ruled out 1,025 and the five samples ruled out 2,656. A separate
station walk confirmed every rejection. The exhaustive search gave
the same score and first winning station on all 102 walks.

Against `4f44d420`, the complete 65,537-station check of those 17
sections took 444 → 227 ms including derivatives. Loading both modules
separately and reversing the starting order gave 650 → 323 ms. Each
time is a median over 16 warm pairs on one logical CPU. Over the full
windshield, 65 U sections took 2.52 → 0.88 s and 2.87 → 1.10 s in
12 pairs per run. The corresponding V sections were slightly slower
at 629 → 644 ms and 716 → 731 ms. Short windows below the
2,048-interval cutoff skip this comparison.

#### When the added curvature spans more than the form

A long section with a local bump can pass the form comparison without
another walk. Subtract the same Hermite trend at the centre and its
two flanking extrema. Include zero at the start. Their range is a
lower bound on the full sampled range of added curvature. With endpoint
curvatures A and B, slopes a and b and arc length w, the cubic lies
between the smallest and largest of its Bernstein controls A,
A + wa/3, B − wb/3 and B. The normalized stations stay in [0, 1]
even after rounding on a nondecreasing arc. Pad both ends with the
existing rounding guard. Only a strict separation skips the curvature
comparison. The swing, offset penalty and tie order stay the same.

On the two-axis Carrera windshield from `e28a19f2`, 2,976 windows
reached these checks on the 102 walks described above. The new bound
settled 227 in favour of the added curvature. The block comparison
ruled out 2,717 as form. All 227 decisions matched the full sampled
comparison. Repeating the search without either bound kept every
score and first winning station. Six dome STEP examples gave another
1,004 such decisions across 240 walks, including a narrow dent.

After the other checks finished, 17 local U sections in both
directions took 222 → 209 ms at 65,537 stations, 441 → 413 ms at
131,073 and 978 → 875 ms at 262,145. These are median elapsed times
over 24, 16 and 12 alternating warm pairs on one Xeon 8573C logical
CPU, including derivatives. Over the whole windshield at 65,537
stations, 65 sections took 811 → 775 ms along U and 505 → 448 ms
along V. Full-span U was faster in only five of eight pairs. The
gain depends on how often the added range clears the bound. The
default face check took 16.23 → 16.39 ms across 32 pairs.

#### Choosing when to compare curvature ranges

Overlapping windows often fail the same test. When the cubic form's
curvature range exceeds the added range on a would-be winner, try
that exact comparison first on the next window that clears the
Horner screen. Keep the padded Horner range for shorter windows.
Return to scoring first when the form comparison lets a window
through. This avoids scanning curvature on every offset loss. A tie
in curvature ranges still qualifies, and every winning score uses
the expanded integral and offset in the original order.

Against `0b882111`, the complete check of the reopened Carrera
highlight windshield at 2,049 × 2,049 took 3.53 → 2.86 s (median of
10 alternating warm pairs on one logical CPU, excluding STEP I/O).
Default checks of all six faces split the 32 pairs evenly. Replaying
the expanded calculation on 17 local U sections at each of 65,537,
131,073 and 262,145 stations confirmed all 650 early form rejections.
Every score and first winning station matched. Five of 65 local cuts
still exceeded 1° at the finest spacing, peaking at 1.0801° forward.

#### Batching the net turn at shared endpoints

For a given centre, every left endpoint uses the same right endpoints.
Gather their arclengths, curvatures, accumulated turns and centred
slopes once. For each left endpoint compute the net turn across this
row of windows before scoring any of them. The net turn depends only
on the two endpoints. Visit the survivors in the original order so the
shared trend bounds and the first winning marker stay the same. Use
the extra 1,920 bytes of scratch space only for double precision.

Against `20d758e1`, the [joined Carrera polish run](RESURFACE.md#constraining-the-polish-on-individual-rays)
used 140 directional grids. The number of right endpoint slopes
computed fell from 5,022,999 to 209,782. Every net turn
matched the scalar calculation exactly, including the 3,895,883
windows rejected at this step. The expanded integral confirmed every
score and marker. The five STEP data sections and nine images matched
byte for byte.

Replaying those grids on one logical CPU took 121.27 → 100.10 ms
median CPU time over 60 alternating warm pairs. The median saving
within pairs was 21.4% (95% interval 17.7–26.3%, resampling adjacent
pairs of opposite order together). Gathering costs extra work on
sections with few left endpoints.

With shared compiled dependencies and no concurrent checks, one
decode and five exports with routine readback took 1.390 → 1.204 s
(24 warm pairs, median paired change −10.1%). The batch difference
was larger than the isolated scoring savings. A separate run with
concurrent checks showed no clear batch change over 20 pairs.

### Locating a bump on a zebra scan

Use `classa.section_bumps` to inspect a band of a regular, nonperiodic
`surfacing.Surface`. For example, walk U at 65 fixed V values on the
reopened Carrera highlight windshield.

```python
import numpy as np
from loadpath import classa

cuts = np.linspace(.5, .75, 65)
rows = classa.section_bumps(surface, "u", cuts, 262145)
peak = max(rows, key=lambda row: row["deg"])
```

Use `"v"` to walk V at fixed U, or `reverse=True` to start at the far
end. Each row gives the fixed parameter (`section`), the angle in degrees
(`deg`) and its normalized `uv` pair, or `None` for a zero score. On a
fixed-UV zebra scan, measure U from the left and V from the bottom.
The walk covers the entire underlying surface interval, ignoring trims.
This diagnostic leaves the grade unchanged and can miss peaks between cuts.

Before the finer repair, five forward cuts exceeded 1°, peaking at
1.080° near (0.50009, 0.58984). At 65,537 stations only three did.
With the finer repair, the same 65 forward cuts at 262,145 stations
peaked at 0.904° and the reverse cuts at 0.902°.
Weighting the bending per projected cell reduced these peaks to
0.710° forward and 0.712° reverse.
Across six windows, all 2,080 angles
and locations matched the batched grid and bump calculation on `ed0404ca`.
Streaming the derivatives for 65 full-span windshield U cuts at 262,145
stations took 3.75 s including scoring, down from 6.05 s with 22 batches
(median of six alternating warm pairs on one logical CPU, excluding STEP I/O).
Peak traced memory fell from 258 to 48 MB. At 4,097 stations the new scan
groups more cuts together and used 13.8 MB against 6.7 MB for nine batches.

#### Checking both ends of each cut

```python
forward, reverse = classa.section_bumps_both(surface, "u", cuts, 262145)
for a, b in zip(forward, reverse, strict=True):
    if max(a["deg"], b["deg"]) >= classa.KINK_DEG:
        print(a, b)
```

Both lists keep the order of `cuts`. The walks share the sampled speeds
and curvatures, then accumulate arc length and select extrema from each
end independently. Keep both locations. On the four-axis Carrera
windshield at V = 0.6640625, 1,048,577 stations gave 0.761° forward
near U = 0.130 and 1.265° in reverse near U = 0.500. Repeating the
walks with OpenCascade D2 derivatives gave the same peak stations.
At 16,385 stations only the forward walk exceeded 1° there. Check
multiple spacings when a reading matters.

Against two calls on `6249473c`, the paired scan of the two-axis
windshield band above took 4.94 s instead of 6.51 s (median of six
alternating warm pairs on one logical CPU, excluding STEP I/O).
Peak traced memory stayed at 48 MB. All 8,536 directional readings
and locations matched across the six windows, two alternative
windshield fits and finer checks of cuts straddling the limit.

For dense scans the diagnostic now keeps only the range of transverse
speeds while that range rules out a collapse on every cut. If it
cannot, the scan recovers earlier strips and checks each complete
row against its own median. Visiting both ends first limits the
extra work on a taper. A narrow spot inside a face can still require
repeating most of the derivative work.

Against `40fc4b08`, peak traced allocations on the reopened two-axis
windshield fell from 48.1 to 39.1 MB walking U and 46.9 to 34.8 MB
walking V (17 cuts from 0.5 to 0.75, 262,145 stations, both walks).
Time varied by case. All 904 dense windshield readings and 1,228
readings across the six windows and their alternative fits matched
in angle and location. The diagnostic leaves the grade unchanged.

Once the regularity checks pass, each open cut is one unbroken row.
Score that row directly and reuse one arc length buffer per batch.
For a reverse walk, flip the private curvature row in place, then
restore it. This keeps the same contiguous inputs as the face grader
and avoids compiling another version of the scorer. Accumulate arc
length from zero for each walk, reversing the actual parameter
intervals along with the speeds. Subtracting forward distances from
the total can round differently and move a peak.

Against `dc88db2e`, peak traced allocations on the reopened two-axis
windshield fell from 77.0 to 72.8 MB walking U and 68.3 to 64.1 MB
walking V (11 offset cuts, 524,289 stations each, both directions).
Median time fell from 1,342 to 1,330 ms along U and rose from 512
to 530 ms along V (eight warm pairs on one logical CPU). Shorter scans
can peak during derivative evaluation and save no memory. All 904 dense
windshield readings and 1,228 readings across the 18 fits retained
their angles and peak locations.

### How deep a wave inside a face is

`surface-check` also reports `faceWiggle` (`loadpath/facewiggle.py`). The `wiggle` row says that a face's
curvature turns too often; it gives no size, and it fails form as well as ripple: a pill's domed end, a waist
and four rounded corners all turn that often. For each face it fails, `faceWiggle` cancels the smallest
curvature turns until the section is as simple as the row allows, puts the largest wave cancelled down to form
(two round a closed section) and reads the next one, the wave that repeats: curvature from crest to trough, that over the
section's mean curvature, its turning, its height and where it is. It counts as a `ripple` past 1 degree and
4 um of height. The grade does not change.

The 4 um come from designers' own STEP files. The highest repeating wave on any B-spline face, 2026-12-31:

| Product | Spline faces | Highest wave um | Ripples |
| --- | --- | --- | --- |
| Flipper One | 874 | 3.8 | 1 |
| Flipper Zero body | 312 | 0.1 | 0 |
| Passport rear housing | 486 | 0.2 | 0 |
| NearDAP enclosure | 209 | 0.2 | 0 |
| TinyWATCH front | 65 | 0.3 | 1 |
| Ubo bottom cover | 24 | 0.1 | 0 |

The two flagged faces are thin rims: a bead that turns four bends in one face (Flipper One 3774) and the edge round
the watch case, whose corners each hold two teeth (TinyWATCH front 9). They are left out of the limit and stay
flagged. A sculpted side drawn as one large face turns as often as the body does: 25 of the Ploopy mouse's 2872 faces
pass both limits, so do not read this row on a shell like that without its zebra. A single lump is left to the
bump rule above.

### Grades that changed on 2026-12-31

Files that graded A or A+ at 12 stations, read again.

| File | Before | Now |
| --- | --- | --- |
| Carrera hood, roof, windshield, rear glass (`budget` fits, the A+ rows above) | A+ | A+ |
| Carrera hood (`default` fit) | A+ | none, 3 extrema |
| Carrera roof (`matched` fit) | A+ | none, 3 extrema |
| Carrera windshield (`matched` fit) | A+ | none, 3 extrema |
| Seven cap and liner parts of the phone mount, its hinge pin, a filled patch and the box with leg | A+ | A+ |
| The blends above and the grip and mouse from two or three views (RESURFACE.md) | as listed | same |

| Flipper One exterior, first sealed run (RESURFACE.md, 52 faces) | A | A |
| The four Porsche panels in the picture above, quintic fits | A+ | A+ |
| 2 × 2 patch networks and joined windows, all whose measured grade was A+ | A+ | A+ |
| Trimmed paint and glazing, 163-face cuts, repairs and inner patches | A+ or A | same |
| Six-window reflection fits, windshield | A+ | none, a bump of 1.5 to 2.2 degrees |
| Six-window reflection fits, the other five | A+ | A+ |

The first three failures already failed at 36 stations, which the published table used.
A claim made with `surface-check` at its old default needs a new run. Skins
that failed before fail on more faces: pebble 36 to 63 of 508, arm link 235
to 292 of 406. On the rippled cube, `cagefair` was credited with taking the
worst face from 7 extrema to 3. Even combs of 24 to 96 read 7 to 6, and the
default reads 7 both times. The skin's total falls from 38 to 31.

The Porsche rows come from regenerating the benchmarks in this file and
RESURFACE.md and grading 603 STEP files with the grader before and after
the change. Two of the 163 faces from `--wraps --fair` read a bump of 1.05
to 1.08 degrees at 65 and 129 stations and pass by default, and the sixth
trim from `highlightfit` counts a third extremum at 129 alone. The old
grader disagreed with itself on the same faces.
